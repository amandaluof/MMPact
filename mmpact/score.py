"""Accuracy and summary-cost report for one run and one QA model.

Definitions (the same as in the paper):

* Accuracy for one budget level and summary seed is ``correct / all questions`` of
  the group. A QA output is valid only if generation finished normally and the
  final content is exactly ``A``, ``B``, ``C`` or ``D``; anything else is incorrect.
* The reported accuracy is the mean over summary seeds, with the sample standard
  deviation (``ddof=1``) across seeds.
* Summary cost is the memory's text plus image tokens, averaged over the distinct
  trajectories of the group for each seed, then over seeds.

A group/level with missing answers is marked ``provisional``: its accuracy is then
``correct / answered`` and must not be reported as a final score.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from .data import TraVQA
from .pipeline import read_json, save_json

TASK_NAMES = {"current": "Current task", "follow_up": "Follow-up task"}


def question_groups(questions: list) -> dict:
    groups = {"All": list(questions)}
    for task, name in TASK_NAMES.items():
        groups[name] = [q for q in questions if q["task_type"] == task]
    for evidence in ("Screenshot Text", "Visual Information"):
        groups[evidence] = [q for q in questions if q["evidence_group"] == evidence]
    for task, name in TASK_NAMES.items():
        for evidence in ("Screenshot Text", "Visual Information"):
            groups[f"{name} / {evidence}"] = [q for q in questions
                                              if q["task_type"] == task and q["evidence_group"] == evidence]
    return {name: rows for name, rows in groups.items() if rows}


def _mean_sd(values: list) -> tuple:
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else None)


def score(run_dir, dataset: TraVQA, qa_name: str = "default") -> dict:
    run_dir = Path(run_dir)
    run = read_json(run_dir / "run.json")
    qa_root = run_dir / "qa" / qa_name
    answers = dataset.answers()
    questions = [q for q in dataset.questions if q["trajectory_id"] in run["trajectories"]]
    levels, seeds = run["levels"], run["seeds"]

    results, costs, statuses = {}, {}, {}
    for level in levels:
        for seed in seeds:
            for question in questions:
                tid, qid = question["trajectory_id"], question["question_id"]
                path = qa_root / "answers" / tid / level / f"seed_{seed}" / qid / "result.json"
                if path.exists():
                    result = read_json(path)
                    results[level, seed, qid] = {
                        "valid": result["valid"],
                        "correct": bool(result["valid"] and result["prediction"] == answers[qid])}
            for tid in run["trajectories"]:
                path = qa_root / "memory_costs" / tid / level / f"seed_{seed}.json"
                if path.exists():
                    costs[level, seed, tid] = read_json(path)
                report = run_dir / "memories" / tid / level / f"seed_{seed}" / "report.json"
                if report.exists():
                    statuses[level, seed, tid] = read_json(report)["status"]

    table = {}
    for name, group in question_groups(questions).items():
        trajectories = sorted({q["trajectory_id"] for q in group})
        table[name] = {}
        for level in levels:
            seed_accuracy, seed_tokens, answered, correct, invalid = [], [], 0, 0, 0
            for seed in seeds:
                rows = [results[level, seed, q["question_id"]] for q in group
                        if (level, seed, q["question_id"]) in results]
                answered += len(rows)
                correct += sum(row["correct"] for row in rows)
                invalid += sum(not row["valid"] for row in rows)
                if len(rows) == len(group):
                    seed_accuracy.append(sum(row["correct"] for row in rows) / len(group))
                observed = [costs[level, seed, tid] for tid in trajectories if (level, seed, tid) in costs]
                if len(observed) == len(trajectories):
                    seed_tokens.append({key: statistics.mean(c[key] for c in observed)
                                        for key in ("text", "image", "total")})
            planned = len(group) * len(seeds)
            complete = len(seed_accuracy) == len(seeds)
            mean, sd = _mean_sd(seed_accuracy) if complete else (None, None)
            token_mean, token_sd = _mean_sd([t["total"] for t in seed_tokens]) \
                if len(seed_tokens) == len(seeds) else (None, None)
            table[name][level] = {
                "questions": len(group), "trajectories": len(trajectories), "seeds": len(seeds),
                "planned": planned, "answered": answered, "correct": correct, "invalid": invalid,
                "provisional": not complete,
                "accuracy_mean": mean, "accuracy_sd": sd,
                "accuracy_answered": correct / answered if answered else None,
                "summary_tokens_mean": token_mean, "summary_tokens_sd": token_sd,
                "summary_text_tokens_mean": _mean_sd([t["text"] for t in seed_tokens])[0]
                if len(seed_tokens) == len(seeds) else None,
                "summary_image_tokens_mean": _mean_sd([t["image"] for t in seed_tokens])[0]
                if len(seed_tokens) == len(seeds) else None,
            }
    memory_status = {}
    for status in statuses.values():
        memory_status[status] = memory_status.get(status, 0) + 1
    report = {"run": str(run_dir), "qa_name": qa_name, "method": run["method"],
              "summary_model": run["summary"]["model"],
              "qa_model": read_json(qa_root / "qa.json")["qa"]["model"] if (qa_root / "qa.json").exists() else None,
              "levels": levels, "seeds": seeds,
              "planned_summaries": len(run["trajectories"]) * len(levels) * len(seeds),
              "memories": len(statuses), "memory_status": memory_status, "groups": table}
    save_json(qa_root / "report.json", report)
    (qa_root / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def _format(mean, sd, scale=1.0, digits=2) -> str:
    if mean is None:
        return "n/a"
    text = f"{mean * scale:.{digits}f}"
    return text + (f" ± {sd * scale:.{digits}f}" if sd is not None else "")


def render_markdown(report: dict) -> str:
    lines = [f"# {report['method']} | summary: {report['summary_model']} | QA: {report['qa_model']}", "",
             f"Seeds: {report['seeds']}. Memories built: {report['memories']} of "
             f"{report['planned_summaries']} planned ({json.dumps(report['memory_status'])}).", "",
             "| Group | Level | Questions | Accuracy (%) | Summary tokens | Answered | Invalid |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, levels in report["groups"].items():
        for level, row in levels.items():
            if row["provisional"]:
                accuracy = (_format(row["accuracy_answered"], None, 100) + " (provisional)"
                            if row["answered"] else "n/a")
            else:
                accuracy = _format(row["accuracy_mean"], row["accuracy_sd"], 100)
            tokens = _format(row["summary_tokens_mean"], row["summary_tokens_sd"], 1, 0)
            lines.append(f"| {name} | {level} | {row['questions']} | {accuracy} | {tokens} | "
                         f"{row['answered']}/{row['planned']} | {row['invalid']} |")
    return "\n".join(lines) + "\n"
