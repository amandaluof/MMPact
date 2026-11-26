"""Summary generation and summary-conditioned QA over TraVQA.

Run directory layout::

    run.json
    summaries/<trajectory>/<level>/seed_<s>/{response.json,raw_output.txt,meta.json}
    memories/<trajectory>/<level>/seed_<s>/{content.json,images/,alerts.json,report.json}
    qa/<qa_name>/qa.json
    qa/<qa_name>/answers/<trajectory>/<level>/seed_<s>/<question_id>/{response.json,result.json}
    qa/<qa_name>/memory_costs/<trajectory>/<level>/seed_<s>.json
    qa/<qa_name>/report.json, report.md

A call with a saved terminal response is never repeated. A call that failed
without a terminal response (transport error, server error, capacity) is left
pending and is attempted again the next time the same command is run.
"""
from __future__ import annotations

import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import __version__
from .client import ApiError, ChatClient, build_payload, encode_messages, memory_tokens, terminal_content
from .data import TraVQA, history_messages, image_sources, question_content, task_text
from .memory import build_memory, cost_parts, load_memory_parts
from .prompts import OUTPUT_MODE, prompt_digests, render_qa_prompt, render_summary_prompt

OPTION_LABELS = ("A", "B", "C", "D")
_print_lock = threading.Lock()


def log(**fields) -> None:
    with _print_lock:
        print(json.dumps(fields, ensure_ascii=False), flush=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _identity(config: dict) -> dict:
    """Settings that define an experiment; the endpoint and credentials do not."""
    return {key: config[key] for key in ("model", "temperature", "max_output_tokens") if key in config} | {
        "extra_body": config.get("extra_body", {})}


# ---------------------------------------------------------------------------
# Request construction
# ---------------------------------------------------------------------------

def summary_messages(dataset: TraVQA, trajectory: dict, system_instruction: str) -> list:
    """System instruction followed by the task and the chronological text-image history."""
    return ([{"role": "system", "content": [{"type": "text", "text": system_instruction}]}]
            + history_messages(dataset, trajectory))


def qa_messages(trajectory: dict, memory_parts: list, question: dict, system_instruction: str) -> list:
    """Task instruction, compacted history and one question; no original records."""
    context = (task_text(trajectory)
               + f"\nSummary cutoff: original step {trajectory['cutoff_step']}. "
               "The supplied summary was generated without this question. "
               "No original trajectory records are supplied.\n")
    return [
        {"role": "system", "content": [{"type": "text", "text": system_instruction}]},
        {"role": "user", "content": [{"type": "text", "text": context}]},
        {"role": "user", "content": [dict(part) for part in memory_parts]},
        {"role": "user", "content": question_content(question)},
    ]


# ---------------------------------------------------------------------------
# Run bookkeeping
# ---------------------------------------------------------------------------

def open_run(run_dir: Path, dataset: TraVQA, method: str, config: dict, levels, seeds,
             prompt_dir=None) -> dict:
    """Create ``run.json`` or check that a continued run uses the same experiment."""
    identity = {"method": method, "dataset": dataset.source, "summary": _identity(config),
                "prompts": prompt_digests() if prompt_dir is None else {"prompt_dir": str(prompt_dir)}}
    path = run_dir / "run.json"
    if path.exists():
        run = read_json(path)
        for key, value in identity.items():
            if run[key] != value:
                raise ValueError(f"{path} was created with a different {key}; use a new run directory")
    else:
        run = {**identity, "mmpact_version": __version__, "dataset_revision": dataset.revision,
               "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "levels": [], "seeds": [], "trajectories": []}
    run["levels"] = [level for level in dict.fromkeys(run["levels"] + list(levels))]
    run["seeds"] = sorted(set(run["seeds"]) | set(seeds))
    run["trajectories"] = sorted(set(run["trajectories"]) | set(dataset.trajectories))
    save_json(path, run)
    return run


def _append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _capacity(client: ChatClient, payload: dict, config: dict) -> int | None:
    """Input tokens when token counting is enabled; raises if the request cannot fit."""
    if not config.get("count_tokens"):
        return None
    count = client.count_tokens(payload["messages"])
    limit = config.get("context_length")
    if limit and count + config["max_output_tokens"] > limit:
        raise ApiError(f"Context capacity exceeded: {count} input + {config['max_output_tokens']} output "
                       f"> {limit}; inputs are never truncated")
    return count


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def summarize(run_dir, dataset: TraVQA, method: str, config: dict, levels, seeds,
              workers: int = 1, prompt_dir=None, client_factory=ChatClient) -> dict:
    """Generate summaries and build their memories. Returns counts by outcome."""
    run_dir = Path(run_dir)
    open_run(run_dir, dataset, method, config, levels, seeds, prompt_dir)
    counts = {"reused": 0, "generated": 0, "failed": 0}
    lock = threading.Lock()

    def one_trajectory(trajectory_id: str) -> None:
        trajectory = dataset.trajectories[trajectory_id]
        client = client_factory(config)
        pending = [(level, seed) for level in levels for seed in seeds
                   if not (run_dir / "summaries" / trajectory_id / level / f"seed_{seed}" / "response.json").exists()]
        sources = image_sources(dataset, trajectory) if OUTPUT_MODE[method] == "multimodal" else []
        # Encode the history once: every level and seed shares it, which also lets
        # the server reuse its prefix cache when the calls run consecutively.
        history = encode_messages(history_messages(dataset, trajectory)) if pending else None
        for level in levels:
            prompt = render_summary_prompt(method, level, prompt_dir)
            system = {"role": "system", "content": [{"type": "text", "text": prompt["system"]}]}
            input_tokens = None
            for seed in seeds:
                folder = run_dir / "summaries" / trajectory_id / level / f"seed_{seed}"
                outcome = "reused"
                if not (folder / "response.json").exists():
                    payload = build_payload([system] + history, prompt["final"], config, seed)
                    try:
                        if input_tokens is None:
                            input_tokens = _capacity(client, payload, config)
                        started = time.monotonic()
                        body = client.chat(payload)
                        finish, raw = terminal_content(body)
                        if finish not in ("stop", "length"):
                            save_json(folder / f"rejected_response_{time.time_ns()}.json", body)
                            raise ApiError(f"Nonterminal finish_reason: {finish}")
                    except ApiError as exc:
                        _append(folder / "errors.jsonl", {"time": time.time(), "error": str(exc)})
                        log(stage="summary", trajectory=trajectory_id, level=level, seed=seed,
                            status="failed", error=str(exc)[:300])
                        with lock:
                            counts["failed"] += 1
                        continue
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / "raw_output.txt").write_text(raw, encoding="utf-8")
                    save_json(folder / "meta.json", {
                        "trajectory_id": trajectory_id, "method": method, "level": level, "seed": seed,
                        "finish_reason": finish, "usage": body.get("usage", {}),
                        "input_tokens": input_tokens, "seconds": time.monotonic() - started})
                    save_json(folder / "response.json", body)  # written last: marks the call as done
                    outcome = "generated"
                _ensure_memory(run_dir, trajectory_id, level, seed, method, sources)
                with lock:
                    counts[outcome] += 1
                if outcome == "generated":
                    log(stage="summary", trajectory=trajectory_id, level=level, seed=seed, status="done")

    _map(one_trajectory, sorted(dataset.trajectories), workers)
    return counts


def _ensure_memory(run_dir: Path, trajectory_id: str, level: str, seed: int, method: str, sources: list) -> None:
    summary = run_dir / "summaries" / trajectory_id / level / f"seed_{seed}"
    folder = run_dir / "memories" / trajectory_id / level / f"seed_{seed}"
    if (folder / "report.json").exists():
        return
    if folder.exists():  # interrupted while materializing; rebuilt from the saved summary
        shutil.rmtree(folder)
    finish, raw = terminal_content(read_json(summary / "response.json"))
    report = build_memory(raw, finish, OUTPUT_MODE[method], sources, folder)
    for alert in report["alerts"]:
        if alert["kind"] != "no_image_references":
            log(stage="memory", trajectory=trajectory_id, level=level, seed=seed, alert=alert["kind"])


# ---------------------------------------------------------------------------
# QA
# ---------------------------------------------------------------------------

def answer_questions(run_dir, dataset: TraVQA, config: dict, qa_name: str = "default", qa_seed: int = 0,
                     levels=None, seeds=None, workers: int = 1, client_factory=ChatClient) -> dict:
    """Answer every question on every available memory. Returns counts by outcome."""
    run_dir = Path(run_dir)
    run = read_json(run_dir / "run.json")
    levels = list(levels or run["levels"])
    seeds = list(seeds if seeds is not None else run["seeds"])
    qa_root = run_dir / "qa" / qa_name
    identity = {"qa": _identity(config), "qa_seed": qa_seed}
    if (qa_root / "qa.json").exists():
        if read_json(qa_root / "qa.json") != identity:
            raise ValueError(f"QA '{qa_name}' was started with different settings; choose another --qa-name")
    else:
        save_json(qa_root / "qa.json", identity)
    prompt = render_qa_prompt()
    counts = {"reused": 0, "answered": 0, "failed": 0, "no_memory": 0}
    lock = threading.Lock()

    def bump(key: str, amount: int = 1) -> None:
        with lock:
            counts[key] += amount

    def one_trajectory(trajectory_id: str) -> None:
        trajectory = dataset.trajectories[trajectory_id]
        questions = dataset.questions_for(trajectory_id)
        client = client_factory(config)
        for level in levels:
            for seed in seeds:
                memory = run_dir / "memories" / trajectory_id / level / f"seed_{seed}"
                if not (memory / "report.json").exists():
                    bump("no_memory", len(questions))
                    continue
                parts = load_memory_parts(memory)
                cost_path = qa_root / "memory_costs" / trajectory_id / level / f"seed_{seed}.json"
                if config.get("count_tokens") and not cost_path.exists():
                    try:
                        save_json(cost_path, memory_tokens(client, cost_parts(parts)))
                    except ApiError as exc:
                        log(stage="memory_cost", trajectory=trajectory_id, level=level, seed=seed,
                            status="failed", error=str(exc)[:300])
                for question in questions:
                    qid = question["question_id"]
                    folder = qa_root / "answers" / trajectory_id / level / f"seed_{seed}" / qid
                    if (folder / "result.json").exists():
                        bump("reused")
                        continue
                    messages = qa_messages(trajectory, parts, question, prompt["system"])
                    payload = build_payload(encode_messages(messages), prompt["final"], config, qa_seed)
                    try:
                        input_tokens = _capacity(client, payload, config)
                        body = client.chat(payload)
                        finish, raw = terminal_content(body)
                        if finish not in ("stop", "length"):
                            save_json(folder / f"rejected_response_{time.time_ns()}.json", body)
                            raise ApiError(f"Nonterminal finish_reason: {finish}")
                    except ApiError as exc:
                        _append(folder / "errors.jsonl", {"time": time.time(), "error": str(exc)})
                        log(stage="qa", question=qid, level=level, seed=seed, status="failed",
                            error=str(exc)[:300])
                        bump("failed")
                        continue
                    prediction = raw.strip()
                    valid = finish == "stop" and prediction in OPTION_LABELS
                    save_json(folder / "response.json", body)
                    save_json(folder / "result.json", {
                        "question_id": qid, "trajectory_id": trajectory_id, "level": level,
                        "summary_seed": seed, "qa_seed": qa_seed, "finish_reason": finish,
                        "valid": valid, "prediction": prediction if valid else None,
                        "usage": body.get("usage", {}), "input_tokens": input_tokens})
                    bump("answered")
                    log(stage="qa", question=qid, level=level, seed=seed, status="done", valid=valid)

    _map(one_trajectory, [tid for tid in run["trajectories"] if tid in dataset.trajectories], workers)
    return counts


def _map(function, items, workers: int) -> None:
    if workers <= 1:
        for item in items:
            function(item)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(function, items))
