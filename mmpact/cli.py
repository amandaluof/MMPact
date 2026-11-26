"""Command line interface: ``mmpact summarize | qa | score | run | prompt | check-data``."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import LEVELS, METHODS
from .data import load_travqa, sha256_file
from .prompts import check_levels, render_qa_prompt, render_summary_prompt

DEFAULT_SEEDS = [0, 1, 2, 3, 4]


def _stage_config(path: Path, stage: str, base_url: str | None) -> dict:
    """Merge a config file's shared settings with its ``summary`` or ``qa`` section."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    config = {key: value for key, value in raw.items() if key not in ("summary", "qa")}
    config.update(raw.get(stage, {}))
    if base_url:
        config["base_url"] = base_url
    missing = [key for key in ("base_url", "model", "temperature", "max_output_tokens") if key not in config]
    if missing:
        raise SystemExit(f"{path}: missing {missing} for stage '{stage}'")
    return config


def _dataset(args):
    source = args.dataset or os.environ.get("TRAVQA_DATASET")
    if not source:
        raise SystemExit("Pass --dataset (a local directory or a Hugging Face dataset ID) or set TRAVQA_DATASET")
    return load_travqa(source, trajectories=args.trajectories, revision=args.revision)


def _add_data(parser) -> None:
    parser.add_argument("--dataset", help="Local TraVQA directory or Hugging Face dataset ID")
    parser.add_argument("--revision", help="Dataset revision (Hugging Face only)")
    parser.add_argument("--trajectories", nargs="+", metavar="ID",
                        help="Restrict to these trajectory IDs (default: all)")


def _add_run(parser) -> None:
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="Model and sampling settings (JSON)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Trajectories processed concurrently; calls within a trajectory stay sequential")


def _add_summary(parser) -> None:
    parser.add_argument("--method", choices=METHODS, default="mmpact")
    parser.add_argument("--levels", nargs="+", default=list(LEVELS), choices=LEVELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS, help="Summary seeds")
    parser.add_argument("--prompt-dir", type=Path, help="Use prompt files from this directory instead")
    parser.add_argument("--summary-base-url", help="Override the summary endpoint from the config")


def _add_qa(parser) -> None:
    parser.add_argument("--qa-name", default="default",
                        help="Label for this QA model; results go to qa/<qa-name>/")
    parser.add_argument("--qa-seed", type=int, default=0)
    parser.add_argument("--qa-config", type=Path, help="Config for the QA model (default: --config)")
    parser.add_argument("--qa-base-url", help="Override the QA endpoint from the config")


def cmd_summarize(args) -> dict:
    from .pipeline import summarize
    config = _stage_config(args.config, "summary", args.summary_base_url)
    counts = summarize(args.run_dir, _dataset(args), args.method, config, check_levels(args.levels),
                       args.seeds, workers=args.workers, prompt_dir=args.prompt_dir)
    print(json.dumps({"summaries": counts}))
    return counts


def cmd_qa(args) -> dict:
    from .pipeline import answer_questions
    config = _stage_config(args.qa_config or args.config, "qa", args.qa_base_url)
    counts = answer_questions(args.run_dir, _dataset(args), config, qa_name=args.qa_name,
                              qa_seed=args.qa_seed, workers=args.workers)
    print(json.dumps({"qa": counts}))
    return counts


def cmd_score(args) -> None:
    from .score import render_markdown, score
    print(render_markdown(score(args.run_dir, _dataset(args), args.qa_name)))


def cmd_run(args) -> None:
    summary = cmd_summarize(args)
    qa = cmd_qa(args)
    cmd_score(args)
    if summary["failed"] or qa["failed"] or qa["no_memory"]:
        raise SystemExit("Some calls did not complete; rerun the same command to continue. "
                         "Scores above are provisional.")


def cmd_prompt(args) -> None:
    if args.stage == "qa":
        print(json.dumps(render_qa_prompt(), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(render_summary_prompt(args.method, args.level, args.prompt_dir),
                         ensure_ascii=False, indent=2))


def cmd_check_data(args) -> None:
    dataset = _dataset(args)
    images = mismatched = 0
    for trajectory in dataset.trajectories.values():
        for record in trajectory["records"]:
            if record.get("image_id") is None:
                continue
            images += 1
            if sha256_file(dataset.image_path(record["image"])) != record["image_sha256"]:
                mismatched += 1
                print(f"checksum mismatch: {record['image']}", file=sys.stderr)
    answers = dataset.answers()
    missing = [q["question_id"] for q in dataset.questions if q["question_id"] not in answers]
    print(json.dumps({"trajectories": len(dataset.trajectories), "questions": len(dataset.questions),
                      "image_occurrences": images, "checksum_mismatches": mismatched,
                      "questions_without_answer": len(missing)}))
    if mismatched or missing:
        raise SystemExit(1)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="mmpact", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("summarize", help="Generate summaries and build memories")
    _add_data(p); _add_run(p); _add_summary(p)
    p.set_defaults(handler=cmd_summarize)

    p = commands.add_parser("qa", help="Answer the benchmark questions from the memories of a run")
    _add_data(p); _add_run(p); _add_qa(p)
    p.set_defaults(handler=cmd_qa)

    p = commands.add_parser("score", help="Report accuracy and summary cost")
    _add_data(p)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--qa-name", default="default")
    p.set_defaults(handler=cmd_score)

    p = commands.add_parser("run", help="summarize, then qa, then score")
    _add_data(p); _add_run(p); _add_summary(p); _add_qa(p)
    p.set_defaults(handler=cmd_run)

    p = commands.add_parser("prompt", help="Print the rendered instructions; no model call")
    p.add_argument("--stage", choices=["summary", "qa"], default="summary")
    p.add_argument("--method", choices=METHODS, default="mmpact")
    p.add_argument("--level", choices=LEVELS, default="concise")
    p.add_argument("--prompt-dir", type=Path)
    p.set_defaults(handler=cmd_prompt)

    p = commands.add_parser("check-data", help="Verify dataset files against recorded checksums")
    _add_data(p)
    p.set_defaults(handler=cmd_check_data)

    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
