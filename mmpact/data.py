"""Load the TraVQA benchmark and serialize trajectories and questions.

Dataset layout (a local directory or a Hugging Face dataset repository)::

    trajectories.jsonl      one trajectory per line, with its ordered records
    questions.jsonl         one question per line, without answers
    answer_key.jsonl        question_id -> answer label
    images/<trajectory_id>/<image_id>.<ext>

Answers are kept in a separate file and are only read for scoring.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

TASK_PREFIX = "Task instruction (official static definition; original runtime match unverified):\n"
STEP_NOTE = ("\n\nOriginal step numbers are preserved. A step may contain multiple records. "
             "Step 0 is the initial observation. Other screenshots follow their recorded actions.\n")
NO_IMAGE = "No screenshot attached to this record.\n"
OPTION_LABELS = ("A", "B", "C", "D")


def read_jsonl(path) -> list:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class TraVQA:
    root: Path
    trajectories: dict  # trajectory_id -> trajectory row
    questions: list     # question rows, in file order
    source: str = ""
    revision: str | None = None

    def questions_for(self, trajectory_id: str) -> list:
        return [q for q in self.questions if q["trajectory_id"] == trajectory_id]

    def answers(self) -> dict:
        """Read the answer key. Call this only when scoring."""
        return {row["question_id"]: row["answer"] for row in read_jsonl(self.root / "answer_key.jsonl")}

    def image_path(self, relative: str) -> Path:
        # Lexical check only: a Hugging Face snapshot stores files as symlinks into its
        # blob store, so resolving them would both leave the snapshot and lose the suffix.
        path = Path(os.path.normpath(self.root / relative))
        if not path.is_relative_to(self.root):
            raise ValueError(f"Image path escapes the dataset directory: {relative}")
        return path


def load_travqa(source: str, trajectories=None, revision: str | None = None) -> TraVQA:
    """Load TraVQA from a local directory or a Hugging Face dataset repository.

    ``trajectories`` optionally restricts the loaded (and downloaded) trajectory IDs.
    """
    selected = set(trajectories) if trajectories else None
    if Path(source).is_dir():
        root, resolved = Path(os.path.abspath(source)), None
    else:
        from huggingface_hub import snapshot_download  # imported lazily: optional for local data
        patterns = None
        if selected:
            patterns = ["*.jsonl", "*.json", "*.md"] + [f"images/{tid}/*" for tid in sorted(selected)]
        root = Path(os.path.abspath(snapshot_download(source, repo_type="dataset", revision=revision,
                                                      allow_patterns=patterns)))
        resolved = root.name
    rows = read_jsonl(root / "trajectories.jsonl")
    by_id = {row["trajectory_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate trajectory IDs in trajectories.jsonl")
    questions = read_jsonl(root / "questions.jsonl")
    if selected:
        missing = selected - set(by_id)
        if missing:
            raise ValueError(f"Unknown trajectory IDs: {sorted(missing)}")
        by_id = {tid: row for tid, row in by_id.items() if tid in selected}
        questions = [q for q in questions if q["trajectory_id"] in selected]
    for question in questions:
        if question["trajectory_id"] not in by_id:
            raise ValueError(f"Question {question['question_id']} references an unknown trajectory")
    return TraVQA(root=root, trajectories=by_id, questions=questions, source=str(source),
                  revision=revision or resolved)


def task_text(trajectory: dict) -> str:
    return TASK_PREFIX + trajectory["instruction"] + STEP_NOTE


def history_messages(dataset: TraVQA, trajectory: dict, with_images: bool = True) -> list:
    """Serialize a trajectory as chat messages with ordered text and image parts.

    Image parts are ``{"type": "image", "image_id": ..., "path": ...}`` and are turned
    into the provider wire format by :mod:`mmpact.client`. With ``with_images=False``
    the image parts are dropped while all text, including image labels, is kept.
    """
    messages = [
        {"role": "user", "content": [{"type": "text", "text":
            f"Retained trajectory cutoff: original step {trajectory['cutoff_step']}.\n"}]},
        {"role": "user", "content": [{"type": "text", "text": task_text(trajectory)}]},
    ]
    for record in trajectory["records"]:
        content = [
            {"type": "text", "text": f"Original step {record['step']}, record {record['record']}\n"},
            {"type": "text", "text": "Response:\n" + _shown(record["response"]) + "\n\n"},
            {"type": "text", "text": "Action:\n" + _shown(record["action"]) + "\n\n"},
        ]
        if record.get("image_id") is None:
            content.append({"type": "text", "text": NO_IMAGE})
        else:
            content.append({"type": "text", "text": f"Image id: {record['image_id']}\n"})
            if with_images:
                content.append({"type": "image", "image_id": record["image_id"],
                                "path": str(dataset.image_path(record["image"]))})
        messages.append({"role": "user", "content": content})
    return messages


def _shown(value) -> str:
    return "null" if value is None else value


def image_sources(dataset: TraVQA, trajectory: dict) -> list:
    """The images supplied to the summary model, addressable by their image ID."""
    from PIL import Image

    sources = []
    for record in trajectory["records"]:
        if record.get("image_id") is None:
            continue
        path = dataset.image_path(record["image"])
        with Image.open(path) as image:
            size = list(image.size)
        sources.append({"source_id": record["image_id"], "path": str(path), "size": size,
                        "sha256": record.get("image_sha256") or sha256_file(path)})
    if len({s["source_id"] for s in sources}) != len(sources):
        raise ValueError(f"Duplicate image IDs in trajectory {trajectory['trajectory_id']}")
    return sources


def question_content(question: dict) -> list:
    """Solver-visible question parts: the question, four options and the answer format."""
    options = question["options"]
    if [option["label"] for option in options] != list(OPTION_LABELS):
        raise ValueError("Expected four ordered options A/B/C/D")
    content = [{"type": "text", "text": "Question:\n" + question["question"] + "\n\nOptions:\n"}]
    content += [{"type": "text", "text": f"{option['label']}. {option['text']}\n"} for option in options]
    content.append({"type": "text", "text": "\nReturn only one option label: A, B, C, or D.\n"})
    return content
