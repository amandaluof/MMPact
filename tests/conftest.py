"""A tiny synthetic TraVQA-shaped dataset and a scripted model client for offline tests."""
import hashlib
import json

import pytest
from PIL import Image

from mmpact.data import load_travqa


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _trajectory(root, tid, colors):
    folder = root / "images" / tid
    folder.mkdir(parents=True)
    records = [{"step": 0, "record": 0, "response": None, "action": None}]
    records += [{"step": step, "record": step, "response": f"Thinking about step {step}.",
                 "action": f"pyautogui.click({step}, {step})"} for step in range(1, len(colors))]
    for record, color in zip(records, colors):
        if color is None:
            record.update(image_id=None, image=None, image_sha256=None)
            continue
        image_id = f"frame_{record['step']:03d}"
        path = folder / f"{image_id}.png"
        Image.new("RGB", (200, 100), color).save(path)
        record.update(image_id=image_id, image=f"images/{tid}/{image_id}.png",
                      image_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return {"trajectory_id": tid, "cutoff_step": len(colors) - 1, "instruction": f"Do task {tid}.",
            "num_records": len(records), "num_images": sum(c is not None for c in colors), "records": records}


def _question(qid, tid, task_type, evidence_group):
    return {"question_id": qid, "trajectory_id": tid, "task_type": task_type,
            "evidence_type": "text" if evidence_group == "Screenshot Text" else "visual",
            "evidence_group": evidence_group, "question": f"What about {qid}?",
            "options": [{"label": label, "text": f"option {label}"} for label in "ABCD"]}


@pytest.fixture
def dataset_dir(tmp_path):
    root = tmp_path / "travqa"
    root.mkdir()
    _write_jsonl(root / "trajectories.jsonl", [
        _trajectory(root, "001", ["red", "green", None, "blue"]),
        _trajectory(root, "002", ["white", "black"]),
    ])
    _write_jsonl(root / "questions.jsonl", [
        _question("001-Q01", "001", "current", "Screenshot Text"),
        _question("001-FU-Q01", "001", "follow_up", "Visual Information"),
        _question("002-Q01", "002", "current", "Visual Information"),
    ])
    _write_jsonl(root / "answer_key.jsonl", [
        {"question_id": "001-Q01", "answer": "A"},
        {"question_id": "001-FU-Q01", "answer": "B"},
        {"question_id": "002-Q01", "answer": "C"},
    ])
    return root


@pytest.fixture
def dataset(dataset_dir):
    return load_travqa(str(dataset_dir))


class ScriptedClient:
    """Stands in for ChatClient. ``reply(payload)`` returns ``(content, finish_reason)``."""

    calls = []
    reply = staticmethod(lambda payload: ("summary", "stop"))

    def __init__(self, config):
        self.config = config

    def chat(self, payload):
        type(self).calls.append(payload)
        content, finish = type(self).reply(payload)
        return {"choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    def count_tokens(self, wire_messages):
        total = 3
        for message in wire_messages:
            if isinstance(message["content"], str):
                total += len(message["content"].split())
                continue
            for part in message["content"]:
                total += len(part["text"].split()) if part["type"] == "text" else 50
        return total


@pytest.fixture
def scripted():
    ScriptedClient.calls = []
    ScriptedClient.reply = staticmethod(lambda payload: ("summary", "stop"))
    return ScriptedClient


CONFIG = {"base_url": "http://unused/v1", "model": "test-model", "temperature": 1.0,
          "max_output_tokens": 64, "extra_body": {"top_p": 0.95}, "count_tokens": True,
          "context_length": 100000}
