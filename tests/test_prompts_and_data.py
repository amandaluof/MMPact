import hashlib
import json

import pytest

from mmpact import LEVELS, METHODS
from mmpact.client import build_payload, encode_messages
from mmpact.data import history_messages, image_sources, question_content, task_text
from mmpact.prompts import prompt_root, render_qa_prompt, render_summary_prompt


def test_packaged_prompts_match_recorded_hashes():
    recorded = json.loads((prompt_root() / "SOURCES.json").read_text())["sha256"]
    assert len(recorded) == 10
    for name, digest in recorded.items():
        assert hashlib.sha256((prompt_root() / name).read_bytes()).hexdigest() == digest, name


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("level", LEVELS)
def test_summary_prompt_renders_every_method_and_level(method, level):
    prompt = render_summary_prompt(method, level)
    assert f"Overall summary budget level: {level}." in prompt["final"]
    assert "{" not in prompt["final"]
    assert prompt["final"].endswith("Return only a Markdown summary.\n")
    assert ("source:frame_NNN" in prompt["system"]) == (method == "mmpact")


def test_budget_levels_differ_only_in_the_final_instruction():
    prompts = [render_summary_prompt("mmpact", level) for level in LEVELS]
    assert len({p["system"] for p in prompts}) == 1
    assert len({p["final"] for p in prompts}) == len(LEVELS)


def test_unknown_level_is_rejected():
    with pytest.raises(ValueError):
        render_summary_prompt("mmpact", "huge")


def test_qa_prompt_asks_for_a_single_label():
    prompt = render_qa_prompt()
    assert "Return only one option label: A, B, C, or D." in prompt["final"]


def test_history_serialization(dataset):
    trajectory = dataset.trajectories["001"]
    messages = history_messages(dataset, trajectory)
    assert messages[0]["content"][0]["text"] == "Retained trajectory cutoff: original step 3.\n"
    assert messages[1]["content"][0]["text"] == task_text(trajectory)
    assert "Do task 001." in task_text(trajectory)
    first = messages[2]["content"]
    assert [part.get("text") for part in first[:4]] == [
        "Original step 0, record 0\n", "Response:\nnull\n\n", "Action:\nnull\n\n", "Image id: frame_000\n"]
    assert first[4]["type"] == "image" and first[4]["image_id"] == "frame_000"
    without_image = messages[4]["content"]
    assert without_image[-1] == {"type": "text", "text": "No screenshot attached to this record.\n"}
    assert len(messages) == 2 + 4


def test_text_history_keeps_labels_but_drops_pixels(dataset):
    messages = history_messages(dataset, dataset.trajectories["001"], with_images=False)
    parts = [part for message in messages for part in message["content"]]
    assert all(part["type"] == "text" for part in parts)
    assert any(part["text"] == "Image id: frame_001\n" for part in parts)


def test_image_sources_are_addressable_by_image_id(dataset):
    sources = image_sources(dataset, dataset.trajectories["001"])
    assert [s["source_id"] for s in sources] == ["frame_000", "frame_001", "frame_003"]
    assert sources[0]["size"] == [200, 100]


def test_question_content_exposes_only_question_and_options(dataset):
    content = question_content(dataset.questions[0])
    text = "".join(part["text"] for part in content)
    assert text == ("Question:\nWhat about 001-Q01?\n\nOptions:\nA. option A\nB. option B\nC. option C\n"
                    "D. option D\n\nReturn only one option label: A, B, C, or D.\n")
    assert "Screenshot Text" not in text and "current" not in text


def test_image_path_cannot_escape_dataset(dataset):
    with pytest.raises(ValueError):
        dataset.image_path("../outside.png")


def test_symlinked_images_keep_their_dataset_path(dataset_dir, tmp_path):
    """A Hugging Face snapshot stores each file as a symlink to an extensionless blob."""
    from mmpact.data import load_travqa
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    for index, image in enumerate(sorted((dataset_dir / "images").rglob("*.png"))):
        blob = blobs / f"blob{index}"
        image.rename(blob)
        image.symlink_to(blob)
    dataset = load_travqa(str(dataset_dir))
    path = dataset.image_path("images/001/frame_000.png")
    assert path.name == "frame_000.png" and path.is_file()
    wire = encode_messages(history_messages(dataset, dataset.trajectories["002"]))
    assert wire[2]["content"][-1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_trajectory_filter(dataset_dir):
    from mmpact.data import load_travqa
    subset = load_travqa(str(dataset_dir), trajectories=["002"])
    assert list(subset.trajectories) == ["002"]
    assert [q["question_id"] for q in subset.questions] == ["002-Q01"]
    with pytest.raises(ValueError):
        load_travqa(str(dataset_dir), trajectories=["999"])


def test_payload_wire_format(dataset):
    config = {"model": "m", "temperature": 1.0, "max_output_tokens": 8, "extra_body": {"top_k": 20}}
    wire = encode_messages(history_messages(dataset, dataset.trajectories["002"]))
    payload = build_payload(wire, "Final.", config, seed=3)
    assert list(payload) == ["model", "messages", "temperature", "max_tokens", "stream", "top_k", "seed"]
    assert payload["messages"][-1] == {"role": "user", "content": "Final."}
    image = payload["messages"][2]["content"][-1]
    assert image["type"] == "image_url" and image["image_url"]["url"].startswith("data:image/png;base64,")
    assert payload["seed"] == 3 and payload["stream"] is False


def test_extra_body_cannot_override_experiment_settings():
    with pytest.raises(ValueError):
        build_payload([], "x", {"model": "m", "temperature": 1, "max_output_tokens": 1,
                                "extra_body": {"max_tokens": 5}}, 0)
    with pytest.raises(ValueError):
        build_payload([], "x", {"model": "m", "temperature": 1, "max_output_tokens": 1,
                                "extra_body": {"seed": 5}}, 0)
