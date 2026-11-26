import json

import pytest
from PIL import Image

from mmpact.data import image_sources
from mmpact.memory import MEMORY_PREFIX, build_memory, cost_parts, load_memory_parts, materialize_parts


@pytest.fixture
def sources(dataset):
    return image_sources(dataset, dataset.trajectories["001"])


def kinds(alerts):
    return [alert["kind"] for alert in alerts]


def test_crop_then_scale(sources, tmp_path):
    raw = "Before.\n![The left half](source:frame_001?crop=0,0,500,1000&scale=50)\nAfter."
    parts, assets, alerts = materialize_parts(raw, sources, tmp_path / "images")
    assert [p["type"] for p in parts] == ["text", "text", "text", "image", "text"]
    assert parts[0]["text"] == MEMORY_PREFIX
    assert parts[1]["text"] == "Before.\n" and parts[2]["text"] == "The left half" and parts[4]["text"] == "\nAfter."
    assert assets[0]["crop"] == [0, 0, 100, 100] and assets[0]["size"] == [50, 50]
    with Image.open(assets[0]["path"]) as image:
        assert image.size == (50, 50)
    assert alerts == []


def test_full_image_and_plain_scale(sources, tmp_path):
    raw = "![full](source:frame_000) and ![small](source:frame_003?scale=10)"
    _, assets, _ = materialize_parts(raw, sources, tmp_path / "images")
    assert [a["size"] for a in assets] == [[200, 100], [20, 10]]


def test_invalid_crop_falls_back_to_full_frame_and_keeps_scale(sources, tmp_path):
    raw = "![bad](source:frame_001?crop=900,900,100,100&scale=50)"
    _, assets, alerts = materialize_parts(raw, sources, tmp_path / "images")
    assert assets[0]["crop"] == [0, 0, 200, 100] and assets[0]["size"] == [100, 50]
    assert kinds(alerts) == ["invalid_crop_to_full"]


def test_tiny_crop_falls_back_to_full_frame(sources, tmp_path):
    _, assets, alerts = materialize_parts("![dot](source:frame_001?crop=0,0,10,10)", sources, tmp_path / "images")
    assert assets[0]["crop"] == [0, 0, 200, 100]
    assert kinds(alerts) == ["invalid_crop_to_full"]


@pytest.mark.parametrize("reference", [
    "![unknown](source:frame_999)",
    "![bare number](source:1)",
    "![bad scale](source:frame_001?scale=150)",
    "![bad parameter](source:frame_001?zoom=2)",
    "![web](https://example.com/a.png)",
])
def test_unusable_reference_stays_literal_text(sources, tmp_path, reference):
    parts, assets, alerts = materialize_parts("See " + reference + ".", sources, tmp_path / "images")
    assert assets == []
    assert "".join(p["text"] for p in parts) == MEMORY_PREFIX + "See " + reference + "."
    assert "image_unavailable" in kinds(alerts)


def test_redundant_syntax_is_repaired_only_for_known_ids(sources, tmp_path):
    raw = "![extra bracket]](source:frame_000) ![doubled prefix](source:frame:frame_001)"
    _, assets, alerts = materialize_parts(raw, sources, tmp_path / "images")
    assert [a["source_id"] for a in assets] == ["frame_000", "frame_001"]
    assert kinds(alerts) == ["format_repair", "format_repair"]


def test_one_bad_reference_does_not_discard_the_others(sources, tmp_path):
    raw = "![ok](source:frame_000) ![missing](source:frame_777) ![also ok](source:frame_003)"
    parts, assets, _ = materialize_parts(raw, sources, tmp_path / "images")
    assert [a["source_id"] for a in assets] == ["frame_000", "frame_003"]
    assert [p["image_id"] for p in parts if p["type"] == "image"] == ["ref_01", "ref_02"]


def test_text_only_multimodal_summary_is_valid(sources, tmp_path):
    parts, assets, alerts = materialize_parts("No images here.", sources, tmp_path / "images")
    assert assets == [] and kinds(alerts) == ["no_image_references"]
    assert parts[1]["text"] == "No images here."


def test_build_memory_stores_relative_paths(sources, tmp_path):
    folder = tmp_path / "memory"
    report = build_memory("![a](source:frame_000?scale=50)", "stop", "multimodal", sources, folder)
    assert report["status"] == "complete" and report["retained_images"] == 1
    stored = json.loads((folder / "content.json").read_text())
    assert stored["parts"][-1]["path"] == "images/ref_01.png"
    moved = tmp_path / "moved"
    folder.rename(moved)
    image = [p for p in load_memory_parts(moved) if p["type"] == "image"][0]
    assert image["path"] == str((moved / "images/ref_01.png").resolve())


def test_text_method_never_parses_image_references(sources, tmp_path):
    raw = "Text with ![a](source:frame_000) kept literally."
    report = build_memory(raw, "stop", "text", sources, tmp_path / "memory")
    parts = load_memory_parts(tmp_path / "memory")
    assert parts == [{"type": "text", "text": MEMORY_PREFIX + raw}]
    assert report["policy"] == "literal_text_memory/v1" and report["retained_images"] == 0


@pytest.mark.parametrize("mode", ["multimodal", "text"])
def test_empty_summary_becomes_empty_memory(sources, tmp_path, mode):
    report = build_memory("  \n", "stop", mode, sources, tmp_path / "memory")
    parts = load_memory_parts(tmp_path / "memory")
    assert parts == [{"type": "text", "text": MEMORY_PREFIX}]
    assert report["status"] == "empty_memory" and cost_parts(parts) == []


def test_summary_cut_at_output_limit_is_used_as_returned(sources, tmp_path):
    report = build_memory("Partial text", "length", "multimodal", sources, tmp_path / "memory")
    assert report["status"] == "partial_generation"
    assert "incomplete_summary" in kinds(report["alerts"])


def test_nonterminal_summary_is_rejected(sources, tmp_path):
    with pytest.raises(ValueError):
        build_memory("x", "abort", "multimodal", sources, tmp_path / "memory")


def test_cost_parts_remove_only_the_wrapper(sources, tmp_path):
    build_memory("Hello ![a](source:frame_000)", "stop", "multimodal", sources, tmp_path / "memory")
    parts = cost_parts(load_memory_parts(tmp_path / "memory"))
    assert [p["type"] for p in parts] == ["text", "text", "image"]
    assert parts[0]["text"] == "Hello "
