import json

import pytest

from conftest import CONFIG
from mmpact.client import ApiError
from mmpact.pipeline import answer_questions, qa_messages, summarize, summary_messages
from mmpact.prompts import render_qa_prompt, render_summary_prompt
from mmpact.score import score

LEVELS = ["minimal", "comprehensive"]
SEEDS = [0, 1]


def is_summary(payload):
    return payload["messages"][0]["content"][0]["text"].startswith("Summarize the supplied interaction history")


def question_id(payload):
    text = payload["messages"][3]["content"][0]["text"]
    return text.split("What about ")[1].split("?")[0]


def test_summary_request_contains_history_but_no_question(dataset):
    prompt = render_summary_prompt("mmpact", "concise")
    messages = summary_messages(dataset, dataset.trajectories["001"], prompt["system"])
    text = json.dumps(messages)
    assert messages[0]["role"] == "system" and "Do task 001." in text
    assert "What about" not in text and "option A" not in text


def test_qa_request_contains_memory_but_no_trajectory_records(dataset):
    memory = [{"type": "text", "text": "Compacted history:\nThe summary."}]
    messages = qa_messages(dataset.trajectories["001"], memory, dataset.questions[0], render_qa_prompt()["system"])
    assert [m["role"] for m in messages] == ["system", "user", "user", "user"]
    assert "Summary cutoff: original step 3." in messages[1]["content"][0]["text"]
    assert messages[2]["content"] == memory
    assert "Original step 1, record 1" not in json.dumps(messages)


def run_all(tmp_path, dataset, scripted, method="mmpact"):
    run = tmp_path / "run"
    summary = summarize(run, dataset, method, {**CONFIG, "max_output_tokens": 64}, LEVELS, SEEDS,
                        client_factory=scripted)
    qa = answer_questions(run, dataset, {**CONFIG, "max_output_tokens": 32}, client_factory=scripted)
    return run, summary, qa


def test_end_to_end_with_images(tmp_path, dataset, scripted):
    answers = {"001-Q01": "A", "001-FU-Q01": "D", "002-Q01": " C\n"}

    def reply(payload):
        if is_summary(payload):
            return "Seen: ![first screen](source:frame_000?scale=50)", "stop"
        return answers[question_id(payload)], "stop"

    scripted.reply = staticmethod(reply)
    run, summary, qa = run_all(tmp_path, dataset, scripted)
    assert summary == {"reused": 0, "generated": 8, "failed": 0}
    assert qa == {"reused": 0, "answered": 12, "failed": 0, "no_memory": 0}
    summary_calls = [p for p in scripted.calls if is_summary(p)]
    assert sorted(p["seed"] for p in summary_calls) == [0, 0, 0, 0, 1, 1, 1, 1]
    assert all(p["seed"] == 0 for p in scripted.calls if not is_summary(p))
    qa_call = next(p for p in scripted.calls if not is_summary(p))
    assert [part["type"] for part in qa_call["messages"][2]["content"]] == ["text", "text", "text", "image_url"]

    report = score(run, dataset)
    groups = report["groups"]
    assert groups["All"]["minimal"]["accuracy_mean"] == pytest.approx(2 / 3)
    assert groups["All"]["minimal"]["accuracy_sd"] == pytest.approx(0.0)
    assert groups["Current task"]["comprehensive"]["accuracy_mean"] == 1.0
    assert groups["Follow-up task"]["minimal"]["accuracy_mean"] == 0.0
    assert groups["Visual Information"]["minimal"]["questions"] == 2
    assert not groups["All"]["minimal"]["provisional"]
    # "Seen: " (1 word) + caption (2 words) + one image (50) in the scripted tokenizer.
    assert groups["All"]["minimal"]["summary_tokens_mean"] == 53
    assert groups["All"]["minimal"]["summary_image_tokens_mean"] == 50
    assert report["memory_status"] == {"complete": 8}
    assert (run / "qa/default/report.md").read_text().startswith("# mmpact")


def test_rerun_reuses_every_saved_call(tmp_path, dataset, scripted):
    scripted.reply = staticmethod(lambda payload: ("text", "stop") if is_summary(payload) else ("A", "stop"))
    run, _, _ = run_all(tmp_path, dataset, scripted)
    calls = len(scripted.calls)
    _, summary, qa = run_all(tmp_path, dataset, scripted)
    assert len(scripted.calls) == calls
    assert summary == {"reused": 8, "generated": 0, "failed": 0}
    assert qa == {"reused": 12, "answered": 0, "failed": 0, "no_memory": 0}


def test_invalid_answers_count_as_incorrect(tmp_path, dataset, scripted):
    def reply(payload):
        if is_summary(payload):
            return "text", "stop"
        return {"001-Q01": ("The answer is A", "stop"), "001-FU-Q01": ("B", "length"),
                "002-Q01": ("C", "stop")}[question_id(payload)]

    scripted.reply = staticmethod(reply)
    run, _, _ = run_all(tmp_path, dataset, scripted, method="text_only")
    row = score(run, dataset)["groups"]["All"]["minimal"]
    assert row["answered"] == 6 and row["invalid"] == 4
    assert row["accuracy_mean"] == pytest.approx(1 / 3)


def test_empty_and_truncated_summaries_still_reach_qa(tmp_path, dataset, scripted):
    def reply(payload):
        if is_summary(payload):
            return ("", "stop") if payload["seed"] == 0 else ("cut off", "length")
        return "A", "stop"

    scripted.reply = staticmethod(reply)
    run, _, qa = run_all(tmp_path, dataset, scripted)
    assert qa["answered"] == 12
    report = score(run, dataset)
    assert report["memory_status"] == {"empty_memory": 4, "partial_generation": 4}
    assert not report["groups"]["All"]["minimal"]["provisional"]


def test_failed_calls_stay_pending_and_scores_are_provisional(tmp_path, dataset, scripted):
    state = {"down": True}

    def reply(payload):
        if is_summary(payload):
            if state["down"] and payload["seed"] == 1:
                raise ApiError("server unavailable")
            return "text", "stop"
        return "A", "stop"

    scripted.reply = staticmethod(reply)
    run, summary, qa = run_all(tmp_path, dataset, scripted)
    assert summary == {"reused": 0, "generated": 4, "failed": 4}
    assert qa["no_memory"] == 6 and qa["answered"] == 6
    row = score(run, dataset)["groups"]["All"]["minimal"]
    assert row["provisional"] and row["accuracy_mean"] is None and row["answered"] == 3

    state["down"] = False
    _, summary, qa = run_all(tmp_path, dataset, scripted)
    assert summary == {"reused": 4, "generated": 4, "failed": 0}
    assert qa == {"reused": 6, "answered": 6, "failed": 0, "no_memory": 0}
    assert not score(run, dataset)["groups"]["All"]["minimal"]["provisional"]


def test_interrupted_memory_is_rebuilt(tmp_path, dataset, scripted):
    run, _, _ = run_all(tmp_path, dataset, scripted)
    memory = run / "memories/001/minimal/seed_0"
    (memory / "report.json").unlink()
    summarize(run, dataset, "mmpact", {**CONFIG, "max_output_tokens": 64}, LEVELS, SEEDS, client_factory=scripted)
    assert (memory / "report.json").exists() and (memory / "content.json").exists()
    assert sorted(path.name for path in memory.parent.iterdir()) == ["seed_0", "seed_1"]


def test_request_that_cannot_fit_is_not_sent(tmp_path, dataset, scripted):
    summary = summarize(tmp_path / "run", dataset, "mmpact", {**CONFIG, "context_length": 100},
                        ["minimal"], [0], client_factory=scripted)
    assert summary["failed"] == 2 and scripted.calls == []


def test_run_directory_is_bound_to_one_experiment(tmp_path, dataset, scripted):
    run, _, _ = run_all(tmp_path, dataset, scripted)
    with pytest.raises(ValueError):
        summarize(run, dataset, "text_only", CONFIG, LEVELS, SEEDS, client_factory=scripted)
    with pytest.raises(ValueError):
        summarize(run, dataset, "mmpact", {**CONFIG, "temperature": 0.2}, LEVELS, SEEDS, client_factory=scripted)
    with pytest.raises(ValueError):
        answer_questions(run, dataset, {**CONFIG, "model": "other"}, client_factory=scripted)
    counts = answer_questions(run, dataset, {**CONFIG, "model": "other"}, qa_name="other",
                              client_factory=scripted)
    assert counts["answered"] == 12


def test_cli_prompt_and_check_data(dataset_dir, capsys):
    from mmpact.cli import main
    main(["prompt", "--method", "text_only", "--level", "minimal"])
    assert "very small overall summary budget" in json.loads(capsys.readouterr().out)["final"]
    main(["check-data", "--dataset", str(dataset_dir)])
    assert json.loads(capsys.readouterr().out) == {
        "trajectories": 2, "questions": 3, "image_occurrences": 5,
        "checksum_mismatches": 0, "questions_without_answer": 0}
