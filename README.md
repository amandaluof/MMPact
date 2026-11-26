# MMPact

**Autonomous Multimodal Context Compaction for LLM Agents**

A long-running multimodal agent accumulates more screenshots and text than its context
can hold. MMPact compacts that history into a short multimodal summary: a
vision-language model reads the task and the text-image trajectory, then decides what
to keep as text, which screenshots to keep, and whether to crop or downscale each one,
under a qualitative budget level.

This repository contains the MMPact compaction pipeline and the evaluation pipeline for
**TraVQA**, a benchmark of 298 multiple-choice questions over 73 computer-use
trajectories. With one command it summarizes every trajectory, answers every question
from the summaries, and reports accuracy against summary cost.

## Install

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python -m pytest -q        # offline tests, no model needed
```

## Data

TraVQA is hosted on the Hugging Face Hub as `feng0929/TraVQA` (about 570 MB). It is
downloaded automatically the first time a command uses it. If the dataset is private or
gated for you, log in first with `hf auth login`.

```bash
mmpact check-data --dataset feng0929/TraVQA
```

`--dataset` also accepts a local directory with the same layout:

```
questions.jsonl      question_id, trajectory_id, task_type, evidence_type, evidence_group, question, options
answer_key.jsonl     question_id, answer
trajectories.jsonl   trajectory_id, cutoff_step, instruction, records
images/<trajectory_id>/<image_id>.jpg
```

Each record of a trajectory has the original `step`, a running `record` index, the
agent's `response`, the executed `action` and, when a screenshot follows the action,
`image_id`, `image` and `image_sha256`. Answers are stored separately from the
questions and are read only for scoring.

## Run

You need an OpenAI-compatible chat-completions endpoint that serves a vision-language
model. The paper uses Qwen3.8-27B on vLLM with a 262,144-token context, for example:

```bash
vllm serve Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 \
  --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 262144 \
  --enable-prefix-caching --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":256,"video":0}' --port 8000
```

Check the setup on one short trajectory first (4 summaries, then 4 QA calls per
question of that trajectory):

```bash
mmpact run --dataset feng0929/TraVQA --method mmpact \
  --config configs/qwen3.8-27b_vllm.json \
  --trajectories 051 --seeds 0 --run-dir runs/smoke
```

Then run the full benchmark for a method:

```bash
mmpact run --dataset feng0929/TraVQA --method mmpact \
  --config configs/qwen3.8-27b_vllm.json --run-dir runs/mmpact --workers 4

mmpact run --dataset feng0929/TraVQA --method text_only \
  --config configs/qwen3.8-27b_vllm.json --run-dir runs/text_only --workers 4
```

A full run of one method is 1,460 summary calls (73 trajectories, 4 budget levels, 5
seeds) and 5,960 QA calls. The command is resumable: a call with a saved response is
never repeated, and calls that failed without a response are attempted again when you
rerun the same command.

The three stages can also be run separately, which lets a second model answer from the
same summaries:

```bash
mmpact summarize --dataset feng0929/TraVQA --method mmpact --config CONFIG --run-dir runs/mmpact
mmpact qa        --dataset feng0929/TraVQA --config CONFIG --run-dir runs/mmpact
mmpact qa        --dataset feng0929/TraVQA --config OTHER_CONFIG --qa-name other --run-dir runs/mmpact
mmpact score     --dataset feng0929/TraVQA --run-dir runs/mmpact --qa-name other
```

| Option | Meaning |
|---|---|
| `--method` | `mmpact` (multimodal summary) or `text_only` (text summary of the same text-image history) |
| `--levels` | Budget levels; default `minimal concise detailed comprehensive` |
| `--seeds` | Summary seeds; default `0 1 2 3 4` |
| `--trajectories` | Restrict to some trajectory IDs |
| `--workers` | Trajectories processed concurrently. Calls for one trajectory stay consecutive so the server can reuse its prefix cache |
| `--qa-name`, `--qa-config` | Label and settings of the QA model |
| `--prompt-dir` | Use your own prompt files with the same file names |

`mmpact prompt --method mmpact --level concise` prints the rendered instructions
without calling a model.

### Configuration

A config file holds the endpoint, model and sampling settings. Keys at the top level
apply to both stages; `summary` and `qa` override them per stage.
[configs/qwen3.8-27b_vllm.json](configs/qwen3.8-27b_vllm.json) is the paper setting:
thinking enabled, temperature 1.0, top-p 0.95, top-k 20, and output limits of 32,768
tokens for summaries and 16,384 for QA, both including reasoning.
[configs/openai_compatible.json](configs/openai_compatible.json) is a template for
other servers.

The API key is read from the environment variable named by `api_key_env`.

`count_tokens: true` uses vLLM's `/tokenize` route to measure summary cost and to check
that each request fits in `context_length` before sending it. A request that does not
fit is reported and left pending; inputs are never truncated. Set it to `false` for
servers without that route: accuracy is still reported, summary cost is not.

## What the pipeline does

**Summary.** The model receives a system instruction, the task instruction, every
trajectory record in order (the agent's response, the executed action and the
screenshot that followed, labelled `Image id: frame_NNN`), and a final instruction
that names the budget level. Questions, options and answers are never part of this
input. Budget levels are qualitative guidance, not token limits.

**Memory.** An MMPact summary is Markdown that may reference source images:

```markdown
The enrolment form after the second course was added.
![Schedule table](source:frame_112?crop=180,240,860,720&scale=60)
```

Crop coordinates are relative integers on a 0-1000 grid and `scale` is a percentage;
cropping happens first. Each reference becomes its caption followed by the cropped and
downscaled image. A `text_only` summary is used literally.

**QA.** The QA model receives the task instruction, the memory and one question, and
must return a single option label. It does not see the original trajectory.

**Score.** For each budget level and summary seed, accuracy is the number of correct
answers divided by all questions in the group. The report gives the mean and sample
standard deviation over summary seeds. Summary cost is the memory's text and image tokens for the QA
model, averaged over the distinct trajectories of the group. Results are broken down
by task type (current, follow-up) and evidence type (Screenshot Text, Visual
Information). A group with missing answers is marked provisional.

## Outputs

```
RUN/run.json
RUN/summaries/<trajectory>/<level>/seed_<s>/   response.json, raw_output.txt, meta.json
RUN/memories/<trajectory>/<level>/seed_<s>/    content.json, images/, alerts.json, report.json
RUN/qa/<qa-name>/answers/<trajectory>/<level>/seed_<s>/<question>/   response.json, result.json
RUN/qa/<qa-name>/memory_costs/...              text, image and total tokens per memory
RUN/qa/<qa-name>/report.json, report.md
```

A run directory belongs to one method, dataset, prompt set and summary model. Starting
it again with different settings is refused; use a new directory.

## Reference results

Paper results with Qwen3.8-27B as both the summary and the QA model: accuracy in
percent, mean ± standard deviation over five summary seeds, and mean summary tokens per
trajectory.

| Method | Level | Current task | Tokens | Follow-up task | Tokens |
|---|---|---:|---:|---:|---:|
| MMPact | minimal | 78.10 ± 1.06 | 482 | 38.46 ± 3.03 | 477 |
| MMPact | concise | 82.50 ± 0.90 | 842 | 37.23 ± 4.13 | 817 |
| MMPact | detailed | 90.95 ± 1.99 | 2,297 | 51.85 ± 4.02 | 2,406 |
| MMPact | comprehensive | 94.29 ± 2.48 | 3,282 | 55.38 ± 4.28 | 3,311 |
| Text-only | minimal | 74.76 ± 2.00 | 325 | 39.85 ± 3.58 | 314 |
| Text-only | concise | 81.67 ± 2.90 | 705 | 38.31 ± 3.54 | 696 |
| Text-only | detailed | 89.29 ± 2.70 | 2,455 | 43.85 ± 2.61 | 2,430 |
| Text-only | comprehensive | 90.60 ± 1.48 | 3,394 | 49.85 ± 1.48 | 3,431 |

Generation is sampled at temperature 1.0, so a new run will not reproduce these numbers
exactly, and outputs for a given seed can change with the serving software and
hardware. Compare against the spread across seeds.

## Repository layout

```
mmpact/prompts/    prompt files, with their SHA-256 in SOURCES.json
mmpact/data.py     dataset loading and trajectory serialization
mmpact/memory.py   summary parsing and image materialization
mmpact/client.py   chat-completions client and token counting
mmpact/pipeline.py summary and QA stages
mmpact/score.py    accuracy and cost report
mmpact/cli.py      command line interface
configs/           model and sampling settings
tests/             offline tests
```
