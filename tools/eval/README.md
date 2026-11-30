# Evaluate a judge

This folder runs an audio language model (the judge) on the benchmark's aspect datasets and scores how well it grades chains of thought. One copy serves all six aspect datasets. Why it works this way: [DESIGN.md](DESIGN.md). Most people only need `bench.py` in the repo's top folder, which calls these scripts.

## Status

- Tested on CPU: building requests, the replay backend, the strict parser, both parses, scoring and the report (`selftest.py`, 180 checks), and the parser LLM on 48 hard replies (`tests/run_parser_cases.py`) and on the 38 untidy replies of the format pilot (2026-11-30: it read a score in 28; a check of the replies' ends by the AI assistant, not by a person, agreed with 27, and one is debatable because that judge also said it could not give a score. Of the other 10, 8 were empty once the thinking was removed, 1 gave no number and 1 gave a number out of range).
- Run on a GPU: the vLLM backend, with all seven vLLM models in `MODELS` (2026-11-30), and homi through `decide.py`. The transformers and API backends have not been run on a GPU.
- `benchmark.yaml` pins the six published aspect datasets. To try your own dataset before it is published, copy `benchmark.yaml`, point it at your data, and pass `--benchmark my_benchmark.yaml --data-root <folder>`.

## Set up

Python 3.11 or newer. Two environments, because vLLM needs older Hugging Face libraries than the dataset tools pin:

```bash
# CPU: requests, scoring, parser, selftest
python3 -m venv .venv-eval && . .venv-eval/bin/activate
pip install -r requirements.txt
python tools/eval/selftest.py          # must end "selftest: N check(s) passed, 0 failed"

# GPU: running judges
python3 -m venv .venv-vllm && . .venv-vllm/bin/activate
pip install -r tools/eval/requirements-vllm.txt
```

Keys come only from the environment, never from the command line: `HF_TOKEN` for private dataset repos, `OPENAI_API_KEY` (or `OPENAI_KEY`) for the parser, `JUDGE_API_KEY` for a judge behind an API. To set one without leaving it in your shell history: `read -s OPENAI_API_KEY && export OPENAI_API_KEY`.

## Run a judge

From the repo's top folder, in the GPU environment:

```bash
python tools/eval/infer.py --model qwen2.5-omni-7b --run runs/qwen25omni --dry-run   # count requests
python tools/eval/infer.py --model qwen2.5-omni-7b --run runs/qwen25omni --limit 6   # a quick try
python tools/eval/infer.py --model qwen2.5-omni-7b --run runs/qwen25omni             # everything
```

On a SLURM cluster, fill in `slurm/infer.sbatch`, keep the filled copy outside the repo, and submit it.

Then score, in either environment:

```bash
python tools/eval/score.py --run runs/qwen25omni                  # the parser LLM reads untidy replies
python tools/eval/score.py --run runs/qwen25omni --parse strict    # only a clean <score>N</score> counts, no key
```

The reports are `runs/qwen25omni/report_llm.md` and `report_strict.md`; the numbers are in `scores_llm.json` and `scores_strict.json`. In the strict parse a reply without a clean tag is the judge's format failure and counts as wrong. If it says INCOMPLETE, some requests failed or were not run: run the same commands again, which retries only what is missing.

## Add a model

Add an entry to `MODELS` at the top of `infer.py`:

```python
"my-judge": {"hf_id": "org/name", "max_model_len": 16384, "max_audio_s": 30},
```

Or try it without editing anything: `--model my-judge --hf-id org/name`. Any field can be set on the command line (`--max-tokens 4096`, `--vllm-arg gpu_memory_utilization=0.8`, `--chat-template-kwargs '{"enable_thinking": false}'`). For a model vLLM cannot run, use `--backend transformers --hf-class <ClassName>`; for a model behind an OpenAI-style server, `--backend api --base-url <url> --api-model <name>`; for replies made by your own code, `--backend replay --replies replies.jsonl` with lines `{"id": <id from requests.jsonl>, "reply": <text>}`.

Set `max_audio_s` for models that cut audio at a fixed length (many cut at 30 s): longer clips are then skipped and reported, instead of being cut without notice.

## What is in the run folder

| File | What it holds |
|---|---|
| `requests.jsonl` | What each judge call gets: the audio file and the prompt. Ids are hashes. |
| `index.jsonl` | Which CoT and question each request id belongs to. Never sent to a judge. |
| `audio/` | The clips, named by their sha256 |
| `run.json` | Model settings, overrides, decoding, prompt and code hashes, datasets |
| `sessions.jsonl` | Library versions and GPU of each session |
| `raw.jsonl` | The judge's replies |
| `extracted_<parse>.jsonl` | The score found in each reply, and how it was found |
| `parser_cache.jsonl` | The parser LLM's answers, so scoring again is free |
| `scores_<parse>.json`, `report_<parse>.md` | The results, for the strict and the llm parse |

## Files here

| File | What it does |
|---|---|
| `infer.py` | Runs a judge; holds `MODELS` |
| `decide.py` | Runs homi (a decision model) in its own environment |
| `score.py` | Finds the scores and computes the measures |
| `core.py` | Data loading, requests, the strict parser |
| `extract.py` | The parser LLM and its checks |
| `selftest.py` | The CPU check of all of the above |
| `benchmark.yaml` | The aspect datasets, pinned by commit and content hash |
| `rubric_20261130.md` | The rubric the judge prompt uses. Earlier ones: `rubric_v2.md` (the same but for two places of section 1) and `rubric_v1.md` (before the temporal section was rewritten) |
| `prompts/` | The judge prompt (`judge_v2.txt`; `judge_v1.txt` is the earlier one), the parser prompt, aspect names |
| `tests/` | The parser test cases and their runner |
| `slurm/infer.sbatch` | A SLURM template |
