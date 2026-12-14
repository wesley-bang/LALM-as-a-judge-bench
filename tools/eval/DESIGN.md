# Evaluating a judge on the benchmark: design

Status: v0.3, 2026-11-30 (changes since v0.2 at the end). v0.2 was 2026-11-16, after a red-team review. Written for the lab: the people who build the six aspect datasets and the people who run judges on them. How to run it: [README.md](README.md).

## What this is for

The benchmark measures how well an audio language model (LALM) judges a chain of thought (CoT). Each aspect dataset holds questions about audio clips, CoTs that answer them, and each CoT's correct scores on the lab's six rubric metrics. This folder holds the code that runs a judge on those datasets and scores the judge, the same way for every aspect and every model.

Two words used throughout:
- **judge**: the LALM under test. It hears the clip and grades one CoT.
- **parser**: a text LLM (`gpt-6-luna` through the OpenAI API) that finds the score in a judge's reply when the reply does not follow the required format.

## Decisions made (2026-11-16)

1. **One copy of the code, in the template repo.** It lives in `tools/eval/` of `LALM-as-a-JudgeBench/data_template`. Aspect repos do not copy it: `upload.py` leaves `tools/eval/` (and the other template-only parts, see `STRUCTURE.md`) out unless given `--template`, which only the template uses.
2. **One inference script for every model.** `infer.py --model <name>`. Per-model settings are one entry in the `MODELS` dictionary at the top of `infer.py`; every setting can be overridden on the command line. vLLM is the default backend; `--backend transformers` and `--backend api` run the rest through the same script, with the same inputs and the same output file.
3. **The judge is told which aspect it grades**, and gets that metric's section of the rubric.
4. **The parser uses an API key** from `OPENAI_API_KEY`, with `gpt-6-luna` (the TA's recommendation).

## The pipeline

```
aspect dataset (Hub, fixed revision, content hash checked)
   │  build one request per CoT, from allowed fields only
   ▼
requests.jsonl ──► infer.py --model X ──► raw.jsonl
                   (vLLM / transformers / API / replay)
   │
   ▼
score.py: 1. strict parser reads <score>N</score>
          2. otherwise the parser LLM, then code checks on its answer
          3. compare with the gold scores; intervals; baselines
   ▼
scores.json + report.md
```

Each stage reads and writes files in one run folder. A run can be stopped and resumed, and a judge run with other code can still be scored: write `raw.jsonl` lines `{"id", "reply"}` for the ids in `requests.jsonl` and use the replay backend.

## Requests

One request per CoT: the audio and one prompt, built from four fields read by name: `question`, `options`, the CoT's `text`, and the dataset's `aspect`. A field added to the format later cannot reach a judge by accident. Never sent: `gold_answer`, transcript, events, `aspect_info`, the CoT's `kind`, `answer`, scores, `writer`, `error`, any id.

- Each CoT is judged in its own call, never next to its siblings.
- Request ids are hashes; `index.jsonl`, which maps them to CoTs, is never sent. Requests run in id order, a fixed shuffle, so a question's CoTs do not share a batch.
- Audio files are named by the sha256 of their bytes.
- A question, option or CoT holding one of the prompt's tags (`<cot>`, `<question>`, `<options>`, `<score>`, in any case or spacing), `<think>`, or a chat-template token (`<|im_end|>`, `<|AUDIO|>`, `<end_of_turn>` …) stops the build.
- A clip longer than the model's `max_audio_s` is skipped and reported as `skipped_long`, never cut.

## The judge prompt

`prompts/judge_v2.txt`, filled with the question, lettered options, the CoT, the aspect's name and range, and the aspect's section of `rubric_20261130.md` (the lab's rubric). An aspect may also set a `system` note in `prompts/aspects_v1.json`; it goes into the system message, after the model's own system prompt. Only `acoustic` sets one: its clips hold Audio A, one second of silence, then Audio B, and the note says so in the words of the judge prompt the acoustic set was built with. The hashes of all prompt files go into every run; `score.py` refuses a run whose prompt files have changed.

| # | What can go wrong | How it is handled |
|---|---|---|
| 1 | The judge answers the question instead of grading | Told not to; the score must come in `<score>N</score>` |
| 2 | One mistake lowers this score, or a wrong final answer does | "Lower the score only for the kinds of mistake that the rubric above describes for this aspect"; "A wrong final answer is not by itself a mistake of this kind" |
| 3 | The reasoning aspect is told to check the CoT against the audio | It gets its own two rules: take the CoT's observations as given, and check whether its answer follows from them |
| 4 | The judge assumes there is an error, or none | "The CoT may be fully correct, or it may contain mistakes. Do not assume either." |
| 5 | Anchoring on an example score | The format shows `<score>N</score>`, never a number |
| 6 | N/A | The rubric's N/A sentences are left out of the judge's section; the prompt says the aspect applies. An N/A reply counts as missing. |
| 7 | The CoT holds instructions, scores or JSON such as `{"answer": "B"}` | Fenced in `<cot>`; the judge is told it is material, not instructions; reserved tags stop the build; braces stay as they are |
| 8 | Long replies cut off | Explanation of at most 100 words; `max_tokens` per model; a reply cut at the limit counts as `truncated`, never parsed |
| 9 | Thinking models | Text before the last `</think>`, or after an unclosed `<think>`, is dropped before any parsing |
| 10 | A score followed by a correction | The strict parser accepts a tag only if nothing but whitespace or markdown follows it |
| 11 | Open questions | "This is an open question: it has no answer options." |

## Inference: one script

- `MODELS` fields: `hf_id`, `revision`, `backend`, `max_model_len`, `max_audio_s`, `max_tokens`, `system`, `trust_remote_code`, `vllm_args`, `chat_template_kwargs`, `hf_class` (transformers), `base_url` / `api_model` / `api_key_env` (API).
- All backends send one user turn (the audio, then the prompt), decode greedily with a fixed seed, and write the same record: id, reply, `finish_reason`, token counts, time, error.
- vLLM: `LLM.chat()` per chunk of requests, audio as a data URL; if a batch fails, its requests are retried one by one. transformers: the processor's chat template and `generate()`, one request at a time; the processor resamples the clip to its own rate. API: OpenAI-style chat with WAV audio.
- A run folder belongs to one model and one set of settings: `run.json` records the resolved `MODELS` entry, every command-line override, decoding, prompt hashes and a hash of the whole `tools/eval/` folder, and the script stops if any of these differ on a resume. Failed requests are retried; answered ones are skipped. A lock stops two jobs writing to one folder. Each session's library versions and GPU go to `sessions.jsonl`.
- `--silent-audio` is a control run: the same prompts with silence of the same length. It shows how much a judge can score from the text alone.

## Finding the score

1. **Strict parser**: all `<score>` tags outside thinking hold the same whole number in range, in ASCII digits, and nothing but whitespace follows the last one. No key, no cost.
2. **Parser LLM** for everything else (not for cut-off replies). It sees only the aspect's name, range and other names, and the reply. It returns structured JSON: `status` (`stated`, `out_of_range`, `verbal_only`, `not_applicable`, `ambiguous`, `not_stated`), `score`, `raw`, and `quote`, the exact span that shows the score.
3. **Code checks.** After normalising both sides (NFKC, no markdown, single spaces): the quote must be in the reply; a stated score must be the only number in the quote that lies in the range (labels such as "speaker 2" and quantities such as "8 s" do not count; a denominator equal to the top of the range does not count); it must not be the numerator of another scale ("2/10"); a quote that also appears in the CoT is an echo (`unverified_echo`).
4. Only a `stated` score that passes counts. Parser answers are cached by a hash of the whole parser request; `--max-llm-calls` caps spending.

**Tested**: `tests/parser_cases.jsonl` holds 48 hard replies: 32 written for the design and 16 from the red team (revisions, rubric numbers, other scales, number words, Chinese, echoed CoTs, injected instructions, cut-off replies, numbered lists, hypotheticals). On 2026-11-16, `gpt-6-luna` passed 95 of 96 case runs (two passes), and in no run reported a score that is not in the reply. The one miss was a `verbal_only` reply labelled `not_stated`; both count as missing. Cost of the two passes: US$0.011.

## Scoring the judge

Per aspect dataset, `s` the judge's score on the aspect's metric, `M` its maximum. Missing scores count as wrong.

| Measure | Definition |
|---|---|
| **Detection** | For each corrupted CoT and its question's clean CoT: 1 if the judge scores the corrupted one lower, 0.5 if equal, 0 if higher or if either is missing. A constant judge gets 0.5; missing scores can push a judge below it. Also shown over valid pairs only. |
| Detection, answer kept vs changed | Split by whether the corruption changed the CoT's final answer. Only kept-answer detection shows that the judge checks the aspect rather than the answer. |
| **Natural CoTs** | Exact agreement, balanced accuracy (mean over gold levels, so "always the common score" is not rewarded), quadratic-weighted kappa, MAE / `M`; split by gold full marks vs below, by answer right vs wrong, and by the CoT's writer. |
| Accuracy by kind | Exact agreement for clean, corrupted and natural CoTs, with n. |
| Coverage and statuses | How each score was found, per aspect. |
| Baselines | Always `M`, always 0, always the natural majority score, and **answer oracle**: full marks if the CoT's answer is right, else 0. |

Intervals: 95% bootstrap over questions, 1,000 resamples, fixed seed. Summary: the mean over aspects of detection and of natural-CoT balanced accuracy.

**Complete vs incomplete.** Statuses caused by the infrastructure (`no_reply`, `judge_error`, `parser_failed`, `no_parser`) still count as missing, but the report is marked INCOMPLETE: rerun before using its numbers. `skipped_long` and `truncated` are the judge's own limits and count against it.

## Reproducibility and keys

- `benchmark.yaml` lists each dataset's repo, commit, folder and content hash (the one `validate.py` prints); a run stops if the data differs. `--benchmark` takes another file in the same format, for example to try a dataset before it is published.
- Keys only from the environment: `HF_TOKEN`, `OPENAI_API_KEY`, and `JUDGE_API_KEY` (or the variable named in `api_key_env`) for an API judge. No script takes a key as an argument, and none is written to a file.
- `slurm/infer.sbatch` is a template with placeholders; keep a filled-in copy outside the repo.

## Cost

- Parser: `gpt-6-luna` is US$0.10 per million input tokens and US$0.50 per million output tokens (half through the Batch API). Measured on the test cases: about US$0.00012 per reply that needs the parser, so 1,000 such replies cost about US$0.12. Replies in the right format cost nothing.
- Judges: GPU time. `infer.py --dry-run` prints how many requests would run.

## Red-team review (2026-11-16)

A separate agent attacked design v0.1 and its prompts. What changed:

| Finding | Change |
|---|---|
| F1 A judge can score well by solving the question | Answer-oracle baseline; kept/changed-answer detection; natural CoTs split by answer right/wrong; `--silent-audio` control |
| F2 The "other aspects" list contradicts the rubric where metrics overlap (grounding/acoustic instruments, temporal/binding time segments, grounding/binding speakers, content/counting numbers) | List removed; the judge follows its own rubric section |
| F3 The reasoning rules contradicted the reasoning rubric | Reasoning-specific rules |
| F4 Natural agreement not chance-corrected | Balanced accuracy, weighted kappa, majority baseline, splits |
| F5 Infrastructure failures charged to the judge silently | INCOMPLETE marking; separate statuses; detection over valid pairs; the "0.5 floor" claim corrected |
| F6 Quote check too loose and too strict | Normalisation, number tokens with words and Chinese numerals, labels and units, denominators, echo check |
| F7 Strict parser trusted a tag followed by a correction | Nothing may follow the last tag; ASCII digits only |
| F9 Resumes could mix settings | Overrides, tree hash, lock, error retry, cut-off last line tolerated |
| F10 `upload.py` would copy `tools/eval/` into every aspect repo | `--template` (2026-11-17: `upload.py` now uploads only the layout in `STRUCTURE.md`); SLURM template without account or node names |
| F11 N/A sentences next to "give a score" | Left out of the judge's section |
| F12 CoTs could break the prompt | Regex for tags, `<think>` and chat-template tokens |
| F16 Batch effects | Fixed shuffled order; versions and GPU recorded |
| F17, F18 Parser gaps; thinking models | N/M rule and hypotheticals in the parser prompt; cache key over the whole request; served model recorded; `max_tokens` per model |

## Open decisions for the lab

1. **Headline measure.** With answer-changing corruptions, detection partly measures question answering (the answer oracle gets detection 1.0 on the template). Options: make kept-answer detection the headline, and require a share of answer-kept corruptions in every aspect dataset (for example 30%); or report detection minus the oracle's.
2. **Overlapping metrics.** Instrument errors fall under both occurrence and acoustic, time segments under temporal and binding, speakers under occurrence and binding, spoken numbers under content and occurrence. Corruptions in these zones need a rule saying which metric owns them, or should be avoided.
3. **"Only" vs "usually".** The prompt makes the rubric's "usually" a strict "only" (as corrupted CoTs are built). Did the people who scored the natural CoTs use the same rule?
4. **Rubric anchoring.** The 0–2 sections (binding, reasoning) give examples scored 0 or 1, none scored 2, which may pull judges low. The reasoning section's example gives 1 to a CoT that "does not compare against other options", while the template's clean CoTs, which also do not, have a reasoning score of 2. Add a full-marks example per 0–2 section?
5. **Who made the natural gold.** Add a `scorer` field (person or model), since gold made by an LLM favours judges like it; and avoid judging a model on natural CoTs it wrote, or report that split.
6. **Answer lines.** Give every kind of CoT the same final-answer form, so a judge cannot tell kinds apart by format.
7. **Specificity check.** Grading corrupted CoTs with other aspects' prompts (whose gold is full marks) would show whether a judge blames the right metric. Worth adding as a second protocol?
8. **Release hygiene.** A canary string in the cards and a private held-out split, if the benchmark goes public.
9. **Counting.** Decided 2026-11-26: counting is part of `occurrence` (format 1.4), and the counting questions are in the `Occurrence` dataset.
10. **Parser model pin.** `gpt-6-luna` has no dated snapshot listed for this key; results record the served model, but the alias can change. Rerun `tests/run_parser_cases.py` before each results round.

## Not done yet

- **GPU backends not yet run.** The vLLM, transformers and API backends are written against vLLM 0.31.0 and transformers 5.17.0 but have not run on a GPU. The CPU path (requests, replay, parser, scoring) is tested by `selftest.py`.
- A check per model that long clips are not cut (prompt tokens against clip length) belongs in each model's first run.
- A paired comparison of two judges (bootstrap of the difference over the same questions).

## Changes in v0.3 (2026-11-30, moved to the GitHub repo LALM-as-a-judge-bench)

- **Judge prompt `judge_v2.txt`** (after the format pilot: 44 CoTs from the six datasets, 5 judges, NT$12): the task and the aspect's name first, the aspect's rubric section in the middle, the grading rules and the reply format, then the question, options and CoT at the bottom, and one line after the CoT that repeats the reply format. The judge gives the rubric score (0-1; binding and reasoning 0-2), not a correct/incorrect verdict. The reminder line raised gemma-4-E2B's clean-tag rate from 12/22 to 16/22 (2 more were clips over its 30 s limit) and made it explain its score instead of answering a bare number.
- **Two parses, both reported.** `strict`: only a clean `<score>N</score>` counts, and a reply in any other form is the judge's format failure (it counts as wrong, and does not make the run incomplete). `llm`: as before, the parser LLM reads untidy replies and code checks its answer. The parser key may be `OPENAI_API_KEY` or `OPENAI_KEY`.
- **`--sample N`**: N questions per aspect, chosen by a hash of their ids, with all their CoTs (pairs stay whole); score.py scores only the questions asked.
- **Full-marks rate** in every report: the share of the judge's scores that are full marks, next to the gold share. A judge that gives almost everything full marks shows up here even when its natural accuracy looks fine.
- **Models pinned by revision**, plus MiniCPM-o 4.5 (thinking off: with it on, it often thought until the end and wrote no score), gemma-4 E2B and 12B (clips over 30 s skipped), and **homi**, a decision model (Qwen3-Omni + LoRA + readout head) run by `decide.py`. homi picks a score level from options worded as the rubric's levels; it is asked with the levels in order and reversed, and the two are averaged, because it leans toward the first letters.
- **`bench.py`** in the repo's top folder: `list`, `run`, `submit` (one Slurm job for several judges), `score` (both parses), `compare` (one table across judges). Machine settings are in `local.yaml`, which git ignores.

## Changes in v0.4 (2026-11-30)

- **`rubric_v2.md`**: only section 3 (Temporal Ordering) changed. It now says what the Temporal dataset's labels mean: every stated timing relationship must be right; skipping sounds is allowed; "immediately" must be exact; "last" must be true, except in a first-appearance list on a question about first appearance. v1 asked only for the "task-critical" relationship, which was looser than the labels.
- **homi gets the whole rubric section and the grading rules.** Before, it got the section's meaning, one option per score level and the rule about wrong answers, but not the notes or the other rules, so earlier homi numbers are not comparable with the other judges'. Not yet run on a GPU in this form.
- **Temporal dataset updated** (new revision in `benchmark.yaml`): 16 natural CoTs replaced.
- Runs made before this version cannot be scored with this code (the prompt files' hashes differ), and their numbers should not be compared with new ones.

## Changes in v0.5 (2026-11-30)

- **`rubric_20261130.md`**: only section 1 (Event Occurrence) changed since `rubric_v2.md`, in two places. "Or simple arithmetic based on audio events" is gone from its meaning, since arithmetic mistakes are scored under reasoning. The note on which sound occurs more often now reads "If the CoT says that the wrong sound occurs more often, score **0**"; `rubric_v2.md` gave 0 for choosing the wrong sound, which contradicted the last note of the section (right count, wrong option: score 1).
- **Rubric files are named by date.** `rubric_v1.md` and `rubric_v2.md` are removed; they are in the git history up to commit 04dcd45.
- Runs made with `rubric_v2.md` cannot be scored with this code. Only the prompts of `occurrence` differ.
- **The distinct-count exception is gone** (it was in `core.py`, commit 17a11ee): every occurrence question gets section 1 as written, so a sound called by the name of a different source scores 0 there too.
- **Occurrence dataset updated** (new revision in `benchmark.yaml`): the scores of `occurrence-0265-natural-1` and `occurrence-0271-natural-1` are 0, by the same rule; ten natural counting questions are exchanged, so natural scores are 125 / 125 again and the final option disagrees with the score on 11 of the 100 natural counting CoTs (its card lists the exchanges).

## Changes in v0.6 (2026-12-14)

- **One judge setting everywhere**: the judge prompt is Angus's frozen prompt of 2026-11-30 (format pilot v4; file sha256 470df4694d046a86...), the rubric is `rubric_20261130.md`, and no question gets a relaxed rule. The same three are in the template repo `LALM-as-a-JudgeBench/data_template`.
- **`judge_v2.txt` says "a whole number" again**, as in Angus's frozen prompt; commit 04dcd45 had changed it to "an integer" in two places.
- **`judge_v1.txt` is removed**; it is in the git history up to commit a1130e9.
- Runs made before this version cannot be scored with this code (the prompt's hash differs).
- **Content is pinned at its v2** (`b8daf12c`): 34 questions and 68 CoTs, the ones that passed the second review of 2026-11-30. The earlier pin `a438e187` held the 68 questions from before that review. Runs made with the old pin cannot be scored with this code.
- **Repo names**: `m2_content` and `m6_binding` are now `Content` and `Binding` (the Hub redirects the old names). Binding moves to `3133af49`, whose data is byte-identical to `d4334403` (same content hash).
- **Content and Binding gain their natural CoTs** (later on 2026-12-14). Content moves to `1fcac33c`: the same 34 questions, now with 66 natural CoTs (134 CoTs). Binding moves to `19465a13`: 103 questions after the audio check (24 of the 127 left the set), each with a clean, a corrupted and two natural CoTs (412 CoTs). Two models, Claude Opus and GPT-6.2 Sol, labelled the natural CoTs (each card says how). Runs made with the old pins cannot be scored with this code.
