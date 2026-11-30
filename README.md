# LALM-as-a-judge bench

Can an audio language model grade a chain of thought (CoT) about an audio clip?
This repo runs audio judges on the benchmark's six aspect datasets and scores them.

| Aspect | What the judge checks | Dataset |
|---|---|---|
| occurrence | the sounds the CoT says it heard are there (and counted right) | `LALM-as-a-JudgeBench/Occurrence` |
| content | what is said in the clip | `LALM-as-a-JudgeBench/m2_content` |
| temporal | the order of sounds | `LALM-as-a-JudgeBench/Temporal` |
| acoustic | how things sound (pitch, emotion, voice, ...) | `LALM-as-a-JudgeBench/Acoustic` |
| binding | evidence goes to the right speaker, sound or option | `LALM-as-a-JudgeBench/m6_binding` |
| reasoning | the conclusion follows from what the CoT heard | `LALM-as-a-JudgeBench/Reasoning` |

The judge hears the clip and reads the question, the options and one CoT. It is told which aspect to grade, gets that
aspect's part of the rubric, and ends its reply with `<score>N</score>` (0-1; binding and reasoning 0-2).
It never sees the answer key, the gold scores or how a CoT was made. The full prompt: [`tools/eval/prompts/judge_v2.txt`](tools/eval/prompts/judge_v2.txt).

## Quick start

```bash
pip install -r requirements.txt            # CPU side: requests, scoring
cp local.example.yaml local.yaml           # your Python environments, Slurm account, key file
python bench.py list                       # judges and aspects

# a quick, complete run: 5 questions per aspect, two judges, one Slurm job
python bench.py submit --models qwen3-omni-30b-a3b-instruct,homi --aspects all --sample 5
# when the job is done
python bench.py score   --name all-sample5
python bench.py compare --name all-sample5      # -> runs/all-sample5/compare.md
```

`--aspects temporal,binding` picks aspects; `--models all` picks every judge. On a GPU machine you are logged in to,
`python bench.py run ...` does all three steps at once. The same command again continues a stopped run.

## Reading a judge's score: two ways

Judges do not always follow the reply format, so every run is scored twice:

- **strict**: only a clean `<score>N</score>` at the end counts. Anything else counts as wrong. No API key needed.
  This measures the judge together with its ability to follow the format.
- **llm**: a parser LLM (`gpt-6-luna`) reads the replies without a clean tag, and code checks its answer: the
  quoted words must be in the reply and hold exactly that score. It never grades anything itself.
  Needs `OPENAI_API_KEY` (or `OPENAI_KEY`) in the environment or in the `env_file` of `local.yaml`.

## What the numbers mean

- **Detection**: for each corrupted CoT and its clean twin, 1 if the judge scores the corrupted one lower, 0.5 if equal,
  0 if higher. A judge that always gives the same score gets 0.5.
- **Natural**: balanced accuracy on CoTs written by real models, against the datasets' labels (chance = 1 / score levels).
  Who labelled them (a person, or an LLM with the reference in hand, partly checked by a person) differs by aspect: see each dataset's card.
- **Full marks**: the share of the judge's scores that are full marks. A judge near 1.00 is just saying yes.
- **Coverage**: the share of CoTs that got a score. A missing score counts as wrong.
- **Baselines**: constant judges, and `answer_oracle`, which gives full marks exactly when the CoT's final answer is
  right. A judge that only solves the question gets about the oracle's numbers.

## Judges

`python bench.py list` shows them. Generative judges run with vLLM (Qwen2.5-Omni, Qwen3-Omni, MiniCPM-o 2.6 and 4.5,
Gemma 4, Gemma 3n). homi is a decision model (Qwen3-Omni with a LoRA and a readout head): it writes no text, it gives a
probability to each score level. To add a judge, add an entry to `MODELS` in [`tools/eval/infer.py`](tools/eval/infer.py).

## More

- [`tools/eval/README.md`](tools/eval/README.md): the scripts under `bench.py`, the run folder, adding models.
- [`tools/eval/DESIGN.md`](tools/eval/DESIGN.md): why it works this way.
- `python tools/eval/selftest.py`: checks the code on CPU (no GPU, network or key).
