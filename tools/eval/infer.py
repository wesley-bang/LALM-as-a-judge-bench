"""Run a judge model on the benchmark. One script for every model; the model is chosen with --model.

Usage:
    python tools/eval/infer.py --model qwen2.5-omni-7b --run runs/qwen25omni
    python tools/eval/infer.py --model qwen2.5-omni-7b --run runs/try --aspects binding --limit 3
    python tools/eval/infer.py --model my-judge --hf-id org/name --run runs/mine        # any model vLLM supports
    python tools/eval/infer.py --model my-judge --backend transformers --hf-id org/name \\
        --hf-class SomeForConditionalGeneration --run runs/mine
    python tools/eval/infer.py --model served --backend api --base-url http://localhost:8000/v1 \\
        --api-model org/name --run runs/served
    python tools/eval/infer.py --model elsewhere --backend replay --replies replies.jsonl --run runs/elsewhere

To add a model, add an entry to MODELS below. Every field can also be set from the command line, which wins.
Backends: vllm (default), transformers (models vLLM cannot run), api (an OpenAI-style server: vllm serve or
a hosted audio API), replay (replies made by your own code, as JSONL lines {"id": <request id>, "reply": <text>}).

Every backend gets the same request (the audio, then the prompt text, in one user turn), decodes greedily with
the same max_tokens, and writes the same record to <run>/raw.jsonl. A run can be stopped and started again:
requests already answered are skipped. A run folder belongs to one model and one set of settings; the script
stops if you point it at a folder made with different ones.

The first run in a folder builds <run>/requests.jsonl from the datasets in benchmark.yaml (from the Hub, or from
--data-root). HF_TOKEN is read from the environment for private repos. Score the run with score.py.
"""
import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

# ------------------------------------------------------------------ the models
# hf_id              Hugging Face id of the model
# backend            vllm | transformers | api | replay
# revision           model commit to pin (None: the latest)
# max_model_len      vLLM context length
# max_audio_s        longest clip the model takes whole; longer clips are skipped, never cut (None: no check)
# system             system prompt, only if the model needs one
# trust_remote_code  for models whose code is in their repo
# vllm_args          extra keyword arguments for vllm.LLM
# chat_template_kwargs  extra arguments for the chat template (for example to switch thinking off)
# hf_class           transformers class name, for the transformers backend
# base_url, api_model, api_key_env   for the api backend
# max_tokens         reply length limit (default 1024; thinking models need more)
# silent_audio       control run: the same prompts with silence of the same length instead of the clip
#                    (set it with --silent-audio; it measures how much a judge scores from the text alone)
MODELS = {
    # Revisions are the snapshots we ran on 2026-11-30; pinning them also lets an offline node
    # find a snapshot when the cache has no refs/main.
    "qwen2.5-omni-7b": {
        "hf_id": "Qwen/Qwen2.5-Omni-7B",
        "revision": "ae9e1690543ffd5c0221dc27f79834d0294cba00",
        "max_model_len": 16384,
        "hf_class": "Qwen2_5OmniThinkerForConditionalGeneration",
    },
    "qwen3-omni-30b-a3b-instruct": {
        "hf_id": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "revision": "26291f793822fb6be9555850f06dfe95f2d7e695",
        "max_model_len": 16384,
        "vllm_args": {"max_num_seqs": 16},
    },
    "minicpm-o-2.6": {
        "hf_id": "openbmb/MiniCPM-o-2_6",
        "revision": "06849bfd36da94da1f5a88fa17e8ba63f08a4c4d",
        "trust_remote_code": True,
        "max_model_len": 8192,
    },
    "minicpm-o-4.5": {
        "hf_id": "openbmb/MiniCPM-o-4_5",
        "revision": "073dbbc8c5bc0af2d789e1ce12e7c17a6be746e1",
        "trust_remote_code": True,
        "max_model_len": 8192,
        # with thinking on it often thinks to the end and never writes the score (format pilot v3)
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "gemma-4-e2b-it": {
        "hf_id": "google/gemma-4-E2B-it",
        "revision": "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
        "max_model_len": 8192,
        "max_audio_s": 30,  # 750 audio tokens of 40 ms
    },
    "gemma-4-12b-it": {
        "hf_id": "google/gemma-4-12B-it",
        "revision": "43c9d014b231474fa7212dbb48a762566c2b255d",
        "max_model_len": 8192,
        "max_audio_s": 30,
    },
    "gemma-3n-e4b-it": {  # needs timm in the vLLM environment
        "hf_id": "google/gemma-3n-E4B-it",
        "revision": "c1221e9c62e34a43ab7ffacd1be0ea71f126ef10",
        "max_model_len": 8192,
        "max_audio_s": 30,
    },
    # A decision model: Qwen3-Omni-30B-A3B-Instruct + homi's LoRA and readout head (egma-ai/homi). It writes no
    # text; it gives a probability to each score level. Run by tools/eval/decide.py in its own environment
    # (bench.py does this); the record it writes has the same fields, with reply "<score>N</score>".
    "homi": {
        "hf_id": "egma-ai/homi",
        "backend": "homi",
        "env": "homi",
        "base_model": "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695",
    },
}
DEFAULTS = {
    "hf_id": None, "backend": "vllm", "revision": None, "max_model_len": 16384, "max_audio_s": None,
    "system": None, "trust_remote_code": False, "vllm_args": {}, "chat_template_kwargs": None,
    "hf_class": None, "base_url": None, "api_model": None, "api_key_env": "JUDGE_API_KEY",
    "max_tokens": 1024, "silent_audio": False, "env": "vllm", "base_model": None,
}
OVERRIDABLE = ["hf_id", "backend", "revision", "max_model_len", "max_audio_s", "system", "hf_class",
               "base_url", "api_model", "api_key_env", "max_tokens"]


def resolve_spec(args):
    """The model's settings: DEFAULTS, then its MODELS entry, then the command line. Also returns what the command line changed."""
    spec = dict(DEFAULTS)
    spec.update(MODELS.get(args.model, {}))
    overrides = {}
    for key in OVERRIDABLE:
        value = getattr(args, key)
        if value is not None:
            spec[key] = overrides[key] = value
    if args.trust_remote_code:
        spec["trust_remote_code"] = overrides["trust_remote_code"] = True
    if args.silent_audio:
        spec["silent_audio"] = overrides["silent_audio"] = True
    if args.vllm_arg:
        spec["vllm_args"] = dict(spec["vllm_args"])
        for item in args.vllm_arg:
            key, _, raw = item.partition("=")
            try:
                spec["vllm_args"][key] = json.loads(raw)
            except json.JSONDecodeError:
                spec["vllm_args"][key] = raw
        overrides["vllm_args"] = spec["vllm_args"]
    if args.chat_template_kwargs:
        spec["chat_template_kwargs"] = overrides["chat_template_kwargs"] = json.loads(args.chat_template_kwargs)
    if spec["backend"] in ("vllm", "transformers") and not spec["hf_id"]:
        raise core.StopRun(f"{args.model} is not in MODELS; give --hf-id")
    if spec["backend"] == "transformers" and not spec["hf_class"]:
        raise core.StopRun("the transformers backend needs --hf-class (or hf_class in MODELS)")
    if spec["backend"] == "api" and not spec["base_url"]:
        raise core.StopRun("the api backend needs --base-url")
    if spec["backend"] == "replay" and not args.replies:
        raise core.StopRun("the replay backend needs --replies")
    if spec["backend"] not in BACKENDS:
        raise core.StopRun(f"unknown backend {spec['backend']}; one of {', '.join(BACKENDS)}")
    return spec, overrides


def lock_run(run_dir):
    """Hold an exclusive lock on the run folder, so two jobs never write to the same raw.jsonl."""
    import fcntl
    fh = open(Path(run_dir) / ".lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise core.StopRun(f"another infer.py is already running on {run_dir}")
    return fh


def silent_copy(run_dir, req):
    """The request with its clip replaced by silence of the same length and sample rate (for --silent-audio)."""
    import numpy as np
    import soundfile as sf
    src = Path(run_dir) / req["audio_file"]
    dst = Path(run_dir) / "audio_silent" / src.name
    if not dst.is_file():
        dst.parent.mkdir(exist_ok=True)
        info = sf.info(str(src))
        sf.write(str(dst), np.zeros((info.frames, info.channels), dtype="int16"), info.samplerate,
                 format="FLAC", subtype="PCM_16")
    return dict(req, audio_file=f"audio_silent/{src.name}")


def environment_record(spec):
    """Library versions and GPU, appended to sessions.jsonl each time the script runs."""
    import importlib.metadata as md
    import platform
    import socket
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "host": socket.gethostname(),
           "python": platform.python_version(), "backend": spec["backend"]}
    for pkg in ["vllm", "torch", "transformers", "openai", "soundfile"]:
        try:
            rec[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            rec["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return rec


def check_run_record(run_dir, record):
    """Write run.json, or stop if the folder was made with another model or other settings."""
    path = Path(run_dir) / "run.json"
    fixed = {k: record[k] for k in ("model", "spec", "decoding", "prompt_files")}
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        old_fixed = {k: old.get(k) for k in fixed}
        if old_fixed != fixed:
            diff = [k for k in fixed if old_fixed[k] != fixed[k]]
            raise core.StopRun(f"{run_dir} was made with other {', '.join(diff)}. Use a new --run folder.")
        return
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ backends
# Each backend: generate(requests) -> list of results, one per request, in order.
# A result: {"reply", "finish_reason", "prompt_tokens", "output_tokens", "error"}.

def result(reply=None, finish_reason=None, prompt_tokens=None, output_tokens=None, error=None):
    return {"reply": reply, "finish_reason": finish_reason, "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens, "error": error}


def audio_data_url(path):
    data = Path(path).read_bytes()
    mime = {".flac": "audio/flac", ".wav": "audio/wav", ".mp3": "audio/mpeg"}.get(Path(path).suffix.lower(), "audio/flac")
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def system_text(spec, req):
    """The system message: the model's own system prompt (MODELS), then the aspect's note (aspects_v1.json)."""
    parts = [p for p in (spec["system"], req.get("system")) if p]
    return "\n\n".join(parts) or None


def openai_messages(req, run_dir, spec, audio_part):
    messages = []
    system = system_text(spec, req)
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": [audio_part(Path(run_dir) / req["audio_file"]),
                                                 {"type": "text", "text": req["prompt"]}]})
    return messages


class VLLMBackend:
    def __init__(self, spec, args):
        from vllm import LLM, SamplingParams
        self.spec, self.run_dir = spec, args.run
        self.llm = LLM(model=spec["hf_id"], revision=spec["revision"], trust_remote_code=spec["trust_remote_code"],
                       max_model_len=spec["max_model_len"], limit_mm_per_prompt={"audio": 1}, seed=args.seed,
                       tensor_parallel_size=args.tp, **spec["vllm_args"])
        self.params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=args.seed)

    def _part(self, path):
        return {"type": "audio_url", "audio_url": {"url": audio_data_url(path)}}

    def _run(self, convs):
        kwargs = {"use_tqdm": False}
        if self.spec["chat_template_kwargs"]:
            kwargs["chat_template_kwargs"] = self.spec["chat_template_kwargs"]
        return self.llm.chat(convs, self.params, **kwargs)

    def generate(self, requests):
        convs = [openai_messages(r, self.run_dir, self.spec, self._part) for r in requests]
        try:
            outs = self._run(convs)
        except Exception:  # one bad request fails the whole batch: retry one by one to find it
            outs = []
            for conv in convs:
                try:
                    outs.append(self._run([conv])[0])
                except Exception as e:
                    outs.append(e)
        results = []
        for out in outs:
            if isinstance(out, Exception):
                results.append(result(error=f"{type(out).__name__}: {out}"[:500]))
                continue
            gen = out.outputs[0]
            results.append(result(gen.text, gen.finish_reason, len(out.prompt_token_ids or []), len(gen.token_ids)))
        return results


class TransformersBackend:
    """For models vLLM cannot run. One request at a time through the processor's chat template and generate()."""

    def __init__(self, spec, args):
        import torch
        import transformers
        from transformers import AutoProcessor
        self.spec, self.run_dir, self.args, self.torch = spec, args.run, args, torch
        cls = getattr(transformers, spec["hf_class"])
        self.model = cls.from_pretrained(spec["hf_id"], revision=spec["revision"], dtype="auto", device_map="auto",
                                         trust_remote_code=spec["trust_remote_code"]).eval()
        self.processor = AutoProcessor.from_pretrained(spec["hf_id"], revision=spec["revision"],
                                                       trust_remote_code=spec["trust_remote_code"])
        torch.manual_seed(args.seed)

    def _one(self, req):
        messages = []
        system = system_text(self.spec, req)
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
        messages.append({"role": "user", "content": [
            {"type": "audio", "path": str(Path(self.run_dir) / req["audio_file"])},
            {"type": "text", "text": req["prompt"]}]})
        kwargs = dict(self.spec["chat_template_kwargs"] or {})
        inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt", **kwargs)
        inputs = inputs.to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.args.max_tokens, do_sample=False)
        n_in = inputs["input_ids"].shape[1]
        new = out[0, n_in:]
        text = self.processor.batch_decode(new[None], skip_special_tokens=True)[0]
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        finish = "stop" if len(new) and int(new[-1]) in eos else ("length" if len(new) >= self.args.max_tokens else "stop")
        return result(text, finish, int(n_in), int(len(new)))

    def generate(self, requests):
        results = []
        for req in requests:
            try:
                results.append(self._one(req))
            except Exception as e:
                results.append(result(error=f"{type(e).__name__}: {e}"[:500]))
        return results


class APIBackend:
    """An OpenAI-style chat server: vllm serve, or a hosted audio model. The key, if any, comes from api_key_env."""

    def __init__(self, spec, args):
        import os
        from openai import OpenAI
        self.spec, self.args, self.run_dir = spec, args, args.run
        self.client = OpenAI(base_url=spec["base_url"], api_key=os.environ.get(spec["api_key_env"]) or "EMPTY")
        self.model = spec["api_model"] or spec["hf_id"]

    def _part(self, path):
        import soundfile as sf
        audio, rate = sf.read(str(path))
        buf = io.BytesIO()
        sf.write(buf, audio, rate, format="WAV", subtype="PCM_16")
        return {"type": "input_audio", "input_audio": {"data": base64.b64encode(buf.getvalue()).decode("ascii"),
                                                        "format": "wav"}}

    def _one(self, req):
        try:
            resp = self.client.chat.completions.create(
                model=self.model, messages=openai_messages(req, self.run_dir, self.spec, self._part),
                max_tokens=self.args.max_tokens, temperature=0.0, seed=self.args.seed)
            choice, usage = resp.choices[0], resp.usage
            return result(choice.message.content, choice.finish_reason,
                          getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None))
        except Exception as e:
            return result(error=f"{type(e).__name__}: {e}"[:500])

    def generate(self, requests):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.args.api_workers) as pool:
            return list(pool.map(self._one, requests))


class ReplayBackend:
    """Replies made elsewhere: JSONL lines {"id": <request id>, "reply": <text>}, optionally finish_reason."""

    def __init__(self, spec, args):
        self.replies = {r["id"]: r for r in core.read_jsonl(args.replies)}

    def generate(self, requests):
        out = []
        for req in requests:
            r = self.replies.get(req["id"])
            if r is None:
                out.append(result(error="no reply in the replies file"))
            else:
                out.append(result(r.get("reply"), r.get("finish_reason", "stop")))
        return out


class HomiBackend:
    """homi runs in its own environment through tools/eval/decide.py; infer.py only builds its run folder (--dry-run)."""

    def __init__(self, spec, args):
        raise core.StopRun("homi is run by tools/eval/decide.py in the homi environment (bench.py does this); "
                           "use infer.py --dry-run to build its run folder")


BACKENDS = {"vllm": VLLMBackend, "transformers": TransformersBackend, "api": APIBackend, "replay": ReplayBackend,
            "homi": HomiBackend}


# ------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a name in MODELS, or any name with --hf-id")
    ap.add_argument("--run", required=True, help="the run folder")
    ap.add_argument("--aspects", default="all", help="'all' or a comma-separated list, such as binding,content")
    ap.add_argument("--data-root", help="read the datasets from this local folder instead of the Hub")
    ap.add_argument("--benchmark", help="a benchmark list other than tools/eval/benchmark.yaml, in the same format "
                                        "(for example to test your own dataset before it is published)")
    ap.add_argument("--limit", type=int, help="answer at most this many requests (for a quick try)")
    ap.add_argument("--sample", type=int, help="only this many questions per aspect (a fixed sample, all their CoTs): "
                                               "a quick run that can still be scored. Changes the requests: use its own --run")
    ap.add_argument("--dry-run", action="store_true", help="build the requests, print what would run, and stop")
    ap.add_argument("--max-tokens", type=int, help="reply length limit (default: the model's max_tokens, else 1024)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--silent-audio", action="store_true", help="control run: silence instead of each clip")
    ap.add_argument("--batch-size", type=int, default=64, help="requests per vLLM call, and between saves")
    ap.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size")
    ap.add_argument("--api-workers", type=int, default=8)
    ap.add_argument("--replies", help="replay backend: JSONL of replies made elsewhere")
    for key in ["hf_id", "backend", "revision", "system", "hf_class", "base_url", "api_model", "api_key_env"]:
        ap.add_argument("--" + key.replace("_", "-"), dest=key)
    ap.add_argument("--max-model-len", dest="max_model_len", type=int)
    ap.add_argument("--max-audio-s", dest="max_audio_s", type=float)
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--vllm-arg", action="append", metavar="KEY=VALUE", help="extra vllm.LLM argument (repeatable)")
    ap.add_argument("--chat-template-kwargs", help="JSON object of chat template arguments")
    args = ap.parse_args(argv)

    try:
        spec, overrides = resolve_spec(args)
        args.max_tokens = spec["max_tokens"]
        run_dir = Path(args.run)
        run_dir.mkdir(parents=True, exist_ok=True)
        lock = lock_run(run_dir)  # noqa: F841  (held until the script ends)
        requests, index, entries = core.prepare_run(run_dir, args.aspects, args.data_root, args.benchmark, args.sample)
        record = {
            "model": args.model,
            "spec": spec,
            "decoding": {"temperature": 0.0, "max_tokens": args.max_tokens, "seed": args.seed},
            "prompt_files": core.prompt_files_record(),
            "overrides": overrides,
            "code_tree_sha256": core.eval_tree_sha256(),
            "benchmark_file": str(Path(args.benchmark or core.BENCHMARK_FILE).resolve()),
            "datasets": entries,
            "sample": args.sample,
            "data_root": str(Path(args.data_root).resolve()) if args.data_root else None,
            "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        }
        check_run_record(run_dir, record)
    except core.StopRun as e:
        print(f"STOP: {e}")
        return 1

    raw_path = run_dir / "raw.jsonl"
    done = {r["id"] for r in core.read_jsonl(raw_path) if r.get("error") is None}
    if raw_path.is_file():  # keep only answered requests, so failed ones are tried again
        core.write_jsonl(raw_path, [r for r in core.read_jsonl(raw_path) if r.get("error") is None])
    pending = [r for r in requests if r["id"] not in done]
    too_long = [r for r in pending if spec["max_audio_s"] and r["duration_s"] > spec["max_audio_s"]]
    pending = [r for r in pending if r not in too_long]
    if args.limit is not None:
        pending = pending[:args.limit]
    by_aspect = {}
    for item in index:
        by_aspect[item["aspect"]] = by_aspect.get(item["aspect"], 0) + 1
    print(f"model {args.model} ({spec['backend']}: {spec.get('hf_id') or spec.get('api_model')})")
    print(f"requests: {len(requests)} {by_aspect}; answered {len(done)}; to run {len(pending)}"
          + (f"; skipped as longer than {spec['max_audio_s']} s: {len(too_long)}" if too_long else ""))
    if too_long:
        core.append_jsonl(raw_path, [dict(id=r["id"], **result(error=f"audio_too_long: {r['duration_s']} s"))
                                     for r in too_long])
    if args.dry_run or not pending:
        return 0
    if spec["silent_audio"]:
        pending = [silent_copy(run_dir, r) for r in pending]

    backend = BACKENDS[spec["backend"]](spec, args)
    core.append_jsonl(run_dir / "sessions.jsonl", [environment_record(spec)])
    n_err = 0
    for start in range(0, len(pending), args.batch_size):
        chunk = pending[start:start + args.batch_size]
        t0 = time.time()
        results = backend.generate(chunk)
        secs = (time.time() - t0) / max(len(chunk), 1)
        recs = [dict(id=req["id"], **res, seconds=round(secs, 3)) for req, res in zip(chunk, results)]
        n_err += sum(r["error"] is not None for r in recs)
        core.append_jsonl(raw_path, recs)
        print(f"  {min(start + len(chunk), len(pending))}/{len(pending)} done, {n_err} error(s)", flush=True)
    print(f"replies in {raw_path}. Next: python tools/eval/score.py --run {run_dir}")
    return 0 if n_err == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
