"""Run a decision model (homi) on a run folder. bench.py does this for you; by hand:

    python tools/eval/infer.py --model homi --run runs/x/homi --dry-run           # builds the folder (CPU env)
    python tools/eval/decide.py --run runs/x/homi --homi-dir /path/to/homi_weights  # GPU, homi's own env

homi (egma-ai/homi) is Qwen3-Omni-30B-A3B-Instruct with a LoRA and a readout head: it writes no text, it gives a
probability to each option of a question. Each request becomes one question: the grading instruction (the aspect's
name, its whole rubric section with the notes, and the grading rules of the judge prompt), the material (question, options, CoT; plus the aspect's
system note, if any, since homi takes no system message) and one option per score level, worded as in the rubric.
So it gets what a generative judge gets, except the reply format; never a gold score, the answer key or an id.

homi leans toward the first letters, so each request is asked twice, with the levels in order (0 first) and in
reverse, and the two probability lists are averaged. The record has infer.py's fields, with reply
"<score>N</score>" for the level with the highest mean probability, so score.py reads it like any judge; it also
keeps the probabilities, the expected score and both orders' picks.

This file imports no benchmark code: homi's environment does not have the datasets library.
Requests already answered are skipped, so a stopped run starts again with the same command.
"""
import argparse
import fcntl
import json
import platform
import socket
import sys
import time
from pathlib import Path


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut off by a crash
                pass
    return out


def append_jsonl(path, records):
    with open(path, "a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()


def questions_for(req):
    """The two homi questions for one request: score levels in order, and reversed."""
    d = req["decision"]
    levels = {str(i): text for i, text in enumerate(d["levels"])}
    forward = dict(levels)
    backward = {k: levels[k] for k in reversed(list(levels))}
    return {name: {"type": "choice", "instructions": d["instruction"], "criteria": crit}
            for name, crit in (("forward", forward), ("reversed", backward))}


def state_text(req):
    return "\n\n".join(p for p in (req.get("system"), req["decision"]["material"]) if p)


def ask_many(decider, batch):
    """Like homi's AudioDecider.ask, for several requests in one forward pass (copied from the temporal-judge
    runner, checked on GPU 2026-11-04: same choices as one request at a time up to bf16 noise).
    batch: [(request, 16 kHz audio)]. Returns one {question name: homi answer} per request."""
    import common as C
    import jev
    torch = decider.torch
    rows = []
    for k, (req, audio) in enumerate(batch):
        for name, q in questions_for(req).items():
            item, keys = jev.question_to_item(name, q, True, state_text(req))
            rows.append((k, name, q, item, keys, audio))
    texts = [decider.processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "audio", "audio": "clip.wav"},
                                      {"type": "text", "text": C.build_prompt_text(item, decider.codes)}]}],
        add_generation_prompt=True, tokenize=False) for _, _, _, item, _, _ in rows]
    enc = decider.processor(text=texts, audio=[a for *_, a in rows], return_tensors="pt", padding=True)
    enc = {k: v.to("cuda", dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to("cuda") for k, v in enc.items()}
    decider.capture.clear()
    with torch.inference_mode():
        decider.model(**enc, use_cache=False)
        log_probs, _ = decider.head(decider.capture["hidden"], [len(item["options"]) for _, _, _, item, _, _ in rows])
    out = [{} for _ in batch]
    for (k, name, q, item, keys, _), row in zip(rows, log_probs.float().cpu().numpy()):
        probs = C.apply_temperature(row[: len(keys)], decider.temperature)
        out[k][name] = jev.probs_to_answer("choice", keys, probs, q["criteria"])
    return out


def to_record(req, answers, seconds):
    n = len(req["decision"]["levels"])
    p = {str(i): (answers["forward"]["probabilities"][str(i)] + answers["reversed"]["probabilities"][str(i)]) / 2
         for i in range(n)}
    best = max(range(n), key=lambda i: (p[str(i)], -i))  # a tie goes to the lower score
    return {"id": req["id"], "reply": f"<score>{best}</score>", "finish_reason": "stop", "prompt_tokens": None,
            "output_tokens": 0, "error": None, "seconds": round(seconds, 3),
            "probabilities": {k: round(v, 4) for k, v in p.items()},
            "expected_score": round(sum(i * p[str(i)] for i in range(n)), 4),
            "picks": {"forward": answers["forward"]["choice"], "reversed": answers["reversed"]["choice"]}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a run folder made by infer.py --model homi --dry-run")
    ap.add_argument("--homi-dir", required=True, help="homi's weights folder (adapter, readout head, predict.py)")
    ap.add_argument("--batch", type=int, default=16, help="requests per forward pass (each is 2 rows)")
    ap.add_argument("--limit", type=int, help="answer at most this many requests")
    args = ap.parse_args(argv)
    run_dir, homi_dir = Path(args.run), Path(args.homi_dir).resolve()

    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if record["spec"].get("backend") != "homi":
        print(f"STOP: {run_dir} is a run of {record['model']} ({record['spec'].get('backend')}), not homi")
        return 1
    lock = open(run_dir / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"STOP: another job is already running on {run_dir}")
        return 1
    requests = read_jsonl(run_dir / "requests.jsonl")
    raw_path = run_dir / "raw.jsonl"
    old = read_jsonl(raw_path)
    done = {r["id"] for r in old if r.get("error") is None}
    if old:  # keep only answered requests, so failed ones are tried again
        raw_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in old if r.get("error") is None),
                            encoding="utf-8")
    todo = [r for r in requests if r["id"] not in done]
    todo.sort(key=lambda r: (r["audio_file"], len(r["prompt"])))  # one clip's requests together, similar lengths
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"homi: {len(requests)} requests, answered {len(done)}, to run {len(todo)}", flush=True)
    if not todo:
        return 0

    sys.path.insert(0, str(homi_dir))
    import jev
    from predict import AudioDecider
    sums = (homi_dir / "SHA256SUMS").read_text() if (homi_dir / "SHA256SUMS").is_file() else None
    import hashlib
    import torch
    env = {"time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "host": socket.gethostname(),
           "python": platform.python_version(), "backend": "homi", "homi_dir": str(homi_dir),
           "homi_sha256sums_sha256": hashlib.sha256(sums.encode()).hexdigest() if sums else None,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    try:
        import transformers
        env["transformers"] = transformers.__version__
    except ImportError:
        pass
    append_jsonl(run_dir / "sessions.jsonl", [env])

    t0 = time.time()
    decider = AudioDecider(homi_dir)
    print(f"homi loaded in {time.time() - t0:.0f} s", flush=True)
    audio = {}
    batch, i, n_done, n_err, t1 = args.batch, 0, 0, 0, time.time()
    while i < len(todo):
        chunk = todo[i: i + batch]
        for r in chunk:
            if r["audio_file"] not in audio:
                audio[r["audio_file"]] = jev.load_audio_file(run_dir / r["audio_file"])
        c0 = time.time()
        try:
            answers = ask_many(decider, [(r, audio[r["audio_file"]]) for r in chunk])
            secs = (time.time() - c0) / len(chunk)
            recs = [to_record(r, a, secs) for r, a in zip(chunk, answers)]
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch > 1:
                batch = max(1, batch // 2)
                print(f"out of memory, batch -> {batch}", flush=True)
                continue
            recs = [{"id": r["id"], "reply": None, "finish_reason": None, "prompt_tokens": None, "output_tokens": None,
                     "error": "OutOfMemoryError at batch 1", "seconds": None} for r in chunk]
        except Exception as e:  # one bad request: record it and go on
            recs = [{"id": r["id"], "reply": None, "finish_reason": None, "prompt_tokens": None, "output_tokens": None,
                     "error": f"{type(e).__name__}: {e}"[:500], "seconds": None} for r in chunk]
        append_jsonl(raw_path, recs)
        n_err += sum(r["error"] is not None for r in recs)
        n_done += len(chunk)
        i += len(chunk)
        for r in chunk:  # free clips no later request uses
            if all(t["audio_file"] != r["audio_file"] for t in todo[i:]):
                audio.pop(r["audio_file"], None)
        if n_done % 128 < len(chunk) or i >= len(todo):
            print(f"  {n_done}/{len(todo)} done, {n_err} error(s), {(time.time() - t1) / n_done:.3f} s per request "
                  f"(batch {batch})", flush=True)
    print(f"replies in {raw_path}. Next: python tools/eval/score.py --run {run_dir} --parse strict")
    return 0 if n_err == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
