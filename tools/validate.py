"""Check Parquet files against the benchmark's format and rules.

Usage:
    python tools/validate.py data/                  # one dataset: every Parquet file under data/
    python tools/validate.py data/test-00000-of-00001.parquet   # one file

All files given (or found under the folders given) are checked together, as one dataset.
It prints every problem with the question id, then a summary and a content hash.
The exit code is 0 only if there is no problem.

The rules are listed in the README, section "Rules every dataset follows".
"""
import argparse
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from datasets import Features

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import ARROW_SCHEMA, FEATURES, FORMAT_VERSION, KINDS, MAX_SCORE, METRICS  # noqa: E402

ID_RE = re.compile(r"^([a-z]+)-([0-9]{4,})$")
DURATION_TOLERANCE_S = 0.05


def letters(n):
    return [chr(ord("A") + i) for i in range(n)]


def json_object(text):
    """Return the object if text is JSON text of an object, else None."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def audio_facts(audio):
    """Decode only the header of the stored audio. Returns (format, seconds) or raises."""
    data = audio.get("bytes") if audio else None
    if not data:
        raise ValueError("audio has no bytes")
    info = sf.info(io.BytesIO(data))
    return info.format, info.frames / info.samplerate


def check_times(items, duration, what, problems):
    last_start = -1.0
    for i, item in enumerate(items):
        start, end = item.get("start_s"), item.get("end_s")
        if start is None or end is None:
            problems.append(f"{what} {i}: start_s and end_s are required")
            continue
        if not (0 <= start <= end <= duration + DURATION_TOLERANCE_S):
            problems.append(f"{what} {i}: times {start}-{end} are not inside the clip (0-{duration})")
        if start < last_start:
            problems.append(f"{what} {i}: not sorted by start_s")
        last_start = start


def check_answer(answer, options, what, problems):
    if options:
        if answer not in letters(len(options)):
            problems.append(f"{what}: must be one of the option letters {letters(len(options))}, not {answer!r}")
    elif not (isinstance(answer, str) and answer.strip()):
        problems.append(f"{what}: an open question needs a non-empty answer")


def check_row(row):
    """Return the list of problems in one question row, as stored."""
    p = []
    qid = row.get("id") or "?"

    # Ids and aspect
    m = ID_RE.match(qid)
    if not m:
        p.append(f"id {qid!r} must look like binding-0042 (the aspect's name, a dash, at least 4 digits)")
    aspect = row.get("aspect")
    if aspect not in METRICS:
        p.append(f"aspect {aspect!r} must be one of {METRICS}")
    elif m and m.group(1) != aspect:
        p.append(f"id {qid} starts with {m.group(1)}, but aspect is {aspect}")

    # Audio
    audio = row.get("audio") or {}
    if audio.get("path") != f"{qid}.flac":
        p.append(f"audio path must be {qid}.flac, not {audio.get('path')!r}")
    duration = row.get("duration_s")
    try:
        fmt, seconds = audio_facts(audio)
        if fmt != "FLAC":
            p.append(f"audio must be FLAC, not {fmt}")
        if duration is None or duration <= 0:
            p.append("duration_s must be above 0")
        elif abs(duration - seconds) > DURATION_TOLERANCE_S:
            p.append(f"duration_s is {duration}, but the audio lasts {seconds:.3f} s")
    except Exception as e:  # unreadable audio
        p.append(f"audio cannot be read: {e}")
        seconds = duration or 0.0
    clip = duration if duration else seconds

    # Source
    src = row.get("source") or {}
    for key in ("corpus", "item_id", "license"):
        if not (src.get(key) or "").strip():
            p.append(f"source.{key} must not be empty")
    if src.get("start_s") is not None and src.get("end_s") is not None:
        if not (0 <= src["start_s"] < src["end_s"]):
            p.append("source.start_s must be at least 0 and below source.end_s")

    # Transcript and events
    for name, required in (("transcript", ("speaker", "text")), ("events", ("label",))):
        items = row.get(name)
        if items is None:
            continue
        if len(items) == 0:
            p.append(f"{name} must be null or a non-empty list")
            continue
        for i, item in enumerate(items):
            for key in required:
                if not (item.get(key) or "").strip():
                    p.append(f"{name} {i}: {key} must not be empty")
        check_times(items, clip, name, p)

    # Question, options, answer
    if not (row.get("question") or "").strip():
        p.append("question must not be empty")
    options = row.get("options") or []
    if options:
        if not (2 <= len(options) <= 26):
            p.append("options must be empty (open question) or hold 2 to 26 texts")
        if any(not (o or "").strip() for o in options):
            p.append("options must not be empty texts")
        if len(set(options)) != len(options):
            p.append("options must all differ")
    check_answer(row.get("gold_answer"), options, "gold_answer", p)

    # Aspect slot
    if json_object(row.get("aspect_info")) is None:
        p.append('aspect_info must be JSON text of an object, such as "{}"')

    # CoTs
    cots = row.get("cots") or []
    if not cots:
        p.append("cots must hold at least one CoT")
    seen, kinds = set(), Counter()
    own = aspect if aspect in METRICS else None
    for cot in cots:
        cid = cot.get("id") or "?"
        what = f"CoT {cid}"
        kind = cot.get("kind")
        if kind not in KINDS:
            p.append(f"{what}: kind must be one of {KINDS}")
            continue
        kinds[kind] += 1
        if cid in seen:
            p.append(f"{what}: id is used twice")
        seen.add(cid)
        expected = re.compile(rf"^{re.escape(qid)}-clean$") if kind == "clean" else re.compile(rf"^{re.escape(qid)}-{kind}-[1-9][0-9]*$")
        if not expected.match(cid):
            form = f"{qid}-clean" if kind == "clean" else f"{qid}-{kind}-1, -2, ..."
            p.append(f"{what}: id must be {form}")
        if not (cot.get("text") or "").strip():
            p.append(f"{what}: text must not be empty")
        if not (cot.get("writer") or "").strip():
            p.append(f"{what}: writer must not be empty")
        if cot.get("answer") is not None:  # null: the CoT picks no option
            check_answer(cot.get("answer"), options, f"{what} answer", p)

        scores = cot.get("scores") or {}
        for metric in METRICS:
            value = scores.get(metric)
            if value is not None and not (0 <= value <= MAX_SCORE[metric]):
                p.append(f"{what}: {metric} is {value}, but it must be null or 0 to {MAX_SCORE[metric]}")
        if own and scores.get(own) is None:
            p.append(f"{what}: the aspect's own metric {own} must not be null")

        error = cot.get("error")
        if kind == "clean":
            if error is not None:
                p.append(f"{what}: a clean CoT has no error")
            if cot.get("answer") != row.get("gold_answer"):
                p.append(f"{what}: a clean CoT must reach the gold answer")
            for metric in METRICS:
                if scores.get(metric) is not None and scores[metric] != MAX_SCORE[metric]:
                    p.append(f"{what}: a clean CoT has full marks, but {metric} is {scores[metric]}")
        elif kind == "corrupted":
            if error is not None:
                for key in ("type", "description"):
                    if not (error.get(key) or "").strip():
                        p.append(f"{what}: error.{key} must not be empty")
                if json_object(error.get("details")) is None:
                    p.append(f"{what}: error.details must be JSON text of an object")
            if own:
                if scores.get(own) is not None and scores[own] >= MAX_SCORE[own]:
                    p.append(f"{what}: a corrupted CoT must lose points on {own}")
                for metric in METRICS:
                    if metric != own and scores.get(metric) is not None and scores[metric] != MAX_SCORE[metric]:
                        p.append(f"{what}: only {own} may lose points, but {metric} is {scores[metric]}")
        elif kind == "natural":
            if error is not None:
                p.append(f"{what}: a natural CoT has no error field (its scores carry its mistakes)")

    if kinds["clean"] > 1:
        p.append("a question has at most one clean CoT")
    if kinds["corrupted"] and not kinds["clean"]:
        p.append("a question with a corrupted CoT also needs its clean CoT")
    return p


def check_dataset(rows):
    """Problems that involve more than one row."""
    p = []
    ids = Counter(r.get("id") for r in rows)
    for qid, n in ids.items():
        if n > 1:
            p.append(f"question id {qid} is used {n} times")
    aspects = sorted({r.get("aspect") for r in rows})
    if len(aspects) > 1:
        p.append(f"one dataset holds one aspect, but these rows hold {aspects}")
    return p


def content_hash(rows):
    """sha256 of the rows' content, independent of Parquet details. Audio counts by its bytes' sha256."""
    canon = []
    for r in sorted(rows, key=lambda r: r.get("id") or ""):
        r = dict(r)
        audio = r.get("audio") or {}
        r["audio"] = {"path": audio.get("path"), "sha256": hashlib.sha256(audio.get("bytes") or b"").hexdigest()}
        canon.append(r)
    text = json.dumps(canon, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_schema(path):
    """Problems with one file's schema: exact column types, and the datasets metadata."""
    p = []
    schema = pq.read_schema(path)
    if not schema.remove_metadata().equals(ARROW_SCHEMA.remove_metadata()):
        p.append(f"{path}: the columns or their types differ from tools/schema.py")
    meta = (schema.metadata or {}).get(b"huggingface")
    try:
        feats = json.loads(meta)["info"]["features"]
        if Features.from_dict(feats) != FEATURES:
            p.append(f"{path}: the datasets metadata does not describe the schema of tools/schema.py")
    except Exception:
        p.append(f"{path}: the datasets metadata is missing, so the audio column would not load as audio")
    return p


def parquet_files(paths):
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files.extend(sorted(path.rglob("*.parquet")))
        elif path.suffix == ".parquet":
            files.append(path)
    return files


def validate_files(files, quiet=False):
    """Check files as one dataset. Returns (problems, rows)."""
    problems, rows = [], []
    for f in files:
        problems += check_schema(f)
        rows += pq.read_table(f).to_pylist()
    for row in rows:
        problems += [f"[{row.get('id')}] {msg}" for msg in check_row(row)]
    problems += check_dataset(rows)
    if not quiet:
        kinds = Counter(c.get("kind") for r in rows for c in (r.get("cots") or []))
        print(f"format {FORMAT_VERSION}: {len(files)} file(s), {len(rows)} question(s), "
              f"CoTs {dict(sorted(kinds.items()))}")
    return problems, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="Parquet files, or folders to search for them")
    args = ap.parse_args()
    files = parquet_files(args.paths)
    if not files:
        print("no Parquet files found")
        return 1
    problems, rows = validate_files(files)
    for msg in problems:
        print("PROBLEM", msg)
    print(f"{len(problems)} problem(s)")
    print(f"content hash: {content_hash(rows)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
