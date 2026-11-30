"""Turn records.jsonl and FLAC files into the dataset's Parquet files.

Usage:
    python tools/build.py --records records.jsonl --audio-dir audio --out-dir data

records.jsonl holds one question per line, in the shape the README shows, with three conveniences:
- "audio" is the FLAC file's name inside --audio-dir
- "duration_s" may be left out, and is then measured from the audio
- "aspect_info" and each error's "details" may be written as objects, and are stored as JSON text

Every row is checked with the rules of validate.py before anything is written.
If any problem is found, nothing is written.
Output files are named <split>-00000-of-0000N.parquet, sorted by question id,
with a new file started every 300 MB of audio.
"""
import argparse
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import ARROW_SCHEMA, COLUMNS, FORMAT_VERSION, METRICS  # noqa: E402
from validate import audio_facts, check_dataset, check_row, content_hash, validate_files  # noqa: E402

ROW_GROUP_SIZE = 50
SHARD_BYTES = 300 * 1024 * 1024
COT_FIELDS = ["id", "kind", "text", "answer", "scores", "writer", "error"]


def as_json_text(value, what):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    raise ValueError(f"{what} must be an object or JSON text of an object")


def to_row(rec, audio_dir):
    """One input record to one stored row. Raises ValueError on a shape problem."""
    qid = rec.get("id", "?")
    missing = [c for c in COLUMNS if c not in rec and c != "duration_s"]
    if missing:
        raise ValueError(f"[{qid}] missing fields: {missing}")
    unknown = [k for k in rec if k not in COLUMNS]
    if unknown:
        raise ValueError(f"[{qid}] unknown fields: {unknown}")

    path = Path(audio_dir) / rec["audio"]
    if not path.is_file():
        raise ValueError(f"[{qid}] audio file not found: {path}")
    row = dict(rec)
    row["audio"] = {"bytes": path.read_bytes(), "path": f"{qid}.flac"}
    if row.get("duration_s") is None:
        row["duration_s"] = round(audio_facts(row["audio"])[1], 3)
    row["aspect_info"] = as_json_text(rec["aspect_info"], f"[{qid}] aspect_info")

    cots = []
    for cot in rec["cots"]:
        cid = cot.get("id", "?")
        missing = [k for k in COT_FIELDS if k not in cot]
        if missing:
            raise ValueError(f"[{qid}] CoT {cid}: missing fields: {missing}")
        unknown = [k for k in cot if k not in COT_FIELDS]
        if unknown:
            raise ValueError(f"[{qid}] CoT {cid}: unknown fields: {unknown}")
        scores = cot["scores"]
        if sorted(scores) != sorted(METRICS):
            raise ValueError(f"[{qid}] CoT {cid}: scores must list all six metrics {METRICS}, with null for N/A")
        c = dict(cot)
        if c["error"] is not None:
            e = dict(c["error"])
            e["details"] = as_json_text(e.get("details"), f"[{qid}] CoT {cid} error.details")
            c["error"] = e
        cots.append(c)
    row["cots"] = cots
    return {c: row[c] for c in COLUMNS}


def shards(rows):
    out, current, size = [], [], 0
    for row in rows:
        n = len(row["audio"]["bytes"])
        if current and size + n > SHARD_BYTES:
            out.append(current)
            current, size = [], 0
        current.append(row)
        size += n
    if current:
        out.append(current)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True, help="records.jsonl, one question per line")
    ap.add_argument("--audio-dir", required=True, help="folder holding the FLAC files")
    ap.add_argument("--out-dir", required=True, help="folder for the Parquet files, such as data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--overwrite", action="store_true", help="replace this split's earlier Parquet files in --out-dir")
    args = ap.parse_args()

    rows, problems = [], []
    with open(args.records, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rows.append(to_row(json.loads(line), args.audio_dir))
            except (ValueError, json.JSONDecodeError) as e:
                problems.append(f"line {n}: {e}")
    for row in rows:
        problems += [f"[{row['id']}] {msg}" for msg in check_row(row)]
    problems += check_dataset(rows)
    if problems:
        for msg in problems:
            print("PROBLEM", msg)
        print(f"{len(problems)} problem(s), nothing written")
        return 1

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    old = sorted(out.glob(f"{args.split}-*.parquet"))
    if old and not args.overwrite:
        print(f"{out} already holds {len(old)} {args.split} file(s). Use --overwrite to replace them. Nothing written.")
        return 1
    for f in old:
        f.unlink()

    rows.sort(key=lambda r: r["id"])
    parts = shards(rows)
    written = []
    for i, part in enumerate(parts):
        path = out / f"{args.split}-{i:05d}-of-{len(parts):05d}.parquet"
        pq.write_table(pa.Table.from_pylist(part, schema=ARROW_SCHEMA), path, row_group_size=ROW_GROUP_SIZE)
        written.append(path)

    again, read_back = validate_files(written, quiet=True)
    if again or content_hash(read_back) != content_hash(rows):
        print("PROBLEM the written files do not read back the same. Check them with validate.py.")
        return 1
    print(f"format {FORMAT_VERSION}: wrote {len(rows)} question(s) to {len(written)} file(s) in {out}")
    print(f"content hash: {content_hash(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
