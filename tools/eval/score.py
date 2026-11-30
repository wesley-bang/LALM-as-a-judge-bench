"""Score a judge's run: find the score in each reply, compare with the gold scores, and write the report.

Usage:
    python tools/eval/score.py --run runs/qwen25omni                     # --parse llm (default)
    python tools/eval/score.py --run runs/qwen25omni --parse strict      # program only: no API key needed
    python tools/eval/score.py --run runs/qwen25omni --max-llm-calls 200

Two ways to find the score in a reply:
- strict: only a clean <score>N</score> on the last line counts. A reply in any other form is a format failure and
  counts as wrong: this measures the judge together with its ability to follow the reply format.
- llm: replies without a clean tag go to the parser LLM (gpt-6-luna; OPENAI_API_KEY, or OPENAI_KEY, from the
  environment), whose answer code then checks (extract.py). Its answers are cached in <run>/parser_cache.jsonl, so
  scoring again costs nothing.
The gold scores are read again from the datasets, which must still match benchmark.yaml's content hashes.

Writes <run>/extracted_<parse>.jsonl (the score found in each reply, and how), <run>/scores_<parse>.json and
<run>/report_<parse>.md. A missing score counts as wrong in every measure. Missing scores caused by the
infrastructure (a backend error, a reply not run yet, a parser failure) mark the report INCOMPLETE: rerun before
using its numbers.
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
import extract  # noqa: E402
from schema import KINDS  # noqa: E402

N_BOOT = 1000
INFRA_STATUSES = {"no_reply", "judge_error", "parser_failed", "no_parser"}
PARSES = ("llm", "strict")


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


# ------------------------------------------------------------------ per-question records

def question_records(rows, metric, pred):
    """Per question: its CoTs' gold and predicted scores, and its clean/corrupted pairs."""
    questions = []
    for row in rows:
        cots = row["cots"] or []
        items = [{"cot_id": c["id"], "kind": c["kind"], "gold": c["scores"][metric], "pred": pred.get(c["id"]),
                  "answer_right": c["answer"] == row["gold_answer"], "writer": c["writer"]} for c in cots]
        pairs = []
        clean = [c for c in cots if c["kind"] == "clean"]
        if clean:
            p_clean = pred.get(clean[0]["id"])
            for c in cots:
                if c["kind"] != "corrupted":
                    continue
                p = pred.get(c["id"])
                valid = p is not None and p_clean is not None
                credit = (1.0 if p < p_clean else 0.5 if p == p_clean else 0.0) if valid else 0.0
                pairs.append({"cot_id": c["id"], "credit": credit, "valid": valid,
                              "answer_kept": c["answer"] == row["gold_answer"],
                              "error_type": (c.get("error") or {}).get("type")})
        questions.append({"id": row["id"], "items": items, "pairs": pairs})
    return questions


def exact(items):
    return mean(i["pred"] is not None and i["pred"] == i["gold"] for i in items)


def mae(items, top):
    """Mean absolute error divided by the metric's maximum; a missing score counts as the largest error, 1."""
    return mean(1.0 if i["pred"] is None else abs(i["pred"] - i["gold"]) / top for i in items)


def balanced_accuracy(items):
    """Mean over gold levels of the share scored exactly right (missing = wrong): 1/levels for a constant judge."""
    levels = sorted({i["gold"] for i in items})
    return mean(exact([i for i in items if i["gold"] == g]) for g in levels) if levels else None


def weighted_kappa(items, top):
    """Quadratic-weighted kappa between judge and gold over items with a score (0 = chance, 1 = perfect)."""
    pairs = [(i["gold"], i["pred"]) for i in items if i["pred"] is not None]
    if len(pairs) < 2:
        return None
    k = top + 1
    obs = [[0] * k for _ in range(k)]
    for g, p in pairs:
        obs[g][p] += 1
    n = len(pairs)
    rg = [sum(obs[a]) for a in range(k)]
    rp = [sum(obs[a][b] for a in range(k)) for b in range(k)]
    w = lambda a, b: (a - b) ** 2 / (k - 1) ** 2  # noqa: E731
    num = sum(w(a, b) * obs[a][b] for a in range(k) for b in range(k))
    den = sum(w(a, b) * rg[a] * rp[b] / n for a in range(k) for b in range(k))
    return None if den == 0 else 1 - num / den


def detection(questions):
    return mean(p["credit"] for q in questions for p in q["pairs"])


def natural_items(questions):
    return [i for q in questions for i in q["items"] if i["kind"] == "natural"]


def summarize(questions, top):
    items = [i for q in questions for i in q["items"]]
    pairs = [p for q in questions for p in q["pairs"]]
    scored = [i for i in items if i["pred"] is not None]
    out = {
        "n_questions": len(questions), "n_cots": len(items), "n_pairs": len(pairs),
        "coverage": mean(i["pred"] is not None for i in items),
        # a judge that gives (almost) everything full marks is useless however high its natural accuracy looks
        "judge_full_marks_rate": mean(i["pred"] == top for i in scored),
        "gold_full_marks_rate": mean(i["gold"] == top for i in items),
        "detection": detection(questions),
        "detection_valid_pairs": mean(p["credit"] for p in pairs if p["valid"]),
        "n_valid_pairs": sum(p["valid"] for p in pairs),
        "detection_answer_kept": mean(p["credit"] for p in pairs if p["answer_kept"]),
        "n_pairs_answer_kept": sum(p["answer_kept"] for p in pairs),
        "detection_answer_changed": mean(p["credit"] for p in pairs if not p["answer_kept"]),
        "n_pairs_answer_changed": sum(not p["answer_kept"] for p in pairs),
        "detection_by_error_type": {},
    }
    for etype in sorted({p["error_type"] for p in pairs if p["error_type"]}):
        sel = [p["credit"] for p in pairs if p["error_type"] == etype]
        out["detection_by_error_type"][etype] = {"n": len(sel), "detection": mean(sel)}
    for kind in KINDS:
        sel = [i for i in items if i["kind"] == kind]
        out[f"{kind}_n"], out[f"{kind}_exact"], out[f"{kind}_mae"] = len(sel), exact(sel), mae(sel, top)
    nat = natural_items(questions)
    out["natural_balanced_accuracy"] = balanced_accuracy(nat)
    out["natural_weighted_kappa"] = weighted_kappa(nat, top)
    out["natural_by_gold"] = {"full_marks": {"n": sum(i["gold"] == top for i in nat),
                                             "exact": exact([i for i in nat if i["gold"] == top])},
                              "below_full": {"n": sum(i["gold"] < top for i in nat),
                                             "exact": exact([i for i in nat if i["gold"] < top])}}
    out["natural_by_answer"] = {name: {"n": len(sel), "exact": exact(sel)} for name, sel in
                                [("answer_right", [i for i in nat if i["answer_right"]]),
                                 ("answer_wrong", [i for i in nat if not i["answer_right"]])]}
    writers = sorted({i["writer"] for i in nat})
    out["natural_by_writer"] = {w: {"n": sum(i["writer"] == w for i in nat), "exact": exact([i for i in nat if i["writer"] == w])}
                                for w in writers}
    confusion = {}
    for i in nat:
        row = confusion.setdefault(str(i["gold"]), {})
        key = "missing" if i["pred"] is None else str(i["pred"])
        row[key] = row.get(key, 0) + 1
    out["natural_confusion_gold_to_judge"] = confusion
    return out


def bootstrap(questions, stat, n=N_BOOT, seed=0):
    """95% interval of stat over questions resampled with replacement (a question's CoTs move together)."""
    if not questions or stat(questions) is None:
        return None
    rng = random.Random(seed)
    values = []
    for _ in range(n):
        v = stat([questions[rng.randrange(len(questions))] for _ in questions])
        if v is not None:
            values.append(v)
    if not values:
        return None
    values.sort()
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]


def score_aspect(rows, metric, pred):
    top = core.MAX_SCORE[metric]
    questions = question_records(rows, metric, pred)
    out = summarize(questions, top)
    out["ci95"] = {
        "detection": bootstrap(questions, detection),
        "natural_exact": bootstrap(questions, lambda qs: exact(natural_items(qs))),
        "natural_balanced_accuracy": bootstrap(questions, lambda qs: balanced_accuracy(natural_items(qs))),
    }
    cots = [(c, r) for r in rows for c in (r["cots"] or [])]
    nat_gold = Counter(c["scores"][metric] for c, _ in cots if c["kind"] == "natural")
    majority = nat_gold.most_common(1)[0][0] if nat_gold else top
    baselines = {
        "always_max": {c["id"]: top for c, _ in cots},
        "always_0": {c["id"]: 0 for c, _ in cots},
        f"always_{majority}_natural_majority": {c["id"]: majority for c, _ in cots},
        # Scores only whether the CoT's answer is right: what a judge gets by solving the question, not checking the aspect.
        "answer_oracle": {c["id"]: (top if c["answer"] == r["gold_answer"] else 0) for c, r in cots},
    }
    out["baselines"] = {}
    for name, const in baselines.items():
        b = summarize(question_records(rows, metric, const), top)
        out["baselines"][name] = {k: b[k] for k in ("detection", "detection_answer_kept", "clean_exact", "corrupted_exact",
                                                     "natural_exact", "natural_balanced_accuracy")}
    return out


# ------------------------------------------------------------------ report

def fmt(x, digits=3):
    return "–" if x is None else f"{x:.{digits}f}"


def fmt_ci(ci):
    return "" if not ci else f" [{ci[0]:.2f}, {ci[1]:.2f}]"


def write_report(path, run_record, per_aspect, summary, status_counts, parser_info, incomplete, parse="llm"):
    spec = run_record["spec"]
    lines = [f"# Judge report: {run_record['model']} ({parse} parse)", ""]
    if incomplete:
        lines += [f"> **INCOMPLETE.** {incomplete}. These count as missing (wrong) below. Rerun infer.py / score.py "
                  "before using the numbers.", ""]
    if any(d["repo"].endswith("/data_template") for d in run_record["datasets"]):
        lines += ["> **Template data.** These are the template's made-up examples with placeholder audio. The numbers "
                  "only show that the pipeline runs; they say nothing about the judge.", ""]
    overrides = run_record.get("overrides") or {}
    lines += [f"- Model: `{spec.get('hf_id') or spec.get('api_model')}` through the {spec['backend']} backend; "
              f"decoding {json.dumps(run_record['decoding'])}",
              f"- Settings changed from the MODELS entry on the command line: {json.dumps(overrides) if overrides else 'none'}",
              f"- tools/eval tree sha256: {run_record.get('code_tree_sha256', '?')[:16]}; prompt files: "
              + ", ".join(f"{k} {v[:12]}" for k, v in run_record["prompt_files"].items()),
              f"- Parser: {parser_info}",
              f"- Scored {time.strftime('%Y-%m-%d %H:%M')}. Missing scores count as wrong. Intervals: 95% bootstrap "
              "over questions.", "",
              "## Summary", "",
              f"Mean over {summary['n_aspects']} aspect(s): detection {fmt(summary['detection'])}, "
              f"natural-CoT balanced accuracy {fmt(summary['natural_balanced_accuracy'])}.", "",
              "## Per aspect", "",
              "| Aspect | Qs | CoTs | Coverage | Full marks (judge / gold) | Detection | Valid pairs only | Kept answer | "
              "Changed answer | Natural exact | Natural bal. acc. | Natural kappa | Clean exact | Corrupted exact |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for aspect, s in per_aspect.items():
        lines.append(
            f"| {aspect} | {s['n_questions']} | {s['n_cots']} | {fmt(s['coverage'], 2)} | "
            f"{fmt(s['judge_full_marks_rate'], 2)} / {fmt(s['gold_full_marks_rate'], 2)} | "
            f"{fmt(s['detection'])}{fmt_ci(s['ci95']['detection'])} (n={s['n_pairs']}) | "
            f"{fmt(s['detection_valid_pairs'])} (n={s['n_valid_pairs']}) | "
            f"{fmt(s['detection_answer_kept'])} (n={s['n_pairs_answer_kept']}) | "
            f"{fmt(s['detection_answer_changed'])} (n={s['n_pairs_answer_changed']}) | "
            f"{fmt(s['natural_exact'])}{fmt_ci(s['ci95']['natural_exact'])} (n={s['natural_n']}) | "
            f"{fmt(s['natural_balanced_accuracy'])} | {fmt(s['natural_weighted_kappa'])} | "
            f"{fmt(s['clean_exact'])} (n={s['clean_n']}) | {fmt(s['corrupted_exact'])} (n={s['corrupted_n']}) |")
    lines += ["", "Detection: for each corrupted CoT and its question's clean CoT, 1 if the judge scores the corrupted one "
              "lower, 0.5 if equal, 0 if higher or if either is missing. A constant judge gets 0.5; missing scores "
              "can push a judge below that. Kept/changed answer: split by whether the corruption changed the CoT's "
              "final answer. Kept-answer detection shows the judge checks the aspect, not just the answer.", "",
              "## Baselines", "",
              "`answer_oracle` gives full marks when the CoT's answer is right and 0 when wrong: a judge that only "
              "solves the question gets about this.", "",
              "| Aspect | Baseline | Detection | Kept answer | Clean exact | Corrupted exact | Natural exact | Natural bal. acc. |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for aspect, s in per_aspect.items():
        for name, b in s["baselines"].items():
            lines.append(f"| {aspect} | {name} | {fmt(b['detection'])} | {fmt(b['detection_answer_kept'])} | "
                         f"{fmt(b['clean_exact'])} | {fmt(b['corrupted_exact'])} | {fmt(b['natural_exact'])} | "
                         f"{fmt(b['natural_balanced_accuracy'])} |")
    lines += ["", "## Natural CoTs in detail", ""]
    for aspect, s in per_aspect.items():
        lines.append(f"- **{aspect}**: gold full marks {json.dumps(s['natural_by_gold']['full_marks'])}, below full "
                     f"{json.dumps(s['natural_by_gold']['below_full'])}; answer right "
                     f"{json.dumps(s['natural_by_answer']['answer_right'])}, wrong {json.dumps(s['natural_by_answer']['answer_wrong'])}; "
                     f"by writer {json.dumps(s['natural_by_writer'])}; gold→judge {json.dumps(s['natural_confusion_gold_to_judge'])}")
    lines += ["", "## How the scores were found", "", "| Aspect | Status | Count |", "|---|---|---:|"]
    for aspect, counts in status_counts.items():
        for key, n in sorted(counts.items()):
            lines.append(f"| {aspect} | {key} | {n} |")
    lines += ["", "`strict/stated`: a clean `<score>` tag. `strict/format_fail` (strict parse only): no clean tag, counted "
              "as wrong. `llm/...`: the parser LLM's status after the code checks. "
              "`strict/truncated`: cut off at max_tokens. `none/skipped_long`: clip longer than the model's max_audio_s. "
              "Infrastructure, which makes the report INCOMPLETE: `none/no_reply` (not run yet), `none/judge_error` "
              "(the backend failed), `llm/parser_failed`, `none/no_parser` (needed the parser LLM, which was off).", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data-root", help="read the gold scores from this local folder (default: as the run did)")
    ap.add_argument("--parse", choices=PARSES, default="llm", help="llm: the parser LLM reads replies without a clean "
                    "tag; strict: only a clean <score>N</score> counts (no key needed)")
    ap.add_argument("--no-llm", action="store_true", help="the same as --parse strict")
    ap.add_argument("--parser-model", default=extract.PARSER_MODEL)
    ap.add_argument("--parser-effort", help="reasoning_effort for the parser model, if it takes one")
    ap.add_argument("--max-llm-calls", type=int, help="stop after this many new parser calls")
    args = ap.parse_args(argv)
    run_dir = Path(args.run)
    parse = "strict" if args.no_llm else args.parse

    try:
        run_record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        if run_record["prompt_files"] != core.prompt_files_record():
            raise core.StopRun("the prompt files changed since this run was made; score it with the code it was run with")
        data_root = args.data_root or run_record.get("data_root")
        index = core.read_jsonl(run_dir / "index.jsonl")
        asked = {i["question_id"] for i in index}  # a --sample run asked about some questions only
        rows_by_aspect = {e["aspect"]: [r for r in core.load_rows(e, data_root) if r["id"] in asked]
                          for e in run_record["datasets"]}
        texts = {}
        for rows in rows_by_aspect.values():
            for r in rows:
                for c in r["cots"] or []:
                    texts[c["id"]] = [c["text"], r["question"]] + list(r["options"] or [])
        raw = {r["id"]: r for r in core.read_jsonl(run_dir / "raw.jsonl")}
        parser = None
        if parse == "llm":
            parser = extract.Parser(args.parser_model, run_dir / "parser_cache.jsonl", args.max_llm_calls,
                                    args.parser_effort)
        extracted, preds, status_counts = [], {}, {}
        for item in index:
            rec = raw.get(item["id"])
            if rec is None:
                found = {"tier": "none", "status": "no_reply", "score": None, "parser_answer": None}
            elif rec.get("error") is not None:
                status = "skipped_long" if str(rec["error"]).startswith("audio_too_long") else "judge_error"
                found = {"tier": "none", "status": status, "score": None, "parser_answer": None}
            else:
                found = extract.extract(item["aspect"], rec.get("reply"), parser, rec.get("finish_reason"),
                                        texts.get(item["cot_id"], ()))
                if parse == "strict" and found["status"] == "no_parser":  # the judge's fault, not the run's
                    found = dict(found, tier="strict", status="format_fail")
            extracted.append({**item, **found, "finish_reason": (rec or {}).get("finish_reason")})
            preds.setdefault(item["aspect"], {})[item["cot_id"]] = found["score"] if found["status"] == "stated" else None
            status_counts.setdefault(item["aspect"], Counter())[f"{found['tier']}/{found['status']}"] += 1
        core.write_jsonl(run_dir / f"extracted_{parse}.jsonl", extracted)
        per_aspect = {a: score_aspect(rows, a, preds.get(a, {})) for a, rows in rows_by_aspect.items()}
    except core.StopRun as e:
        print(f"STOP: {e}")
        return 1

    det = [s["detection"] for s in per_aspect.values() if s["detection"] is not None]
    nat = [s["natural_balanced_accuracy"] for s in per_aspect.values() if s["natural_balanced_accuracy"] is not None]
    summary = {"n_aspects": len(per_aspect), "detection": mean(det), "natural_balanced_accuracy": mean(nat)}
    infra = Counter(e["status"] for e in extracted if e["status"] in INFRA_STATUSES)
    incomplete = ", ".join(f"{n} × {s}" for s, n in sorted(infra.items()))
    parser_info = "off (strict parse: only a clean <score>N</score> counts)" if parser is None else (
        f"{parser.model} (served by {', '.join(sorted(parser.served_models)) or 'cache only'}), {parser.calls} new "
        f"call(s), usage {json.dumps(parser.usage)}")
    out = {"model": run_record["model"], "parse": parse, "sample": run_record.get("sample"),
           "complete": not incomplete, "incomplete": incomplete or None,
           "summary": summary, "per_aspect": per_aspect,
           "status_counts": {a: dict(c) for a, c in status_counts.items()},
           "parser": {"model": None if parser is None else parser.model,
                      "served_by": None if parser is None else sorted(parser.served_models),
                      "prompt_sha256": core.sha256_file(core.EXTRACT_PROMPT_FILE),
                      "new_calls": 0 if parser is None else parser.calls,
                      "usage": None if parser is None else parser.usage},
           "scored": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    (run_dir / f"scores_{parse}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(run_dir / f"report_{parse}.md", run_record, per_aspect, summary,
                 {a: dict(c) for a, c in status_counts.items()}, parser_info, incomplete, parse)
    print(f"summary: {json.dumps(summary)}" + (f"  INCOMPLETE: {incomplete}" if incomplete else ""))
    for aspect, counts in status_counts.items():
        print(f"  {aspect}: {dict(counts)}")
    print(f"wrote {run_dir / f'scores_{parse}.json'} and {run_dir / f'report_{parse}.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
