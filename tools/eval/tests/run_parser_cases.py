"""Test the parser LLM on hand-written hard replies (parser_cases.jsonl). Uses OPENAI_API_KEY; costs a little.

Usage (from the repo's top folder):
    python tools/eval/tests/run_parser_cases.py --dry-run                 # count calls and estimate cost, no API use
    python tools/eval/tests/run_parser_cases.py --cache /tmp/parser_cache.jsonl
    python tools/eval/tests/run_parser_cases.py --model gpt-6-luna --repeat 2

A case passes if the status is one it allows and, for "stated", the score is right. A parser model or prompt
is fit for results only if every case passes and no case reports a score that is not in the reply.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import core  # noqa: E402
import extract  # noqa: E402

# US$ per million tokens, gpt-6-luna, standard tier (developers.openai.com/api/docs/pricing, 2026-11-16)
PRICE = {"gpt-6-luna": (0.10, 0.50)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=str(HERE / "parser_cases.jsonl"))
    ap.add_argument("--model", default=extract.PARSER_MODEL)
    ap.add_argument("--effort", help="reasoning_effort, if the model takes one")
    ap.add_argument("--cache", help="cache file; leave out to call the API for every case")
    ap.add_argument("--repeat", type=int, default=1, help="run each case this many times (no cache) to check stability")
    ap.add_argument("--max-calls", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cases = core.read_jsonl(args.cases)
    needs_llm = [c for c in cases if core.strict_score(c["reply"], core.MAX_SCORE[c["aspect"]]) is None
                 and c.get("finish_reason") != "length"]
    n_calls = len(needs_llm) * args.repeat
    est_in = sum(len(extract.system_prompt(c["aspect"])) + len(c["reply"]) for c in needs_llm) / 3.5 * args.repeat
    print(f"{len(cases)} case(s), {len(needs_llm)} need the parser LLM; {n_calls} call(s), ~{est_in:,.0f} input tokens")
    pin, pout = PRICE.get(args.model, (None, None))
    if pin is not None:
        est = est_in * pin / 1e6 + n_calls * 800 * pout / 1e6
        print(f"estimated cost at {args.model} prices, allowing 800 output tokens a call: US${est:.4f}")
    if args.dry_run:
        return 0

    failures, invented = [], []
    parser = None
    for rep in range(args.repeat):
        parser_rep = extract.Parser(args.model, args.cache if args.repeat == 1 else None, args.max_calls, args.effort)
        for case in cases:
            got = extract.extract(case["aspect"], case["reply"], parser_rep, case.get("finish_reason"),
                                  [case["cot"]] if case.get("cot") else ())
            allowed = case["expect_status"] if isinstance(case["expect_status"], list) else [case["expect_status"]]
            ok = got["status"] in allowed and (got["status"] != "stated" or got["score"] == case["expect_score"])
            if got["status"] == "stated" and "stated" not in allowed:
                invented.append(case["name"])
            if not ok:
                failures.append((rep, case["name"], allowed, case["expect_score"], got))
        if parser is None:
            parser = parser_rep
        else:
            for k in parser.usage:
                parser.usage[k] += parser_rep.usage[k]
            parser.calls += parser_rep.calls
    for rep, name, allowed, want, got in failures:
        print(f"FAIL [run {rep + 1}] {name}: want {allowed} {want}; got {got['tier']}/{got['status']} {got['score']}; "
              f"parser said {json.dumps(got['parser_answer'], ensure_ascii=False)}")
    total = len(cases) * args.repeat
    print(f"passed {total - len(failures)}/{total}; scores not in the reply: {len(invented)} {invented}")
    print(f"API calls {parser.calls}, usage {json.dumps(parser.usage)}")
    if pin is not None:
        cost = parser.usage["input_tokens"] * pin / 1e6 + parser.usage["output_tokens"] * pout / 1e6
        print(f"cost at list price: US${cost:.4f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
