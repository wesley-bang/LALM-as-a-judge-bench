"""Find the score in a judge's reply.

1. The strict parser reads <score>N</score> (core.strict_score). It needs no key and costs nothing.
2. Replies it cannot settle go to the parser LLM (default gpt-6-luna through the OpenAI API; the key is read
   from OPENAI_API_KEY, or else OPENAI_KEY). The parser LLM sees only the aspect's name and range and the reply, with any thinking
   removed: never the audio, the question, the CoT or the gold scores. A reply cut off at the length limit is
   not sent: it never reached its score line, so any number in it is a draft.
3. Code then checks the parser's answer. Its quote must be in the reply. A stated score must be the only number
   in the quote that lies in the score range, apart from a denominator equal to the top of the range, and must
   not be the numerator of another scale. A quote that also appears in the CoT is an echo, not the judge's score.

Only a "stated" score that passes counts. Parser answers are cached by a hash of everything that shapes them.
"""
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

PARSER_MODEL = "gpt-6-luna"
STATUSES = ["stated", "out_of_range", "verbal_only", "not_applicable", "ambiguous", "not_stated"]
SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": STATUSES},
        "score": {"type": ["integer", "null"]},
        "raw": {"type": ["string", "null"]},
        "quote": {"type": ["string", "null"]},
    },
    "required": ["status", "score", "raw", "quote"],
    "additionalProperties": False,
}
WORD_VALUES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
               "nine": 9, "ten": 10, "零": 0, "〇": 0, "一": 1, "壹": 1, "二": 2, "兩": 2, "两": 2, "貳": 2,
               "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
NUMBER_RE = re.compile(
    r"(?<![0-9.])[0-9]+(?:\.[0-9]+)?(?![0-9])"
    r"|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten)\b"
    r"|[零〇一壹二兩两貳三四五六七八九十]")
DENOMINATOR_RE = re.compile(r"\s*(?:/|out of)\s*$")
# A number right after one of these words, or right before one of these units, is a label or a quantity, not a score.
LABEL_BEFORE_RE = re.compile(r"(?:speaker|option|clip|step|turn|metric|question|segment|part|item|line|no\.|#)\s*$")
UNIT_AFTER_RE = re.compile(r"^\s*(?:s\b|sec|second|minute|times\b|speakers?\b|options?\b|%|k?hz\b)")


def normalize(text):
    """NFKC (full-width digits and colons become ASCII), no markdown emphasis, single spaces, lower case."""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"[*_`]+", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def numbers_in(text):
    """[(value, is_denominator)] for every number in normalized text that could be a score
    (labels such as "speaker 2" and quantities such as "8 s" are left out)."""
    out = []
    for m in NUMBER_RE.finditer(text):
        before, after = text[:m.start()], text[m.end():]
        if LABEL_BEFORE_RE.search(before) or UNIT_AFTER_RE.match(after):
            continue
        token = m.group(0)
        value = WORD_VALUES[token] if token in WORD_VALUES else float(token)
        out.append((value, bool(DENOMINATOR_RE.search(before))))
    return out


def system_prompt(aspect):
    info = core.load_aspects()[aspect]
    template = core.EXTRACT_PROMPT_FILE.read_text(encoding="utf-8")
    return template.format(aspect_name=info["name"], lo=0, hi=core.MAX_SCORE[aspect],
                           aliases=", ".join(f'"{a}"' for a in info["aliases"]))


def verify(answer, reply, hi, echo_texts=()):
    """Apply the code checks to a parser answer. Returns (status, score)."""
    status = answer.get("status")
    if status not in STATUSES:
        return "unverified", None
    if status == "not_stated":
        return status, None
    quote = normalize(answer.get("quote"))
    if not quote or quote not in normalize(reply):
        return "unverified", None
    if status != "stated":
        return status, None
    score = answer.get("score")
    if not isinstance(score, int) or isinstance(score, bool) or not 0 <= score <= hi:
        return "unverified", None
    nums = numbers_in(quote)
    for i, (value, is_den) in enumerate(nums):  # "2/10": 2 on another scale
        if is_den and value != hi and i > 0 and nums[i - 1][0] == score:
            return "unverified", None
    in_range = {v for v, is_den in nums if 0 <= v <= hi and not (is_den and v == hi)}
    if in_range != {score}:
        return "unverified", None
    if len(quote) >= 5 and any(quote in normalize(t) for t in echo_texts if t):
        return "unverified_echo", None
    return "stated", score


class Parser:
    def __init__(self, model=PARSER_MODEL, cache_path=None, max_calls=None, effort=None):
        from openai import OpenAI
        key = core.env_or_none("OPENAI_API_KEY") or core.env_or_none("OPENAI_KEY")
        if not key:
            raise core.StopRun("OPENAI_API_KEY (or OPENAI_KEY) is not set. Set it in the environment or in .env, "
                               "or score with --parse strict.")
        self.client = OpenAI(api_key=key)
        self.model, self.max_calls, self.effort = model, max_calls, effort
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {r["key"]: r for r in core.read_jsonl(self.cache_path)} if self.cache_path else {}
        self.calls = 0
        self.usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
        self.served_models = set()

    def key(self, aspect, reply):
        """Hash of the whole parser request: model, effort, the rendered system prompt and the reply."""
        return core.sha256_text(json.dumps([self.model, self.effort, system_prompt(aspect), reply], ensure_ascii=False))

    def ask(self, aspect, reply):
        """The parser LLM's raw answer for one reply (cached)."""
        key = self.key(aspect, reply)
        if key in self.cache:
            return self.cache[key]["answer"]
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise core.StopRun(f"reached --max-llm-calls {self.max_calls}; rerun to continue (answers so far are cached)")
        kwargs = {"reasoning_effort": self.effort} if self.effort else {}
        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system_prompt(aspect)},
                              {"role": "user", "content": f"<reply>\n{reply or ''}\n</reply>"}],
                    response_format={"type": "json_schema",
                                     "json_schema": {"name": "score_extraction", "strict": True, "schema": SCHEMA}},
                    **kwargs)
                break
            except Exception as e:  # network or rate limit: wait and try again, then give up
                if attempt == 2:
                    raise core.StopRun(f"the parser API failed 3 times: {type(e).__name__}: {e}"[:400])
                print(f"parser call failed ({type(e).__name__}), retrying", flush=True)
                time.sleep(5 * (attempt + 1))
        self.calls += 1
        self.served_models.add(f"{resp.model} {getattr(resp, 'system_fingerprint', None)}")
        usage = resp.usage
        if usage is not None:
            self.usage["input_tokens"] += usage.prompt_tokens or 0
            self.usage["output_tokens"] += usage.completion_tokens or 0
            details = getattr(usage, "completion_tokens_details", None)
            self.usage["reasoning_tokens"] += getattr(details, "reasoning_tokens", 0) or 0
        choice = resp.choices[0]
        if getattr(choice.message, "refusal", None) or choice.finish_reason != "stop":
            answer = {"status": "parser_failed", "score": None, "raw": choice.finish_reason, "quote": None}
        else:
            answer = json.loads(choice.message.content)
            if answer.get("status") != "stated":
                answer["score"] = None
        if self.cache_path and answer.get("status") != "parser_failed":
            core.append_jsonl(self.cache_path, [{"key": key, "model": self.model, "served_by": resp.model,
                                                 "answer": answer}])
        self.cache[key] = {"answer": answer}
        return answer


def extract(aspect, reply, parser=None, finish_reason=None, echo_texts=()):
    """{"tier", "status", "score", "parser_answer"} for one reply. parser=None: strict parser only.
    echo_texts: the CoT, question and options, to catch a quote the judge copied from them."""
    hi = core.MAX_SCORE[aspect]
    score = core.strict_score(reply, hi)
    if score is not None:
        return {"tier": "strict", "status": "stated", "score": score, "parser_answer": None}
    if finish_reason == "length":
        return {"tier": "strict", "status": "truncated", "score": None, "parser_answer": None}
    reply = core.drop_thinking(reply)  # only the final reply counts, as in the strict parser
    if not reply.strip():
        return {"tier": "strict", "status": "not_stated", "score": None, "parser_answer": None}
    if parser is None:
        return {"tier": "none", "status": "no_parser", "score": None, "parser_answer": None}
    answer = parser.ask(aspect, reply)
    if answer.get("status") == "parser_failed":
        return {"tier": "llm", "status": "parser_failed", "score": None, "parser_answer": answer}
    status, score = verify(answer, reply, hi, echo_texts)
    return {"tier": "llm", "status": status, "score": score, "parser_answer": answer}
