"""LALM-as-a-judge benchmark: one command to run judges on aspects, score them, and compare them.

    python bench.py list                                                   # judges and aspects you can pick
    python bench.py submit --models qwen3-omni-30b-a3b-instruct,homi --aspects temporal,binding
    python bench.py score  --name temporal+binding                         # after the job: both parses
    python bench.py compare --name temporal+binding                        # one table across judges

    python bench.py run --models qwen2.5-omni-7b --aspects all --sample 10 # on a GPU machine you are logged in to

--models: names from `list`, comma-separated, or all. --aspects: all, or a comma-separated list.
--sample N: only N questions per aspect (a fixed sample, every CoT of each), for a quick run that can be scored.
Runs go to runs/<name>/<model>/ (name: the aspects, plus -sampleN). The same command again continues a stopped
run; requests already answered are not run again.

Two ways to read a judge's score (both are reported):
  strict  only a clean <score>N</score> at the end of the reply counts; anything else counts as wrong.
  llm     replies without a clean tag are read by a parser LLM (gpt-6-luna), whose answer code checks.

Machine settings (Python environments, Slurm account, key file) are in local.yaml: copy local.example.yaml.
Keys are read from the environment or from the env_file in local.yaml (KEY=VALUE lines), never from the
command line, and never printed: OPENAI_API_KEY or OPENAI_KEY for the llm parse, HF_TOKEN for private datasets.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "tools" / "eval"
sys.path.insert(0, str(EVAL))

PARSES = ("strict", "llm")
KEY_NAMES = ("OPENAI_API_KEY", "OPENAI_KEY", "HF_TOKEN", "JUDGE_API_KEY")  # all that is read from the env_file


class Stop(Exception):
    pass


# ------------------------------------------------------------------ settings

def load_local():
    import yaml
    path = ROOT / "local.yaml"
    if not path.is_file():
        raise Stop("local.yaml is missing: copy local.example.yaml to local.yaml and fill it in")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg.setdefault("python", {})
    cfg["python"].setdefault("cpu", sys.executable)
    return cfg


def load_env_file(cfg):
    """KEY=VALUE lines of the env_file into os.environ (a variable already set wins). Values are never printed."""
    name = cfg.get("env_file")
    if not name:
        return []
    path = Path(name) if Path(name).is_absolute() else ROOT / name
    if not path.is_file():
        return []
    keys = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key in KEY_NAMES and value and not os.environ.get(key):
            os.environ[key] = value
            keys.append(key)
    return keys


def child_env(cfg):
    env = dict(os.environ)
    if cfg.get("hf_home"):
        env["HF_HOME"] = str(cfg["hf_home"])
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    return env


def env_bin(cmd):
    """The bin folder of the interpreter in cmd[0]: put first on PATH, as `activate` would, so tools installed in
    that environment (vLLM's compile step calls `ninja`) are found."""
    return str(Path(cmd[0]).parent)


def python_for(cfg, env_name):
    py = cfg["python"].get(env_name)
    if not py:
        raise Stop(f"local.yaml has no python.{env_name}: the interpreter of the {env_name} environment")
    return str(py)


# ------------------------------------------------------------------ models, aspects, folders

def models_table():
    import infer
    return {name: dict(infer.DEFAULTS, **spec) for name, spec in infer.MODELS.items()}


def pick_models(arg):
    table = models_table()
    names = list(table) if arg == "all" else [m.strip() for m in arg.split(",") if m.strip()]
    unknown = [m for m in names if m not in table]
    if unknown:
        raise Stop(f"unknown model(s): {', '.join(unknown)}. See: python bench.py list "
                   "(or add one to MODELS in tools/eval/infer.py)")
    return names, table


def pick_aspects(arg):
    import core
    known = [e["aspect"] for e in core.load_benchmark()["datasets"]]
    if arg == "all":
        return "all", known
    names = [a.strip() for a in arg.split(",") if a.strip()]
    unknown = [a for a in names if a not in known]
    if unknown:
        raise Stop(f"unknown aspect(s): {', '.join(unknown)}; one of {', '.join(known)}")
    names = [a for a in known if a in names]  # benchmark order
    return ",".join(names), names


def run_name(args, aspects):
    if args.name:
        return args.name
    key = "all" if args.aspects == "all" else "+".join(aspects)
    return key + (f"-sample{args.sample}" if args.sample else "")


def infer_args(model, run_dir, args, aspects_arg):
    out = ["--model", model, "--run", str(run_dir), "--aspects", aspects_arg]
    if args.sample:
        out += ["--sample", str(args.sample)]
    if getattr(args, "eager", False):
        out += ["--vllm-arg", "enforce_eager=true"]
    return out


def gpu_command(cfg, model, spec, run_dir, args, aspects_arg):
    """The command that answers a model's requests (it needs a GPU)."""
    if spec["backend"] == "homi":
        homi_dir = cfg.get("homi_dir")
        if not homi_dir:
            raise Stop("local.yaml has no homi_dir (homi's weights folder)")
        cmd = [python_for(cfg, "homi"), str(EVAL / "decide.py"), "--run", str(run_dir), "--homi-dir", str(homi_dir)]
    else:
        cmd = [python_for(cfg, spec["env"]), str(EVAL / "infer.py")] + infer_args(model, run_dir, args, aspects_arg)
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    return cmd


def prepare(cfg, model, run_dir, args, aspects_arg):
    """Build the run folder on this machine (data download, requests, run.json) without running the model."""
    cmd = [python_for(cfg, "cpu"), str(EVAL / "infer.py")] + infer_args(model, run_dir, args, aspects_arg) + ["--dry-run"]
    out = subprocess.run(cmd, env=child_env(cfg), capture_output=True, text=True)
    text = (out.stdout + out.stderr).strip()
    if out.returncode != 0 or "STOP:" in text:
        raise Stop(f"{model}: could not build {run_dir}:\n{text[-1500:]}")
    return [line for line in text.splitlines() if line.startswith("requests:")]


# ------------------------------------------------------------------ commands

def cmd_list(args):
    import core
    table = models_table()
    print("Judges (--models):")
    for name, s in table.items():
        kind = "decision model" if s["backend"] == "homi" else s["backend"]
        extra = []
        if s.get("max_audio_s"):
            extra.append(f"clips over {s['max_audio_s']:g} s skipped")
        if s.get("chat_template_kwargs"):
            extra.append(f"chat template {json.dumps(s['chat_template_kwargs'])}")
        print(f"  {name:30s} {s['hf_id']:36s} {kind}" + (f"  ({'; '.join(extra)})" if extra else ""))
    print("\nAspects (--aspects):")
    for e in core.load_benchmark()["datasets"]:
        print(f"  {e['aspect']:12s} {e['repo']}@{e['revision'][:8]}  scores 0-{core.MAX_SCORE[e['aspect']]}")
    runs = sorted(p.name for p in (ROOT / "runs").glob("*") if p.is_dir()) if (ROOT / "runs").is_dir() else []
    if runs:
        print("\nRuns so far (--name):\n  " + "\n  ".join(runs))
    return 0


def cmd_run(args):
    """Prepare, run on this machine's GPU, then score."""
    cfg = load_local()
    load_env_file(cfg)
    models, table = pick_models(args.models)
    aspects_arg, aspects = pick_aspects(args.aspects)
    name = run_name(args, aspects)
    status = 0
    for m in models:
        run_dir = ROOT / "runs" / name / m
        print(f"=== {m} -> {run_dir.relative_to(ROOT)}", flush=True)
        if table[m]["backend"] == "homi":
            prepare(cfg, m, run_dir, args, aspects_arg)
        cmd = gpu_command(cfg, m, table[m], run_dir, args, aspects_arg)
        env = child_env(cfg)
        env["PATH"] = env_bin(cmd) + os.pathsep + env.get("PATH", "")
        code = subprocess.run(cmd, env=env).returncode
        if code not in (0, 2):
            print(f"{m}: the run stopped (exit {code}); scoring what there is")
            status = 1
    args.name = name
    args.models = ",".join(models)
    return max(status, cmd_score(args))


def cmd_submit(args):
    """Prepare every run folder here (needs the network), then send one Slurm job that runs the models one after
    another on one GPU, offline."""
    cfg = load_local()
    load_env_file(cfg)
    models, table = pick_models(args.models)
    aspects_arg, aspects = pick_aspects(args.aspects)
    name = run_name(args, aspects)
    base = ROOT / "runs" / name
    lines = []
    for m in models:
        run_dir = base / m
        for line in prepare(cfg, m, run_dir, args, aspects_arg):
            print(f"{m}: {line}")
        cmd = gpu_command(cfg, m, table[m], run_dir, args, aspects_arg)
        lines.append(f'echo "=== {m}  $(date +%T)"')
        cap = f"timeout --signal=KILL {args.model_timeout}m " if args.model_timeout else ""
        lines.append(f'PATH={shlex.quote(env_bin(cmd))}:"$PATH" ' + cap + " ".join(shlex.quote(c) for c in cmd)
                     + f" > {shlex.quote(str(run_dir / 'gpu.log'))} 2>&1")
        lines.append(f'echo "{m}: exit $? at $(date +%T)"')
    s = dict({"gres": "gpu:1", "cpus_per_task": 12, "mem": "160G", "time": "01:00:00"}, **(cfg.get("slurm") or {}))
    if args.time:
        s["time"] = args.time
    for key in ("account", "partition"):
        if not s.get(key):
            raise Stop(f"local.yaml has no slurm.{key}")
    head = ["#!/bin/bash", f"# made by: python bench.py {' '.join(shlex.quote(a) for a in sys.argv[1:])}",
            f"#SBATCH --job-name=ljb-{name}"[:60], f"#SBATCH --account={s['account']}",
            f"#SBATCH --partition={s['partition']}", f"#SBATCH --gres={s['gres']}",
            f"#SBATCH --cpus-per-task={s['cpus_per_task']}", f"#SBATCH --mem={s['mem']}", f"#SBATCH --time={s['time']}",
            f"#SBATCH --output={base}/slurm-%j.out"]
    if s.get("exclude"):
        head.append(f"#SBATCH --exclude={s['exclude']}")
    env = ["set -u", f"cd {shlex.quote(str(ROOT))}",
           "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false "
           "PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_PROGRESS_BARS=1"]
    if cfg.get("hf_home"):
        env.append(f"export HF_HOME={shlex.quote(str(cfg['hf_home']))}")
    script = "\n".join(head + env + ['echo "node $(hostname), start $(date +%T)"'] + lines + ['echo "end $(date +%T)"']) + "\n"
    job = base / "job.sbatch"
    job.write_text(script, encoding="utf-8")
    print(f"wrote {job.relative_to(ROOT)}")
    if args.dry_run:
        print(script)
        return 0
    # sbatch copies this environment into the job: leave the keys out (the job is offline and needs none)
    env = {k: v for k, v in os.environ.items() if k not in KEY_NAMES}
    out = subprocess.run(["sbatch", str(job)], capture_output=True, text=True, env=env)
    print((out.stdout + out.stderr).strip())
    if out.returncode == 0:
        print(f"when it is done: python bench.py score --name {name} && python bench.py compare --name {name}")
    return out.returncode


def cmd_score(args):
    cfg = load_local()
    load_env_file(cfg)
    base = ROOT / "runs" / args.name
    if not base.is_dir():
        raise Stop(f"no runs/{args.name}")
    models = [m.strip() for m in args.models.split(",")] if args.models else sorted(
        p.name for p in base.iterdir() if (p / "run.json").is_file())
    parses = [p.strip() for p in args.parse.split(",")]
    status = 0
    for m in models:
        run_dir = base / m
        if not (run_dir / "raw.jsonl").is_file():
            print(f"{m}: no replies yet, skipped")
            continue
        for parse in parses:
            cmd = [python_for(cfg, "cpu"), str(EVAL / "score.py"), "--run", str(run_dir), "--parse", parse]
            if parse == "llm" and args.max_llm_calls is not None:
                cmd += ["--max-llm-calls", str(args.max_llm_calls)]
            out = subprocess.run(cmd, env=child_env(cfg), capture_output=True, text=True)
            text = (out.stdout + out.stderr).strip().splitlines()
            print(f"{m} [{parse}]: " + (next((l for l in text if l.startswith(("summary", "STOP"))), text[-1] if text else "")))
            if out.returncode != 0 or any(l.startswith("STOP") for l in text):
                status = 1
    return status


def cmd_compare(args):
    import core
    base = ROOT / "runs" / args.name
    rows = []
    for d in sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []:
        for parse in PARSES:
            f = d / f"scores_{parse}.json"
            if f.is_file():
                rows.append((d.name, parse, json.loads(f.read_text(encoding="utf-8"))))
    if not rows:
        raise Stop(f"no scored runs in runs/{args.name}: run python bench.py score --name {args.name}")
    aspects = [a for a in core.METRICS if any(a in s["per_aspect"] for _, _, s in rows)]
    f3 = lambda x: "–" if x is None else f"{x:.3f}"  # noqa: E731
    f2 = lambda x: "–" if x is None else f"{x:.2f}"  # noqa: E731
    sample = {s.get("sample") for _, _, s in rows}
    out = [f"# Judges compared: {args.name}", "",
           f"{len(rows)} scored run(s); " + (f"sample of {sample.pop()} question(s) per aspect" if len(sample) == 1 and None not in sample
                                             else "all questions" if sample == {None} else f"samples {sorted(map(str, sample))}") + ".",
           "Detection: corrupted CoT scored below its clean twin (1), equal (0.5), above or missing (0); a constant "
           "judge gets 0.5. Natural: balanced accuracy over gold levels on natural CoTs (chance = 1 / levels). "
           "Full marks: share of the judge's scores that are full marks (gold share in the baseline rows). "
           "Coverage: share of CoTs with a score; missing counts as wrong.", ""]
    for parse in PARSES:
        sel = [(m, s) for m, p, s in rows if p == parse]
        if not sel:
            continue
        out += [f"## {parse} parse" + (" (only a clean <score>N</score> counts)" if parse == "strict"
                                        else " (a parser LLM reads untidy replies)"), "",
                "| Judge | Detection (mean) | Natural (mean) | " + " | ".join(f"{a}: det / nat / full / cov" for a in aspects) + " |",
                "|---|---:|---:|" + "---:|" * len(aspects)]
        for m, s in sorted(sel, key=lambda x: -(x[1]["summary"]["detection"] or 0)):
            cells = []
            for a in aspects:
                x = s["per_aspect"].get(a)
                cells.append("–" if x is None else f"{f3(x['detection'])} / {f3(x['natural_balanced_accuracy'])} / "
                             f"{f2(x['judge_full_marks_rate'])} / {f2(x['coverage'])}")
            flag = "" if s["complete"] else " (INCOMPLETE)"
            out.append(f"| {m}{flag} | {f3(s['summary']['detection'])} | {f3(s['summary']['natural_balanced_accuracy'])} | "
                       + " | ".join(cells) + " |")
        out.append("")
    _, _, any_s = rows[0]
    out += ["## Baselines (no judge)", "", "| Baseline | " + " | ".join(f"{a}: det / nat" for a in aspects) + " |",
            "|---|" + "---:|" * len(aspects)]
    def baseline_key(x, b):  # the natural-majority baseline is named after its score, which differs by aspect
        return b if b in x else next((k for k in x if b == "natural_majority" and k.endswith("_natural_majority")), None)

    for b in ("always_max", "always_0", "natural_majority", "answer_oracle"):
        cells = []
        for a in aspects:
            x = any_s["per_aspect"].get(a, {}).get("baselines", {})
            key = baseline_key(x, b)
            label = "" if key is None or key == b else f" ({key.split('_')[1]})"
            cells.append("–" if key is None else f"{f3(x[key]['detection'])} / {f3(x[key]['natural_balanced_accuracy'])}{label}")
        out.append(f"| {b} | " + " | ".join(cells) + " |")
    out += ["", "`answer_oracle`: full marks when the CoT's final answer is right, else 0: what a judge gets by "
            "solving the question instead of checking the aspect.", "",
            f"Gold full-marks share per aspect: " + ", ".join(
                f"{a} {f2(any_s['per_aspect'][a]['gold_full_marks_rate'])}" for a in aspects if a in any_s["per_aspect"]), ""]
    text = "\n".join(out)
    (base / "compare.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"(written to runs/{args.name}/compare.md)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="judges, aspects and runs")
    for name, helptext in (("run", "run on this machine's GPU, then score"),
                           ("submit", "prepare here, then run in one Slurm job")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--models", required=True, help="comma-separated names from `list`, or all")
        p.add_argument("--aspects", default="all", help="all, or comma-separated (temporal,binding)")
        p.add_argument("--sample", type=int, help="only N questions per aspect (fixed sample, all their CoTs)")
        p.add_argument("--name", help="run name (default: the aspects, plus -sampleN)")
        p.add_argument("--limit", type=int, help="at most N requests per model (a smoke test; leaves the run incomplete)")
        p.add_argument("--eager", action="store_true", help="vLLM without CUDA graphs: loads faster, decodes slower "
                       "(good for small runs). Recorded in the run, so use one setting per run name")
        if name == "submit":
            p.add_argument("--time", help="Slurm time limit (default: local.yaml's slurm.time)")
            p.add_argument("--model-timeout", type=int, help="minutes one model may take before it is stopped and the "
                           "job goes on to the next (a stopped run continues with the same command)")
            p.add_argument("--dry-run", action="store_true", help="prepare and write the job script, do not submit")
        else:
            p.add_argument("--parse", default="strict,llm", help="score with these parses")
            p.add_argument("--max-llm-calls", type=int)
    p = sub.add_parser("score", help="score runs with both parses")
    p.add_argument("--name", required=True)
    p.add_argument("--models", help="only these (default: every run in runs/<name>)")
    p.add_argument("--parse", default="strict,llm", help="strict, llm, or both (default)")
    p.add_argument("--max-llm-calls", type=int, help="stop the llm parse after this many new parser calls per run")
    p = sub.add_parser("compare", help="one table across the judges of a run name")
    p.add_argument("--name", required=True)
    args = ap.parse_args(argv)
    try:
        return {"list": cmd_list, "run": cmd_run, "submit": cmd_submit, "score": cmd_score,
                "compare": cmd_compare}[args.cmd](args)
    except Stop as e:
        print(f"STOP: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
