"""Readiness check. Run any time:  python preflight.py

Prints OK / MISSING for every stage with the exact fix. Never prints secrets.
"""
import json
import os
import sys

problems = []


def report(ok: bool, label: str, fix: str = "") -> None:
    print(f"  [{'OK' if ok else 'MISSING'}] {label}")
    if not ok:
        problems.append(label)
        if fix:
            print(f"           fix: {fix}")


print("Environment")
report(sys.version_info >= (3, 10), f"Python {sys.version.split()[0]} (need 3.10+)",
       "recreate the venv: uv venv --seed --python 3.13 .venv")
report(sys.prefix != sys.base_prefix, "running inside the project venv", "run: source .venv/bin/activate")
for mod in ("adaption", "huggingface_hub", "kagglehub", "scipy"):
    try:
        __import__(mod)
        report(True, f"package {mod}")
    except ImportError:
        report(False, f"package {mod}", "pip install -r requirements.txt")

print("\nData")
counts = {}
for path in ("data/seeds_train.jsonl", "data/seeds_adapt_200.jsonl", "data/holdout_eval.jsonl"):
    if os.path.exists(path):
        counts[path] = sum(1 for _ in open(path, encoding="utf-8"))
    report(path in counts, f"{path}" + (f" ({counts[path]} rows)" if path in counts else ""), "python build_dataset.py")
if len(counts) == 3:
    train = [json.loads(l)["prompt"].split("Document:\n", 1)[1] for l in open("data/seeds_train.jsonl", encoding="utf-8")]
    hold = [json.loads(l)["raw_doc"] for l in open("data/holdout_eval.jsonl", encoding="utf-8")]
    grams = lambda t: set(zip(*[t.lower().split()[i:] for i in range(8)]))  # noqa: E731
    tg = [grams(t) for t in train]
    worst = max((len(g & h) / max(1, len(g | h)) for h in map(grams, hold) for g in tg), default=0)
    report(not set(train) & set(hold) and worst < 0.35,
           f"holdout is disjoint from training (max 8-gram overlap {worst:.2f}, limit 0.35)", "python build_dataset.py")

print("\nAdaption (estimate/expand/train/wait)")
key = os.environ.get("ADAPTION_API_KEY")
report(bool(key), "ADAPTION_API_KEY is set", 'export ADAPTION_API_KEY="pt_live_..."   (app: Settings -> API keys)')
if key:
    try:
        from adaption import Adaption

        ids = [m.id for m in Adaption().autoscientist.list_models().models]
        report(True, "API key accepted by Adaption")
        report(any("qwen3.5-2b" in i.lower() for i in ids), "Qwen3.5-2B offered by AutoScientist",
               f"use one of: {ids}")
    except Exception as e:
        report(False, f"API key accepted by Adaption ({type(e).__name__})", "re-create the key and re-export it")

print("\nHugging Face (publish)")
try:
    from huggingface_hub import HfApi

    who = HfApi().whoami()
    report(True, f"logged in as '{who['name']}'  (use this as --hf-user)")
except Exception:
    report(False, "Hugging Face login", "optional now: publish.py will ask for your Write token (huggingface.co/settings/tokens)")

print("\nKaggle (publish)")
try:
    from kagglehub.config import get_kaggle_credentials

    report(get_kaggle_credentials() is not None, "Kaggle credentials found",
           "optional now: publish.py will ask for your API token (Kaggle -> Settings -> API -> Create New Token)")
except Exception as e:
    report(False, f"Kaggle credentials readable ({e})", "check ~/.kaggle/kaggle.json")

print("\nSummary:", "all ready" if not problems else f"{len(problems)} item(s) to fix (see above)")
