"""Evaluate the base vs adapted Qwen3.5 model on the frozen holdout (run on a Kaggle GPU notebook).

    python eval_kaggle.py base                                  # untuned model
    python eval_kaggle.py adapted --adapter ./best-checkpoint   # LoRA dir or Hugging Face repo id
    python eval_kaggle.py compare                               # paired McNemar test + smoke gate

Add --limit 4 for a quick smoke test; it writes *_smoke files that are never mixed with real results.
Base and adapted runs must use the same --dtype / --batch-size / --max-new-tokens (compare checks this).
"""
import argparse
import json
import os
import sys
import time

from scipy.stats import binomtest

from tds_engine import compute_tds, grounding_guard, parse_model_json, validate_extraction

DEFAULT_BASE = "Qwen/Qwen3.5-2B"


def load_model(base_model: str, adapter, dtype_name: str):
    import torch
    import transformers

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_name]
    # CRITICAL: Qwen3.5 is multimodal. Loading it with AutoModelForCausalLM can silently drop LoRA weights.
    cls = getattr(transformers, "Qwen3_5ForConditionalGeneration", None) or transformers.AutoModelForImageTextToText
    tok = transformers.AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = "left"
    try:
        model = cls.from_pretrained(base_model, dtype=dtype, device_map="auto")
    except TypeError:  # older transformers
        model = cls.from_pretrained(base_model, torch_dtype=dtype, device_map="auto")
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
        assert lora_b, "FATAL: no LoRA parameters attached (wrong model class or layer names)."
        # PEFT initialises B to zero, so an all-zero B means the adapter file did not actually load.
        assert any(p.detach().abs().max().item() > 0 for p in lora_b), (
            "FATAL: every LoRA B matrix is zero: adapter weights were not loaded (key-name mismatch?)."
        )
        print(f"[ADAPTER GATE PASSED] {len(lora_b)} LoRA B tensors attached and non-zero.")
    return tok, model.eval()


def generate_batch(tok, model, prompts, max_new_tokens: int):
    import torch

    texts = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        try:  # Qwen3.5 thinks by default; this switches it off for direct JSON answers
            texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        except TypeError:
            texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    start = enc["input_ids"].shape[1]
    return [tok.decode(o[start:], skip_special_tokens=True).strip() for o in out]


def score_one(row: dict, raw_output: str) -> dict:
    parsed = parse_model_json(raw_output)
    ok, _ = validate_extraction(parsed)
    rec = {"id": row["id"], "raw_output": raw_output, "valid_json": ok, "grounded": False, "exact_tds": False,
           "category_ok": False, "pan_hallucinated": False}
    if not ok:
        return rec
    g_ok, issues = grounding_guard(row["raw_doc"], parsed)
    rec["grounded"] = g_ok
    rec["pan_hallucinated"] = "hallucinated_pan" in issues
    rec["category_ok"] = parsed["payment_category"] == row["gold_json"]["payment_category"]
    try:
        pred, gold = compute_tds(parsed), row["gold_tds"]
        rec["exact_tds"] = (pred["payment_code"] == gold["payment_code"]
                            and pred["tds_rate_pct"] == gold["tds_rate_pct"]
                            and abs(pred["tds_amount_inr"] - gold["tds_amount_inr"]) < 0.01)
    except Exception:
        rec["exact_tds"] = False
    return rec


def summarize(recs: list, meta: dict) -> dict:
    n = len(recs)
    guarded = [r for r in recs if r["valid_json"] and r["grounded"]]
    pct = lambda k: round(100 * sum(1 for r in recs if r[k]) / n, 1)  # noqa: E731
    return {**meta, "n": n,
            "valid_json_pct": pct("valid_json"),
            "category_acc_pct": pct("category_ok"),
            "exact_statutory_tds_pct": pct("exact_tds"),
            "pan_hallucination_pct": pct("pan_hallucinated"),
            "guarded_precision_pct": round(100 * sum(1 for r in guarded if r["exact_tds"]) / max(1, len(guarded)), 1),
            "guarded_coverage": f"{len(guarded)}/{n}"}


def run_eval(a) -> dict:
    with open(a.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if a.limit:
        rows = rows[: a.limit]
    suffix = "_smoke" if a.limit else ""
    tok, model = load_model(a.base_model, a.adapter if a.mode == "adapted" else None, a.dtype)

    recs, t0 = [], time.time()
    pred_file = f"predictions_{a.mode}{suffix}.jsonl"
    with open(pred_file, "w", encoding="utf-8") as out:
        for i in range(0, len(rows), a.batch_size):
            chunk = rows[i:i + a.batch_size]
            for r, raw in zip(chunk, generate_batch(tok, model, [c["prompt"] for c in chunk], a.max_new_tokens)):
                rec = score_one(r, raw)
                recs.append(rec)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            done = len(recs)
            print(f"[{a.mode}] {done}/{len(rows)} | valid JSON {sum(r['valid_json'] for r in recs)}/{done} | "
                  f"exact TDS {sum(r['exact_tds'] for r in recs)}/{done} | {int(time.time() - t0)}s", flush=True)

    meta = {"mode": a.mode, "base_model": a.base_model, "adapter": a.adapter if a.mode == "adapted" else None,
            "dtype": a.dtype, "batch_size": a.batch_size, "max_new_tokens": a.max_new_tokens}
    summary = summarize(recs, meta)
    with open(f"summary_{a.mode}{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== {a.mode.upper()} SUMMARY ===\n{json.dumps(summary, indent=2)}")
    return summary


def compare(a) -> None:
    suffix = "_smoke" if a.limit else ""
    load = lambda p: [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]  # noqa: E731
    b, ad = load(f"predictions_base{suffix}.jsonl"), load(f"predictions_adapted{suffix}.jsonl")
    sb, sa = (json.load(open(f"summary_{m}{suffix}.json", encoding="utf-8")) for m in ("base", "adapted"))
    assert [x["id"] for x in b] == [x["id"] for x in ad], "base and adapted were evaluated on different rows"
    for k in ("dtype", "batch_size", "max_new_tokens", "n"):
        assert sb[k] == sa[k], f"settings differ between runs ({k}: {sb[k]} vs {sa[k]}); rerun with identical flags"
    diverged = sum(1 for x, y in zip(b, ad) if x["raw_output"] != y["raw_output"])
    assert diverged > 0, "SMOKE GATE FAILED: adapted outputs are identical to base (adapter had no effect)."
    fixed = sum(1 for x, y in zip(b, ad) if not x["exact_tds"] and y["exact_tds"])
    broken = sum(1 for x, y in zip(b, ad) if x["exact_tds"] and not y["exact_tds"])
    p = binomtest(fixed, fixed + broken, 0.5).pvalue if fixed + broken else 1.0
    print(f"[PAIRED McNEMAR] diverged outputs {diverged}/{len(b)} | fixed {fixed} | broken {broken} | p={p:.2e}")
    print(f"Exact statutory TDS: base {sb['exact_statutory_tds_pct']}% -> adapted {sa['exact_statutory_tds_pct']}%")
    with open(f"comparison{suffix}.json", "w", encoding="utf-8") as f:
        json.dump({"diverged": diverged, "fixed": fixed, "broken": broken, "p_value": p}, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["base", "adapted", "compare"])
    ap.add_argument("--base-model", default=DEFAULT_BASE)
    ap.add_argument("--adapter", default="./best-checkpoint", help="LoRA directory or Hugging Face repo id")
    ap.add_argument("--data", default="data/holdout_eval.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (smoke test)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    a = ap.parse_args()
    if a.mode == "compare":
        compare(a)
    else:
        if a.mode == "adapted" and not os.path.isdir(a.adapter) and "/" not in a.adapter:
            sys.exit(f"Adapter '{a.adapter}' not found. Pass --adapter <dir or HF repo id>.")
        run_eval(a)


if __name__ == "__main__":
    main()
