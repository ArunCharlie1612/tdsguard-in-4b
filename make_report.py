"""Render the model card + submission text from MEASURED results (no hand-typed numbers).

Inputs: summary_base.json, summary_adapted.json, predictions_base.jsonl, predictions_adapted.jsonl
(from eval_kaggle.py) and data/adaption_state.json (written by adaption_pipeline.py).

    python make_report.py --hf-user NAME --kaggle-user NAME --github-user NAME \
        [--viz-url URL] [--kaggle-notebook-url URL] [--linkedin-url URL] [--base-model Qwen/Qwen3.5-2B]

Outputs: best-checkpoint/README.md (model card) and SUBMISSION.md (form fields + LinkedIn text).
"""
import argparse
import json
import os

from scipy.stats import binomtest

STATE_FILE = "data/adaption_state.json"
FINAL_FILE = "data/final_verified_sft.jsonl"


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(x):
    if x is None:
        return "n/a"
    v = float(x)
    return f"{(v * 100 if v <= 1 else v):.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-user", required=True)
    ap.add_argument("--kaggle-user", required=True)
    ap.add_argument("--github-user", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--github-repo", default="tdsguard-in-4b", help="name of the GitHub repository")
    ap.add_argument("--viz-url", default="")
    ap.add_argument("--adaptive-gain", default="",
                    help="Adaptive Data gain shown in the Adaption app; write it with '=' like --adaptive-gain=-12.0%%")
    ap.add_argument("--kaggle-notebook-url", default="")
    ap.add_argument("--linkedin-url", default="")
    ap.add_argument("--run-id", help="override the AutoScientist run id from the saved state")
    ap.add_argument("--win-rate", help="override best win rate (as shown in the app)")
    ap.add_argument("--credits-expand", help="override Expand credits")
    ap.add_argument("--clean-rows", help="override final SFT row count")
    a = ap.parse_args()

    st = load_json(STATE_FILE) if os.path.exists(STATE_FILE) else {}
    run_id = a.run_id or st.get("autoscientist_run_id")
    if not run_id:
        raise SystemExit("No AutoScientist run id found. Pass --run-id RUN_ID.")
    win = pct(a.win_rate if a.win_rate is not None else st.get("best_win_rate"))
    credits = a.credits_expand or st.get("expand_credits") or "n/a"
    rows = a.clean_rows or st.get("final_rows") or (sum(1 for _ in open(FINAL_FILE)) if os.path.exists(FINAL_FILE) else "n/a")
    kept = st.get("kept_expanded")
    generated = st.get("expand_similar_rows") or st.get("total_expanded")
    gate_note = f"{kept} of {generated} Expand-generated rows passed the gate" if kept is not None else "expanded rows were gated"
    gate_short = (f"{generated} generated rows, {kept} passed my deterministic gate" if kept is not None
                  else "deterministically gated")
    lesson = (f"\nWhat I learned: the Adaption app reported an Adaptive Data gain of {a.adaptive_gain} on my already-verified "
              "seed set, so I kept my verified labels as ground truth and used Expand rows only after a gate.\n"
              if a.adaptive_gain else "")
    if a.adaptive_gain:
        gate_note += (f"; the Adaption app reported an Adaptive Data gain of {a.adaptive_gain} for this run, so verified seed "
                      "labels remain the ground truth and Expand rows are used only after the deterministic gate")

    b, d = load_json("summary_base.json"), load_json("summary_adapted.json")
    for s in (b, d):
        assert s.get("base_model") == a.base_model, f"{s['mode']} summary used {s.get('base_model')}, not {a.base_model}"
    pb, pa = load_jsonl("predictions_base.jsonl"), load_jsonl("predictions_adapted.jsonl")
    assert [x["id"] for x in pb] == [x["id"] for x in pa], "prediction files cover different rows"
    fixed = sum(1 for x, y in zip(pb, pa) if not x["exact_tds"] and y["exact_tds"])
    broken = sum(1 for x, y in zip(pb, pa) if x["exact_tds"] and not y["exact_tds"])
    p = binomtest(fixed, fixed + broken, 0.5).pvalue if fixed + broken else 1.0
    gain = round(d["exact_statutory_tds_pct"] - b["exact_statutory_tds_pct"], 1)

    size = a.base_model.rsplit("-", 1)[-1].lower()
    name = f"tdsguard-in-{size}"
    title = f"TDSGuard-IN-{size.upper()}"
    hf = f"https://huggingface.co/{a.hf_user}/{name}-lora"
    hf_data = f"https://huggingface.co/datasets/{a.hf_user}/tdsguard-in-fy26-27-data"
    kg = f"https://www.kaggle.com/models/{a.kaggle_user}/{name}"
    gh = f"https://github.com/{a.github_user}/{a.github_repo}"
    n = b["n"]

    table = (
        f"| Metric ({n} unseen invoices, greedy decoding) | Base {a.base_model.split('/')[-1]} | {title} |\n|---|---|---|\n"
        f"| Exact statutory TDS (code + rate + amount) | {b['exact_statutory_tds_pct']}% | {d['exact_statutory_tds_pct']}% |\n"
        f"| Valid 7-key JSON | {b['valid_json_pct']}% | {d['valid_json_pct']}% |\n"
        f"| Category accuracy | {b['category_acc_pct']}% | {d['category_acc_pct']}% |\n"
        f"| PAN hallucination | {b['pan_hallucination_pct']}% | {d['pan_hallucination_pct']}% |\n"
        f"| Grounded precision (coverage) | {b['guarded_precision_pct']}% ({b['guarded_coverage']}) | "
        f"{d['guarded_precision_pct']}% ({d['guarded_coverage']}) |\n"
    )
    stats = f"Paired McNemar on exact TDS: fixed={fixed}, broken={broken}, exact binomial p={p:.2e}."
    hp = st.get("best_hyperparams")

    card = f"""---
base_model: {a.base_model}
library_name: peft
license: apache-2.0
tags: [lora, india, tds, income-tax-act-2025, adaption-labs, autoscientist]
---
# {title} (LoRA)

LoRA adapter on {a.base_model} that extracts a strict 7-key JSON from Indian vendor invoices / AP messages
(English + Hinglish). A deterministic engine (`tds_engine.py`) then applies FY 2026-27 TDS rules
(Income-tax Act, 2025 s.393 mapping, legacy section, payment code, Section 206AA handling).
Research prototype for AP triage, **not tax advice**.

## Results
{table}
{stats}
Base and adapted runs used identical decoding settings ({d['dtype']}, greedy, batch size {d['batch_size']}).

## Training
- Adaption Adaptive Data + Blueprint + Expand (~{credits} credits). Expanded rows were machine-generated and
  filtered by deterministic checks (schema, grounding, label consistency, 8-gram holdout decontamination):
  {gate_note}. Final SFT set: {rows} rows (verified seeds + gated expansion).
- Adaption AutoScientist run `{run_id}`, best win rate {win}, zero extra augmentation, hyperparameters: {hp}.
- Visualize collection: {a.viz_url or 'n/a'}

## Load
```python
import torch, transformers
from peft import PeftModel
tok = transformers.AutoTokenizer.from_pretrained("{a.base_model}")
# Use the multimodal class: AutoModelForCausalLM can silently drop the adapter weights.
base = transformers.AutoModelForImageTextToText.from_pretrained("{a.base_model}", dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "{a.hf_user}/{name}-lora")
```
Prompt format: `SYSTEM_BLUEPRINT` from `tds_engine.py`, then two newlines, `Document:`, a newline and the text.
Generate with `enable_thinking=False` in the chat template.

## Limitations
Training and evaluation data are synthetic and templated; the holdout uses disjoint vendors and phrasings but is
still synthetic. Labels of Adaption-expanded rows are not independently verified beyond the deterministic checks.
Statutory tables must be re-verified against the official Income-tax Act, 2025 and CBDT notifications before any
real use. The engine follows the Finance Act 2025 thresholds (194H Rs 20,000; 194J Rs 50,000; 194T Rs 20,000; rent
Rs 50,000 per month, about Rs 6 lakh per year), assumes a business deductor (194-IB / 194M are not modelled) and
treats rent per monthly payment. AI coding tools were used under the author's direction for scaffolding and
evaluation scripts.

Dataset and benchmark: {hf_data} | Code: {gh}
"""
    os.makedirs("best-checkpoint", exist_ok=True)
    with open("best-checkpoint/README.md", "w", encoding="utf-8") as f:
        f.write(card)

    sub = f"""# Submission text (generated from measured results)

## Project Title
{title}: Offline FY 2026-27 Indian TDS & Income-tax Act 2025 (Sec. 393) Auditor

## Brief description
{title} is an open-weight LoRA adapter (base {a.base_model}) built on Adaption Labs to triage Indian FY 2026-27
vendor-invoice TDS under the Income-tax Act, 2025 (s.393) with legacy 194C/H/I/J/T mappings.
Stack: Adaptive Data + Blueprint + Expand (~{credits} credits) -> deterministic quality gate + 8-gram holdout
decontamination ({gate_note}) -> {rows} clean SFT rows; Adaption Visualize class-balance audit; AutoScientist run
{run_id} (best win rate {win}, zero extra augmentation). A neural extractor emits a strict 7-key JSON; a
deterministic Grounding Guard + rules engine computes section, payment code, rate and TDS amount.
Results on {n} unseen invoices (Kaggle GPU, greedy decoding):
- Exact statutory TDS: {b['exact_statutory_tds_pct']}% -> {d['exact_statutory_tds_pct']}% ({gain:+} pp; McNemar p={p:.2e})
- Valid JSON: {b['valid_json_pct']}% -> {d['valid_json_pct']}%
- Grounded precision: {d['guarded_precision_pct']}% across {d['guarded_coverage']} approved invoices
Research prototype, not tax advice; data is synthetic; AI coding tools were used under my direction.

## Links
GitHub: {gh}
Kaggle model: {kg}
Hugging Face model: {hf}
Additional URL: {a.viz_url or a.kaggle_notebook_url or '(Visualize collection or Kaggle notebook URL)'}
Kaggle notebook: {a.kaggle_notebook_url or '(paste after publishing)'}
LinkedIn: {a.linkedin_url or '(paste after posting)'}

## LinkedIn post (attach a screenshot: the Adaption Visualize chart or the results table)
India's TDS rulebook changed on 1 April 2026: the Income-tax Act, 2025 replaced the 1961 Act. The old section names (194C, 194J, 194H, 194I, 194T) became Section 393 with 4-digit payment codes (1006, 1023, 1027, 1067...), and several thresholds moved (194J Rs 50,000, 194H Rs 20,000, partner remuneration Rs 20,000).

The hard parts for an accounts-payable team: telling 194C from 194J, keeping GST out of the TDS base, applying the 20% rate for a missing or invalid PAN, and getting clean structured data out of messy English/Hinglish invoices.

So I built {title} for the Adaptive Intelligence Challenge by @Adaption x @HackCulture:
- A {a.base_model.split('/')[-1]} LoRA, fine-tuned with Adaption AutoScientist, turns an invoice or AP message into a strict 7-field JSON
- A deterministic Grounding Guard rejects any PAN or amount that is not literally in the source text
- A deterministic FY 2026-27 rules engine maps it to the Section 393 code, rate, TDS amount and audit flags

Built on the Adaption stack: Adaptive Data + Blueprint + Expand ({gate_short}), Visualize for a class-balance audit, and AutoScientist.

Results on {n} unseen invoices (different vendors and document templates, Kaggle GPU, greedy decoding):
- Exact TDS (payment code + rate + amount): {b['exact_statutory_tds_pct']}% -> {d['exact_statutory_tds_pct']}% ({gain:+} pp, McNemar p={p:.1e})
- Valid JSON: {b['valid_json_pct']}% -> {d['valid_json_pct']}%
{lesson}
Limits: synthetic data, research prototype, not tax advice.

Model: {hf}
Kaggle: {kg}
Code: {gh}

#AdaptiveIntelligenceChallenge #AdaptionLabs #HackCulture #OpenWeights #FineTuning #AI #FinTechIndia

## X (Twitter) post (optional)
{title}: {a.base_model.split('/')[-1]} LoRA + a deterministic Section 393 engine for India's FY26-27 TDS rules, built on @adaption_ai for #AdaptiveIntelligenceChallenge. Exact TDS accuracy {b['exact_statutory_tds_pct']}% -> {d['exact_statutory_tds_pct']}% on {n} unseen invoices.
{hf} {gh}
"""
    with open("SUBMISSION.md", "w", encoding="utf-8") as f:
        f.write(sub)
    print(table, stats, sep="\n")
    print("\nWrote best-checkpoint/README.md and SUBMISSION.md")


if __name__ == "__main__":
    main()
