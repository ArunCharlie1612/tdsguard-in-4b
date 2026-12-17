"""Publish the adapter + dataset to Hugging Face and the adapter to Kaggle Models.

    export HF_TOKEN=hf_...         # huggingface.co/settings/tokens (type: Write)
    export KAGGLE_API_TOKEN=...    # Kaggle -> Settings -> API -> Create New Token (or put ~/.kaggle/kaggle.json)
    python publish.py --hf-user NAME --kaggle-user NAME [--skip-hf] [--skip-kaggle]

Run make_report.py first so best-checkpoint/README.md (the model card) exists.
"""
import argparse
import glob
import os
import shutil
import sys
import tempfile

DATASET_CARD = """---
license: apache-2.0
language: [en, hi]
tags: [india, tds, income-tax-act-2025, synthetic]
---
# TDSGuard-IN FY 2026-27 (synthetic)

Synthetic English/Hinglish Indian vendor invoices and AP messages labelled with a strict 7-key JSON
(payment_category, pan, base_amount_inr, gst_amount_inr, prior_fy_paid_inr, ldc_rate_pct, evidence_quote).

- `seeds_train.jsonl`: 1,200 verified training seeds. `seeds_adapt_200.jsonl`: the subset sent to Adaption.
- `adaption_expanded.jsonl`: raw Adaption Adaptive Data + Expand output; `final_verified_sft.jsonl`: gated SFT set.
- `holdout_eval.jsonl`: 200 frozen held-out cases (disjoint vendors and document templates), never sent to Adaption.
- `results/`: base vs adapted predictions and summaries. Code: `tds_engine.py`, `build_dataset.py`.

Research prototype, not tax advice. All data is synthetic.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-user", required=True)
    ap.add_argument("--kaggle-user", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--skip-kaggle", action="store_true")
    a = ap.parse_args()

    size = a.base_model.rsplit("-", 1)[-1].lower()
    name = f"tdsguard-in-{size}"
    if not os.path.exists("best-checkpoint/README.md") or not os.path.exists("best-checkpoint/adapter_config.json"):
        sys.exit("best-checkpoint/ must contain the extracted adapter and README.md (run make_report.py first).")

    if not a.skip_hf:
        from huggingface_hub import HfApi

        api = HfApi()
        try:
            who = api.whoami()["name"]
        except Exception:
            sys.exit("Not logged in to Hugging Face. Run: export HF_TOKEN=hf_... (a Write token) and retry.")
        if who != a.hf_user:
            print(f"WARNING: logged in as '{who}' but --hf-user is '{a.hf_user}'.")
        model_repo, data_repo = f"{a.hf_user}/{name}-lora", f"{a.hf_user}/tdsguard-in-fy26-27-data"
        api.create_repo(model_repo, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path="best-checkpoint", repo_id=model_repo, repo_type="model")

        with tempfile.TemporaryDirectory() as tmp:
            # adaption_state.json holds internal ids only, so it is left out
            shutil.copytree("data", os.path.join(tmp, "data"), ignore=shutil.ignore_patterns("adaption_state.json"))
            for f in ("tds_engine.py", "build_dataset.py"):
                shutil.copy(f, tmp)
            os.makedirs(os.path.join(tmp, "results"))
            for f in glob.glob("predictions_*.jsonl") + glob.glob("summary_*.json") + glob.glob("comparison*.json"):
                shutil.copy(f, os.path.join(tmp, "results"))
            with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as f:
                f.write(DATASET_CARD)
            api.create_repo(data_repo, repo_type="dataset", exist_ok=True)
            api.upload_folder(folder_path=tmp, repo_id=data_repo, repo_type="dataset")
        print("Hugging Face model  :", f"https://huggingface.co/{model_repo}")
        print("Hugging Face dataset:", f"https://huggingface.co/datasets/{data_repo}")

    if not a.skip_kaggle:
        import kagglehub

        kagglehub.model_upload(
            handle=f"{a.kaggle_user}/{name}/transformers/lora-v1",
            local_model_dir="best-checkpoint",
            license_name="Apache 2.0",
            version_notes="FY 2026-27 Indian TDS / Income-tax Act 2025 s.393 LoRA adapter trained with Adaption AutoScientist",
        )
        print("Kaggle model:", f"https://www.kaggle.com/models/{a.kaggle_user}/{name}")
    print("\nNext: open each page while logged out (incognito) and confirm it is public.")


if __name__ == "__main__":
    main()
