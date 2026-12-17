"""Publish the adapter + dataset to Hugging Face and the adapter to Kaggle Models.

    python publish.py --hf-user NAME --kaggle-user NAME [--skip-hf] [--skip-kaggle]

Not logged in? It asks for your Hugging Face Write token and your Kaggle API token (hidden input).
(Non-interactive alternative: export HF_TOKEN=hf_... and KAGGLE_API_TOKEN=...)
Run make_report.py first so best-checkpoint/README.md (the model card) exists.
"""
import argparse
import getpass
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

- `seeds_train.jsonl`: 1,200 verified seed rows (1,199 unique prompts). `seeds_adapt_200.jsonl`: the subset sent to Adaption.
- `adaption_expanded.jsonl`: raw Adaption Adaptive Data + Expand output (600 generated rows).
- `final_verified_sft.jsonl`: the gated training set (verified seeds plus the Expand rows that passed the quality gate).
- `holdout_eval.jsonl`: 200 frozen held-out cases (disjoint vendors and document templates), never sent to Adaption.
- `results/`: base vs adapted predictions and summaries. Code: `tds_engine.py`, `build_dataset.py`.

Research prototype, not tax advice. All data is synthetic.
"""


def why(e: Exception) -> str:
    text = str(e)
    if "401" in text or "nauthorized" in text or "nvalid" in text:
        return "the token was rejected (wrong or expired token)"
    if "403" in text or "orbidden" in text:
        return "permission denied (Hugging Face needs a Write token; Kaggle needs a verified phone number and a fresh token)"
    return f"{type(e).__name__}: {text[:200]}"


def publish_hf(a, name: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        who = api.whoami()["name"]
    except Exception:
        if not sys.stdin.isatty():
            sys.exit("Not logged in to Hugging Face. Run: export HF_TOKEN=hf_... (a Write token) and retry.")
        from huggingface_hub import login

        try:
            login(token=getpass.getpass("Paste your Hugging Face Write token (input is hidden): ").strip())
            who = api.whoami()["name"]
        except Exception as e:
            sys.exit(f"Hugging Face login failed: {why(e)}. Create a Write token at huggingface.co/settings/tokens "
                     "and run this command again.")
    if who != a.hf_user:
        print(f"WARNING: logged in as '{who}' but --hf-user is '{a.hf_user}'.")
    model_repo, data_repo = f"{a.hf_user}/{name}-lora", f"{a.hf_user}/tdsguard-in-fy26-27-data"
    try:
        if not a.data_only:
            api.create_repo(model_repo, repo_type="model", exist_ok=True)
            api.upload_folder(folder_path="best-checkpoint", repo_id=model_repo, repo_type="model")

        with tempfile.TemporaryDirectory() as tmp:
            # adaption_state.json holds internal ids only, so it is left out
            shutil.copytree("data", os.path.join(tmp, "data"), ignore=shutil.ignore_patterns("adaption_state.json"))
            for f in ("tds_engine.py", "build_dataset.py", "adaption_pipeline.py", "eval_kaggle.py"):
                shutil.copy(f, tmp)
            results = glob.glob("predictions_*.jsonl") + glob.glob("summary_*.json") + glob.glob("comparison*.json")
            results = [f for f in results if "_smoke" not in f]
            if results:
                os.makedirs(os.path.join(tmp, "results"))
                for f in results:
                    shutil.copy(f, os.path.join(tmp, "results"))
            card = DATASET_CARD if results else DATASET_CARD.replace(
                "- `results/`: base vs adapted predictions and summaries. Code: `tds_engine.py`, `build_dataset.py`.",
                "- Code: `tds_engine.py` (rules engine + Grounding Guard), `build_dataset.py`, `adaption_pipeline.py`, "
                "`eval_kaggle.py`.\n- Status: the LoRA adapter is being trained with Adaption AutoScientist "
                f"({a.base_model}); evaluation results will be added here when available.")
            with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as f:
                f.write(card)
            api.create_repo(data_repo, repo_type="dataset", exist_ok=True)
            api.upload_folder(folder_path=tmp, repo_id=data_repo, repo_type="dataset")
    except Exception as e:
        sys.exit(f"Hugging Face upload failed: {why(e)}. Fallback: create the repo on huggingface.co (New -> Dataset) "
                 "and drag the files from data/ into it.")
    if not a.data_only:
        print("Hugging Face model  :", f"https://huggingface.co/{model_repo}")
    print("Hugging Face dataset:", f"https://huggingface.co/datasets/{data_repo}")


def publish_kaggle(a, name: str) -> None:
    import kagglehub
    from kagglehub.config import get_kaggle_credentials

    try:
        if get_kaggle_credentials() is None:
            if not sys.stdin.isatty():
                sys.exit("No Kaggle credentials. Set KAGGLE_API_TOKEN (Kaggle -> Settings -> API) and retry.")
            kagglehub.login()  # asks for the API token with hidden input
        kagglehub.model_upload(
            handle=f"{a.kaggle_user}/{name}/transformers/lora-v1",
            local_model_dir="best-checkpoint",
            license_name="Apache 2.0",
            version_notes="FY 2026-27 Indian TDS / Income-tax Act 2025 s.393 LoRA adapter trained with Adaption AutoScientist",
        )
    except Exception as e:
        sys.exit(f"Kaggle upload failed: {why(e)}. Fallback: Kaggle -> Models -> New Model, then upload the files in "
                 "best-checkpoint/ (framework Transformers, variation lora-v1, license Apache 2.0).")
    print("Kaggle model:", f"https://www.kaggle.com/models/{a.kaggle_user}/{name}")
    print("NOTE: new Kaggle models start PRIVATE. Open that page -> Edit/Settings -> set visibility to Public.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-user", default="aruncharlie1612")
    ap.add_argument("--kaggle-user", default="aruncharlie1612")
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--skip-kaggle", action="store_true")
    ap.add_argument("--data-only", action="store_true",
                    help="publish only the Hugging Face dataset repo (data + code); no adapter needed")
    a = ap.parse_args()

    size = a.base_model.rsplit("-", 1)[-1].lower()
    name = f"tdsguard-in-{size}"
    if a.data_only:
        publish_hf(a, name)
        return
    if not os.path.exists("best-checkpoint/README.md") or not os.path.exists("best-checkpoint/adapter_config.json"):
        sys.exit("best-checkpoint/ must contain the extracted adapter and README.md (run make_report.py first).")

    if not a.skip_hf:
        publish_hf(a, name)
    if not a.skip_kaggle:
        publish_kaggle(a, name)
    print("\nNext: open each page while logged out (incognito) and confirm it is public.")


if __name__ == "__main__":
    main()
