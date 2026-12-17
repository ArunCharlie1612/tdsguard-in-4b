# TDSGuard-IN

Offline FY 2026-27 Indian TDS auditor. A Qwen3.5 LoRA (the submitted run uses Qwen3.5-2B, trained with Adaption
AutoScientist) extracts a strict
7-key JSON from vendor invoices / AP messages; a deterministic engine ([tds_engine.py](tds_engine.py)) grounds the
extraction in the source text and computes the Income-tax Act 2025 s.393 section, payment code, rate and TDS.
(The repository keeps its original name, `tdsguard-in-4b`; the base model is selectable with `--model` / `--base-model`.)

> Research prototype for AP triage, not tax advice. Data is synthetic. Statutory tables must be verified against
> official sources before real use.

## Files
| File | Purpose |
|---|---|
| `tds_engine.py` | Rules engine, schema validator, Grounding Guard, blueprint prompt |
| `build_dataset.py` | 1,200 train seeds, 200-row Adaption seed subset, 200 disjoint holdout cases (free, local, deterministic) |
| `adaption_pipeline.py` | `estimate` -> `expand` -> `gate` -> `train` -> `wait` (credit-safe, resumable) |
| `eval_kaggle.py` | Base vs adapted evaluation on the holdout (`base`, `adapted`, `compare`) |
| `kaggle_eval.ipynb` | Ready-to-run Kaggle notebook around `eval_kaggle.py` |
| `make_report.py` | Renders model card + submission text from measured results |
| `publish.py` | Pushes adapter + dataset to Hugging Face and Kaggle Models |
| `preflight.py` | Checks environment, data and credentials, with the fix for anything missing |

## Setup
```bash
python3 -m venv .venv          # or: uv venv --seed --python 3.13 .venv
source .venv/bin/activate
pip install -r requirements.txt
python build_dataset.py        # only if data/ is missing
python preflight.py
```

## Reproduce
```bash
export ADAPTION_API_KEY=...
python adaption_pipeline.py estimate --similar-rows 600   # free: credit quote
python adaption_pipeline.py expand   --similar-rows 600   # spends credits
python adaption_pipeline.py gate                          # local quality gate + decontamination
python adaption_pipeline.py train                         # upload + launch AutoScientist
python adaption_pipeline.py wait                          # progress, then downloads best-checkpoint/
```
Evaluation (Kaggle GPU notebook, see `kaggle_eval.ipynb`; the same commands work anywhere with `requirements-eval.txt`):
```bash
python eval_kaggle.py base
python eval_kaggle.py adapted --adapter ./best-checkpoint
python eval_kaggle.py compare
```
Then `python make_report.py --hf-user ... --kaggle-user ... --github-user ...` and `python publish.py --hf-user ... --kaggle-user ...`.

The holdout (`data/holdout_eval.jsonl`) uses vendors and document templates never used in training and is never
uploaded to Adaption. Adaption-expanded rows are kept only if they pass schema, grounding, label-consistency and
8-gram holdout-decontamination checks; verified seed rows always take precedence.

## Status (17 Dec 2026, submission time)
Done: deterministic FY 2026-27 rules engine and Grounding Guard; 1,200 verified seed rows and a 200-row disjoint
holdout; Adaption Adaptive Data + Blueprint + Expand (600 generated rows, 318 passed the deterministic quality gate);
1,517-row training set uploaded to Adaption.

In progress: Adaption AutoScientist fine-tuning of Qwen/Qwen3.5-2B (LoRA, 2 iterations, no extra augmentation) on that
set. Evaluation numbers are deliberately not reported until the base-vs-adapted holdout run has actually been done.

## Results
Generated from `summary_*.json` and `predictions_*.jsonl` by `make_report.py` (see `SUBMISSION.md` and the model card).
