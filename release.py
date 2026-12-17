"""One-command release: model card + submission text -> Hugging Face + Kaggle upload -> git push.

    python release.py

Run it AFTER the Kaggle evaluation outputs (summary_*.json, predictions_*.jsonl) are in this folder and
best-checkpoint/ holds the adapter. It asks for the optional Visualize and notebook links, then runs
make_report.py, publish.py (which asks for your Hugging Face and Kaggle tokens, hidden) and git push.
"""
import argparse
import os
import subprocess
import sys

NEEDED = ["best-checkpoint/adapter_config.json", "summary_base.json", "summary_adapted.json",
          "predictions_base.jsonl", "predictions_adapted.jsonl"]


def run(cmd, must_succeed=True):
    print("\n$", " ".join(cmd), flush=True)
    code = subprocess.run(cmd).returncode
    if code and must_succeed:
        sys.exit(f"\nStopped: '{' '.join(cmd[:3])}' failed (see the message above). Fix it, then run: python release.py")
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-user", default="aruncharlie1612")
    ap.add_argument("--kaggle-user", default="aruncharlie1612")
    ap.add_argument("--github-user", default="ArunCharlie1612")
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--adaptive-gain", default="-12.0%", help="Adaptive Data gain shown in the Adaption app ('' to omit)")
    ap.add_argument("--viz-url")
    ap.add_argument("--kaggle-notebook-url")
    ap.add_argument("--skip-publish", action="store_true", help="only build SUBMISSION.md and the model card")
    ap.add_argument("--no-push", action="store_true", help="do not commit/push to GitHub")
    a = ap.parse_args()

    missing = [f for f in NEEDED if not os.path.exists(f)]
    if missing:
        sys.exit("Not ready yet. Missing: " + ", ".join(missing) +
                 "\n(training must finish and the Kaggle run's output files must be downloaded into this folder)")
    viz = a.viz_url if a.viz_url is not None else input("Adaption Visualize collection link (Enter to skip): ").strip()
    nb = (a.kaggle_notebook_url if a.kaggle_notebook_url is not None
          else input("Public Kaggle notebook link (Enter to skip): ").strip())

    report = [sys.executable, "make_report.py", "--hf-user", a.hf_user, "--kaggle-user", a.kaggle_user,
              "--github-user", a.github_user, "--base-model", a.base_model, f"--adaptive-gain={a.adaptive_gain}"]
    if viz:
        report += ["--viz-url", viz]
    if nb:
        report += ["--kaggle-notebook-url", nb]
    run(report)
    if not a.skip_publish:
        run([sys.executable, "publish.py", "--hf-user", a.hf_user, "--kaggle-user", a.kaggle_user,
             "--base-model", a.base_model])
    if not a.no_push:
        run(["git", "add", "-A"])
        run(["git", "commit", "-m", "Add evaluation results, model card and submission text",
             "-m", "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"], must_succeed=False)
        run(["git", "push", "-u", "origin", "main"])

    size = a.base_model.rsplit("-", 1)[-1].lower()
    print("\n=== RELEASE DONE. Values for the HackCulture form ===")
    print(f"GitHub        : https://github.com/{a.github_user}/tdsguard-in-4b")
    print(f"Kaggle (model): https://www.kaggle.com/models/{a.kaggle_user}/tdsguard-in-{size}   <- set it to PUBLIC")
    print(f"Hugging Face  : https://huggingface.co/{a.hf_user}/tdsguard-in-{size}-lora")
    print(f"Additional URL: {viz or nb or '(Visualize collection or public notebook link)'}")
    print("LinkedIn / X text, title and description: open SUBMISSION.md")


if __name__ == "__main__":
    main()
