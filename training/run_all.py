#!/usr/bin/env python3
"""
Runs the whole study end-to-end (Windows, macOS, Linux):

    python run_all.py                 # hyperparameters selected on dev-30 (default)
    python run_all.py --params fixed  # use summarization.fixed_params from config.yaml

Output: runs/<YYYYMMDD_HHMMSS>/ ; the newest run name is written to runs/LATEST.txt.
Any failing step stops the pipeline.
"""
import argparse
import datetime
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def step(title, args, env):
    print(f"\n=== {title} ===", flush=True)
    r = subprocess.run([sys.executable] + args, cwd=ROOT, env=env)
    if r.returncode != 0:
        sys.exit(f"FAILED: {title} (exit {r.returncode}). Stopping.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", choices=["tuned", "fixed"], default="tuned")
    a = ap.parse_args()
    env = dict(os.environ, USE_TF="0", USE_TORCH="1", PYTHONIOENCODING="utf-8")
    run = Path("runs") / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    r = str(run)

    step("1. Data: raw -> cleaned -> dev-30 / eval-45 + integrity checks", ["scripts/prepare_data.py"], env)
    step("2. Experiments: dev-30 hyperparameter selection, 21 methods", ["scripts/run_all_experiments.py", "--params", a.params, "--run-dir", r], env)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (ROOT / run / "pip_freeze.txt").write_text(freeze, encoding="utf-8")
    step("3. ROUGE vs GPT-6 references + paired Wilcoxon / Holm tests", ["scripts/run_rouge_evaluation.py", "--run-dir", r], env)
    step("4. Audit", ["scripts/audit_run.py", "--run-dir", r], env)
    step("5. Summary and table", ["scripts/write_summary.py", "--run-dir", r], env)
    step("6. Figures", ["scripts/generate_figures.py", "--run-dir", r], env)
    (ROOT / "runs" / "LATEST.txt").write_text(run.name + "\n", encoding="utf-8")
    print(f"\nDONE: {run}  (see {run / 'results_summary.md'} and {run / 'figures'})")


if __name__ == "__main__":
    main()
