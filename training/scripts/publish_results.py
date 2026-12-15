#!/usr/bin/env python3
"""
Copy one run (default: the one in runs/LATEST.txt) into results/ — the version-controlled copy of
the final results. runs/ itself is not committed. Large files are not involved (no caches).
    python scripts/publish_results.py [--run runs/<ts>]
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--run")
a = ap.parse_args()
run = Path(a.run) if a.run else ROOT / "runs" / (ROOT / "runs" / "LATEST.txt").read_text(encoding="utf-8").strip()
if not (run / "audit.json").exists():
    raise SystemExit(f"{run} is not a completed run (no audit.json).")
# Do not publish files that contain this computer's absolute paths (user name etc.).
home = str(Path.home())
leaks = [f.name for f in run.rglob("*") if f.is_file() and f.suffix in {".json", ".log", ".md", ".txt", ".yaml", ".csv"}
         and (home in f.read_text(encoding="utf-8", errors="ignore") or home.replace("\\", "\\\\") in f.read_text(encoding="utf-8", errors="ignore"))]
if leaks:
    raise SystemExit(f"Refusing to publish: local paths found in {leaks}. Re-run with the current code.")
dst = ROOT / "results"
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(run, dst)
(dst / "SOURCE_RUN.txt").write_text(run.name + "\n", encoding="utf-8")
print(f"[OK] {run.name} -> results/")
