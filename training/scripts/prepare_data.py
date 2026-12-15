#!/usr/bin/env python3
"""
Step 1: raw 2,750 articles -> cleaned dataset -> dev-30 / eval-45, then integrity checks:
  1. the inputs (raw corpus, GPT-6 references) are the original, unmodified files (SHA-256);
  2. all 45 GPT-6 references verify against the eval-45 text (their sentence indices point at
     the same sentences). If this fails, the references cannot be used and the pipeline stops.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from clean_and_prepare_dataset import clean_dataset  # noqa: E402
from src.references import build_dev_and_eval_subsets, verify_single_reference_entry  # noqa: E402


def sha(p: Path) -> str:
    # Line endings are normalised (CRLF -> LF) so the check is the same on Windows and macOS.
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    P = {k: ROOT / v for k, v in cfg["paths"].items()}
    D = cfg["data"]
    expected = json.loads(P["expected_hashes"].read_text(encoding="utf-8"))
    P["cleaned_dataset"].parent.mkdir(parents=True, exist_ok=True)
    problems = []

    print("[1/3] Cleaning raw dataset ...")
    clean_dataset(P["raw_dataset"], P["cleaned_dataset"], P["pilot_subset"], P["cleaning_report"],
                  min_sentences=int(D["min_sentence_count"]))
    cleaned = json.loads(P["cleaned_dataset"].read_text(encoding="utf-8"))
    print(f"      cleaned articles: {len(cleaned)}, sentences: {sum(len(a['txt']) for a in cleaned)}")

    print("[2/3] Building dev/eval subsets (seed=%d) ..." % cfg["project"]["seed"])
    dev, ev = build_dev_and_eval_subsets(cleaned, dev_size=int(D["dev_subset_size"]),
                                         eval_size=int(D["eval_subset_size"]), seed=int(cfg["project"]["seed"]))
    for obj, key in [(dev, "dev_subset"), (ev, "eval_subset")]:
        with open(P[key], "w", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    print("[3/3] Integrity checks ...")
    result = {}
    # Inputs must be the original, untouched files (raw corpus and GPT-6 references).
    for name, exp_key in [("raw_dataset", "ikon_dataset_raw.json"), ("references", "reference_summaries.json")]:
        ok = sha(P[name]) == expected[exp_key]
        result[name] = "intact" if ok else "MODIFIED"
        print(f"      {name:<16} {result[name]}")
        if not ok:
            problems.append(f"input file {name} has been modified")

    refs = json.loads(P["references"].read_text(encoding="utf-8"))
    ref_list = refs.get("references", refs) if isinstance(refs, dict) else refs
    by_id = {a["article_id"]: a for a in ev}
    n_valid = 0
    for entry in ref_list:
        art = by_id.get(entry.get("article_id"))
        if art is not None and verify_single_reference_entry(entry, art, expected_k=int(cfg["summarization"]["k"]))["is_valid"]:
            n_valid += 1
    result["gpt6_references_valid"] = f"{n_valid}/{len(ev)}"
    print(f"      GPT-6 references valid against new eval-45: {n_valid}/{len(ev)}")
    if n_valid != len(ev):
        problems.append("not all GPT-6 references verify against eval-45")

    (P["cleaned_dataset"].parent / "data_verification.json").write_text(
        json.dumps({"result": result, "problems": problems}, ensure_ascii=False, indent=2), encoding="utf-8")
    if problems:
        print("[FAIL] " + "; ".join(problems))
        sys.exit(1)
    print(f"[PASS] {len(cleaned)} articles, dev-{len(dev)}, eval-{len(ev)}; all GPT-6 references valid.")


if __name__ == "__main__":
    main()
