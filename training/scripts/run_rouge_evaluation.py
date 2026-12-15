#!/usr/bin/env python3
"""
Step 6: ROUGE-1, ROUGE-2, ROUGE-L Evaluation & Statistical Comparison Pipeline.
Strictly verifies `data/reference_summaries.json` first (ensuring all reference sentences
exist verbatim in the source article and indices match), then evaluates all 21 summarization
methods against the verified extractive reference summaries under:
  1. Primary: Raw Cyrillic Word Tokenization (case-insensitive word tokens)
  2. Secondary: Morphologically Normalized Mongolian Tokenization (stem overlap)
Computes Mean, SD, Median, Min, Max, 95% Bootstrap CI, and Paired Wilcoxon + Holm tests,
and outputs `results/rouge_results.json` and `results/comparison_tables.csv`.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import evaluate_rouge_pair
from src.statistical_analysis import (
    apply_holm_bonferroni,
    paired_statistical_comparison,
    summarize_distribution,
)
from src.references import verify_single_reference_entry


def run_rouge_evaluation(
    eval_articles: List[Dict[str, Any]],
    references_payload: Dict[str, Any],
    raw_results_payload: Dict[str, Any],
    intrinsic_payload: Dict[str, Any],
    output_json_path: Path,
    output_csv_path: Path,
) -> Dict[str, Any]:
    art_by_id = {int(a["article_id"]): a for a in eval_articles}
    selections_by_id = {
        int(k): v for k, v in raw_results_payload.get("eval_subset_45_selections", {}).items()
    }

    # Verify every reference entry before computing ROUGE
    valid_refs: Dict[int, List[str]] = {}
    verification_log: List[Dict[str, Any]] = []
    for ref_item in references_payload.get("references", []):
        aid = int(ref_item.get("article_id", -1))
        if aid not in art_by_id:
            continue
        v_check = verify_single_reference_entry(ref_item, art_by_id[aid], expected_k=3)
        verification_log.append(v_check)
        if v_check["is_valid"]:
            valid_refs[aid] = v_check["reference_summary"]

    if not valid_refs:
        raise RuntimeError(
            "No valid verified reference summaries found in reference_summaries.json. "
            "Check data/references/reference_summaries.json."
        )

    # Determine available methods from selections
    sample_aid = next(iter(valid_refs.keys()))
    if sample_aid not in selections_by_id:
        raise RuntimeError(f"No predictions for reference article {sample_aid}")
    methods = list(selections_by_id[sample_aid].keys())
    if not methods:
        raise RuntimeError("No summarization methods found")
    # Every verified article must have all methods, otherwise averages use unequal samples.
    for aid in valid_refs:
        missing = set(methods) - set(selections_by_id.get(aid, {}))
        extra = set(selections_by_id.get(aid, {})) - set(methods)
        if missing or extra:
            raise RuntimeError(f"Inconsistent method set for article {aid}: missing={sorted(missing)}, extra={sorted(extra)}")

    per_method_raw: Dict[str, Dict[str, List[float]]] = {
        m: {
            "r1_p": [], "r1_r": [], "r1_f1": [],
            "r2_p": [], "r2_r": [], "r2_f1": [],
            "rl_p": [], "rl_r": [], "rl_f1": [],
        }
        for m in methods
    }
    per_method_norm: Dict[str, Dict[str, List[float]]] = {
        m: {"r1_f1": [], "r2_f1": [], "rl_f1": []} for m in methods
    }

    for aid, ref_sents in sorted(valid_refs.items()):
        art = art_by_id[aid]
        sents = art.get("txt", [])
        sels = selections_by_id.get(aid, {})
        for m in methods:
            if m not in sels:
                continue
            pred_sents = [sents[i] for i in sels[m] if 0 <= i < len(sents)]
            r_raw = evaluate_rouge_pair(pred_sents, ref_sents, normalized=False)
            r_norm = evaluate_rouge_pair(pred_sents, ref_sents, normalized=True)

            per_method_raw[m]["r1_p"].append(r_raw["rouge1"]["precision"])
            per_method_raw[m]["r1_r"].append(r_raw["rouge1"]["recall"])
            per_method_raw[m]["r1_f1"].append(r_raw["rouge1"]["f1"])

            per_method_raw[m]["r2_p"].append(r_raw["rouge2"]["precision"])
            per_method_raw[m]["r2_r"].append(r_raw["rouge2"]["recall"])
            per_method_raw[m]["r2_f1"].append(r_raw["rouge2"]["f1"])

            per_method_raw[m]["rl_p"].append(r_raw["rougeL"]["precision"])
            per_method_raw[m]["rl_r"].append(r_raw["rougeL"]["recall"])
            per_method_raw[m]["rl_f1"].append(r_raw["rougeL"]["f1"])

            per_method_norm[m]["r1_f1"].append(r_norm["rouge1"]["f1"])
            per_method_norm[m]["r2_f1"].append(r_norm["rouge2"]["f1"])
            per_method_norm[m]["rl_f1"].append(r_norm["rougeL"]["f1"])

    aggregated_rouge = {}
    for m in methods:
        raw_d = per_method_raw[m]
        norm_d = per_method_norm[m]
        aggregated_rouge[m] = {
            "rouge1_precision": round(float(np.mean(raw_d["r1_p"])), 4),
            "rouge1_recall": round(float(np.mean(raw_d["r1_r"])), 4),
            "rouge1_f1": summarize_distribution(raw_d["r1_f1"]),
            "rouge2_precision": round(float(np.mean(raw_d["r2_p"])), 4),
            "rouge2_recall": round(float(np.mean(raw_d["r2_r"])), 4),
            "rouge2_f1": summarize_distribution(raw_d["r2_f1"]),
            "rougeL_precision": round(float(np.mean(raw_d["rl_p"])), 4),
            "rougeL_recall": round(float(np.mean(raw_d["rl_r"])), 4),
            "rougeL_f1": summarize_distribution(raw_d["rl_f1"]),
            "normalized_morph_rouge1_f1": round(float(np.mean(norm_d["r1_f1"])), 4),
            "normalized_morph_rouge2_f1": round(float(np.mean(norm_d["r2_f1"])), 4),
            "normalized_morph_rougeL_f1": round(float(np.mean(norm_d["rl_f1"])), 4),
        }

    # Paired Wilcoxon tests on ROUGE-L F1 for Position and MMR additions
    paired_rouge_tests = []
    for base_m in ["TF-IDF", "TextRank", "LexRank", "BERT", "SBERT"]:
        for suffix_m in [f"{base_m} + Position", f"{base_m} + MMR", f"{base_m} + Position + MMR"]:
            if base_m in per_method_raw and suffix_m in per_method_raw:
                comp = paired_statistical_comparison(
                    per_method_raw[base_m]["rl_f1"],
                    per_method_raw[suffix_m]["rl_f1"],
                )
                comp["comparison"] = f"{suffix_m} vs {base_m} (ROUGE-L F1)"
                comp["method_a"] = base_m
                comp["method_b"] = suffix_m
                paired_rouge_tests.append(comp)
    paired_rouge_tests = apply_holm_bonferroni(paired_rouge_tests)

    out_payload = {
        "evaluation_metadata": {
            "reference_metadata": references_payload.get("metadata", {}),
            "verified_valid_articles_count": len(valid_refs),
            "tokenization_primary": "Raw Cyrillic word tokenization ([А-ЯЁӨҮа-яёөүA-Za-z0-9]+, lowercase)",
            "tokenization_secondary": "Morphologically normalized Mongolian stems (safe suffix stripping)",
            "summary_length_k": 3,
        },
        "aggregated_rouge_by_method": aggregated_rouge,
        "paired_wilcoxon_rougeL_tests": paired_rouge_tests,
        "verification_audit": verification_log,
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)

    # Export consolidated CSV table combining ROUGE + Intrinsic metrics
    intr_full = intrinsic_payload.get("full_corpus_2400_tfidf_space", {})
    with open(output_csv_path, "w", encoding="utf-8-sig", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow([
            "Method",
            "ROUGE-1_F1", "ROUGE-1_CI95",
            "ROUGE-2_F1", "ROUGE-2_CI95",
            "ROUGE-L_F1", "ROUGE-L_CI95",
            "Coverage_2400", "TitleSim_2400", "Redundancy_2400", "Coherence_2400",
            "OrderCont_2400", "RelPos_2400", "Lead3_Overlap_2400", "Runtime_Sec",
        ])
        for m in methods:
            rg = aggregated_rouge[m]
            inf = intr_full.get(m, {})
            writer.writerow([
                m,
                rg["rouge1_f1"]["mean"], f"[{rg['rouge1_f1']['ci95_low']}, {rg['rouge1_f1']['ci95_high']}]",
                rg["rouge2_f1"]["mean"], f"[{rg['rouge2_f1']['ci95_low']}, {rg['rouge2_f1']['ci95_high']}]",
                rg["rougeL_f1"]["mean"], f"[{rg['rougeL_f1']['ci95_low']}, {rg['rougeL_f1']['ci95_high']}]",
                inf.get("coverage", ""), inf.get("title_sim", ""), inf.get("redundancy", ""),
                inf.get("coherence", ""), inf.get("order_continuity", ""),
                inf.get("mean_rel_pos", ""), inf.get("lead3_overlap", ""), inf.get("runtime_sec", ""),
            ])

    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="ROUGE evaluation of one run against the GPT-6 silver references.")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--eval-subset", type=str, default=str(PROJECT_ROOT / "data/processed/evaluation_articles.json"))
    parser.add_argument("--references", type=str, default=str(PROJECT_ROOT / "data/references/reference_summaries.json"))
    args = parser.parse_args()
    run = Path(args.run_dir)

    ref_path = Path(args.references)
    if not ref_path.exists():
        print(f"[ERROR] Reference file '{ref_path}' not found. The GPT-6 references are a fixed input and are not regenerated.")
        sys.exit(1)

    with open(args.eval_subset, "r", encoding="utf-8") as f:
        eval_articles = json.load(f)
    with open(ref_path, "r", encoding="utf-8") as f:
        references_payload = json.load(f)
    with open(run / "raw_results.json", "r", encoding="utf-8") as f:
        raw_results_payload = json.load(f)
    with open(run / "intrinsic_metrics.json", "r", encoding="utf-8") as f:
        intrinsic_payload = json.load(f)

    res = run_rouge_evaluation(
        eval_articles,
        references_payload,
        raw_results_payload,
        intrinsic_payload,
        run / "rouge_results.json",
        run / "comparison_tables.csv",
    )
    print(f"[OK] Evaluated ROUGE on {res['evaluation_metadata']['verified_valid_articles_count']} verified articles.")
    for m, d in res["aggregated_rouge_by_method"].items():
        print(
            f"  {m:<26} | R1-F1: {d['rouge1_f1']['mean']:.4f} | "
            f"R2-F1: {d['rouge2_f1']['mean']:.4f} | RL-F1: {d['rougeL_f1']['mean']:.4f}"
        )


if __name__ == "__main__":
    main()
