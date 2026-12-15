#!/usr/bin/env python3
"""Final audit of ONE run directory. Exit code 1 on any failure."""
import argparse
import json
import sys
from pathlib import Path

import yaml  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
NEURAL = ["BERT", "BERT + Position", "BERT + MMR", "BERT + Position + MMR",
          "SBERT", "SBERT + Position", "SBERT + MMR", "SBERT + Position + MMR"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    run = Path(ap.parse_args().run_dir)
    cfg = yaml.safe_load((run / "config_used.yaml").read_text(encoding="utf-8"))
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    raw = json.loads((run / "raw_results.json").read_text(encoding="utf-8"))
    intr = json.loads((run / "intrinsic_metrics.json").read_text(encoding="utf-8"))
    rouge = json.loads((run / "rouge_results.json").read_text(encoding="utf-8"))
    ev = json.loads((ROOT / cfg["paths"]["eval_subset"]).read_text(encoding="utf-8"))
    n_sent = {str(a["article_id"]): len(a["txt"]) for a in ev}
    k = int(cfg["summarization"]["k"])
    fails, notes = [], []

    sel = raw["eval_subset_45_selections"]
    methods = set.union(*[set(v) for v in sel.values()])
    expected_n = 21 if info["use_neural"] else 13
    if len(sel) != 45: fails.append(f"eval articles = {len(sel)} (expected 45)")
    if len(methods) != expected_n: fails.append(f"methods = {len(methods)} (expected {expected_n})")
    if any(set(v) != methods for v in sel.values()): fails.append("method set differs between articles")
    bad = [(aid, m) for aid, v in sel.items() for m, idx in v.items()
           if len(idx) != min(k, n_sent[str(aid)]) or idx != sorted(set(idx)) or not all(0 <= i < n_sent[str(aid)] for i in idx)]
    if bad: fails.append(f"{len(bad)} invalid selections, e.g. {bad[:3]}")
    if set(rouge["aggregated_rouge_by_method"]) != methods: fails.append("ROUGE method set != selection method set")
    acc = intr["accounting"]
    notes.append(f"accounting: {acc}")

    if info["use_neural"]:
        for key in ("mongolian_bert", "mongolian_sbert"):
            st = intr["neural_models_status"][key]
            if st.get("status") != "ok": fails.append(f"{key} status: {st.get('status')}")
            notes.append(f"{key}: tokenizer={st.get('tokenizer_class')} fast={st.get('tokenizer_is_fast')} "
                         f"device={st.get('device')} cached={st.get('cached')} runtime={st.get('runtime_sec')}s")
        bert = intr["neural_models_status"]["mongolian_bert"]
        if bert.get("tokenizer_is_fast") != bool(cfg["models"]["mongolian_bert"]["use_fast_tokenizer"]):
            fails.append("BERT tokenizer type differs from config")
        if not set(NEURAL) <= methods: fails.append("neural methods missing")
    else:
        notes.append("WARNING: --no-neural debug run; NOT a final result")

    hp = json.loads((run / "applied_hyperparameters.json").read_text(encoding="utf-8"))
    notes.append(f"applied hyperparameters ({hp['params_mode']}): tau={hp['lexrank_threshold_tau']} "
                 f"alpha={hp['position_alpha']} lambda={hp['mmr_lambda']} idf={hp['tfidf_idf_mode']}")

    report = {"run": run.name, "pass": not fails, "failures": fails, "notes": notes}
    (run / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for n in notes: print("  " + n)
    if fails:
        print("[FAIL] " + " | ".join(fails)); sys.exit(1)
    print(f"[PASS] {len(sel)} articles x {len(methods)} methods, selections valid, ROUGE consistent")


if __name__ == "__main__":
    main()
