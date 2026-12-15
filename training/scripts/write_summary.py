#!/usr/bin/env python3
"""
results_summary.md (Mongolian) + results_table.csv for ONE run. All numbers from the run's JSON.
  python scripts/write_summary.py --run-dir runs/<ts>
"""
import argparse, csv, json
from pathlib import Path

FAM = ["TF-IDF", "TextRank", "LexRank", "BERT", "SBERT"]
VAR = ["", " + Position", " + MMR", " + Position + MMR"]

# Selection rules exactly as implemented in run_dev_hyperparameter_tuning.
RULES = {
    "tfidf_idf_regime_comparison": ("TF-IDF IDF горим", "coverage + title_sim",
                                    lambda r: r["coverage"] + r["title_sim"]),
    "lexrank_threshold_tau_tuning": ("LexRank босго τ", "coverage − redundancy",
                                     lambda r: r["coverage"] - r["redundancy"]),
    "position_bonus_alpha_tuning": ("Байрлалын жин α (TextRank дээр)", "coverage + title_sim − 0.1·redundancy",
                                    lambda r: r["coverage"] + r["title_sim"] - 0.1 * r["redundancy"]),
    "mmr_lambda_tuning": ("MMR λ (TextRank дээр)", "coverage + title_sim + 1.2·order_continuity − 0.15·redundancy",
                          lambda r: r["coverage"] + r["title_sim"] + 1.2 * r["order_continuity"] - 0.15 * r["redundancy"]),
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True)
    run = Path(ap.parse_args().run_dir)
    J = lambda n: json.loads((run / n).read_text(encoding="utf-8"))
    R, I, D, HP, INFO = J("rouge_results.json"), J("intrinsic_metrics.json"), J("dev_tuning.json"), J("applied_hyperparameters.json"), J("run_info.json")
    agg = R["aggregated_rouge_by_method"]; full = I["full_corpus_2400_tfidf_space"]; acc = I["accounting"]
    tests = R["paired_wilcoxon_rougeL_tests"]
    methods = ["Lead-3"] + [f + v for f in FAM for v in VAR]
    rl = lambda m: agg[m]["rougeL_f1"]["mean"]
    rank = {m: i + 1 for i, m in enumerate(sorted(methods, key=lambda m: -rl(m)))}
    L = []
    L += [f"# Үр дүнгийн хураангуй — `{run.name}`", "",
          f"Горим: **{HP['params_mode']}** · k = {HP['k']} өгүүлбэр · ажилласан: {INFO['started']} · "
          f"төхөөрөмж: {I['neural_models_status'].get('mongolian_bert', {}).get('device', '-')}", "",
          "## 1. Өгөгдөл", "",
          f"- Түүхий корпус: {acc.get('raw_corpus_total_articles')} мэдээ → цэвэрлэгээгээр {acc.get('excluded_during_cleaning')} хасагдсан → **{acc['evaluated_articles']} мэдээ, {acc['total_sentences_evaluated']:,} өгүүлбэр**",
          f"- Яг 3 өгүүлбэртэй (сонголт хийгдэхгүй) мэдээ: {acc.get('trivial_articles_n_eq_3')}; 4+ өгүүлбэртэй: {acc.get('non_trivial_articles_n_ge_4')}",
          f"- Hyperparameter сонгох багц: dev-30; үнэлгээний багц: eval-45 (dev-тэй давхцахгүй, seed=42)",
          f"- Жишиг хураангуй: GPT-6-ийн 45 extractive silver reference (хүний gold биш)", "",
          "## 2. Hyperparameter-ийн сонголт (dev-30)", "",
          "Утга бүрийг dev-30 дээр туршиж, доорх шалгуурын оноо хамгийн өндөр утгыг сонгосон. Шалгуурууд нь TF-IDF орон зайн "
          "intrinsic хэмжүүрүүдийн жинлэсэн нийлбэр бөгөөд ROUGE болон eval-45-ыг ашиглаагүй. Шалгуурын жингүүдийг гараар тогтоосон.", ""]
    for key, (name, rule, fn) in RULES.items():
        rows = D[key]; best = max(rows, key=lambda k: fn(rows[k]))
        L += [f"**{name}** — шалгуур: `{rule}`", "", "| утга | coverage | title_sim | redundancy | order_cont. | оноо | |", "|---|---|---|---|---|---|---|"]
        for k, r in rows.items():
            L.append(f"| {k} | {r['coverage']:.4f} | {r['title_sim']:.4f} | {r['redundancy']:.4f} | {r['order_continuity']:.4f} | {fn(r):.4f} | {'✔ сонгосон' if k == best else ''} |")
        L.append("")
    L += [f"**Хэрэглэсэн утгууд:** IDF = {HP['tfidf_idf_mode']}, τ = {HP['lexrank_threshold_tau']}, α = {HP['position_alpha']}, λ = {HP['mmr_lambda']}. "
          "TextRank, LexRank-ийн damping = 0.85 (тогтмол).", "",
          "## 3. ROUGE (eval-45, GPT-6 жишигтэй)", "",
          "| байр | арга | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-L 95% CI |", "|---|---|---|---|---|---|"]
    for m in sorted(methods, key=lambda m: -rl(m)):
        a = agg[m]
        L.append(f"| {rank[m]} | {m} | {a['rouge1_f1']['mean']:.4f} | {a['rouge2_f1']['mean']:.4f} | {rl(m):.4f} | "
                 f"[{a['rougeL_f1']['ci95_low']:.3f}, {a['rougeL_f1']['ci95_high']:.3f}] |")
    L += ["", "## 4. Сайжруулалтын нөлөө (ROUGE-L, хосолсон Wilcoxon, Holm залруулга, n=45)", "",
          "| харьцуулалт | ΔROUGE-L | 95% CI | Holm p | ач холбогдолтой |", "|---|---|---|---|---|"]
    for t in tests:
        L.append(f"| {t['method_b']} vs {t['method_a']} | {t['mean_diff_b_minus_a']:+.4f} | [{t['diff_ci95_low']:+.3f}, {t['diff_ci95_high']:+.3f}] | "
                 f"{t['p_value_holm']:.4g} | {'тийм' if t['p_value_holm'] < 0.05 else 'үгүй'} |")
    L += ["", f"## 5. Intrinsic хэмжүүр ({acc['evaluated_articles']} мэдээ, TF-IDF орон зай — proxy хэмжүүр)", "",
          "| арга | coverage | title_sim | redundancy | order_cont. |", "|---|---|---|---|---|"]
    for m in methods:
        r = full[m]; L.append(f"| {m} | {r['coverage']:.4f} | {r['title_sim']:.4f} | {r['redundancy']:.4f} | {r['order_continuity']:.4f} |")
    L += ["", "## 6. Neural загварын embedding зардал", "", "| загвар | tokenizer | хэмжээс | хугацаа (с) | өгүүлбэр/с | санах ой (MB) |", "|---|---|---|---|---|---|"]
    for k, lab in [("mongolian_bert", "BERT"), ("mongolian_sbert", "SBERT")]:
        s = I["neural_models_status"].get(k, {})
        if s.get("status") == "ok":
            L.append(f"| {lab} `{s['model_name']}` | {s.get('tokenizer_class')} | {s['embedding_dim']} | {s['runtime_sec']} | {s.get('sents_per_sec')} | {s['peak_memory_mb']} |")
    lv = INFO.get("library_versions", {})
    L += ["", "Хугацаа нь GPU-ийн тухайн үеийн ачааллаас хамаардаг тул нэг хэмжилтийн утга гэж тайлбарлана.", "",
          "## 7. Орчин", "", "- " + ", ".join(f"{k} {v}" for k, v in lv.items()), "",
          "## 8. Хязгаарлалт", "",
          "- Жишиг нь AI-аар үүсгэсэн 45 silver reference; хүний үнэлгээ хийгээгүй.",
          "- Зөвхөн Ikon.mn мэдээний домэйн; BERT/SBERT-д fine-tuning хийгээгүй.",
          "- Coverage, redundancy нь TF-IDF орон зайн proxy хэмжүүр.",
          "- Hyperparameter сонголтын шалгуурын жингүүдийг гараар тогтоосон; α, λ-г зөвхөн TextRank дээр тохируулаад бүх аргад хэрэглэсэн.",
          "- Тэнцүү оноотой өгүүлбэрүүдээс эх текстэд түрүүлж буйг нь сонгоно (тогтоосон дүрэм)."]
    (run / "results_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(run / "results_table.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["rank", "method", "ROUGE1_F1", "ROUGE2_F1", "ROUGEL_F1", "ROUGEL_CI_low", "ROUGEL_CI_high", "coverage", "title_sim", "redundancy"])
        for m in sorted(methods, key=lambda m: -rl(m)):
            a = agg[m]; r = full[m]
            w.writerow([rank[m], m] + [f"{a[k]['mean']:.4f}" for k in ("rouge1_f1", "rouge2_f1", "rougeL_f1")] +
                       [f"{a['rougeL_f1']['ci95_low']:.4f}", f"{a['rougeL_f1']['ci95_high']:.4f}", f"{r['coverage']:.4f}", f"{r['title_sim']:.4f}", f"{r['redundancy']:.4f}"])
    print(f"[OK] {run / 'results_summary.md'}")


if __name__ == "__main__":
    main()
