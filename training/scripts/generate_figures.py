#!/usr/bin/env python3
"""
5 simple figures (Mongolian labels) from ONE run directory. Every number is read from
the run's JSON files; nothing is hard-coded.
  python scripts/generate_figures.py --run-dir runs/<ts>
"""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FAM = ["TF-IDF", "TextRank", "LexRank", "BERT", "SBERT"]
VAR = ["", " + Position", " + MMR", " + Position + MMR"]
VAR_MN = ["Суурь", "+ Байрлал", "+ MMR", "+ Байрлал + MMR"]
COL = {"Lead-3": "#8a8a8a", "TF-IDF": "#257de0", "TextRank": "#f47230", "LexRank": "#00b894", "BERT": "#f2a600", "SBERT": "#ee7fac"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bbbbbb", "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.labelcolor": TXT, "axes.spines.top": False, "axes.spines.right": False})


def fam_of(m): return "Lead-3" if m == "Lead-3" else m.split(" + ")[0]
def grid(ax, axis="y"): ax.grid(axis=axis, color=GRID, lw=0.8); ax.set_axisbelow(True)
def title(ax, t, sub=None):
    ax.set_title(t + (f"\n{sub}" if sub else ""), loc="left", color=TXT, fontsize=12 if not sub else 11)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True)
    run = Path(ap.parse_args().run_dir); out = run / "figures"; out.mkdir(exist_ok=True)
    J = lambda n: json.loads((run / n).read_text(encoding="utf-8"))
    R = J("rouge_results.json"); agg = R["aggregated_rouge_by_method"]
    I = J("intrinsic_metrics.json"); full = I["full_corpus_2400_tfidf_space"]; ns = I["neural_models_status"]
    tests = {t["method_b"]: t for t in R["paired_wilcoxon_rougeL_tests"]}
    n_eval = R["evaluation_metadata"].get("verified_valid_articles_count", 45)
    n_full = I["accounting"]["evaluated_articles"]
    rl = lambda m: agg[m]["rougeL_f1"]["mean"]
    made = []

    # 1. ROUGE-L ranking
    S = sorted(agg, key=rl); fig, ax = plt.subplots(figsize=(10, 8.5)); y = np.arange(len(S))
    ax.barh(y, [rl(m) for m in S], 0.72, color=[COL[fam_of(m)] for m in S])
    for yi, m in zip(y, S): ax.text(rl(m) + 0.004, yi, f"{rl(m):.3f}", va="center", fontsize=9, color=TXT,
                                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=4)
    ax.axvline(rl("Lead-3"), color="#8a8a8a", ls="--", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(S); ax.set_xlim(0, max(rl(m) for m in S) * 1.12)
    ax.set_xlabel("ROUGE-L F1 (их байх тусам GPT-6 жишигтэй ойр)")
    hs = [plt.Rectangle((0, 0), 1, 1, color=COL[f]) for f in COL]; ax.legend(hs, list(COL), frameon=False, loc="lower left", bbox_to_anchor=(1.0, 0.0))
    title(ax, f"Зураг 1. 21 аргын ROUGE-L үзүүлэлт ({n_eval} мэдээ)", "Тасархай шугам: эхний 3 өгүүлбэр (Lead-3)")
    grid(ax, "x"); fig.tight_layout(); fig.savefig(out / "fig1_rougeL_ranking.png", dpi=220); plt.close(fig); made.append(1)

    # 2. Heatmap
    H = np.array([[rl(f + v) for v in VAR] for f in FAM]); fig, ax = plt.subplots(figsize=(7.5, 4.4))
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#0f4a96"])
    im = ax.imshow(H, cmap=cm, aspect="auto")
    for i in range(len(FAM)):
        for j in range(len(VAR)):
            ax.text(j, i, f"{H[i, j]:.3f}", ha="center", va="center", fontsize=11,
                    color="white" if H[i, j] > (H.min() + H.max()) / 2 else TXT, fontweight="bold" if H[i, j] == H[i].max() else None)
    ax.set_xticks(range(4)); ax.set_xticklabels(VAR_MN); ax.set_yticks(range(5)); ax.set_yticklabels(FAM)
    for s in ax.spines.values(): s.set_visible(False)
    fig.colorbar(im, ax=ax, label="ROUGE-L F1", shrink=0.85)
    title(ax, "Зураг 2. Арга ба сайжруулалтын хослол (ROUGE-L)", f"Мөр бүрийн хамгийн өндрийг тодоор тэмдэглэв. Lead-3 = {rl('Lead-3'):.3f}")
    fig.tight_layout(); fig.savefig(out / "fig2_method_x_enhancement.png", dpi=220); plt.close(fig); made.append(2)

    # 3. Enhancement effect
    fig, ax = plt.subplots(figsize=(10, 4.8)); x = np.arange(len(FAM)); w = 0.26
    for j, (v, lab, c) in enumerate(zip(VAR[1:], VAR_MN[1:], ["#257de0", "#f47230", "#00b894"])):
        d = [tests[f + v]["mean_diff_b_minus_a"] for f in FAM]; xs = x + (j - 1) * w
        ax.bar(xs, d, w * 0.9, color=c, label=lab)
        for xi, f, di in zip(xs, FAM, d):
            if tests[f + v]["p_value_holm"] < 0.05:
                ax.text(xi, di + 0.003, "★", ha="center", fontsize=12, color=TXT)
    ax.axhline(0, color="#888888", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(FAM)
    ax.set_ylabel("ROUGE-L-ийн өөрчлөлт"); ax.legend(frameon=False, ncol=3, loc="upper left"); grid(ax)
    title(ax, "Зураг 3. Байрлал ба MMR нэмэхэд ROUGE-L хэрхэн өөрчлөгдсөн бэ",
          "0-ээс дээш = сайжирсан. ★ = статистикийн хувьд ач холбогдолтой (Wilcoxon, Holm p<0.05)")
    fig.tight_layout(); fig.savefig(out / "fig3_enhancement_effect.png", dpi=220); plt.close(fig); made.append(3)

    # 4. MMR redundancy
    fig, ax = plt.subplots(figsize=(9, 4.6)); x = np.arange(len(FAM))
    b = [full[f]["redundancy"] for f in FAM]; mm = [full[f + " + MMR"]["redundancy"] for f in FAM]
    ax.bar(x - 0.2, b, 0.38, color="#84b9f3", label="Суурь"); ax.bar(x + 0.2, mm, 0.38, color="#0f4a96", label="+ MMR")
    for xi, bi, mi in zip(x, b, mm): ax.text(xi + 0.2, mi + 0.003, f"−{(bi - mi) / bi * 100:.0f}%", ha="center", fontsize=9, color=TXT)
    ax.set_xticks(x); ax.set_xticklabels(FAM); ax.set_ylabel("Давхардал (бага байх тусам сайн)"); ax.legend(frameon=False); grid(ax)
    title(ax, f"Зураг 4. MMR сонгосон өгүүлбэрүүдийн давхардлыг бууруулсан нь ({n_full:,} мэдээ)")
    fig.tight_layout(); fig.savefig(out / "fig4_mmr_redundancy.png", dpi=220); plt.close(fig); made.append(4)

    # 5. BERT vs SBERT cost
    bb, ss = ns.get("mongolian_bert", {}), ns.get("mongolian_sbert", {})
    if bb.get("status") == "ok" and ss.get("status") == "ok":
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, key, lab in [(axes[0], "runtime_sec", "Хугацаа (секунд)"), (axes[1], "peak_memory_mb", "Санах ой (MB)")]:
            vals = [bb[key], ss[key]]; ax.bar(["BERT\n(768 хэмжээс)", "SBERT\n(384 хэмжээс)"], vals, 0.5, color=[COL["BERT"], COL["SBERT"]])
            for i, vv in enumerate(vals): ax.text(i, vv * 1.02, f"{vv:,.0f}", ha="center", color=TXT)
            ax.set_title(lab, color=TXT); grid(ax)
        n_s = I["accounting"]["total_sentences_evaluated"]
        fig.suptitle(f"Зураг 5. {n_s:,} өгүүлбэрийн embedding тооцоолох зардал ({bb.get('device', '').upper()})", x=0.01, ha="left", color=TXT)
        fig.tight_layout(); fig.savefig(out / "fig5_bert_vs_sbert_cost.png", dpi=220); plt.close(fig); made.append(5)
    print(f"[OK] {len(made)} figures -> {out}")


if __name__ == "__main__":
    main()
