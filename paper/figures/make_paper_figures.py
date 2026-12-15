"""Өгүүллийн зургууд (ROUGE үнэлгээг анхны бутархай утгаар, 0-1), training/results/*.json-оос.
   python make_paper_figures.py [results_dir] [out_dir]
   Анхдагч: ../../training/results  ->  paper/figures/rouge_decimal/"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
res = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent.parent / "training" / "results"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "rouge_decimal"
out.mkdir(parents=True, exist_ok=True)
J = lambda n: json.loads((res / n).read_text(encoding="utf-8"))
R = J("rouge_results.json"); agg = R["aggregated_rouge_by_method"]
I = J("intrinsic_metrics.json"); full = I["full_corpus_2400_tfidf_space"]
tests = {t["method_b"]: t for t in R["paired_wilcoxon_rougeL_tests"]}
FAM = ["TF-IDF", "TextRank", "LexRank", "BERT", "SBERT"]
VAR = ["", " + Position", " + MMR", " + Position + MMR"]
VAR_MN = ["Үндсэн", "+Position", "+MMR", "+Pos.+MMR"]
COL = {"Lead-3": "#8a8a8a", "TF-IDF": "#257de0", "TextRank": "#f47230", "LexRank": "#00b894", "BERT": "#f2a600", "SBERT": "#ee7fac"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "xtick.color": "#333333", "ytick.color": "#333333"})
fam = lambda m: "Lead-3" if m == "Lead-3" else m.split(" + ")[0]
rl = lambda m: agg[m]["rougeL_f1"]["mean"]
W = 3.2

# 1: ranking
S = sorted(agg, key=rl); fig, ax = plt.subplots(figsize=(W, 4.1)); y = np.arange(len(S))
ax.barh(y, [rl(m) for m in S], 0.72, color=[COL[fam(m)] for m in S])
for yi, m in zip(y, S): ax.text(rl(m) + 0.005, yi, f"{rl(m):.3f}", va="center", fontsize=6.5, bbox=dict(facecolor="white", edgecolor="none", pad=0.3), zorder=4)
ax.axvline(rl("Lead-3"), color="#666666", ls="--", lw=0.8)
ax.set_yticks(y); ax.set_yticklabels(S, fontsize=7); ax.set_xlim(0, 0.56); ax.set_xlabel("ROUGE-L F1")
ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in COL.values()], list(COL), fontsize=6.5, frameon=False,
           loc="lower center", ncol=6, handlelength=1.0, columnspacing=0.8)
fig.tight_layout(pad=0.3, rect=(0, 0.05, 1, 1)); fig.savefig(out / "fig1.png", dpi=300); plt.close(fig)

# 2: heatmap
H = np.array([[rl(f + v) for v in VAR] for f in FAM]); fig, ax = plt.subplots(figsize=(W, 2.0))
im = ax.imshow(H, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#0f4a96"]), aspect="auto")
for i in range(5):
    for j in range(4):
        ax.text(j, i, f"{H[i, j]:.3f}", ha="center", va="center", fontsize=7.5,
                color="white" if H[i, j] > (H.min() + H.max()) / 2 else "#191919", fontweight="bold" if H[i, j] == H[i].max() else None)
ax.set_xticks(range(4)); ax.set_xticklabels(VAR_MN); ax.set_yticks(range(5)); ax.set_yticklabels(FAM)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.ax.tick_params(labelsize=6.5); cb.set_label("ROUGE-L F1", fontsize=7)
fig.tight_layout(pad=0.3); fig.savefig(out / "fig2.png", dpi=300); plt.close(fig)

# 3: enhancement effect
fig, ax = plt.subplots(figsize=(W, 2.5)); x = np.arange(5); w = 0.27
for j, (v, lab, c) in enumerate(zip(VAR[1:], VAR_MN[1:], ["#257de0", "#f47230", "#00b894"])):
    d = [tests[f + v]["mean_diff_b_minus_a"] for f in FAM]; xs = x + (j - 1) * w
    ax.bar(xs, d, w * 0.92, color=c, label=lab)
    for xi, f, di in zip(xs, FAM, d):
        if tests[f + v]["p_value_holm"] < 0.05: ax.text(xi, di + 0.003, "*", ha="center", fontsize=10)
ax.axhline(0, color="#777777", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(FAM)
ax.set_ylabel("ΔROUGE-L F1"); fig.legend(fontsize=6.5, frameon=False, ncol=3, loc="lower center")
ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.set_ylim(-0.055, 0.105)
fig.tight_layout(pad=0.3, rect=(0, 0.08, 1, 1)); fig.savefig(out / "fig3.png", dpi=300); plt.close(fig)

# 4: MMR redundancy
fig, ax = plt.subplots(figsize=(W, 2.0)); x = np.arange(5)
b = [full[f]["redundancy"] for f in FAM]; mm = [full[f + " + MMR"]["redundancy"] for f in FAM]
ax.bar(x - 0.2, b, 0.38, color="#84b9f3", label="Үндсэн"); ax.bar(x + 0.2, mm, 0.38, color="#0f4a96", label="+MMR")
for xi, bi, mi in zip(x, b, mm): ax.text(xi + 0.2, mi + 0.006, f"−{(bi - mi) / bi * 100:.1f}%", ha="center", fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels(FAM); ax.set_ylabel("Redundancy"); ax.legend(fontsize=6.5, frameon=False)
ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(pad=0.3); fig.savefig(out / "fig4.png", dpi=300); plt.close(fig)
print("ok")
