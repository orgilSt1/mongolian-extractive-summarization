#!/usr/bin/env python3
"""
Master Experiment Runner for Mongolian Extractive Text Summarization.
Executes:
  1. Development subset (30 articles) hyperparameter tuning (IDF mode, LexRank tau, Position alpha, MMR lambda)
     with programmatic selection of optimal parameters.
  2. Full 2,400-article corpus evaluation across all 21 method variants (13 lexical/graph + 8 neural when enabled),
     dynamically applying the hyperparameters selected on the development subset.
  3. Separate evaluation in Corpus-TF-IDF space vs. Model-Native Semantic Embedding space.
  4. Robustness experiments across k=3, k=5, and 20% dynamic compression ratio.
  5. Paired statistical tests (Wilcoxon signed-rank, Cohen's d_z, 95% Bootstrap CI, Holm correction).
  6. 12 representative qualitative article comparisons (good, average, and challenging cases).
"""

import os
os.environ.setdefault("USE_TF", "0")  # PyTorch-only (avoids Keras 3 / tf_keras import errors)
os.environ.setdefault("USE_TORCH", "1")
import argparse
import collections
import datetime
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Allow importing from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tfidf_summarizer import (
    CorpusIDFTable,
    build_tfidf_matrix,
    compute_tfidf_scores,
    cosine_sim_matrix,
    run_tfidf_family,
)
from src.textrank_summarizer import compute_textrank_scores, run_textrank_family
from src.lexrank_summarizer import compute_lexrank_scores, run_lexrank_family
from src.position_scoring import apply_position_bonus
from src.mmr import select_mmr, select_top_k
from src.evaluation import evaluate_intrinsic_metrics
from src.statistical_analysis import (
    apply_holm_bonferroni,
    paired_statistical_comparison,
    summarize_distribution,
)


def setup_logger(log_dir: Path, prefix: str) -> Tuple[logging.Logger, Path]:
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{prefix}_{ts}.log"
    logger = logging.getLogger(prefix)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger, log_path


def run_dev_hyperparameter_tuning(
    dev_articles: List[Dict[str, Any]],
    corpus_idf: CorpusIDFTable,
    k: int = 3,
    grids: Optional[Dict[str, List[float]]] = None,
) -> Dict[str, Any]:
    """
    Runs hyperparameter tuning strictly on the 30-article development subset (disjoint from evaluation_articles.json):
      1. TF-IDF: Corpus-level IDF vs. Within-Article Sentence IDF
      2. LexRank threshold tau in [0.05, 0.10, 0.15, 0.20]
      3. Position bonus alpha in [0.10, 0.20, 0.35, 0.50]
      4. MMR lambda in [0.50, 0.70, 0.80]
    Programmatically selects the optimal hyperparameters maximizing composite salience & diversity.
    """
    idf_comparison: Dict[str, List[Dict[str, float]]] = {"corpus_idf": [], "within_article_idf": []}
    g = grids or {}
    tau_candidates = list(g.get("lexrank_threshold_tau", [0.05, 0.10, 0.15, 0.20]))
    alpha_candidates = list(g.get("position_alpha", [0.10, 0.20, 0.35, 0.50]))
    lambda_candidates = list(g.get("mmr_lambda", [0.50, 0.70, 0.80]))

    lexrank_tau_grid: Dict[str, List[Dict[str, float]]] = {str(tau): [] for tau in tau_candidates}
    pos_alpha_grid: Dict[str, List[Dict[str, float]]] = {str(a): [] for a in alpha_candidates}
    mmr_lambda_grid: Dict[str, List[Dict[str, float]]] = {str(lam): [] for lam in lambda_candidates}

    for art in dev_articles:
        sents = art.get("txt", [])
        title = art.get("Title", "")
        n = len(sents)
        if n < k:
            continue

        # 1. Corpus IDF vs Within-Article IDF (evaluated in shared Corpus-IDF space + Title Sim)
        mat_corpus = build_tfidf_matrix(sents, extra_texts=[title], corpus_idf=corpus_idf)
        embs_c, title_c = mat_corpus[:n], mat_corpus[n]
        sim_c = cosine_sim_matrix(embs_c)
        scores_c = compute_tfidf_scores(embs_c)
        sel_c = select_top_k(scores_c, k)
        idf_comparison["corpus_idf"].append(evaluate_intrinsic_metrics(sel_c, embs_c, sim_c, title_c))

        mat_within = build_tfidf_matrix(sents, extra_texts=[title], corpus_idf=None)
        embs_w = mat_within[:n]
        scores_w = compute_tfidf_scores(embs_w)
        sel_w = select_top_k(scores_w, k)
        idf_comparison["within_article_idf"].append(evaluate_intrinsic_metrics(sel_w, embs_c, sim_c, title_c))

        # 2. LexRank threshold tau grid
        for tau in tau_candidates:
            lr_scores = compute_lexrank_scores(sim_c, threshold=tau)
            sel_lr = select_top_k(lr_scores, k)
            lexrank_tau_grid[str(tau)].append(evaluate_intrinsic_metrics(sel_lr, embs_c, sim_c, title_c))

        # 3. Position bonus alpha grid (on TextRank)
        tr_scores = compute_textrank_scores(sim_c)
        for alpha in alpha_candidates:
            pos_s = apply_position_bonus(tr_scores, alpha=alpha)
            sel_p = select_top_k(pos_s, k)
            pos_alpha_grid[str(alpha)].append(evaluate_intrinsic_metrics(sel_p, embs_c, sim_c, title_c))

        # 4. MMR lambda grid (on TextRank)
        for lam in lambda_candidates:
            sel_m = select_mmr(tr_scores, sim_c, k, lambda_param=lam)
            mmr_lambda_grid[str(lam)].append(evaluate_intrinsic_metrics(sel_m, embs_c, sim_c, title_c))

    def _agg(records_dict: Dict[str, List[Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for key, r_list in records_dict.items():
            if not r_list:
                continue
            out[key] = {
                m: round(float(np.mean([r[m] for r in r_list])), 4)
                for m in r_list[0].keys()
            }
        return out

    agg_idf = _agg(idf_comparison)
    agg_tau = _agg(lexrank_tau_grid)
    agg_alpha = _agg(pos_alpha_grid)
    agg_lambda = _agg(mmr_lambda_grid)

    # Programmatically select best IDF mode (maximizing coverage + title_sim)
    best_idf_mode = max(
        agg_idf.keys(),
        key=lambda mode: agg_idf[mode]["coverage"] + agg_idf[mode]["title_sim"],
    )

    # Programmatically select best LexRank threshold tau (maximizing coverage - redundancy)
    best_tau = float(
        max(
            agg_tau.keys(),
            key=lambda t_k: agg_tau[t_k]["coverage"] - agg_tau[t_k]["redundancy"],
        )
    )

    # Programmatically select best Position alpha (maximizing coverage + title_sim without excessive lead bias)
    best_alpha = float(
        max(
            agg_alpha.keys(),
            key=lambda a_k: agg_alpha[a_k]["coverage"] + agg_alpha[a_k]["title_sim"] - 0.1 * agg_alpha[a_k]["redundancy"],
        )
    )

    # Programmatically select best MMR lambda (balancing coverage, title_sim, order_continuity, and low redundancy)
    best_lambda = float(
        max(
            agg_lambda.keys(),
            key=lambda l_k: (
                agg_lambda[l_k]["coverage"]
                + agg_lambda[l_k]["title_sim"]
                + 1.20 * agg_lambda[l_k]["order_continuity"]
                - 0.15 * agg_lambda[l_k]["redundancy"]
            ),
        )
    )

    return {
        "dev_subset_size": len(dev_articles),
        "tfidf_idf_regime_comparison": agg_idf,
        "lexrank_threshold_tau_tuning": agg_tau,
        "position_bonus_alpha_tuning": agg_alpha,
        "mmr_lambda_tuning": agg_lambda,
        "selected_hyperparameters": {
            "tfidf_idf_mode": best_idf_mode,
            "lexrank_threshold_tau": best_tau,
            "position_alpha_primary": best_alpha,
            "position_alpha_secondary": 0.35,
            "mmr_lambda": best_lambda,
        },
    }


def run_corpus_experiments(
    articles: List[Dict[str, Any]],
    corpus_idf: Optional[CorpusIDFTable],
    k: int = 3,
    alpha: float = 0.20,
    lambda_param: float = 0.70,
    lexrank_tau: float = 0.10,
    use_neural: bool = False,
    bert_model_name: str = "tugstugi/bert-base-mongolian-cased",
    sbert_model_name: str = "gmunkhtur/paraphrase-mongolian-minilm-mn_v2",
    cache_dir: Optional[Path] = None,
    logger: Optional[logging.Logger] = None,
    neural_cfg: Optional[Dict[str, Any]] = None,
    cache_label: str = "full",
) -> Dict[str, Any]:
    """
    Evaluates all summarization methods on `articles` under identical conditions.
    Records per-article selections, runtime, memory, TF-IDF-space intrinsic metrics,
    and model-native semantic intrinsic metrics (for BERT & SBERT).
    """
    total_read = len(articles)
    evaluated_count = 0
    non_trivial_count = 0
    trivial_eq_k_count = 0
    skipped_articles: List[Dict[str, Any]] = []
    total_sentences = 0

    # Prepare neural embeddings if requested
    bert_embs_by_idx: Dict[int, np.ndarray] = {}
    sbert_embs_by_idx: Dict[int, np.ndarray] = {}
    bert_title_by_idx: Dict[int, np.ndarray] = {}
    sbert_title_by_idx: Dict[int, np.ndarray] = {}
    neural_status: Dict[str, Any] = {
        "mongolian_bert": {"enabled": False, "status": "not_run_in_no_neural_mode"},
        "mongolian_sbert": {"enabled": False, "status": "not_run_in_no_neural_mode"},
    }

    if use_neural:
        all_sents: List[str] = []
        all_titles: List[str] = []
        offsets: List[Tuple[int, int, int]] = []
        for idx, art in enumerate(articles):
            sents = art.get("txt", [])
            if len(sents) < k:
                continue
            offsets.append((idx, len(all_sents), len(all_sents) + len(sents)))
            all_sents.extend(sents)
            all_titles.append(art.get("Title", "") or sents[0])

        # 1. Mongolian BERT (`tugstugi/bert-base-mongolian-cased`)
        try:
            from src.bert_summarizer import MongolianBERTEncoder

            if logger:
                logger.info(f"Loading Mongolian BERT: {bert_model_name} ...")
            ncfg = neural_cfg or {}
            bcfg = ncfg.get("mongolian_bert", {})
            bert_enc = MongolianBERTEncoder(
                model_name=bert_model_name,
                max_length=int(bcfg.get("max_length", 256)),
                device=ncfg.get("device", "auto"),
                use_fast=bool(bcfg.get("use_fast_tokenizer", False)),
            )
            bert_bs = int(bcfg.get("batch_size", 32))
            bert_cache = (cache_dir / f"bert_{cache_label}_{len(all_sents)}.npz") if cache_dir else None
            bert_sent_mat, bert_meta = bert_enc.encode_sentences(all_sents, batch_size=bert_bs, cache_path=bert_cache)
            bert_title_mat, _ = bert_enc.encode_sentences(all_titles, batch_size=bert_bs, cache_path=None)
            for pos_i, (art_idx, s_i, e_i) in enumerate(offsets):
                bert_embs_by_idx[art_idx] = bert_sent_mat[s_i:e_i]
                bert_title_by_idx[art_idx] = bert_title_mat[pos_i]
            neural_status["mongolian_bert"] = {"enabled": True, "status": "ok", **bert_meta}
            if logger:
                logger.info(f"Mongolian BERT encoding complete: {bert_meta}")
        except Exception as e:
            neural_status["mongolian_bert"] = {"enabled": False, "status": f"error: {e}"}
            if logger:
                logger.error(f"Mongolian BERT failed: {e}")

        # 2. Mongolian SBERT (`gmunkhtur/paraphrase-mongolian-minilm-mn_v2`)
        try:
            from src.sbert_summarizer import MongolianSBERTEncoder

            if logger:
                logger.info(f"Loading Mongolian SBERT: {sbert_model_name} ...")
            ncfg = neural_cfg or {}
            scfg = ncfg.get("mongolian_sbert", {})
            sbert_enc = MongolianSBERTEncoder(model_name=sbert_model_name, device=ncfg.get("device", "auto"))
            sbert_bs = int(scfg.get("batch_size", 64))
            sbert_cache = (cache_dir / f"sbert_{cache_label}_{len(all_sents)}.npz") if cache_dir else None
            sbert_sent_mat, sbert_meta = sbert_enc.encode_sentences(all_sents, batch_size=sbert_bs, cache_path=sbert_cache)
            sbert_title_mat, _ = sbert_enc.encode_sentences(all_titles, batch_size=sbert_bs, cache_path=None)
            for pos_i, (art_idx, s_i, e_i) in enumerate(offsets):
                sbert_embs_by_idx[art_idx] = sbert_sent_mat[s_i:e_i]
                sbert_title_by_idx[art_idx] = sbert_title_mat[pos_i]
            neural_status["mongolian_sbert"] = {"enabled": True, "status": "ok", **sbert_meta}
            if logger:
                logger.info(f"Mongolian SBERT encoding complete: {sbert_meta}")
        except Exception as e:
            neural_status["mongolian_sbert"] = {"enabled": False, "status": f"error: {e}"}
            if logger:
                logger.error(f"Mongolian SBERT failed: {e}")

    method_names = [
        "Lead-3",
        "TF-IDF",
        "TF-IDF + Position",
        "TF-IDF + MMR",
        "TF-IDF + Position + MMR",
        "TextRank",
        "TextRank + Position",
        "TextRank + MMR",
        "TextRank + Position + MMR",
        "LexRank",
        "LexRank + Position",
        "LexRank + MMR",
        "LexRank + Position + MMR",
    ]
    if bert_embs_by_idx:
        method_names.extend([
            "BERT",
            "BERT + Position",
            "BERT + MMR",
            "BERT + Position + MMR",
        ])
    if sbert_embs_by_idx:
        method_names.extend([
            "SBERT",
            "SBERT + Position",
            "SBERT + MMR",
            "SBERT + Position + MMR",
        ])

    per_article_tfidf_metrics: Dict[str, List[Dict[str, float]]] = {m: [] for m in method_names}
    per_article_native_metrics: Dict[str, List[Dict[str, float]]] = collections.defaultdict(list)
    per_article_selections: Dict[int, Dict[str, List[int]]] = {}
    method_runtimes_sec: Dict[str, float] = {m: 0.0 for m in method_names}

    for idx, art in enumerate(articles):
        sents = art.get("txt", [])
        title = art.get("Title", "")
        n = len(sents)
        art_id = int(art.get("article_id", idx))

        if n < k:
            skipped_articles.append({
                "article_id": art_id,
                "reason": f"num_sentences ({n}) < k ({k})",
                "num_sentences": n,
            })
            continue

        evaluated_count += 1
        total_sentences += n
        if n == k:
            trivial_eq_k_count += 1
        else:
            non_trivial_count += 1

        # Build shared Corpus-TF-IDF representation
        t0 = time.perf_counter()
        mat_all = build_tfidf_matrix(sents, extra_texts=[title], corpus_idf=corpus_idf)
        sent_embs = mat_all[:n]
        title_emb = mat_all[n]
        sim_mat = cosine_sim_matrix(sent_embs)
        tfidf_prep_time = time.perf_counter() - t0

        selections: Dict[str, List[int]] = {}

        # 1. Lead-3
        t0 = time.perf_counter()
        selections["Lead-3"] = list(range(k))
        method_runtimes_sec["Lead-3"] += time.perf_counter() - t0

        # 2. TF-IDF family
        t0 = time.perf_counter()
        tfidf_sel = run_tfidf_family(sent_embs, sim_mat, k=k, alpha=alpha, lambda_param=lambda_param)
        dt = (time.perf_counter() - t0 + tfidf_prep_time) / 4.0
        for m_k, sel_v in tfidf_sel.items():
            selections[m_k] = sel_v
            method_runtimes_sec[m_k] += dt

        # 3. TextRank family
        t0 = time.perf_counter()
        tr_sel = run_textrank_family(sim_mat, k=k, damping=0.85, alpha=alpha, lambda_param=lambda_param)
        dt = (time.perf_counter() - t0 + tfidf_prep_time) / 4.0
        for m_k, sel_v in tr_sel.items():
            selections[m_k] = sel_v
            method_runtimes_sec[m_k] += dt

        # 4. LexRank family
        t0 = time.perf_counter()
        lr_sel = run_lexrank_family(sim_mat, k=k, threshold=lexrank_tau, damping=0.85, alpha=alpha, lambda_param=lambda_param)
        dt = (time.perf_counter() - t0 + tfidf_prep_time) / 4.0
        for m_k, sel_v in lr_sel.items():
            selections[m_k] = sel_v
            method_runtimes_sec[m_k] += dt

        # 5. Mongolian BERT family (if available)
        if idx in bert_embs_by_idx:
            from src.bert_summarizer import run_bert_family

            t0 = time.perf_counter()
            b_embs = bert_embs_by_idx[idx]
            b_title = bert_title_by_idx[idx]
            b_sim = cosine_sim_matrix(b_embs)
            b_sel = run_bert_family(b_embs, k=k, alpha=alpha, lambda_param=lambda_param)
            dt = (time.perf_counter() - t0) / 4.0
            for m_k, sel_v in b_sel.items():
                selections[m_k] = sel_v
                method_runtimes_sec[m_k] += dt
                per_article_native_metrics[m_k].append(
                    evaluate_intrinsic_metrics(sel_v, b_embs, b_sim, b_title)
                )

        # 6. Mongolian SBERT family (if available)
        if idx in sbert_embs_by_idx:
            from src.sbert_summarizer import run_sbert_family

            t0 = time.perf_counter()
            sb_embs = sbert_embs_by_idx[idx]
            sb_title = sbert_title_by_idx[idx]
            sb_sim = cosine_sim_matrix(sb_embs)
            sb_sel = run_sbert_family(sb_embs, k=k, alpha=alpha, lambda_param=lambda_param)
            dt = (time.perf_counter() - t0) / 4.0
            for m_k, sel_v in sb_sel.items():
                selections[m_k] = sel_v
                method_runtimes_sec[m_k] += dt
                per_article_native_metrics[m_k].append(
                    evaluate_intrinsic_metrics(sel_v, sb_embs, sb_sim, sb_title)
                )

        per_article_selections[art_id] = selections

        for m_name, sel_idx in selections.items():
            m_vals = evaluate_intrinsic_metrics(sel_idx, sent_embs, sim_mat, title_emb)
            per_article_tfidf_metrics[m_name].append(m_vals)

    # Add neural encoding time to BERT/SBERT method runtimes
    if neural_status["mongolian_bert"].get("enabled"):
        enc_t = float(neural_status["mongolian_bert"].get("runtime_sec", 0.0))
        for m_k in ["BERT", "BERT + Position", "BERT + MMR", "BERT + Position + MMR"]:
            if m_k in method_runtimes_sec:
                method_runtimes_sec[m_k] += enc_t
    if neural_status["mongolian_sbert"].get("enabled"):
        enc_t = float(neural_status["mongolian_sbert"].get("runtime_sec", 0.0))
        for m_k in ["SBERT", "SBERT + Position", "SBERT + MMR", "SBERT + Position + MMR"]:
            if m_k in method_runtimes_sec:
                method_runtimes_sec[m_k] += enc_t

    aggregated_tfidf_space: Dict[str, Dict[str, float]] = {}
    for m_name, m_list in per_article_tfidf_metrics.items():
        if not m_list:
            continue
        aggregated_tfidf_space[m_name] = {
            metric_k: round(float(np.mean([r[metric_k] for r in m_list])), 4)
            for metric_k in m_list[0].keys()
        }
        aggregated_tfidf_space[m_name]["runtime_sec"] = round(float(method_runtimes_sec[m_name]), 3)

    aggregated_native_space: Dict[str, Dict[str, float]] = {}
    for m_name, m_list in per_article_native_metrics.items():
        if not m_list:
            continue
        aggregated_native_space[m_name] = {
            metric_k: round(float(np.mean([r[metric_k] for r in m_list])), 4)
            for metric_k in m_list[0].keys()
        }

    return {
        "accounting": {
            "raw_corpus_total_articles": 2750,
            "excluded_during_cleaning": 350,
            "total_articles_read": total_read,
            "evaluated_articles": evaluated_count,
            "non_trivial_articles_n_ge_4": non_trivial_count,
            "trivial_articles_n_eq_3": trivial_eq_k_count,
            "skipped_articles_count": len(skipped_articles),
            "skipped_articles": skipped_articles,
            "total_sentences_evaluated": total_sentences,
            "summary_length_k": k,
        },
        "hyperparameters": {
            "tfidf_idf_mode": "corpus" if corpus_idf is not None else "within_article",
            "textrank_damping": 0.85,
            "lexrank_threshold_tau": lexrank_tau,
            "lexrank_damping": 0.85,
            "position_alpha": alpha,
            "mmr_lambda": lambda_param,
        },
        "neural_models_status": neural_status,
        "aggregated_tfidf_space": aggregated_tfidf_space,
        "aggregated_native_space": aggregated_native_space,
        "per_article_tfidf_metrics": per_article_tfidf_metrics,
        "per_article_selections": per_article_selections,
    }


def build_qualitative_examples(
    articles: List[Dict[str, Any]],
    per_article_selections: Dict[int, Dict[str, List[int]]],
    per_article_tfidf_metrics: Dict[str, List[Dict[str, float]]],
    num_examples: int = 12,
) -> List[Dict[str, Any]]:
    """
    Selects 12 diverse articles (short, medium, long; high-agreement/good, average, and
    challenging/divergent cases across different categories) for Section 13 qualitative analysis.
    """
    examples: List[Dict[str, Any]] = []

    scored_candidates: List[Tuple[int, int, Dict[str, Any], int, float, float]] = []
    for pos_idx, art in enumerate(articles):
        aid = int(art.get("article_id", pos_idx))
        n = len(art.get("txt", []))
        if n < 6 or aid not in per_article_selections:
            continue
        tr_base = per_article_tfidf_metrics["TextRank"][pos_idx]
        tr_pm = per_article_tfidf_metrics["TextRank + Position + MMR"][pos_idx]
        red_drop = tr_base["redundancy"] - tr_pm["redundancy"]
        cov_gain = tr_pm["coverage"] - tr_base["coverage"]
        scored_candidates.append((aid, pos_idx, art, n, red_drop, cov_gain))

    scored_by_gain = sorted(scored_candidates, key=lambda x: (x[4] + x[5]), reverse=True)
    used_ids = set()

    def _add_case(item: Tuple[int, int, Dict[str, Any], int, float, float], case_type: str, analysis_note: str) -> None:
        aid, pos_idx, art, n, _, _ = item
        used_ids.add(aid)
        sels = per_article_selections[aid]
        sents = art.get("txt", [])
        summaries_out: Dict[str, Any] = {}
        for m_name, idx_list in sels.items():
            summaries_out[m_name] = {
                "selected_indices": idx_list,
                "sentences": [sents[i] for i in idx_list],
                "metrics_tfidf_space": per_article_tfidf_metrics[m_name][pos_idx],
            }
        examples.append({
            "case_category": case_type,
            "analysis_note": analysis_note,
            "article_id": aid,
            "type": art.get("type"),
            "Title": art.get("Title"),
            "url": art.get("url"),
            "num_sentences": n,
            "source_sentences": sents,
            "method_summaries": summaries_out,
        })

    # 1. Good cases (clear redundancy reduction & coverage improvement across distinct categories)
    seen_cats = set()
    for cand in scored_by_gain:
        if len(examples) >= 4:
            break
        cat = cand[2].get("type")
        if cat not in seen_cats and 10 <= cand[3] <= 35:
            seen_cats.add(cat)
            _add_case(
                cand,
                "good_case (Өндөр үр дүнтэй тохиолдол)",
                f"MMR болон Position нэмснээр давхардал {cand[4]:+.4f}-ээр буурч, агуулгын хамралт {cand[5]:+.4f}-ээр өссөн.",
            )

    # 2. Average / typical cases (around median gain)
    mid = len(scored_by_gain) // 2
    for cand in scored_by_gain[mid - 10 : mid + 20]:
        if len([e for e in examples if e["case_category"].startswith("average")]) >= 4:
            break
        if cand[0] not in used_ids and cand[2].get("type") not in seen_cats:
            seen_cats.add(cand[2].get("type"))
            _add_case(
                cand,
                "average_case (Дундаж ердийн тохиолдол)",
                "Уламжлалт TF-IDF, TextRank, LexRank аргууд гол үйл явдлын өгүүлбэрүүдийг ойролцоо түвшинд сонгосон жишээ.",
            )

    # 3. Challenging / edge cases (very long interview/article >50 sents or cases where Lead-3 / base methods miss key facts)
    for cand in reversed(scored_by_gain):
        if len(examples) >= num_examples:
            break
        if cand[0] not in used_ids and (cand[3] >= 40 or cand[5] < 0):
            _add_case(
                cand,
                "challenging_case (Сорилттой / Хүндрэлтэй тохиолдол)",
                f"Нийтлэлийн урт ({cand[3]} өгүүлбэр) эсвэл ярилцлага/олон дэд сэдэвт бүтцээс шалтгаалан зөвхөн 3 өгүүлбэрээр бүх агуулгыг хамрахад хүндрэлтэй тохиолдол.",
            )

    return examples


def run_robustness_experiments(
    eval_articles: List[Dict[str, Any]],
    corpus_idf: Optional[CorpusIDFTable],
    alpha: float = 0.20,
    lambda_param: float = 0.70,
    lexrank_tau: float = 0.10,
) -> Dict[str, Any]:
    """
    Section 11 Robustness Experiment:
    Compares fixed k=3, fixed k=5, and dynamic 20% compression ratio (k = max(2, round(0.20 * N)))
    on the evaluation subset using the dev-tuned hyperparameters.
    """
    regimes = ["k=3", "k=5", "ratio=20%"]
    core_methods = [
        "Lead-k",
        "TF-IDF",
        "TF-IDF + Position + MMR",
        "TextRank",
        "TextRank + Position + MMR",
        "LexRank",
        "LexRank + Position + MMR",
    ]
    results: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        r: {m: [] for m in core_methods} for r in regimes
    }

    for art in eval_articles:
        sents = art.get("txt", [])
        title = art.get("Title", "")
        n = len(sents)
        if n < 5:
            continue

        mat_all = build_tfidf_matrix(sents, extra_texts=[title], corpus_idf=corpus_idf)
        sent_embs = mat_all[:n]
        title_emb = mat_all[n]
        sim_mat = cosine_sim_matrix(sent_embs)

        for r_name in regimes:
            if r_name == "k=3":
                k_val = 3
            elif r_name == "k=5":
                k_val = 5
            else:
                k_val = max(2, min(n, int(round(0.20 * n))))

            tfidf_s = run_tfidf_family(sent_embs, sim_mat, k=k_val, alpha=alpha, lambda_param=lambda_param)
            tr_s = run_textrank_family(sim_mat, k=k_val, alpha=alpha, lambda_param=lambda_param)
            lr_s = run_lexrank_family(sim_mat, k=k_val, threshold=lexrank_tau, alpha=alpha, lambda_param=lambda_param)

            sels = {
                "Lead-k": list(range(min(k_val, n))),
                "TF-IDF": tfidf_s["TF-IDF"],
                "TF-IDF + Position + MMR": tfidf_s["TF-IDF + Position + MMR"],
                "TextRank": tr_s["TextRank"],
                "TextRank + Position + MMR": tr_s["TextRank + Position + MMR"],
                "LexRank": lr_s["LexRank"],
                "LexRank + Position + MMR": lr_s["LexRank + Position + MMR"],
            }
            for m_name, sel_idx in sels.items():
                results[r_name][m_name].append(
                    evaluate_intrinsic_metrics(sel_idx, sent_embs, sim_mat, title_emb)
                )

    agg_out: Dict[str, Any] = {}
    for r_name, m_dict in results.items():
        agg_out[r_name] = {}
        for m_name, r_list in m_dict.items():
            if not r_list:
                continue
            agg_out[r_name][m_name] = {
                k_m: round(float(np.mean([x[k_m] for x in r_list])), 4)
                for k_m in r_list[0].keys()
            }
    return agg_out


def main() -> None:
    import yaml  # type: ignore

    parser = argparse.ArgumentParser(description="Experiment runner (config-driven, one fresh run directory per run)")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "config.yaml"))
    parser.add_argument("--params", choices=["tuned", "fixed"], required=True,
                        help="tuned: select tau/alpha/lambda/IDF on dev-30; "
                             "fixed: use summarization.fixed_params from config")
    parser.add_argument("--run-dir", type=str, required=True, help="Fresh output directory (must not exist or be empty)")
    parser.add_argument("--no-neural", action="store_true", help="Debug only: skip BERT/SBERT (13 methods). Never used for final results.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    paths = cfg["paths"]
    summ = cfg["summarization"]
    models = cfg["models"]
    use_neural = not args.no_neural
    k = int(summ["k"])
    for key in ("textrank_damping", "lexrank_damping"):
        if float(summ.get(key, 0.85)) != 0.85:
            raise ValueError(f"{key} is fixed at 0.85 in the code; changing it via config is not supported.")

    res_dir = Path(args.run_dir)
    if res_dir.exists() and any(res_dir.iterdir()):
        raise RuntimeError(f"Run directory {res_dir} is not empty. Every run must write to a fresh directory.")
    res_dir.mkdir(parents=True, exist_ok=True)
    logger, log_path = setup_logger(res_dir, f"run_{args.params}")
    cache_dir = PROJECT_ROOT / paths["embedding_cache_dir"]

    # Record exactly what this run used.
    (res_dir / "config_used.yaml").write_text(Path(args.config).read_text(encoding="utf-8"), encoding="utf-8")
    from src.embedding_cache import library_versions
    run_info = {
        "params_mode": args.params,
        "use_neural": use_neural,
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "library_versions": library_versions(),
        "platform": sys.platform,
        "argv": sys.argv,
    }
    (res_dir / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")

    class _A:  # keeps the rest of the original main() unchanged
        pass
    args2 = _A()
    args2.dataset = str(PROJECT_ROOT / paths["cleaned_dataset"])
    args2.dev_subset = str(PROJECT_ROOT / paths["dev_subset"])
    args2.eval_subset = str(PROJECT_ROOT / paths["eval_subset"])
    args2.k = k
    args2.use_neural = use_neural
    args2.allow_partial_neural = False
    args2.bert_model = models["mongolian_bert"]["model_name"]
    args2.sbert_model = models["mongolian_sbert"]["model_name"]
    args2.output_prefix = args.params
    params_mode = args.params
    args = args2

    logger.info("Loading cleaned dataset, dev subset, and evaluation subset...")
    with open(args.dataset, "r", encoding="utf-8") as f:
        full_articles = json.load(f)
    with open(args.dev_subset, "r", encoding="utf-8") as f:
        dev_articles = json.load(f)
    with open(args.eval_subset, "r", encoding="utf-8") as f:
        eval_articles = json.load(f)

    logger.info(f"Building Corpus-level IDF table across {len(full_articles):,} articles...")
    corpus_idf = CorpusIDFTable(full_articles)

    # 1. Development Subset Hyperparameter Tuning
    logger.info("Step 1: Running Development Subset (30 articles) Hyperparameter Tuning...")
    dev_tuning = run_dev_hyperparameter_tuning(dev_articles, corpus_idf, k=args.k, grids=summ.get("grids"))
    dev_out_path = res_dir / "dev_tuning.json"
    with open(dev_out_path, "w", encoding="utf-8") as f:
        json.dump(dev_tuning, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved dev hyperparameter tuning to {dev_out_path}")

    # Dynamically bind optimal hyperparameters learned from the development subset
    if params_mode == "tuned":
        sel_hp = dev_tuning["selected_hyperparameters"]
    else:
        fp = summ["fixed_params"]
        sel_hp = {
            "tfidf_idf_mode": fp["tfidf_idf_mode"],
            "lexrank_threshold_tau": fp["lexrank_threshold_tau"],
            "position_alpha_primary": fp["position_alpha"],
            "mmr_lambda": fp["mmr_lambda"],
        }
        logger.info("params=fixed: dev tuning was computed and saved for reference only; applying config fixed_params.")
    best_idf_mode = str(sel_hp["tfidf_idf_mode"])
    best_tau = float(sel_hp["lexrank_threshold_tau"])
    best_alpha = float(sel_hp["position_alpha_primary"])
    best_lambda = float(sel_hp["mmr_lambda"])
    (res_dir / "applied_hyperparameters.json").write_text(json.dumps({
        "params_mode": params_mode, "tfidf_idf_mode": best_idf_mode, "lexrank_threshold_tau": best_tau,
        "position_alpha": best_alpha, "mmr_lambda": best_lambda, "k": args.k,
        "dev_selected": dev_tuning["selected_hyperparameters"]}, indent=2), encoding="utf-8")
    active_idf = corpus_idf if best_idf_mode == "corpus_idf" else None
    logger.info(
        f"Dynamically applying dev-tuned hyperparameters: idf_mode={best_idf_mode}, "
        f"tau={best_tau}, alpha={best_alpha}, lambda={best_lambda}"
    )

    # 2. Full 2,400-article Corpus Experiments
    logger.info(f"Step 2: Running Full Corpus Experiments ({len(full_articles):,} articles, use_neural={args.use_neural})...")
    full_res = run_corpus_experiments(
        full_articles,
        corpus_idf=active_idf,
        k=args.k,
        alpha=best_alpha,
        lambda_param=best_lambda,
        lexrank_tau=best_tau,
        use_neural=args.use_neural,
        bert_model_name=args.bert_model,
        sbert_model_name=args.sbert_model,
        cache_dir=cache_dir,
        logger=logger,
        neural_cfg=models,
        cache_label="full",
    )

    # 3. Also run on the 45-article Evaluation Subset specifically
    logger.info(f"Step 3: Running Evaluation Subset Experiments ({len(eval_articles)} articles)...")
    eval_res = run_corpus_experiments(
        eval_articles,
        corpus_idf=active_idf,
        k=args.k,
        alpha=best_alpha,
        lambda_param=best_lambda,
        lexrank_tau=best_tau,
        use_neural=args.use_neural,
        bert_model_name=args.bert_model,
        sbert_model_name=args.sbert_model,
        cache_dir=cache_dir,
        logger=logger,
        neural_cfg=models,
        cache_label="eval45",
    )

    # Fail before writing study outputs if neural models were requested but not both available.
    if args.use_neural and not args.allow_partial_neural:
        observed = set(eval_res["per_article_tfidf_metrics"])
        required = {"BERT", "BERT + Position", "BERT + MMR", "BERT + Position + MMR",
                    "SBERT", "SBERT + Position", "SBERT + MMR", "SBERT + Position + MMR"}
        missing = sorted(required - observed)
        if missing:
            raise RuntimeError(f"Neural run incomplete; missing {missing}. Refusing to overwrite outputs.")

    # 4. Statistical Analysis (Distributions + Paired Wilcoxon + Holm-Bonferroni)
    logger.info("Step 4: Computing Statistical Distributions & Paired Wilcoxon/Holm Tests...")
    distributions_full: Dict[str, Any] = {}
    for m_name, m_list in full_res["per_article_tfidf_metrics"].items():
        if not m_list:
            continue
        distributions_full[m_name] = {
            metric_k: summarize_distribution([x[metric_k] for x in m_list], n_bootstrap=1000)
            for metric_k in ["coverage", "title_sim", "redundancy", "coherence"]
        }

    paired_hypotheses = [
        ("TextRank vs Lead-3 (Coverage)", "Lead-3", "TextRank", "coverage"),
        ("LexRank vs Lead-3 (Coverage)", "Lead-3", "LexRank", "coverage"),
        ("TextRank vs TF-IDF (Coverage)", "TF-IDF", "TextRank", "coverage"),
        ("LexRank vs TextRank (Coverage)", "TextRank", "LexRank", "coverage"),
        ("TF-IDF + Position vs TF-IDF (TitleSim)", "TF-IDF", "TF-IDF + Position", "title_sim"),
        ("TextRank + Position vs TextRank (TitleSim)", "TextRank", "TextRank + Position", "title_sim"),
        ("LexRank + Position vs LexRank (TitleSim)", "LexRank", "LexRank + Position", "title_sim"),
        ("TF-IDF + MMR vs TF-IDF (Redundancy)", "TF-IDF", "TF-IDF + MMR", "redundancy"),
        ("TextRank + MMR vs TextRank (Redundancy)", "TextRank", "TextRank + MMR", "redundancy"),
        ("LexRank + MMR vs LexRank (Redundancy)", "LexRank", "LexRank + MMR", "redundancy"),
        ("TF-IDF + MMR vs TF-IDF (Coverage)", "TF-IDF", "TF-IDF + MMR", "coverage"),
        ("TextRank + MMR vs TextRank (Coverage)", "TextRank", "TextRank + MMR", "coverage"),
        ("LexRank + MMR vs LexRank (Coverage)", "LexRank", "LexRank + MMR", "coverage"),
        ("TextRank + Position + MMR vs TextRank (Redundancy)", "TextRank", "TextRank + Position + MMR", "redundancy"),
        ("LexRank + Position + MMR vs LexRank (Redundancy)", "LexRank", "LexRank + Position + MMR", "redundancy"),
    ]

    def _compute_paired_suite(metrics_dict: Dict[str, List[Dict[str, float]]]) -> List[Dict[str, Any]]:
        suite = []
        for label, m_a, m_b, metric_k in paired_hypotheses:
            if m_a in metrics_dict and m_b in metrics_dict and metrics_dict[m_a] and metrics_dict[m_b]:
                vals_a = [x[metric_k] for x in metrics_dict[m_a]]
                vals_b = [x[metric_k] for x in metrics_dict[m_b]]
                comp = paired_statistical_comparison(vals_a, vals_b, n_bootstrap=2000)
                comp["comparison"] = label
                comp["method_a"] = m_a
                comp["method_b"] = m_b
                comp["metric"] = metric_k
                suite.append(comp)
        return apply_holm_bonferroni(suite)

    paired_full = _compute_paired_suite(full_res["per_article_tfidf_metrics"])
    paired_eval45 = _compute_paired_suite(eval_res["per_article_tfidf_metrics"])

    # 5. Qualitative Examples (12 articles)
    logger.info("Step 5: Extracting 12 Representative Qualitative Examples...")
    qualitative_12 = build_qualitative_examples(
        full_articles,
        full_res["per_article_selections"],
        full_res["per_article_tfidf_metrics"],
        num_examples=12,
    )

    # 6. Robustness Experiments (k=3, k=5, ratio=20%)
    logger.info("Step 6: Running Robustness Experiments across k=3, k=5, and 20% compression ratio...")
    robustness_res = run_robustness_experiments(
        eval_articles,
        corpus_idf=active_idf,
        alpha=best_alpha,
        lambda_param=best_lambda,
        lexrank_tau=best_tau,
    )

    # Save all output files without overwriting different prefixes
    intrinsic_out = {
        "accounting": full_res["accounting"],
        "hyperparameters": full_res["hyperparameters"],
        "neural_models_status": full_res["neural_models_status"],
        "full_corpus_2400_tfidf_space": full_res["aggregated_tfidf_space"],
        "full_corpus_2400_native_space": full_res["aggregated_native_space"],
        "eval_subset_45_tfidf_space": eval_res["aggregated_tfidf_space"],
        "eval_subset_45_native_space": eval_res["aggregated_native_space"],
        "robustness_experiments_eval45": robustness_res,
    }
    with open(res_dir / "intrinsic_metrics.json", "w", encoding="utf-8") as f:
        json.dump(intrinsic_out, f, ensure_ascii=False, indent=2)

    with open(res_dir / "raw_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "eval_subset_45_selections": eval_res["per_article_selections"],
                "full_corpus_accounting": full_res["accounting"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(res_dir / "statistical_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "distributions_full_2400": distributions_full,
                "paired_tests_full_2400": paired_full,
                "paired_tests_eval_45": paired_eval45,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(res_dir / "qualitative_examples.json", "w", encoding="utf-8") as f:
        json.dump(qualitative_12, f, ensure_ascii=False, indent=2)

    logger.info("=" * 118)
    logger.info(
        f"{'Method':<26} | {'Coverage':>8} | {'TitleSim':>8} | {'Redund.':>8} | "
        f"{'Coher.':>8} | {'OrderCont':>9} | {'RelPos':>8} | {'Lead3%':>7} | {'Time(s)':>7}"
    )
    logger.info("-" * 118)
    for m_name, v in full_res["aggregated_tfidf_space"].items():
        logger.info(
            f"{m_name:<26} | {v['coverage']:>8.4f} | {v['title_sim']:>8.4f} | {v['redundancy']:>8.4f} | "
            f"{v['coherence']:>8.4f} | {v['order_continuity']:>9.4f} | {v['mean_rel_pos']:>8.4f} | "
            f"{v['lead3_overlap']*100:>6.1f}% | {v['runtime_sec']:>7.2f}"
        )
    logger.info("=" * 118)
    logger.info(f"All experiment artifacts saved to {res_dir} (Log: {log_path})")


if __name__ == "__main__":
    main()