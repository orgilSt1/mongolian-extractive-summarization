"""
Unified Extractive Summarization Evaluation Module:
  1. Unicode-safe ROUGE-1, ROUGE-2, ROUGE-L (Precision, Recall, F1)
     - Supports both Raw Cyrillic tokenization (primary) and Morphologically Normalized tokenization (secondary).
  2. Intrinsic Evaluation Metrics (explicitly tagged by embedding space: Corpus-TF-IDF vs. Native Neural):
     - coverage (embedding-based semantic coverage proxy)
     - title_sim (title relevance)
     - redundancy (mean pairwise cosine similarity)
     - coherence (semantic similarity-based coherence proxy)
     - order_continuity (positional gap smoothness exp(-(i_{a+1}-i_a-1)/5))
     - mean_rel_pos (mean relative position in [0, 1])
     - lead3_overlap (overlap fraction with Lead-3 baseline)
"""

import collections
import math
from typing import Dict, List, Optional
import numpy as np
from .preprocessing import tokenize_normalized_mn, tokenize_raw_cyrillic


def _get_ngrams(tokens: List[str], n: int) -> collections.Counter:
    if len(tokens) < n:
        return collections.Counter()
    return collections.Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_rouge_n(
    pred_tokens: List[str],
    ref_tokens: List[str],
    n: int = 1,
) -> Dict[str, float]:
    """Computes exact ROUGE-N Precision, Recall, and F1."""
    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    pred_ngrams = _get_ngrams(pred_tokens, n)
    ref_ngrams = _get_ngrams(ref_tokens, n)
    if not pred_ngrams or not ref_ngrams:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    overlap = sum(min(cnt, ref_ngrams[g]) for g, cnt in pred_ngrams.items())
    prec = overlap / sum(pred_ngrams.values())
    rec = overlap / sum(ref_ngrams.values())
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1)}


def _lcs_length(x: List[str], y: List[str]) -> int:
    """Computes token-level Longest Common Subsequence length."""
    m, n = len(x), len(y)
    if m == 0 or n == 0:
        return 0
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        xi = x[i - 1]
        for j in range(1, n + 1):
            temp = dp[j]
            if xi == y[j - 1]:
                dp[j] = prev + 1
            else:
                if dp[j - 1] > dp[j]:
                    dp[j] = dp[j - 1]
            prev = temp
    return dp[n]


def compute_rouge_l(pred_tokens: List[str], ref_tokens: List[str]) -> Dict[str, float]:
    """Computes summary-level ROUGE-L Precision, Recall, and F1."""
    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    lcs = _lcs_length(pred_tokens, ref_tokens)
    prec = lcs / len(pred_tokens)
    rec = lcs / len(ref_tokens)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1)}


def evaluate_rouge_pair(
    pred_sentences: List[str],
    ref_sentences: List[str],
    normalized: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Computes ROUGE-1, ROUGE-2, and ROUGE-L between predicted and reference summaries."""
    pred_text = " ".join(pred_sentences)
    ref_text = " ".join(ref_sentences)
    if normalized:
        pred_toks = tokenize_normalized_mn(pred_text, remove_stopwords=False, strip_suffixes=True)
        ref_toks = tokenize_normalized_mn(ref_text, remove_stopwords=False, strip_suffixes=True)
    else:
        pred_toks = tokenize_raw_cyrillic(pred_text)
        ref_toks = tokenize_raw_cyrillic(ref_text)

    return {
        "rouge1": compute_rouge_n(pred_toks, ref_toks, n=1),
        "rouge2": compute_rouge_n(pred_toks, ref_toks, n=2),
        "rougeL": compute_rouge_l(pred_toks, ref_toks),
    }


def evaluate_intrinsic_metrics(
    selected_indices: List[int],
    sent_embeddings: np.ndarray,
    sim_matrix: np.ndarray,
    title_embedding: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Computes intrinsic evaluation metrics within the given `sent_embeddings` space.
    Can be called with Corpus-TF-IDF embeddings (shared comparison space) OR
    with BERT/SBERT embeddings (model-native semantic space).
    """
    n = sent_embeddings.shape[0]
    if not selected_indices or n == 0:
        return {
            "coverage": 0.0,
            "title_sim": 0.0,
            "redundancy": 0.0,
            "coherence": 0.0,
            "order_continuity": 0.0,
            "mean_rel_pos": 0.0,
            "lead3_overlap": 0.0,
        }

    doc_centroid = np.mean(sent_embeddings, axis=0)
    doc_norm = np.linalg.norm(doc_centroid)
    if doc_norm > 0:
        doc_centroid = doc_centroid / doc_norm

    sum_centroid = np.mean(sent_embeddings[selected_indices], axis=0)
    sum_norm = np.linalg.norm(sum_centroid)
    if sum_norm > 0:
        sum_centroid = sum_centroid / sum_norm

    coverage = float(np.clip(np.dot(sum_centroid, doc_centroid), 0.0, 1.0))

    title_sim = 0.0
    if title_embedding is not None:
        t_norm = np.linalg.norm(title_embedding)
        if t_norm > 0:
            title_sim = float(np.clip(np.dot(sum_centroid, title_embedding / t_norm), 0.0, 1.0))

    k = len(selected_indices)
    if k > 1:
        pair_sims = [
            float(sim_matrix[selected_indices[i], selected_indices[j]])
            for i in range(k)
            for j in range(i + 1, k)
        ]
        redundancy = float(np.mean(pair_sims))
        adj_sims = [
            float(sim_matrix[selected_indices[i], selected_indices[i + 1]])
            for i in range(k - 1)
        ]
        coherence = float(np.mean(adj_sims))
        gaps = [max(0, selected_indices[i + 1] - selected_indices[i] - 1) for i in range(k - 1)]
        order_continuity = float(np.mean([math.exp(-g / 5.0) for g in gaps]))
    else:
        redundancy = 0.0
        coherence = 1.0
        order_continuity = 1.0

    mean_rel_pos = float(np.mean([idx / max(n - 1, 1) for idx in selected_indices]))
    lead3_set = set(range(min(3, n)))
    lead3_overlap = len(set(selected_indices) & lead3_set) / max(k, 1)

    return {
        "coverage": coverage,
        "title_sim": title_sim,
        "redundancy": redundancy,
        "coherence": coherence,
        "order_continuity": order_continuity,
        "mean_rel_pos": mean_rel_pos,
        "lead3_overlap": lead3_overlap,
    }
