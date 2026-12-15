"""
TF-IDF Extractive Summarizer Module.
Supports two IDF regimes:
  1. Corpus-level IDF (primary): IDF(w) = log((1 + N_articles) / (1 + DF_articles(w))) + 1
     computed across all articles in the news corpus so key topic terms repeated across
     multiple sentences of a single article are NOT penalized.
  2. Within-Article Sentence-level IDF (ablation): IDF(w) computed across the sentences
     of the current article only.
"""

import collections
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
from .preprocessing import tokenize_normalized_mn
from .position_scoring import apply_position_bonus, min_max_normalize
from .mmr import select_mmr, select_top_k


class CorpusIDFTable:
    """Precomputes and stores corpus-wide document frequencies across all articles."""

    def __init__(self, articles: List[ dict ]) -> None:
        self.num_articles = len(articles)
        self.doc_freq: Dict[str, int] = collections.Counter()
        for art in articles:
            sents = art.get("txt", [])
            title = art.get("Title", "")
            doc_tokens = set()
            for text in sents + ([title] if title else []):
                doc_tokens.update(tokenize_normalized_mn(text))
            for tok in doc_tokens:
                self.doc_freq[tok] += 1

    def get_idf(self, word: str) -> float:
        df = self.doc_freq.get(word, 0)
        return math.log((1.0 + self.num_articles) / (1.0 + df)) + 1.0


def build_tfidf_matrix(
    sentences: List[str],
    extra_texts: Optional[List[str]] = None,
    corpus_idf: Optional[CorpusIDFTable] = None,
) -> np.ndarray:
    """
    Builds L2-normalized TF-IDF matrix for `sentences` (+ optional `extra_texts` like Title).
    If `corpus_idf` is provided, uses corpus-level IDF; otherwise uses within-article sentence IDF.
    """
    all_texts = sentences + (extra_texts if extra_texts else [])
    tokenized = [tokenize_normalized_mn(s) for s in all_texts]
    vocab = sorted({w for doc in tokenized for w in doc})
    if not vocab:
        return np.zeros((len(all_texts), 1), dtype=np.float64)

    vocab_idx = {w: i for i, w in enumerate(vocab)}
    n_sents = len(sentences)

    sent_df: Dict[str, int] = collections.Counter()
    if corpus_idf is None:
        for doc in tokenized[:n_sents]:
            for w in set(doc):
                sent_df[w] += 1

    mat = np.zeros((len(all_texts), len(vocab)), dtype=np.float64)
    for row_i, doc in enumerate(tokenized):
        if not doc:
            continue
        tf = collections.Counter(doc)
        doc_len = len(doc)
        for w, cnt in tf.items():
            col_i = vocab_idx[w]
            if corpus_idf is not None:
                idf = corpus_idf.get_idf(w)
            else:
                idf = math.log((1.0 + n_sents) / (1.0 + sent_df[w])) + 1.0
            mat[row_i, col_i] = (cnt / doc_len) * idf

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def cosine_sim_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Computes pairwise cosine similarity matrix for L2-normalized sentence vectors."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = embeddings / norms
    return np.clip(normed @ normed.T, 0.0, 1.0)


def compute_tfidf_scores(sent_embeddings: np.ndarray) -> np.ndarray:
    """Computes sentence centrality as cosine similarity to the article TF-IDF centroid."""
    if len(sent_embeddings) == 0:
        return np.array([])
    centroid = np.mean(sent_embeddings, axis=0)
    c_norm = np.linalg.norm(centroid)
    if c_norm > 0:
        centroid = centroid / c_norm
    return min_max_normalize(sent_embeddings @ centroid)


def run_tfidf_family(
    sent_embeddings: np.ndarray,
    sim_matrix: np.ndarray,
    k: int = 3,
    alpha: float = 0.20,
    lambda_param: float = 0.70,
) -> Dict[str, List[int]]:
    """Runs all 4 variants of the TF-IDF family under identical inputs."""
    base_scores = compute_tfidf_scores(sent_embeddings)
    pos_scores = apply_position_bonus(base_scores, alpha=alpha)
    return {
        "TF-IDF": select_top_k(base_scores, k),
        "TF-IDF + Position": select_top_k(pos_scores, k),
        "TF-IDF + MMR": select_mmr(base_scores, sim_matrix, k, lambda_param=lambda_param),
        "TF-IDF + Position + MMR": select_mmr(pos_scores, sim_matrix, k, lambda_param=lambda_param),
    }
