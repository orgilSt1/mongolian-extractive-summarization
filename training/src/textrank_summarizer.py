"""
TextRank Extractive Summarizer Module (Mihalcea & Tarau, 2004).
Constructs a continuous weighted undirected graph where edge weights W_{ij}
are the exact cosine similarities between sentence vectors (with self-loops zeroed),
and computes stationary PageRank centrality scores via power iteration.
"""

from typing import Dict, List
import numpy as np
from .position_scoring import apply_position_bonus, min_max_normalize
from .mmr import select_mmr, select_top_k


def compute_textrank_scores(
    sim_matrix: np.ndarray,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    """Computes continuous weighted TextRank PageRank centrality scores."""
    n = sim_matrix.shape[0]
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([1.0])

    graph = sim_matrix.copy().astype(np.float64)
    np.fill_diagonal(graph, 0.0)

    row_sums = graph.sum(axis=1, keepdims=True)
    transition = np.where(row_sums > 1e-12, graph / np.maximum(row_sums, 1e-12), 1.0 / n)

    scores = np.ones(n, dtype=np.float64) / n
    teleport = np.ones(n, dtype=np.float64) / n

    for _ in range(max_iter):
        prev = scores.copy()
        scores = (1.0 - damping) * teleport + damping * (transition.T @ prev)
        if np.linalg.norm(scores - prev, ord=1) < tol:
            break

    return min_max_normalize(scores)


def run_textrank_family(
    sim_matrix: np.ndarray,
    k: int = 3,
    damping: float = 0.85,
    alpha: float = 0.20,
    lambda_param: float = 0.70,
) -> Dict[str, List[int]]:
    """Runs all 4 variants of the TextRank family."""
    base_scores = compute_textrank_scores(sim_matrix, damping=damping)
    pos_scores = apply_position_bonus(base_scores, alpha=alpha)
    return {
        "TextRank": select_top_k(base_scores, k),
        "TextRank + Position": select_top_k(pos_scores, k),
        "TextRank + MMR": select_mmr(base_scores, sim_matrix, k, lambda_param=lambda_param),
        "TextRank + Position + MMR": select_mmr(pos_scores, sim_matrix, k, lambda_param=lambda_param),
    }
