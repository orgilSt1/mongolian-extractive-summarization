"""
LexRank Extractive Summarizer Module (Erkan & Radev, 2004).
Distinct from TextRank:
  1. Applies an explicit similarity threshold tau (e.g. tau = 0.10 tuned on dev set)
     to filter out weak/noisy lexical overlaps and construct an unweighted adjacency
     graph A_{ij} = 1 if Sim(S_i, S_j) >= tau else 0 (including self-connections or degree normalization).
  2. Normalizes each row by vertex degree d_i = sum_j A_{ij} to form a discrete Markov chain
     transition matrix B_{ij} = A_{ij} / d_i.
  3. Computes the stationary eigenvector distribution with damping factor d = 0.85 via power method.
"""

from typing import Dict, List
import numpy as np
from .position_scoring import apply_position_bonus, min_max_normalize
from .mmr import select_mmr, select_top_k


def compute_lexrank_scores(
    sim_matrix: np.ndarray,
    threshold: float = 0.10,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    """
    Computes thresholded LexRank centrality scores (Erkan & Radev, 2004, Section 3.2).
    Edges with cosine similarity < threshold are pruned (set to 0), and surviving edges
    are unweighted (set to 1.0) before degree normalization and damped power iteration.
    """
    n = sim_matrix.shape[0]
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([1.0])

    # Discrete thresholded adjacency matrix (excluding self-loops to highlight inter-sentence consensus;
    # isolated nodes receive uniform transition probability)
    adj = (sim_matrix >= threshold).astype(np.float64)
    np.fill_diagonal(adj, 0.0)

    degrees = adj.sum(axis=1, keepdims=True)
    transition = np.where(degrees > 0, adj / np.maximum(degrees, 1.0), 1.0 / n)

    scores = np.ones(n, dtype=np.float64) / n
    teleport = np.ones(n, dtype=np.float64) / n

    for _ in range(max_iter):
        prev = scores.copy()
        scores = (1.0 - damping) * teleport + damping * (transition.T @ prev)
        if np.linalg.norm(scores - prev, ord=1) < tol:
            break

    return min_max_normalize(scores)


def run_lexrank_family(
    sim_matrix: np.ndarray,
    k: int = 3,
    threshold: float = 0.10,
    damping: float = 0.85,
    alpha: float = 0.20,
    lambda_param: float = 0.70,
) -> Dict[str, List[int]]:
    """Runs all 4 variants of the LexRank family."""
    base_scores = compute_lexrank_scores(sim_matrix, threshold=threshold, damping=damping)
    pos_scores = apply_position_bonus(base_scores, alpha=alpha)
    return {
        "LexRank": select_top_k(base_scores, k),
        "LexRank + Position": select_top_k(pos_scores, k),
        "LexRank + MMR": select_mmr(base_scores, sim_matrix, k, lambda_param=lambda_param),
        "LexRank + Position + MMR": select_mmr(pos_scores, sim_matrix, k, lambda_param=lambda_param),
    }
