"""
Maximal Marginal Relevance (MMR) Sentence Selection Module (Carbonell & Goldstein, 1998).
Implements:
  MMR(S_i) = lambda * Rel(S_i) - (1 - lambda) * max_{S_j in Selected} Sim(S_i, S_j)
and returns selected sentence indices ordered chronologically as in the source document.
"""

from typing import List
import numpy as np
from .position_scoring import min_max_normalize


def select_top_k(scores: np.ndarray, k: int) -> List[int]:
    """Selects top-k highest-scoring sentences and sorts their indices in original document order."""
    n = len(scores)
    if n <= k:
        return list(range(n))
    # Deterministic tie-break: higher score first; on equal scores the sentence that appears
    # EARLIER in the document wins. (A plain np.argsort(...)[::-1] is not stable, so equal scores,
    # which are frequent in thresholded LexRank graphs, would give platform-dependent selections.)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.lexsort((np.arange(n), -scores))
    return sorted(int(i) for i in order[:k])


def select_mmr(
    relevance_scores: np.ndarray,
    sim_matrix: np.ndarray,
    k: int,
    lambda_param: float = 0.70,
) -> List[int]:
    """
    Iteratively selects k sentences maximizing Marginal Relevance:
      1. Picks highest-relevance sentence first.
      2. Penalizes candidate sentences by their maximum cosine similarity to already selected sentences.
      3. Sorts the final k selected indices in ascending document order.
    """
    n = len(relevance_scores)
    if n <= k:
        return list(range(n))

    rel = min_max_normalize(relevance_scores)
    selected: List[int] = []
    candidates = set(range(n))

    first_idx = int(np.argmax(rel))
    selected.append(first_idx)
    candidates.remove(first_idx)

    while len(selected) < k and candidates:
        best_idx = -1
        best_mmr = -1e9
        for idx in sorted(candidates):  # deterministic order: earlier sentence wins exact ties
            redundancy = max(float(sim_matrix[idx, j]) for j in selected)
            mmr_score = lambda_param * float(rel[idx]) - (1.0 - lambda_param) * redundancy
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        selected.append(best_idx)
        candidates.remove(best_idx)

    return sorted(selected)
