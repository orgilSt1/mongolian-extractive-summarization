"""
Position-Based Sentence Scoring Module.
Implements:
  Score_new(S_i) = Score_norm(S_i) + alpha * PositionBonus(S_i)
where both Score_norm(S_i) and PositionBonus(S_i) are bounded in [0, 1]
so that position bonus acts as a controlled prior without overwhelming content salience.
"""

import numpy as np


def min_max_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalizes an array of base scores to [0, 1]."""
    if len(scores) == 0:
        return scores
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    if s_max - s_min < 1e-12:
        return np.ones_like(scores, dtype=np.float64) * 0.5
    return (scores - s_min) / (s_max - s_min)


def compute_position_bonus(n_sentences: int, mode: str = "exp_decay") -> np.ndarray:
    """
    Computes sentence position bonus in [0, 1]:
      - exp_decay: exp(-2 * i / N), smoothly rewarding inverted-pyramid news lead sentences.
      - linear: 1 - i / (N - 1)
      - inverse: 1 / (1 + i)
    """
    if n_sentences <= 1:
        return np.ones(n_sentences, dtype=np.float64)
    indices = np.arange(n_sentences, dtype=np.float64)
    if mode == "linear":
        return 1.0 - (indices / (n_sentences - 1))
    if mode == "inverse":
        return 1.0 / (1.0 + indices)
    return np.exp(-2.0 * indices / n_sentences)


def apply_position_bonus(
    base_scores: np.ndarray,
    alpha: float = 0.20,
    mode: str = "exp_decay",
) -> np.ndarray:
    """Combines min-max normalized base scores with alpha-weighted position bonus."""
    norm_base = min_max_normalize(base_scores)
    pos_bonus = compute_position_bonus(len(base_scores), mode=mode)
    return norm_base + alpha * pos_bonus
