"""
Mongolian SBERT Extractive Summarizer Module (`gmunkhtur/paraphrase-mongolian-minilm-mn_v2`).
Implements:
  - SentenceTransformer API with native Siamese mean pooling (384 dimensions)
  - L2 normalization & cosine similarity to document centroid
  - Device from config (auto = CUDA > MPS > CPU), batch encoding, disk caching, and memory/runtime profiling
"""

import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .position_scoring import apply_position_bonus, min_max_normalize
from .mmr import select_mmr, select_top_k
from .tfidf_summarizer import cosine_sim_matrix
from .embedding_cache import library_versions, load_cache, resolve_device, save_cache, sentences_sha256


class MongolianSBERTEncoder:
    """Encoder wrapper for `gmunkhtur/paraphrase-mongolian-minilm-mn_v2`.

    Device from config ('auto' = cuda > mps > cpu); provenance-checked embedding cache.
    The model's own max_seq_length is used and recorded in the cache metadata.
    """

    def __init__(
        self,
        model_name: str = "gmunkhtur/paraphrase-mongolian-minilm-mn_v2",
        device: Optional[str] = "auto",
    ) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model_name = model_name
        self.device = resolve_device(device)
        self.model = SentenceTransformer(model_name, device=self.device)
        self.embedding_dim = int(self.model.get_sentence_embedding_dimension() or 384)
        tok = getattr(self.model, "tokenizer", None)
        self.tokenizer_class = type(tok).__name__ if tok is not None else "unknown"
        self.tokenizer_is_fast = bool(getattr(tok, "is_fast", False))
        self.max_length = int(getattr(self.model, "max_seq_length", 0) or 0)
        print(f"[SBERT] tokenizer={self.tokenizer_class} is_fast={self.tokenizer_is_fast} "
              f"max_seq_length={self.max_length} device={self.device}")

    def _identity(self, sentences: List[str]) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "tokenizer_class": self.tokenizer_class,
            "tokenizer_is_fast": self.tokenizer_is_fast,
            "pooling": "sentence_transformer_mean",
            "max_length": self.max_length,
            "n_sentences": len(sentences),
            "sentences_sha256": sentences_sha256(sentences),
            "embedding_dim": self.embedding_dim,
        }

    def encode_sentences(
        self,
        sentences: List[str],
        batch_size: int = 64,
        cache_path: Optional[Path] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Encodes natural Cyrillic sentences using SentenceTransformer with L2 normalization."""
        identity = self._identity(sentences)
        cached = load_cache(cache_path, identity)
        if cached is not None:
            return cached["embeddings"], {**cached["meta"], "cached": True, "cache_file": cache_path.name}

        tracemalloc.start()
        t0 = time.time()
        embs = self.model.encode(
            sentences,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        mat = np.asarray(embs, dtype=np.float64)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat = mat / norms

        elapsed = time.time() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = round(peak_bytes / (1024 * 1024), 2)

        meta = {
            **identity,
            "device": self.device,
            "batch_size": batch_size,
            "runtime_sec": round(elapsed, 3),
            "sents_per_sec": round(len(sentences) / max(elapsed, 1e-6), 2),
            "peak_memory_mb": peak_mb,
            "library_versions": library_versions(),
        }
        save_cache(cache_path, mat, meta)
        return mat, {**meta, "cached": False}


def run_sbert_family(
    sent_embeddings: np.ndarray,
    k: int = 3,
    alpha: float = 0.20,
    lambda_param: float = 0.70,
) -> Dict[str, List[int]]:
    """Runs all 4 variants of the Mongolian SBERT family."""
    sim_matrix = cosine_sim_matrix(sent_embeddings)
    centroid = np.mean(sent_embeddings, axis=0)
    c_norm = np.linalg.norm(centroid)
    if c_norm > 0:
        centroid = centroid / c_norm
    base_scores = min_max_normalize(sent_embeddings @ centroid)
    pos_scores = apply_position_bonus(base_scores, alpha=alpha)
    return {
        "SBERT": select_top_k(base_scores, k),
        "SBERT + Position": select_top_k(pos_scores, k),
        "SBERT + MMR": select_mmr(base_scores, sim_matrix, k, lambda_param=lambda_param),
        "SBERT + Position + MMR": select_mmr(pos_scores, sim_matrix, k, lambda_param=lambda_param),
    }
