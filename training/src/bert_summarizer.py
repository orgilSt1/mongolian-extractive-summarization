"""
Mongolian BERT Extractive Summarizer Module (`tugstugi/bert-base-mongolian-cased`).
Implements:
  - AutoTokenizer with explicit `use_fast` (default False, SentencePiece); no silent fallback
  - AutoModel extraction of `last_hidden_state` (768 dimensions)
  - Attention-Mask-Weighted Mean Pooling (excluding [PAD] tokens) rather than raw [CLS]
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


class MongolianBERTEncoder:
    """Encoder wrapper for `tugstugi/bert-base-mongolian-cased` with masked mean pooling.

    * The tokenizer type is explicit (`use_fast` from config); a load failure is fatal, there is
      no fallback to a different tokenizer (different tokenizers give different embeddings).
    * Device from config ('auto' = cuda > mps > cpu); an explicitly requested device never falls back.
    * The embedding cache stores provenance metadata and is reused only on an exact match.
    * The tokenizer has one more token (<pad>, id 32000) than the model's embedding table (32000 rows):
      the table is resized, the new pad row is zeroed and config.pad_token_id is aligned.
      Masked mean pooling ignores pad positions, so this does not affect sentence vectors.
    """

    def __init__(
        self,
        model_name: str = "tugstugi/bert-base-mongolian-cased",
        max_length: int = 256,
        device: Optional[str] = "auto",
        use_fast: bool = False,
    ) -> None:
        import torch  # type: ignore
        from transformers import AutoModel, AutoTokenizer  # type: ignore

        self.torch = torch
        self.model_name = model_name
        self.max_length = max_length
        self.device = resolve_device(device)

        # Explicit tokenizer choice; any failure is fatal (no fallback).
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=use_fast)
        self.tokenizer_class = type(self.tokenizer).__name__
        self.tokenizer_is_fast = bool(getattr(self.tokenizer, "is_fast", False))
        if self.tokenizer_is_fast != bool(use_fast):
            raise RuntimeError(f"Requested use_fast={use_fast} but got {self.tokenizer_class} (is_fast={self.tokenizer_is_fast}).")

        self.model = AutoModel.from_pretrained(model_name)
        tokenizer_size = len(self.tokenizer)
        embedding_size = self.model.get_input_embeddings().num_embeddings
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            raise ValueError("BERT tokenizer has no padding token.")
        self.resized_from = None
        if tokenizer_size > embedding_size:
            print(f"[BERT] Resizing token embeddings: {embedding_size} -> {tokenizer_size}")
            self.model.resize_token_embeddings(tokenizer_size)
            with torch.no_grad():
                self.model.get_input_embeddings().weight[pad_id].zero_()
            self.resized_from = embedding_size
        self.model.config.pad_token_id = pad_id
        self.model = self.model.to(self.device)
        self.model.eval()
        self.embedding_dim = int(getattr(self.model.config, "hidden_size", 768))
        print(f"[BERT] tokenizer={self.tokenizer_class} is_fast={self.tokenizer_is_fast} "
              f"len={tokenizer_size} pad_id={pad_id} device={self.device}")

    def _identity(self, sentences: List[str]) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "tokenizer_class": self.tokenizer_class,
            "tokenizer_is_fast": self.tokenizer_is_fast,
            "pooling": "mean_masked",
            "max_length": self.max_length,
            "n_sentences": len(sentences),
            "sentences_sha256": sentences_sha256(sentences),
            "embedding_dim": self.embedding_dim,
        }

    def encode_sentences(
        self,
        sentences: List[str],
        batch_size: int = 32,
        cache_path: Optional[Path] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Encodes natural Cyrillic sentences using attention-mask-weighted Mean Pooling."""
        identity = self._identity(sentences)
        cached = load_cache(cache_path, identity)
        if cached is not None:
            m = cached["meta"]
            return cached["embeddings"], {**m, "cached": True, "cache_file": cache_path.name}

        tracemalloc.start()
        t0 = time.time()
        all_vecs = []

        with self.torch.no_grad():
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i : i + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                outputs = self.model(**encoded)
                last_hidden = outputs.last_hidden_state  # [B, L, 768]
                mask = encoded["attention_mask"].unsqueeze(-1).expand(last_hidden.size()).float()
                sum_embeddings = self.torch.sum(last_hidden * mask, dim=1)
                sum_mask = self.torch.clamp(mask.sum(dim=1), min=1e-9)
                mean_pooled = (sum_embeddings / sum_mask).cpu().numpy()
                all_vecs.append(mean_pooled)

        mat = np.vstack(all_vecs).astype(np.float64)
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
            "vocab_resized_from": self.resized_from,
            "batch_size": batch_size,
            "runtime_sec": round(elapsed, 3),
            "sents_per_sec": round(len(sentences) / max(elapsed, 1e-6), 2),
            "peak_memory_mb": peak_mb,
            "library_versions": library_versions(),
        }
        save_cache(cache_path, mat, meta)
        return mat, {**meta, "cached": False}


def run_bert_family(
    sent_embeddings: np.ndarray,
    k: int = 3,
    alpha: float = 0.20,
    lambda_param: float = 0.70,
) -> Dict[str, List[int]]:
    """Runs all 4 variants of the Mongolian BERT family."""
    sim_matrix = cosine_sim_matrix(sent_embeddings)
    centroid = np.mean(sent_embeddings, axis=0)
    c_norm = np.linalg.norm(centroid)
    if c_norm > 0:
        centroid = centroid / c_norm
    base_scores = min_max_normalize(sent_embeddings @ centroid)
    pos_scores = apply_position_bonus(base_scores, alpha=alpha)
    return {
        "BERT": select_top_k(base_scores, k),
        "BERT + Position": select_top_k(pos_scores, k),
        "BERT + MMR": select_mmr(base_scores, sim_matrix, k, lambda_param=lambda_param),
        "BERT + Position + MMR": select_mmr(pos_scores, sim_matrix, k, lambda_param=lambda_param),
    }
