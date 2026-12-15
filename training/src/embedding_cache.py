"""
Embedding cache with provenance metadata.

Every cache stores a metadata JSON (model, tokenizer, pooling, max_length, sentence hash, library
versions, device, runtime) and is reused ONLY if the identity fields match the current run exactly.
A shape check alone is not enough: a cache from another model or sentence order has the same shape.
"""

import hashlib
import json
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def sentences_sha256(sentences: List[str]) -> str:
    h = hashlib.sha256()
    for s in sentences:
        h.update(s.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def library_versions() -> Dict[str, str]:
    out = {"python": platform.python_version(), "numpy": np.__version__}
    for name in ("torch", "transformers", "sentence_transformers", "tokenizers", "sentencepiece"):
        try:
            mod = __import__(name)
            out[name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            out[name] = "not_installed"
    return out


# Keys that must match for a cache to be reused. Versions/device are recorded but not required
# to match (they are reported), because float differences between devices are tiny.
IDENTITY_KEYS = ("model_name", "tokenizer_class", "tokenizer_is_fast", "pooling",
                 "max_length", "n_sentences", "sentences_sha256", "embedding_dim")


def load_cache(cache_path: Optional[Path], identity: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Returns {'embeddings', 'meta'} if a valid matching cache exists, else None.
    Raises if a cache exists but its identity does not match (never silently reuse or overwrite)."""
    if cache_path is None or not cache_path.exists():
        return None
    data = np.load(cache_path, allow_pickle=False)
    if "meta_json" not in data.files:
        raise RuntimeError(f"Cache {cache_path} has no provenance metadata (unknown format). "
                           f"Delete or move it to recompute.")
    meta = json.loads(str(data["meta_json"]))
    mismatch = {k: (meta.get(k), identity.get(k)) for k in IDENTITY_KEYS if meta.get(k) != identity.get(k)}
    if mismatch:
        raise RuntimeError(f"Cache {cache_path} does not match the current run: {mismatch}. "
                           f"Delete or move it to recompute.")
    emb = data["embeddings"]
    if emb.shape != (identity["n_sentences"], identity["embedding_dim"]) or not np.isfinite(emb).all():
        raise RuntimeError(f"Cache {cache_path} is corrupt (shape {emb.shape} or non-finite values).")
    return {"embeddings": emb, "meta": meta}


def save_cache(cache_path: Optional[Path], embeddings: np.ndarray, meta: Dict[str, Any]) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, embeddings=embeddings, meta_json=np.array(json.dumps(meta, ensure_ascii=False)))
    tmp.replace(cache_path)
    cache_path.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def resolve_device(requested: Optional[str]) -> str:
    """'auto' -> cuda, then mps, then cpu 
    An explicit device that is unavailable raises instead of silently falling back."""
    import torch  # type: ignore
    req = (requested or "auto").lower()
    has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else ("mps" if has_mps else "cpu")
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=cuda requested but CUDA is not available.")
    if req == "mps" and not has_mps:
        raise RuntimeError("device=mps requested but MPS is not available.")
    return req
