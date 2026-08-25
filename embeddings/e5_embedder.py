"""E5 embedder implementation using sentence-transformers with local caching."""
from __future__ import annotations

# Suppress progress bars BEFORE any imports that might use tqdm
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import logging
from pathlib import Path
from typing import Optional

from .base import Embedder

# Local model cache directory
MODEL_CACHE_DIR = Path(os.environ.get("E5_MODEL_CACHE", Path.home() / ".cache" / "e5_models"))
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Suppress logging from HF libraries
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.CRITICAL)
logging.getLogger("huggingface_hub.utils._auth").setLevel(logging.CRITICAL)  # Suppress auth warning

# Singleton instance
_E5_INSTANCE: Optional["E5Embedder"] = None


def get_e5_embedder(
    model_name: str = "intfloat/e5-small-v2",
    device: Optional[str] = None,
    batch_size: int = 32,
    normalize: bool = True,
) -> "E5Embedder":
    """Get or create singleton E5Embedder instance."""
    global _E5_INSTANCE
    if _E5_INSTANCE is None:
        _E5_INSTANCE = E5Embedder(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            normalize=normalize,
        )
    return _E5_INSTANCE


def reset_e5_embedder() -> None:
    """Reset singleton (useful for testing or model switching)."""
    global _E5_INSTANCE
    _E5_INSTANCE = None


class E5Embedder:
    """E5-family embedder (intfloat/e5-*) with passage/query prefixes."""

    def __init__(
        self,
        model_name: str = "intfloat/e5-small-v2",
        device: Optional[str] = None,
        batch_size: int = 32,
        normalize: bool = True,
    ):
        import sys
        from contextlib import redirect_stderr
        from io import StringIO

        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize

        # Use local cache directory - suppress stderr during import AND init to hide HF auth warning
        with redirect_stderr(StringIO()):
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(
                model_name,
                device=device,
                cache_folder=str(MODEL_CACHE_DIR),
                local_files_only=False,
            )
        self._model.tokenizer.model_max_length = 512
        # Use get_embedding_dimension (newer API), fallback for older versions
        self._dimension = getattr(self._model, 'get_embedding_dimension',
                                   lambda: self._model.get_sentence_embedding_dimension())()

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed passages with 'passage: ' prefix."""
        passages = [f"passage: {t}" for t in texts]
        embeddings = self._model.encode(
            passages,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed query with 'query: ' prefix."""
        embedding = self._model.encode(
            f"query: {query}",
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embedding.tolist()