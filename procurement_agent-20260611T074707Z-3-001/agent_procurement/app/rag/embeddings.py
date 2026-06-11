"""
Embedding service: tries sentence-transformers first, falls back to TF-IDF vectors.
"""
from typing import List
import numpy as np
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class TFIDFEmbedder:
    """Lightweight deterministic TF-IDF-style embedder. No downloads needed."""
    def __init__(self, dim: int = 384):
        self.dim = dim
        self._vocab: dict = {}

    def _tokenize(self, text: str) -> List[str]:
        import re
        return re.findall(r"[a-z]+", text.lower())

    def _fit_token(self, token: str) -> int:
        if token not in self._vocab:
            self._vocab[token] = len(self._vocab) % self.dim
        return self._vocab[token]

    def encode(self, texts: List[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = self._tokenize(text)
            if not tokens:
                continue
            counts = {}
            for t in tokens:
                idx = self._fit_token(t)
                counts[idx] = counts.get(idx, 0) + 1
            for idx, cnt in counts.items():
                vecs[i, idx] += cnt / len(tokens)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        return (vecs / norms).astype(np.float32)


class EmbeddingService:
    def __init__(self):
        self._model = None
        self.model_name = settings.EMBEDDING_MODEL
        self.dim = settings.EMBEDDING_DIM

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            logger.info("Sentence-transformers model loaded")
        except Exception as e:
            logger.warning(f"Sentence-transformers unavailable ({e}), using TF-IDF embedder")
            self._model = TFIDFEmbedder(dim=self.dim)
        return self._model

    def embed(self, texts: List[str]) -> np.ndarray:
        model = self._load()
        if isinstance(model, TFIDFEmbedder):
            return model.encode(texts)
        vecs = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return vecs.astype(np.float32)

    def embed_single(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


embedding_service = EmbeddingService()
