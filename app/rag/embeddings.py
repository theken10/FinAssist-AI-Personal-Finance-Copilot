"""Embedding backends.

* ``sentence-transformers`` - real semantic embeddings (production / eval path).
* ``hash`` - dependency-light lexical embedding (stemmed unigrams+bigrams, hashed, L2-normalised).
  Lets tests, CI and offline demos run with zero model downloads.
"""
import re
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, HashingVectorizer, TfidfTransformer

from app.config import Settings

_TOKEN = re.compile(r"[a-z0-9]+")
_SUFFIXES = ("ing", "ed", "es", "s")


def _stem(tok: str) -> str:
    for suf in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            tok = tok[: -len(suf)]
            break
    if tok.endswith("e") and len(tok) > 4:
        tok = tok[:-1]
    return tok


def _analyzer(text: str) -> list[str]:
    toks = [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]
    return toks


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Lexical embedder. ``fit`` learns IDF weights from the KB so generic words
    ('account', 'card') count for less than rare, discriminative ones ('NEFT', 'UPI')."""

    dim = 2048

    def __init__(self) -> None:
        self._vec = HashingVectorizer(
            n_features=self.dim, alternate_sign=False, norm=None, analyzer=_analyzer
        )
        self._tfidf: TfidfTransformer | None = None

    def fit(self, corpus: list[str]) -> None:
        self._tfidf = TfidfTransformer(sublinear_tf=True).fit(self._vec.transform(corpus))

    def embed(self, texts: list[str]) -> list[list[float]]:
        m = self._vec.transform(texts)
        m = self._tfidf.transform(m) if self._tfidf is not None else m
        if self._tfidf is None:
            from sklearn.preprocessing import normalize
            m = normalize(m)
        return m.toarray().astype(np.float32).tolist()


class STEmbedder:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, lazy

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True).tolist()


def get_embedder(settings: Settings) -> Embedder:
    if settings.embedding_backend == "sentence-transformers":
        return STEmbedder(settings.embedding_model)
    return HashEmbedder()
