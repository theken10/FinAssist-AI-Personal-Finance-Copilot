from dataclasses import dataclass, field
import re

from app.rag.store import Hit, VectorStore

# Never retrieve or repeat authentication secrets through the finance assistant.
_CREDENTIAL_QUERY = re.compile(
    r"\b(password|passphrase|one[- ]?time password|otp|pin|cvv|cvc|security code)\b",
    re.IGNORECASE,
)


@dataclass
class RetrievalResult:
    hits: list[Hit] = field(default_factory=list)  # only hits above the relevance threshold
    top_score: float = 0.0

    @property
    def supported(self) -> bool:
        return bool(self.hits)


class Retriever:
    def __init__(self, store: VectorStore, min_score: float, k: int = 4) -> None:
        self.store, self.min_score, self.k = store, min_score, k

    def retrieve(self, query: str) -> RetrievalResult:
        # Credential and authentication-secret requests are out of scope even if lexical
        # similarity happens to match a knowledge-base chunk.
        if _CREDENTIAL_QUERY.search(query):
            return RetrievalResult([], 0.0)
        hits = self.store.search(query, self.k)
        top = hits[0].score if hits else 0.0
        return RetrievalResult([h for h in hits if h.score >= self.min_score], top)
