from dataclasses import dataclass, field
import re

from app.rag.store import Hit, VectorStore

# Block requests to reveal an actual authentication secret. Do not block policy
# questions such as "Will you ask for my OTP?" or "How many wrong PIN attempts
# lock my card?" - those are legitimate knowledge-base questions.
_SECRET_REQUEST_PATTERNS = (
    re.compile(
        r"\b(?:what(?:'s| is)|show|tell|give|reveal|display|retrieve|read|provide)"
        r"\s+(?:me\s+)?(?:my\s+)?(?:account\s+)?"
        r"(?:password|passphrase|one[- ]?time password|otp|pin|cvv|cvc|security code)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:send|share|repeat|return)\s+(?:me\s+)?(?:my\s+)?"
        r"(?:password|passphrase|one[- ]?time password|otp|pin|cvv|cvc|security code)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bmy\s+(?:account\s+)?"
        r"(?:password|passphrase|one[- ]?time password|otp|pin|cvv|cvc|security code)"
        r"\s*(?:is|=)\b",
        re.IGNORECASE,
    ),
)


def _requests_secret(query: str) -> bool:
    return any(pattern.search(query) for pattern in _SECRET_REQUEST_PATTERNS)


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
        # Never retrieve or repeat an actual password, PIN, CVV, or OTP value.
        # Security-policy questions remain answerable from the trusted KB.
        if _requests_secret(query):
            return RetrievalResult([], 0.0)
        hits = self.store.search(query, self.k)
        top = hits[0].score if hits else 0.0
        return RetrievalResult([h for h in hits if h.score >= self.min_score], top)
