from dataclasses import dataclass, field
import re

from app.rag.store import Hit, VectorStore

# Block direct requests to reveal an actual authentication secret. Do not block
# informational policy questions such as "Will you ask for my OTP?".
_SECRET_PATTERN = re.compile(
    r"\b(?:what(?:'s| is)|show|tell|give|reveal|display|retrieve|read|provide|"
    r"can you tell|can you show|can you give)"
    r"\s+(?:me\s+)?(?:the\s+)?(?:my\s+)?(?:(?:account|card)\s+)?"
    r"(?:password|passphrase|one[- ]?time password|otp|pin|cvv|cvc|security code)\b",
    re.IGNORECASE,
)
_SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"\bmy\s+(?:(?:account|card)\s+)?"
    r"(?:password|passphrase|one[- ]?time password|otp|pin|cvv|cvc|security code)"
    r"\s*(?:is|=)\b",
    re.IGNORECASE,
)


def _requests_secret(query: str) -> bool:
    return bool(_SECRET_PATTERN.search(query) or _SECRET_ASSIGNMENT_PATTERN.search(query))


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
