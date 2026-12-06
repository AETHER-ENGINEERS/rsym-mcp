"""Deterministic SHA-256 hashing, symmetric PII scrubbing, and search term tokenization."""

from __future__ import annotations

import hashlib
import re

_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    (re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"), "[PHONE_REDACTED]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN_REDACTED]"),
    (re.compile(r"\b(?:sk|pk|ghp|gho|xoxb|AIza)[A-Za-z0-9_-]{16,}\b"), "[SECRET_REDACTED]"),
]

_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "what", "when",
        "where", "which", "about", "have", "been", "will", "were", "they", "their",
        "there", "would", "could", "should", "your", "our", "are", "was", "has",
        "had", "not", "but", "can", "how", "why", "who", "all", "any", "more", "need",
    }
)


def sha256_hex(text: str) -> str:
    """Compute a deterministic SHA-256 hex digest over UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def scrub_pii(raw: str) -> tuple[str, int]:
    """Deterministically scrub emails, phone numbers, SSNs, and API secret prefixes."""
    cleaned = raw
    redactions = 0
    for pattern, replacement in _PII_PATTERNS:
        cleaned, count = pattern.subn(replacement, cleaned)
        redactions += count
    return cleaned, redactions


def tokenize_index_terms(text: str) -> list[str]:
    """Extract deduplicated lowercase alphanumeric index terms."""
    seen: set[str] = set()
    terms: list[str] = []
    for tok in re.split(r"[^a-z0-9_]+", text.lower()):
        if len(tok) >= 2 and tok not in _STOP_WORDS and tok not in seen:
            seen.add(tok)
            terms.append(tok)
    return terms
