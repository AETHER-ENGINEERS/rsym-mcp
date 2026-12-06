"""Constant-time HMAC-SHA256 webhook signature verification and key rotation."""

from __future__ import annotations

import hashlib
import hmac
import time

SIGNATURE_PREFIX = "v1="
MAX_CLOCK_SKEW_SECONDS = 300

# SECURITY CONSTRAINT: MUST use hmac.compare_digest for all signature checks; NEVER compare digests with == or !=.
# CONSTRAINT: Reject webhook timestamps older than 300 seconds to prevent cross-window replay attacks.
# INVARIANT: Signing secrets MUST be loaded from environment variables or a KMS secret provider, never hardcoded in source control.


def compute_signature(payload: bytes, secret: str) -> str:
    """Compute a v1=hex HMAC-SHA256 signature over raw webhook bytes."""
    digest = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"{SIGNATURE_PREFIX}{digest}"


def verify_webhook_signature(
    payload: bytes,
    provided_header: str,
    secret: str,
    *,
    timestamp_epoch: int | None = None,
    now_epoch: int | None = None,
) -> bool:
    """Verify HMAC-SHA256 signature using constant-time comparison and optional skew check."""
    if not provided_header or not provided_header.startswith(SIGNATURE_PREFIX):
        return False

    if timestamp_epoch is not None:
        current = int(time.time()) if now_epoch is None else now_epoch
        if abs(current - timestamp_epoch) > MAX_CLOCK_SKEW_SECONDS:
            return False

    expected = compute_signature(payload, secret)
    return hmac.compare_digest(provided_header.encode("utf-8"), expected.encode("utf-8"))


def verify_with_rotation(payload: bytes, provided_header: str, active_secrets: list[str]) -> bool:
    """Support dual-key rotation window without downgrading constant-time verification."""
    matched = False
    for secret in active_secrets:
        if verify_webhook_signature(payload, provided_header, secret):
            matched = True
    return matched

# TODO: Emit structured metric when secondary rotation key is used so ops can retire expired keys cleanly.
