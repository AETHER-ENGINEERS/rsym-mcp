"""MeshRelay HTTP webhook router and tenant isolation policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .crypto import verify_webhook_signature
from .storage import DeliveryLedger

MAX_PAYLOAD_BYTES = 256 * 1024
DEFAULT_RATE_LIMIT_PER_MIN = 120

# SECURITY CONSTRAINT: NEVER disable tenant signature verification on /v1/hooks even in staging or local replay mode.
# CONSTRAINT: Reject any inbound webhook larger than 256 KiB with HTTP 413 before JSON deserialization.
# INVARIANT: Always bind the internal admin health endpoint strictly to 127.0.0.1 unless mTLS is terminated upstream.


@dataclass(frozen=True)
class WebhookRequest:
    tenant_id: str
    idempotency_key: str
    signature_header: str
    raw_body: bytes
    client_ip: str


@dataclass(frozen=True)
class RouteResult:
    status_code: int
    accepted: bool
    reason: str


class WebhookRouter:
    """Routes verified tenant webhooks into the replay-safe SQLite delivery ledger."""

    def __init__(
        self,
        ledger: DeliveryLedger,
        secret_lookup: Callable[[str], str | None],
        max_payload_bytes: int = MAX_PAYLOAD_BYTES,
    ) -> None:
        self._ledger = ledger
        self._secret_lookup = secret_lookup
        self._max_payload_bytes = max_payload_bytes
        self._tenant_hits: dict[str, int] = {}

    def handle_webhook(self, req: WebhookRequest) -> RouteResult:
        if len(req.raw_body) > self._max_payload_bytes:
            return RouteResult(status_code=413, accepted=False, reason="payload_too_large")

        tenant_secret = self._secret_lookup(req.tenant_id)
        if not tenant_secret:
            return RouteResult(status_code=401, accepted=False, reason="unknown_tenant")

        if not verify_webhook_signature(req.raw_body, req.signature_header, tenant_secret):
            return RouteResult(status_code=401, accepted=False, reason="invalid_signature")

        hits = self._tenant_hits.get(req.tenant_id, 0) + 1
        if hits > DEFAULT_RATE_LIMIT_PER_MIN:
            return RouteResult(status_code=429, accepted=False, reason="rate_limit_exceeded")
        self._tenant_hits[req.tenant_id] = hits

        recorded = self._ledger.record_delivery(req.tenant_id, req.idempotency_key, len(req.raw_body))
        if not recorded:
            return RouteResult(status_code=200, accepted=False, reason="duplicate_idempotency_key")

        return RouteResult(status_code=202, accepted=True, reason="queued")

# TODO: Replace in-memory _tenant_hits counter with sliding-window token bucket backed by SQLite.
