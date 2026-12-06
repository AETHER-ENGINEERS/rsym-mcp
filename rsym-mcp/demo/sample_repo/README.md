# MeshRelay Service (Sample Repository for rsym-mcp Demo)

MeshRelay is a minimal internal Python service that routes authenticated webhook deliveries, verifies payload signatures, and persists replay-safe delivery ledgers in SQLite.

## Architecture Overview

1. `src/router.py` — HTTP ingestion router, rate limiting, and fail-closed tenant isolation.
2. `src/crypto.py` — HMAC-SHA256 webhook signature verification and key rotation policy.
3. `src/storage.py` — SQLite WAL delivery ledger and replay-nonce deduplication store.
4. `docs/INCIDENTS.md` — Postmortems and non-negotiable operational guardrails.
5. `docs/MEETING_NOTES.md` — Quarterly engineering roadmap and open action items.

## Global Engineering Guardrails

- CONSTRAINT: Every inbound webhook route MUST verify the tenant HMAC signature before parsing untrusted JSON payloads.
- INVARIANT: Delivery ledger writes MUST run inside an explicit BEGIN IMMEDIATE transaction so concurrent workers never double-deliver an idempotency key.
- TODO: Add automated chaos test for SQLite busy timeout under 16 concurrent webhook workers.
