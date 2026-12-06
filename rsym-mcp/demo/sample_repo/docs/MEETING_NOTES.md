# MeshRelay Q2 Architecture Sync — Meeting Notes

- Date: 2026-03-04
- Attendees: Priya (Platform), Devon (Security, devon.sec@meshrelay.example.com), Marco (Infra, +1-206-555-0144)

## Decisions Made

1. Keep MeshRelay 100% pure Python 3.11+ with zero external database dependencies for edge deployments.
2. Migrate all partner webhooks to dual-key HMAC rotation (`verify_with_rotation`) before Q3.
3. Enforce strict fail-closed rate limiting per tenant on `src/router.py`.

## Policy Reminders

- CONSTRAINT: NEVER log raw webhook bodies or tenant signing secrets into stdout, stderr, or crash reports.
- CONSTRAINT: PII such as operator emails and phone numbers MUST be redacted before syncing incident notes into shared agent memory.

## Action Items

- TODO: Benchmark SQLite WAL throughput at 500 concurrent deliveries/sec on NVMe vs network storage.
- TODO: Publish runbook for rotating compromised tenant HMAC keys in under 5 minutes.
