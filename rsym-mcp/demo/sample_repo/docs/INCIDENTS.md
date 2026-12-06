# MeshRelay Incident Postmortems

## INC-2026-014 — Duplicate Webhook Billing Caused by Unprotected Upsert

- Date: 2026-01-19
- Incident Commander: oncall-lead@meshrelay.example.com (backup phone +1-415-555-0192)
- Severity: SEV-1

### Root Cause
An older storage patch used `INSERT OR REPLACE` on the `deliveries` table under concurrent worker retries. When two workers processed the same idempotency key within 4ms, the replacement wiped the linked `delivery_audit` foreign-key rows and triggered a second downstream billing dispatch.

### Remediation & Permanent Guardrails
- CONSTRAINT: NEVER use SQLite INSERT OR REPLACE on tables referenced by foreign keys; use explicit ON CONFLICT DO NOTHING or DO UPDATE.
- CONSTRAINT: Retain delivery idempotency keys for a minimum of 72 hours before archival pruning.

## INC-2026-021 — Oversized Payload OOM Crash

- Date: 2026-02-08
- Reporter: sre-alerts@meshrelay.example.com
- Severity: SEV-2

### Root Cause
A misconfigured partner sent a 48 MiB webhook body. Because JSON decoding ran before size checks, three worker processes hit memory limits and restarted.

### Remediation & Permanent Guardrails
- SECURITY CONSTRAINT: Enforce the 256 KiB Content-Length and stream byte cap BEFORE signature or JSON parsing.
- TODO: Add canary alert when p99 webhook payload size exceeds 128 KiB for any tenant.
