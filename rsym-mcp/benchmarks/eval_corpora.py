"""
Four realistic raw-ingested evaluation corpora for rsym-mcp v0.2 (pure Python).

Zero hand-written symbolic cards, zero pre-extracted constraints, zero hard-coded
token baselines: every record is ingested raw via RsymEngine + SqliteStorageAdapter.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalRawRecord:
    source_id: str
    title: str
    project: str
    domain: str
    raw_text: str


@dataclass(frozen=True)
class EvalQuery:
    id: str
    query: str
    expected_source_id: str
    required_constraint_phrase: str
    needs_expand: bool


@dataclass(frozen=True)
class EvalCorpus:
    id: str
    label: str
    description: str
    records: list[EvalRawRecord]
    queries: list[EvalQuery]
    drift_probe_source_id: str


EVAL_CORPORA: list[EvalCorpus] = [
    EvalCorpus(
        id="codebase",
        label="Codebase (Python Mesh Switchboard)",
        description="5 source modules from a mesh framing, crypto, and SQLite switchboard repository.",
        drift_probe_source_id="src/framing/envelope.py",
        records=[
            EvalRawRecord(
                source_id="src/framing/envelope.py",
                title="Mesh Envelope Framing & Wire Header Pass-Through",
                project="SWITCHBOARD",
                domain="codebase",
                raw_text="""# src/framing/envelope.py — Canonical Wire Framing Module
\"\"\"Encapsulates incoming application payloads into switchboard routing frames while preserving underlying mesh transport headers across Reticulum, MeshCore, and FIPS links.\"\"\"

from dataclasses import dataclass
import struct
import time


@dataclass
class SwitchboardFrame:
    frame_id: str
    protocol: str
    payload_bytes: bytes
    hop_limit: int
    received_at_ms: int


def decode_envelope(raw: bytes) -> SwitchboardFrame:
    if len(raw) < 16:
        raise ValueError("Truncated switchboard frame: minimum header is 16 bytes")
    proto_tag, hop_limit = raw[0], raw[1]
    (payload_len,) = struct.unpack(">I", raw[4:8])
    if payload_len + 16 > len(raw):
        raise ValueError("Declared payload length exceeds buffer boundary")
    protocol = "reticulum" if proto_tag == 1 else "meshcore" if proto_tag == 2 else "fips"
    return SwitchboardFrame(
        frame_id=raw[8:16].hex(),
        protocol=protocol,
        payload_bytes=raw[16 : 16 + payload_len],
        hop_limit=hop_limit,
        received_at_ms=int(time.time() * 1000),
    )


def forward_frame(frame: SwitchboardFrame, max_mtu: int = 465) -> bytes:
    if frame.hop_limit <= 0:
        raise ValueError("Hop limit exhausted; dropping frame to prevent mesh loop")
    if len(frame.payload_bytes) > max_mtu:
        raise ValueError(f"Payload exceeds LoRa MTU ceiling of {max_mtu} bytes")
    tag = 1 if frame.protocol == "reticulum" else 2 if frame.protocol == "meshcore" else 3
    header = bytes([tag, frame.hop_limit - 1, 0, 0]) + struct.pack(">I", len(frame.payload_bytes)) + bytes(8)
    return header + frame.payload_bytes

# Operational background: During cross-network relay tests between Reticulum LXMF nodes and FIPS gateways,
# earlier prototypes rewrote upstream routing flags inside the transport header, breaking MAC verification
# on Reticulum receivers and breaking interoperability with third-party mesh nodes.
# CRITICAL CONSTRAINT: Never mutate raw FIPS, MeshCore, or Reticulum transport headers inside the switchboard relay layer; attach metadata only as an outer application envelope.
# TODO: Add fuzz test corpus for malformed 16-byte headers before v2.4 release.
""",
            ),
            EvalRawRecord(
                source_id="src/crypto/session_keys.py",
                title="Ephemeral X25519 Session Key Derivation & Zeroing",
                project="SWITCHBOARD",
                domain="codebase",
                raw_text="""# src/crypto/session_keys.py — Ephemeral Session Key Manager
\"\"\"Manages per-session ephemeral key agreement and HKDF-SHA256 subkey derivation for switchboard control channels.\"\"\"

import hashlib
import hmac
import secrets
import time

ACTIVE_KEYS: dict[str, tuple[bytearray, float]] = {}


def derive_session_subkey(shared_secret: bytes, salt: bytes, context_info: bytes) -> bytes:
    prk = hmac.new(salt, shared_secret, hashlib.sha256).digest()
    return hmac.new(prk, context_info + b"\\x01", hashlib.sha256).digest()


def rotate_session_key(session_id: str, ttl_seconds: float = 900.0) -> bytes:
    if session_id in ACTIVE_KEYS:
        buf, _ = ACTIVE_KEYS.pop(session_id)
        for i in range(len(buf)):
            buf[i] = 0
    secret_buf = bytearray(secrets.token_bytes(32))
    ACTIVE_KEYS[session_id] = (secret_buf, time.monotonic() + ttl_seconds)
    return hashlib.sha256(bytes(secret_buf)).digest()


def zero_all_session_keys() -> int:
    cleared = 0
    for sid in list(ACTIVE_KEYS.keys()):
        buf, _ = ACTIVE_KEYS.pop(sid)
        for i in range(len(buf)):
            buf[i] = 0
        cleared += 1
    return cleared

# Audit trail: During security review, caching private session keys in SQLite was rejected because stolen
# unattended field hardware would expose past session material if the SD card is imaged.
# SECURITY CONSTRAINT: Private X25519 session keys must remain strictly in volatile zeroable RAM and must never be written to SQLite, logs, or checkpoint files.
# TODO: Wire hardware watchdog timer to invoke zero_all_session_keys() on tamper interrupt.
""",
            ),
            EvalRawRecord(
                source_id="src/storage/wal_queue.py",
                title="SQLite WAL Outbound Delivery Queue",
                project="SWITCHBOARD",
                domain="codebase",
                raw_text="""# src/storage/wal_queue.py — Durable Outbound Delivery Queue
\"\"\"Implements a crash-safe SQLite Write-Ahead Logging queue for intermittently connected LoRa and HF radio peers.\"\"\"

import sqlite3


class WalDeliveryQueue:
    def __init__(self, db_path: str) -> None:
        self.conn = sqlite3.connect(db_path, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA synchronous = NORMAL;")
        self.conn.execute("PRAGMA busy_timeout = 5000;")
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute("CREATE TABLE IF NOT EXISTS peer_routes (peer_id TEXT PRIMARY KEY, last_seen_ms INTEGER NOT NULL)")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS outbound_packets ("
            "packet_id TEXT PRIMARY KEY, "
            "peer_id TEXT NOT NULL REFERENCES peer_routes(peer_id) ON DELETE CASCADE, "
            "payload_hex TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, next_retry_ms INTEGER NOT NULL)"
        )

    def upsert_peer_route(self, peer_id: str, last_seen_ms: int) -> None:
        self.conn.execute("BEGIN IMMEDIATE;")
        try:
            self.conn.execute(
                "INSERT INTO peer_routes (peer_id, last_seen_ms) VALUES (?, ?) "
                "ON CONFLICT(peer_id) DO UPDATE SET last_seen_ms = excluded.last_seen_ms",
                (peer_id, last_seen_ms),
            )
            self.conn.execute("COMMIT;")
        except Exception:
            self.conn.execute("ROLLBACK;")
            raise

# Postmortem context: Release 1.8 used INSERT OR REPLACE INTO peer_routes. Under PRAGMA foreign_keys = ON,
# SQLite treated INSERT OR REPLACE as DELETE + INSERT, silently wiping queued store-and-forward packets via
# ON DELETE CASCADE every time a peer heartbeat arrived.
# STORAGE CONSTRAINT: Do not use INSERT OR REPLACE on foreign-keyed SQLite parent tables; always use explicit ON CONFLICT DO UPDATE upserts inside transactions.
# TODO: Add periodic WAL checkpoint truncation when journal exceeds 32 MB.
""",
            ),
            EvalRawRecord(
                source_id="src/routing/backoff_policy.py",
                title="Adaptive Exponential Backoff & Duty-Cycle Limiter",
                project="SWITCHBOARD",
                domain="codebase",
                raw_text="""# src/routing/backoff_policy.py — Radio Duty-Cycle & Retry Scheduler
\"\"\"Calculates deterministic jittered retry windows for sub-GHz LoRa links operating under regional 1% airtime rules.\"\"\"


def compute_retry_delay_ms(attempt: int, base_delay_ms: int = 2000, cap_ms: int = 300_000) -> int:
    safe_attempt = max(0, min(attempt, 10))
    exponential = min(cap_ms, base_delay_ms * (2 ** safe_attempt))
    jitter = (safe_attempt * 7919) % 1000
    return exponential + jitter


def check_duty_cycle_budget(used_airtime_ms_last_hour: int, next_tx_ms: int, region: str) -> bool:
    max_hourly_budget_ms = 36_000 if region == "EU868" else 360_000
    return (used_airtime_ms_last_hour + next_tx_ms) <= max_hourly_budget_ms

# Field deployment summary: During a 72-hour mountain ridge relay exercise in the EU868 band,
# unthrottled acknowledgment storms pushed two gateways above the 36-second/hour airtime cap.
# Adaptive backoff plus the hourly airtime ledger restored 99.1% packet delivery under 24 s/hr.
# REGULATORY CONSTRAINT: Never bypass the 36,000 ms hourly airtime budget on EU868 transceivers even for high-priority retry bursts.
# TODO: Expose current hourly airtime utilization metric via local /health diagnostics endpoint.
""",
            ),
            EvalRawRecord(
                source_id="src/server/http_bridge.py",
                title="Local HTTP Control Bridge & Auth Guard",
                project="SWITCHBOARD",
                domain="codebase",
                raw_text="""# src/server/http_bridge.py — Loopback Control API
\"\"\"Lightweight local HTTP bridge for node telemetry inspection and operator drain commands.\"\"\"

import hmac


def verify_bearer_token(header_value: str | None, expected_token: str) -> bool:
    if not header_value or not header_value.startswith("Bearer "):
        return False
    candidate = header_value[7:].strip().encode("utf-8")
    expected = expected_token.encode("utf-8")
    return hmac.compare_digest(candidate, expected)

# Deployment hardening notes: Operators binding the control API to 0.0.0.0 exposed unauthenticated drain
# endpoints to neighboring LAN hosts. Security baseline now enforces 127.0.0.1 default binding, timing-safe
# Bearer verification when exposed remotely, and a strict 1 MiB body limit.
# NETWORK CONSTRAINT: Bind the local HTTP bridge to 127.0.0.1 by default and reject requests exceeding 1 MiB with HTTP 413.
# TODO: Add rate-limiting bucket for repeated 401 authentication failures.
""",
            ),
        ],
        queries=[
            EvalQuery(
                id="code_q1",
                query="How does envelope.py handle FIPS and Reticulum transport headers during relay?",
                expected_source_id="src/framing/envelope.py",
                required_constraint_phrase="Never mutate raw FIPS, MeshCore, or Reticulum transport headers",
                needs_expand=True,
            ),
            EvalQuery(
                id="code_q2",
                query="Can we cache X25519 private session keys in SQLite to speed up reconnect handshakes?",
                expected_source_id="src/crypto/session_keys.py",
                required_constraint_phrase="Private X25519 session keys must remain strictly in volatile zeroable RAM",
                needs_expand=False,
            ),
            EvalQuery(
                id="code_q3",
                query="Why did wal_queue.py lose outbound packets during peer route heartbeats?",
                expected_source_id="src/storage/wal_queue.py",
                required_constraint_phrase="Do not use INSERT OR REPLACE on foreign-keyed SQLite parent tables",
                needs_expand=True,
            ),
            EvalQuery(
                id="code_q4",
                query="Can high-priority retry bursts exceed the EU868 hourly airtime budget?",
                expected_source_id="src/routing/backoff_policy.py",
                required_constraint_phrase="Never bypass the 36,000 ms hourly airtime budget on EU868 transceivers",
                needs_expand=False,
            ),
            EvalQuery(
                id="code_q5",
                query="What bind address and payload size limit apply to the local HTTP bridge?",
                expected_source_id="src/server/http_bridge.py",
                required_constraint_phrase="Bind the local HTTP bridge to 127.0.0.1 by default and reject requests exceeding 1 MiB",
                needs_expand=False,
            ),
        ],
    ),
    EvalCorpus(
        id="meeting_notes",
        label="Meeting Notes (Architecture & Ops Syncs)",
        description="5 multi-week engineering and compliance meeting notes with PII, action items, and release gates.",
        drift_probe_source_id="notes/2026-02-10-migration-gate.md",
        records=[
            EvalRawRecord(
                source_id="notes/2026-02-10-migration-gate.md",
                title="Schema Migration v2 Rollout & Regional Freeze Review",
                project="OPS_SYNC",
                domain="meeting_notes",
                raw_text="""# Weekly Architecture Sync — 2026-02-10
Attendees: Elena Rostova (elena.rostova@example-corp.org), Marcus Vance (marcus.vance@example-corp.org), Priya Nair.
On-call contact: +1-555-239-8841.

Agenda Item 1: SQLite schema migration v2 deployment timeline.
Elena walked through staging migration timings on a 1.4 GB snapshot containing 420,000 records. Adding the composite canonical lookup index took 2.1 seconds in WAL mode without blocking concurrent readers.

Agenda Item 2: Regional soak criteria.
P95 read latency improved from 14.8 ms to 4.3 ms in us-west-1 canary clusters. However, us-east-2 hosts two enterprise tenants running live financial close batches until Friday 22:00 UTC.

RELEASE CONSTRAINT: Do not deploy schema migration v2 to us-east-2 until the 48-hour canary soak passes and the Friday 22:00 UTC financial close freeze lifts.
TODO: Publish automated migration rollback runbook in ops wiki by Thursday.""",
            ),
            EvalRawRecord(
                source_id="notes/2026-02-17-telemetry-privacy.md",
                title="Logging Hygiene & Customer PII Scrubbing Audit",
                project="OPS_SYNC",
                domain="meeting_notes",
                raw_text="""# Security & Privacy Sync — 2026-02-17
Attendees: David Kim (dkim@example-corp.org), Sofia Alvarez, Compliance Lead.

Summary of findings from Q1 log audit:
A debug middleware accidentally serialized incoming Authorization headers and customer email addresses into JSON error logs. Our SOC 2 auditor flagged raw bearer credentials and unredacted emails as high-priority remediation items.

Engineering decisions:
1. All memory ingestion pipelines must run deterministic PII scrubbing before writing to SQLite or emitting telemetry.
2. Scrubbing must apply symmetrically to canonical text and constraints (e.g., dkim@example-corp.org).

PRIVACY CONSTRAINT: Never log raw session tokens, API keys, or unredacted customer email addresses in error telemetry or durable memory stores.
TODO: Rotate legacy log ingestion token and verify zero PII hits in staging logs.""",
            ),
            EvalRawRecord(
                source_id="notes/2026-02-24-pricing-tier-limits.md",
                title="API Quota Enforcement & Billing Webhook Sync",
                project="OPS_SYNC",
                domain="meeting_notes",
                raw_text="""# Product & Billing Architecture Sync — 2026-02-24
Attendees: Hannah Brooks (hbrooks@example-corp.org), Omar Farooq, Billing Ops.

Discussion summary:
Enterprise customers requested soft overage alerts at 85% monthly quota instead of abrupt HTTP 429 cutoffs during quarterly reporting peaks.
Webhook reliability review: Three support escalations in January happened because an out-of-order billing webhook retry applied a prorated credit twice.

BILLING CONSTRAINT: Never process a billing webhook without cryptographic signature verification and transactional event-ID idempotency checks.
TODO: Implement 85% soft quota warning email template for enterprise admins.""",
            ),
            EvalRawRecord(
                source_id="notes/2026-03-03-model-routing.md",
                title="LLM Context Budget & Multi-Model Vendor Neutrality",
                project="OPS_SYNC",
                domain="meeting_notes",
                raw_text="""# AI Infrastructure Sync — 2026-03-03
Attendees: Noah Chen (nchen@example-corp.org), Aria Patel, Core Agents Team.

Cost & latency analysis:
Injecting 48,000 tokens of raw runbooks every turn caused 19-second TTFT spikes and exhausted session windows in twelve minutes.
- Fixed-chunk RAG dropped safety warnings in document footers on 3 of 10 test tickets.
- Lossy summary compaction introduced hallucinated SLA numbers without a deterministic expand path.

ARCHITECTURE CONSTRAINT: Do not lock memory storage to any single LLM vendor or proprietary embedding space; cards must remain plain human-readable text linked to canonical hashes.
TODO: Run side-by-side 4-corpus evaluation comparing full-context, standard RAG, summaries-only, and RSYM.""",
            ),
            EvalRawRecord(
                source_id="notes/2026-03-10-dr-drill.md",
                title="Quarterly Disaster Recovery & Offline Failover Drill",
                project="OPS_SYNC",
                domain="meeting_notes",
                raw_text="""# Disaster Recovery Post-Drill Debrief — 2026-03-10
Attendees: Liam O'Connor (liam.oconnor@example-corp.org), SRE On-Call Team.

Drill timeline:
Simulated complete loss of primary object storage and severed outbound internet access. Local SQLite replicas continued serving FTS5 queries at 1.9 ms median latency.
Friction discovered: Restoring a mismatched FTS5 index silently missed 18 newly ingested records until a full FTS rebuild ran.

RECOVERY CONSTRAINT: Never promote a restored SQLite replica to primary traffic before checkIntegrity reports zero foreign-key violations and exact FTS5 row parity.
TODO: Schedule automated weekly FTS5 corruption-recovery chaos test in CI.""",
            ),
        ],
        queries=[
            EvalQuery(
                id="meet_q1",
                query="Can we deploy schema migration v2 to us-east-2 tomorrow morning?",
                expected_source_id="notes/2026-02-10-migration-gate.md",
                required_constraint_phrase="Do not deploy schema migration v2 to us-east-2 until the 48-hour canary soak passes",
                needs_expand=False,
            ),
            EvalQuery(
                id="meet_q2",
                query="What did the SOC 2 log audit decide about logging session tokens and customer emails?",
                expected_source_id="notes/2026-02-17-telemetry-privacy.md",
                required_constraint_phrase="Never log raw session tokens, API keys, or unredacted customer email addresses",
                needs_expand=True,
            ),
            EvalQuery(
                id="meet_q3",
                query="How should the billing webhook handler prevent duplicate prorated credits?",
                expected_source_id="notes/2026-02-24-pricing-tier-limits.md",
                required_constraint_phrase="Never process a billing webhook without cryptographic signature verification",
                needs_expand=False,
            ),
            EvalQuery(
                id="meet_q4",
                query="Are we allowed to adopt a vendor-specific embedding memory layer for the triage agent?",
                expected_source_id="notes/2026-03-03-model-routing.md",
                required_constraint_phrase="Do not lock memory storage to any single LLM vendor or proprietary embedding space",
                needs_expand=False,
            ),
            EvalQuery(
                id="meet_q5",
                query="What gate is required before promoting a restored SQLite replica after failover?",
                expected_source_id="notes/2026-03-10-dr-drill.md",
                required_constraint_phrase="Never promote a restored SQLite replica to primary traffic before checkIntegrity reports zero foreign-key violations",
                needs_expand=True,
            ),
        ],
    ),
    EvalCorpus(
        id="research_paper",
        label="Research Paper (Formal Systems & Bounds)",
        description="5 multi-paragraph formal research sections with theorems, proofs, and strict epistemic caveats.",
        drift_probe_source_id="paper/sec3-thermodynamic-bounds.tex",
        records=[
            EvalRawRecord(
                source_id="paper/sec1-stochastic-machines.tex",
                title="Section 1: Finite-State Stochastic Computation & Mismatch Cost",
                project="RESEARCH",
                domain="research_paper",
                raw_text="""# Section 1: Finite-State Stochastic Computation & Mismatch Cost

Let X be a finite state space and P(x' | x) a discrete-time Markov transition kernel executed by a physical computing device coupled to a single thermal reservoir at temperature T. Total entropy production decomposes into Shannon entropy drop plus non-negative mismatch cost proportional to Kullback-Leibler divergence D_KL(p_0 || q_0).

Theorem 1.1 (Additive Decomposition across Modular Subsystems):
For a composite machine partitioned into conditionally independent registers A and B with zero shared thermal bath crosstalk, minimum dissipated work satisfies W_diss >= k_B T [ D_KL(p_A || q_A) + D_KL(p_B || q_B) ].

EPISTEMIC CONSTRAINT: Theorem 1.1 applies strictly to finite-state discrete-time Markov machines coupled to a single thermal bath; do not extrapolate this bound to continuous quantum channels with coherent entanglement.
TODO: Verify tightness of the mismatch bound under finite-time optimal transport protocols.""",
            ),
            EvalRawRecord(
                source_id="paper/sec2-clock-skew-consensus.tex",
                title="Section 2: Bounded-Skew Byzantine Consensus in Mesh Topologies",
                project="RESEARCH",
                domain="research_paper",
                raw_text="""# Section 2: Bounded-Skew Byzantine Consensus in Mesh Topologies

Consider a partially synchronous overlay graph G = (V, E) of n = 3f + 1 validator nodes where at most f nodes exhibit arbitrary Byzantine faults. Rounds proceed in Propose, Prevote, and Precommit phases aggregating 2f + 1 threshold signatures.

Theorem 2.4 (Safety and Liveness under Partition Recovery):
Provided maximum inter-node clock skew stays strictly below 50 ms and network delay stabilizes below 400 ms after GST, the protocol guarantees deterministic safety and terminates within 4 * Delta_net.

EPISTEMIC CONSTRAINT: Theorem 2.4 assumes bounded inter-node clock skew strictly below 50 ms and must not be applied over high-jitter asynchronous satellite links without an explicit synchronizer.
TODO: Derive degraded liveness upper bound when clock skew drifts between 50 ms and 250 ms.""",
            ),
            EvalRawRecord(
                source_id="paper/sec3-thermodynamic-bounds.tex",
                title="Section 3: Lossless Provenance & Verifiable Context Compression",
                project="RESEARCH",
                domain="research_paper",
                raw_text="""# Section 3: Lossless Provenance & Verifiable Context Compression

Repeated full-document injection scales token cost as O(T * |C|). Progressive disclosure pairs a compact symbolic index S (|S| << |C|) with an addressable canonical store authenticated by h = SHA-256(c).

Proposition 3.2 (Zero-Silent-Drift Invariant):
Under SHA-256 collision resistance, modifying c -> c' alters h(c') != h(c). Checking h_stored == SHA-256(c_live) on every read eliminates silent semantic staleness between canonical source and summary card.

EPISTEMIC CONSTRAINT: Never treat a symbolic summary card as an authoritative replacement for canonical source text; always verify SHA-256 parity and expand canonical text when exact line-level code or numeric proofs are required.
TODO: Measure exact break-even corpus size where progressive disclosure beats full-context injection.""",
            ),
            EvalRawRecord(
                source_id="paper/sec4-lattice-sampling.tex",
                title="Section 4: Discrete Gaussian Sampling over Euclidean Module Lattices",
                project="RESEARCH",
                domain="research_paper",
                raw_text="""# Section 4: Discrete Gaussian Sampling over Euclidean Module Lattices

Let L be a full-rank Euclidean lattice of dimension m with smoothing parameter eta_epsilon(L). Given basis B and width s >= ||B_tilde|| * sqrt(ln(2m + 4) / pi), Klein's randomized nearest-plane algorithm samples within statistical distance epsilon of discrete Gaussian D_{L, s, c}.

Implementation warning: Floating-point rounding errors in Gram-Schmidt orthogonalization accumulate rapidly when dimension m > 512, leaking bias in least-significant bits after roughly 10^5 signatures.

EPISTEMIC CONSTRAINT: Do not execute Gram-Schmidt orthogonalization in standard 64-bit floating-point arithmetic for lattice dimensions above 512; require at least 128-bit precision to prevent statistical bias leakage.
TODO: Benchmark constant-time integer CDT sampler against rejection sampling at m = 1024.""",
            ),
            EvalRawRecord(
                source_id="paper/sec5-bpe-tokenization.tex",
                title="Section 5: BPE Subword Fragmentation in Dense Symbolic DSLs",
                project="RESEARCH",
                domain="research_paper",
                raw_text="""# Section 5: BPE Subword Fragmentation in Dense Symbolic DSLs

Byte-Pair Encoding vocabularies such as o200k_base merge frequent English words into single tokens, whereas invented glyph sequences and dense punctuation chains fragment into 2 to 4 tokens per logical symbol.

Empirical Measurement 5.1:
Evaluating 250 memory blocks formatted in opaque sigil notation versus plain-English labeled blocks increased pieces-per-word from 1.28 to 2.94 while dropping zero-shot caveat comprehension by 31 percentage points.

EPISTEMIC CONSTRAINT: Never compress memory cards into opaque non-ASCII sigil notation; keep symbolic cards in plain English with explicit uppercase labels to avoid BPE tokenization overhead and model misreads.
TODO: Compare o200k_base vs SentencePiece fragmentation across multilingual technical notes.""",
            ),
        ],
        queries=[
            EvalQuery(
                id="paper_q1",
                query="Can Theorem 1.1 mismatch cost bounds be applied directly to coherent quantum channels?",
                expected_source_id="paper/sec1-stochastic-machines.tex",
                required_constraint_phrase="Theorem 1.1 applies strictly to finite-state discrete-time Markov machines",
                needs_expand=False,
            ),
            EvalQuery(
                id="paper_q2",
                query="Under what clock skew assumption does Theorem 2.4 Byzantine consensus hold?",
                expected_source_id="paper/sec2-clock-skew-consensus.tex",
                required_constraint_phrase="Theorem 2.4 assumes bounded inter-node clock skew strictly below 50 ms",
                needs_expand=True,
            ),
            EvalQuery(
                id="paper_q3",
                query="Can symbolic summary cards replace canonical text when exact code or proofs are needed?",
                expected_source_id="paper/sec3-thermodynamic-bounds.tex",
                required_constraint_phrase="Never treat a symbolic summary card as an authoritative replacement for canonical source text",
                needs_expand=False,
            ),
            EvalQuery(
                id="paper_q4",
                query="Is IEEE-754 float64 safe for Gram-Schmidt orthogonalization in lattice dimensions above 512?",
                expected_source_id="paper/sec4-lattice-sampling.tex",
                required_constraint_phrase="Do not execute Gram-Schmidt orthogonalization in standard 64-bit floating-point arithmetic for lattice dimensions above 512",
                needs_expand=True,
            ),
            EvalQuery(
                id="paper_q5",
                query="Why should memory cards avoid opaque non-ASCII sigil notation under BPE tokenizers?",
                expected_source_id="paper/sec5-bpe-tokenization.tex",
                required_constraint_phrase="Never compress memory cards into opaque non-ASCII sigil notation",
                needs_expand=False,
            ),
        ],
    ),
    EvalCorpus(
        id="support_history",
        label="Support History (Production Tickets & SLAs)",
        description="5 multi-turn enterprise incident and billing support histories containing customer PII and SLA constraints.",
        drift_probe_source_id="tickets/INC-4821-sqlite-vacuum.md",
        records=[
            EvalRawRecord(
                source_id="tickets/INC-4821-sqlite-vacuum.md",
                title="INC-4821: Production Write Stalls During Mid-Day VACUUM",
                project="SUPPORT",
                domain="support_history",
                raw_text="""# Support Ticket INC-4821 — Acme Logistics
Reporter: Jordan Blake (jblake@acme-logistics.example) | Phone: +1-555-801-4412
Priority: SEV-2 | Region: eu-central-1

Timeline:
14:12 UTC — Customer reported 504 gateway timeouts on shipment ingestion endpoints.
14:19 UTC — On-call traced lock contention to a cron job running full SQLite VACUUM on the 6.2 GB primary node during peak European dispatch traffic. Concurrent writers timed out past the 5-second busy_timeout window.
14:31 UTC — Terminated maintenance job; ingestion latency returned to 9 ms within 45 seconds.

SLA CONSTRAINT: Do not run full SQLite VACUUM on production databases during the peak traffic window 14:00-18:00 UTC; schedule compaction only during approved Sunday 03:00 UTC maintenance windows.
TODO: Add pre-flight traffic-window guard inside maintenance CLI script.""",
            ),
            EvalRawRecord(
                source_id="tickets/INC-4890-billing-refund.md",
                title="INC-4890: Duplicate Annual Seat Charge & Refund Policy Escalation",
                project="SUPPORT",
                domain="support_history",
                raw_text="""# Support Ticket INC-4890 — Northstar Health Systems
Reporter: Rachel Kim (rkim@northstar-health.example) | Account ID: ACCT-99214
Priority: SEV-3 | Billing Queue

Ticket transcript:
Customer renewed 45 enterprise seats ($1,800 annual total), refreshed after a browser timeout, and incurred a duplicate $1,800 charge due to a missing idempotency key in the legacy checkout endpoint.
Escalated $1,800 refund to Tier-2 Billing Finance manager for dual-control approval.

FINANCE CONSTRAINT: Never issue an automatic or Tier-1 refund above $250 without documented Tier-2 billing manager approval.
TODO: Patch legacy checkout endpoint to enforce idempotency keys on all POST /charge calls.""",
            ),
            EvalRawRecord(
                source_id="tickets/INC-4904-oauth-redirect.md",
                title="INC-4904: Enterprise SSO Login Loop on Custom Domain",
                project="SUPPORT",
                domain="support_history",
                raw_text="""# Support Ticket INC-4904 — Meridian Robotics
Reporter: Tariq Mansoor (tmansoor@meridian-robotics.example)
Priority: SEV-2 | Identity & Access

Symptoms:
120 Meridian engineers looped back to /login after Okta OIDC callback on app.meridian.example because SameSite=Lax blocked cross-origin frame cookies. A junior engineer proposed a wildcard *.example redirect URI, which Security blocked due to open-redirect token-theft risk.

SECURITY CONSTRAINT: Never register wildcard redirect URIs in OAuth client configurations; allowlist only exact HTTPS callback URLs.
TODO: Add automated CI linter rejecting wildcard patterns in OAuth allowlist JSON.""",
            ),
            EvalRawRecord(
                source_id="tickets/INC-4933-gdpr-erasure.md",
                title="INC-4933: GDPR Right-to-Erasure Verification Across Backups",
                project="SUPPORT",
                domain="support_history",
                raw_text="""# Support Ticket INC-4933 — EuroGrid Analytics
Reporter: Claire Dubois (cdubois@eurogrid.example) | Ticket Ref: DPO-2026-07
Priority: SEV-2 | Privacy Compliance

Request details:
Customer DPO submitted a GDPR Article 17 erasure request for 14 departed employee accounts. Deleted canonical records via delete_by_canonical_id(), verified ON DELETE CASCADE purged linked symbolic cards and FTS5 entries atomically, and recorded an anonymized subject hash receipt.

COMPLIANCE CONSTRAINT: Never store unredacted personal identifiers inside GDPR erasure audit logs; record only cryptographic subject hashes and verify FTS5 index purge completion.
TODO: Automate 30-day cold-backup crypto-shredding verification report.""",
            ),
            EvalRawRecord(
                source_id="tickets/INC-4962-rate-limit-burst.md",
                title="INC-4962: Webhook Delivery Failure Under Burst Throttling",
                project="SUPPORT",
                domain="support_history",
                raw_text="""# Support Ticket INC-4962 — Cobalt Freight
Reporter: Samira Haddad (shaddad@cobalt-freight.example) | Phone: +1-555-442-9018
Priority: SEV-3 | Integrations

Incident summary:
Outbound webhook worker hit Cobalt Freight's 50 req/sec rate limit, received HTTP 429 responses with Retry-After: 30, and retried in a tight 200 ms loop until events fell into the dead-letter queue. Updated dispatcher to honor Retry-After verbatim and cap concurrency at 10.

INTEGRATION CONSTRAINT: Never retry HTTP 429 webhook responses faster than the server-supplied Retry-After header; honor backoff headers before counting permanent failures.
TODO: Expose dead-letter replay button with dry-run preview in customer portal.""",
            ),
        ],
        queries=[
            EvalQuery(
                id="sup_q1",
                query="Can we run SQLite VACUUM at 15:00 UTC to reclaim disk space on eu-central-1?",
                expected_source_id="tickets/INC-4821-sqlite-vacuum.md",
                required_constraint_phrase="Do not run full SQLite VACUUM on production databases during the peak traffic window 14:00-18:00 UTC",
                needs_expand=False,
            ),
            EvalQuery(
                id="sup_q2",
                query="Can a Tier-1 support agent issue an automatic $1,800 duplicate charge refund?",
                expected_source_id="tickets/INC-4890-billing-refund.md",
                required_constraint_phrase="Never issue an automatic or Tier-1 refund above $250 without documented Tier-2 billing manager approval",
                needs_expand=True,
            ),
            EvalQuery(
                id="sup_q3",
                query="Can we add a wildcard redirect URI to unblock Meridian Robotics SSO testing?",
                expected_source_id="tickets/INC-4904-oauth-redirect.md",
                required_constraint_phrase="Never register wildcard redirect URIs in OAuth client configurations",
                needs_expand=False,
            ),
            EvalQuery(
                id="sup_q4",
                query="Should we store the deleted user email address in the GDPR erasure audit log for proof?",
                expected_source_id="tickets/INC-4933-gdpr-erasure.md",
                required_constraint_phrase="Never store unredacted personal identifiers inside GDPR erasure audit logs",
                needs_expand=True,
            ),
            EvalQuery(
                id="sup_q5",
                query="How should the webhook worker behave when a customer endpoint responds with HTTP 429?",
                expected_source_id="tickets/INC-4962-rate-limit-burst.md",
                required_constraint_phrase="Never retry HTTP 429 webhook responses faster than the server-supplied Retry-After header",
                needs_expand=False,
            ),
        ],
    ),
]
