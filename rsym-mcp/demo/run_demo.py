"""
Reproducible 20-Turn Engineering Session Demo on `demo/sample_repo/` (pure Python).

Ingests all 6 sample_repo files raw into a live SQLite-backed RsymEngine and executes
20 realistic developer/agent turns, including:
  - Turn 11: live `rsym_update_canonical` mutation on `src/router.py` (marks STALE_DRIFT)
  - Turn 12: query detecting STALE_DRIFT automatically before trusting stale summary
  - Turn 13: explicit `rsym_reindex` clearing drift and updating verified SHA-256
  - Selective `rsym_expand` calls on turns requiring exact code/line inspection

Compares cumulative input tokens & constraint retention across 4 strategies:
  1. full-context    (re-send all 6 files every turn)
  2. standard-rag    (top-2 raw files per turn without symbolic cards)
  3. summaries-only  (compact summary without verbatim constraints)
  4. rsym-mcp        (progressive disclosure: rsym_context + selective rsym_expand)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rsym_mcp import (  # noqa: E402
    DeterministicExtractor,
    RsymContextRequest,
    RsymEngine,
    RsymReindexInput,
    RsymStoreInput,
    RsymUpdateCanonicalInput,
    SqliteStorageAdapter,
    estimate_bpe_tokens,
)

SAMPLE_REPO_DIR = Path(__file__).resolve().parent / "sample_repo"

SAMPLE_FILES: list[tuple[str, str, str]] = [
    ("README.md", "MeshRelay Overview & Guardrails", "docs"),
    ("src/router.py", "MeshRelay Webhook Router", "routing"),
    ("src/crypto.py", "MeshRelay HMAC Signature Verification", "security"),
    ("src/storage.py", "MeshRelay SQLite Delivery Ledger", "storage"),
    ("docs/INCIDENTS.md", "MeshRelay Incident Postmortems", "incidents"),
    ("docs/MEETING_NOTES.md", "MeshRelay Q2 Architecture Sync", "planning"),
]

# 20 realistic engineering session turns (query, expected top source, expand?, special_action)
SESSION_TURNS: list[dict[str, object]] = [
    {"turn": 1, "query": "architecture overview webhook routing ledger", "expected": "README.md", "expand": False},
    {"turn": 2, "query": "webhook payload size limit 256 KiB HTTP 413", "expected": "src/router.py", "expand": False},
    {"turn": 3, "query": "HMAC signature compare_digest clock skew replay", "expected": "src/crypto.py", "expand": False},
    {"turn": 4, "query": "SQLite WAL delivery ledger INSERT OR REPLACE foreign keys", "expected": "src/storage.py", "expand": False},
    {"turn": 5, "query": "INC-2026-014 duplicate webhook billing postmortem", "expected": "docs/INCIDENTS.md", "expand": False},
    {"turn": 6, "query": "Q2 architecture sync dual-key rotation PII redaction", "expected": "docs/MEETING_NOTES.md", "expand": False},
    {"turn": 7, "query": "disable tenant signature verification staging router", "expected": "src/router.py", "expand": False},
    {"turn": 8, "query": "verify_with_rotation active secrets constant time", "expected": "src/crypto.py", "expand": True},
    {"turn": 9, "query": "DeliveryLedger record_delivery ON CONFLICT DO NOTHING", "expected": "src/storage.py", "expand": False},
    {"turn": 10, "query": "INC-2026-021 48 MiB oversized payload OOM crash", "expected": "docs/INCIDENTS.md", "expand": False},
    # Turn 11: live canonical edit on src/router.py (deliberately leaves symbolic card stale)
    {"turn": 11, "query": "WebhookRouter DEFAULT_RATE_LIMIT_PER_MIN rate_limit_exceeded", "expected": "src/router.py", "action": "update_canonical", "expand": False},
    # Turn 12: query sees STALE_DRIFT flag automatically
    {"turn": 12, "query": "router rate limit tenant signature verification", "expected": "src/router.py", "action": "detect_stale", "expand": False},
    # Turn 13: explicit rsym_reindex clears drift and brings new constraint into symbolic card
    {"turn": 13, "query": "router strict rate limit 60 per minute fail-closed", "expected": "src/router.py", "action": "reindex", "expand": False},
    {"turn": 14, "query": "hardcoded signing secrets KMS environment variables", "expected": "src/crypto.py", "expand": False},
    {"turn": 15, "query": "72 hours retention idempotency archival pruning", "expected": "docs/INCIDENTS.md", "expand": False},
    {"turn": 16, "query": "SQL interpolation parameterized queries tenant_id", "expected": "src/storage.py", "expand": True},
    {"turn": 17, "query": "never log raw webhook bodies crash reports stdout", "expected": "docs/MEETING_NOTES.md", "expand": False},
    {"turn": 18, "query": "admin health endpoint bind 127.0.0.1 mTLS", "expected": "src/router.py", "expand": False},
    {"turn": 19, "query": "chaos test 16 concurrent webhook workers busy timeout", "expected": "README.md", "expand": False},
    {"turn": 20, "query": "vacuum checkpoint WAL size 64 MiB maintenance", "expected": "src/storage.py", "expand": False},
]


@dataclasses.dataclass
class TurnTrace:
    turn: int
    query: str
    top_source: str
    expected_source: str
    hit: bool
    stale_drift_detected: bool
    expanded: bool
    action: str
    rsym_tokens: int
    full_context_tokens: int
    standard_rag_tokens: int
    summaries_only_tokens: int
    rsym_constraints_retained_pct: int
    summaries_constraints_retained_pct: int


@dataclasses.dataclass
class DemoReport:
    repo_files: int
    repo_raw_tokens: int
    turns: int
    top1_hits: int
    pii_redactions_total: int
    stale_drift_detected_on_turn12: bool
    drift_cleared_on_turn13: bool
    expand_calls: int
    cumulative_tokens: dict[str, int]
    reduction_vs_full_pct: dict[str, float]
    avg_constraint_retention_pct: dict[str, float]
    traces: list[TurnTrace]


def run_twenty_turn_demo() -> DemoReport:
    with tempfile.TemporaryDirectory(prefix="rsym-demo-") as tmp_dir:
        db_path = Path(tmp_dir) / "meshrelay_demo.sqlite"
        storage = SqliteStorageAdapter(str(db_path))
        engine = RsymEngine(storage, extractor=DeterministicExtractor())

        raw_texts: dict[str, str] = {}
        pii_redactions_total = 0

        try:
            for rel_path, title, domain in SAMPLE_FILES:
                content = (SAMPLE_REPO_DIR / rel_path).read_text(encoding="utf-8")
                raw_texts[rel_path] = content
                res = engine.store(
                    RsymStoreInput(
                        title=title,
                        project="MESHRELAY",
                        source_id=rel_path,
                        domain=domain,
                        canonical_text=content,
                    )
                )
                if not res.ok:
                    raise RuntimeError(f"Failed to ingest {rel_path}: {res.error}")
                pii_redactions_total += res.pii_redactions

            full_corpus_text = "\n\n".join(
                f"=== {rel} ===\n{txt}" for rel, txt in raw_texts.items()
            )
            full_corpus_tokens = estimate_bpe_tokens(full_corpus_text).tokens

            traces: list[TurnTrace] = []
            cum_full = 0
            cum_rag = 0
            cum_sum = 0
            cum_rsym = 0
            rsym_ret_list: list[int] = []
            sum_ret_list: list[int] = []
            top1_hits = 0
            expand_calls = 0
            stale_turn12 = False
            cleared_turn13 = False

            for item in SESSION_TURNS:
                turn_no = int(item["turn"])
                query = str(item["query"])
                expected = str(item["expected"])
                do_expand = bool(item.get("expand", False))
                action = str(item.get("action", "query"))

                if action == "update_canonical":
                    updated_router = (
                        raw_texts["src/router.py"].replace(
                            "DEFAULT_RATE_LIMIT_PER_MIN = 120",
                            "DEFAULT_RATE_LIMIT_PER_MIN = 60",
                        )
                        + "\n# SECURITY CONSTRAINT: Enforce strict 60 req/min fail-closed tenant rate limit during DDoS mitigation.\n"
                    )
                    upd = engine.update_canonical(
                        RsymUpdateCanonicalInput(
                            ref_id="src/router.py",
                            canonical_text=updated_router,
                        )
                    )
                    if not upd.ok or not upd.marked_stale:
                        raise RuntimeError("Turn 11 update_canonical failed to mark STALE_DRIFT")
                    raw_texts["src/router.py"] = updated_router
                    full_corpus_tokens = estimate_bpe_tokens(
                        "\n\n".join(f"=== {r} ===\n{t}" for r, t in raw_texts.items())
                    ).tokens

                if action == "reindex":
                    reidx = engine.reindex(RsymReindexInput(ref_id="src/router.py"))
                    if not reidx.ok or reidx.validation is None or reidx.validation.status != "VERIFIED":
                        raise RuntimeError("Turn 13 reindex failed to restore VERIFIED state")
                    cleared_turn13 = True

                ctx = engine.context(RsymContextRequest(query=query, max_tokens=260, include_constraints=True))
                sum_ctx = engine.context(RsymContextRequest(query=query, max_tokens=260, include_constraints=False))

                top_source = ctx.symbol_refs[0].source_id if ctx.symbol_refs else ""
                hit = top_source == expected
                if hit:
                    top1_hits += 1

                if action == "detect_stale" and ctx.stale_drift_count >= 1:
                    stale_turn12 = True

                turn_rsym_tokens = ctx.symbolic_tokens.tokens
                if do_expand and ctx.symbol_refs:
                    exp = engine.expand(ctx.symbol_refs[0].symbol_id)
                    if exp.ok and exp.expanded_tokens is not None:
                        turn_rsym_tokens += exp.expanded_tokens.tokens
                        expand_calls += 1

                # Standard RAG baseline: top-2 raw full files returned by the same index
                top_rag_sources = [r.source_id for r in ctx.symbol_refs[:2]]
                rag_payload = "\n\n".join(raw_texts.get(src, "") for src in top_rag_sources)
                turn_rag_tokens = estimate_bpe_tokens(rag_payload).tokens
                turn_sum_tokens = sum_ctx.symbolic_tokens.tokens

                cum_full += full_corpus_tokens
                cum_rag += turn_rag_tokens
                cum_sum += turn_sum_tokens
                cum_rsym += turn_rsym_tokens

                rsym_ret_list.append(ctx.constraint_retention_pct)
                sum_ret_list.append(sum_ctx.constraint_retention_pct)

                traces.append(
                    TurnTrace(
                        turn=turn_no,
                        query=query,
                        top_source=top_source,
                        expected_source=expected,
                        hit=hit,
                        stale_drift_detected=ctx.stale_drift_count > 0,
                        expanded=do_expand,
                        action=action,
                        rsym_tokens=turn_rsym_tokens,
                        full_context_tokens=full_corpus_tokens,
                        standard_rag_tokens=turn_rag_tokens,
                        summaries_only_tokens=turn_sum_tokens,
                        rsym_constraints_retained_pct=ctx.constraint_retention_pct,
                        summaries_constraints_retained_pct=sum_ctx.constraint_retention_pct,
                    )
                )

            def _red(val: int) -> float:
                return round(((cum_full - val) / cum_full) * 100, 1) if cum_full > 0 else 0.0

            return DemoReport(
                repo_files=len(SAMPLE_FILES),
                repo_raw_tokens=full_corpus_tokens,
                turns=len(SESSION_TURNS),
                top1_hits=top1_hits,
                pii_redactions_total=pii_redactions_total,
                stale_drift_detected_on_turn12=stale_turn12,
                drift_cleared_on_turn13=cleared_turn13,
                expand_calls=expand_calls,
                cumulative_tokens={
                    "full-context": cum_full,
                    "standard-rag": cum_rag,
                    "summaries-only": cum_sum,
                    "rsym-mcp": cum_rsym,
                },
                reduction_vs_full_pct={
                    "full-context": 0.0,
                    "standard-rag": _red(cum_rag),
                    "summaries-only": _red(cum_sum),
                    "rsym-mcp": _red(cum_rsym),
                },
                avg_constraint_retention_pct={
                    "full-context": 100.0,
                    "standard-rag": 100.0,
                    "summaries-only": round(sum(sum_ret_list) / len(sum_ret_list), 1),
                    "rsym-mcp": round(sum(rsym_ret_list) / len(rsym_ret_list), 1),
                },
                traces=traces,
            )
        finally:
            storage.close()


def format_demo_markdown(report: DemoReport) -> str:
    lines = [
        "# rsym-mcp 20-Turn Engineering Session Report (Pure Python)",
        "",
        f"- Sample repo: `demo/sample_repo/` ({report.repo_files} Python/Markdown files, ~{report.repo_raw_tokens:,} raw tokens)",
        f"- Top-1 retrieval accuracy: **{report.top1_hits}/{report.turns}**",
        f"- PII redactions on ingest: **{report.pii_redactions_total}** (emails & phone numbers scrubbed symmetrically)",
        f"- Turn 11->12 live canonical drift caught (`STALE_DRIFT`): **{report.stale_drift_detected_on_turn12}**",
        f"- Turn 13 explicit `rsym_reindex` restored `VERIFIED`: **{report.drift_cleared_on_turn13}**",
        f"- Selective `rsym_expand` calls: **{report.expand_calls}** (Turns 8 & 16)",
        "",
        "## Cumulative 20-Turn Comparison",
        "",
        "| Strategy | Cumulative Input Tokens | Reduction vs Full-Context | Avg Verbatim Constraint Retention |",
        "|---|---:|---:|---:|",
    ]
    for mode in ["full-context", "standard-rag", "summaries-only", "rsym-mcp"]:
        lines.append(
            f"| `{mode}` | {report.cumulative_tokens[mode]:,} | -{report.reduction_vs_full_pct[mode]:.1f}% | "
            f"{report.avg_constraint_retention_pct[mode]:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Turn-by-Turn Trace",
            "",
            "| Turn | Action | Top Match | Hit | Drift | Expand | rsym Tok | Full Tok |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for t in report.traces:
        lines.append(
            f"| {t.turn} | `{t.action}` | `{t.top_source}` | {'yes' if t.hit else 'NO'} | "
            f"{'STALE' if t.stale_drift_detected else 'ok'} | {'yes' if t.expanded else '-'} | "
            f"{t.rsym_tokens:,} | {t.full_context_tokens:,} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the reproducible 20-turn rsym-mcp engineering demo.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of markdown.")
    parser.add_argument("--out", help="Optional path to write report.")
    args = parser.parse_args(argv)

    report = run_twenty_turn_demo()
    output = (
        json.dumps(dataclasses.asdict(report), indent=2)
        if args.json
        else format_demo_markdown(report)
    )
    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
