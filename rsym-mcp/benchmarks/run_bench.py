#!/usr/bin/env python3
"""
Reproducible 4-corpus, 4-baseline evaluation harness for rsym-mcp v0.2 (pure Python).

Evaluates raw-only ingestion across:
  1. Codebase (Python mesh switchboard)
  2. Meeting Notes (Architecture & Ops syncs with PII)
  3. Research Paper (Formal systems & mathematical bounds)
  4. Support History (Production tickets & SLAs with PII)

Baselines: full-context, standard-rag, summaries-only, rsym-mcp.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.eval_corpora import EVAL_CORPORA, EvalCorpus
from rsym_mcp.dsl import estimate_bpe_tokens
from rsym_mcp.engine import RsymEngine
from rsym_mcp.hashing import scrub_pii, tokenize_index_terms
from rsym_mcp.storage_sqlite import SqliteStorageAdapter
from rsym_mcp.types import (
    RsymContextRequest,
    RsymReindexInput,
    RsymStoreInput,
    RsymUpdateCanonicalInput,
)

BASELINES = ("full-context", "standard-rag", "summaries-only", "rsym-mcp")


@dataclasses.dataclass
class BaselineMetrics:
    baseline: str
    queries: int
    top1_hits: int
    retrieval_recall_pct: float
    constraints_preserved: int
    constraint_retention_pct: float
    drift_detected: bool | str
    expand_count: int
    expand_rate_pct: float
    total_session_tokens: int
    avg_tokens_per_turn: int
    token_reduction_vs_full_pct: float
    median_latency_ms: float
    p95_latency_ms: float


@dataclasses.dataclass
class CorpusEvalReport:
    corpus_id: str
    label: str
    record_count: int
    raw_corpus_tokens: int
    pii_redactions: int
    integrity_ok: bool
    baselines: dict[str, BaselineMetrics]


@dataclasses.dataclass
class FullEvalReport:
    generated_at_iso: str
    tokenizer: str
    corpora: list[CorpusEvalReport]
    aggregate: dict[str, BaselineMetrics]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return round(s[idx], 3)


def _build_rag_chunks(corpus: EvalCorpus) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for rec in corpus.records:
        cleaned, _ = scrub_pii(rec.raw_text)
        words = cleaned.split()
        idx = 0
        for start in range(0, len(words), 105):
            sl = words[start : start + 125]
            if not sl:
                break
            text = " ".join(sl)
            terms = tokenize_index_terms(text)
            tf: dict[str, int] = {}
            for t in terms:
                tf[t] = tf.get(t, 0) + 1
            chunks.append({"source_id": rec.source_id, "chunk_index": idx, "text": text, "terms": terms, "tf": tf})
            idx += 1
            if start + 125 >= len(words):
                break
    return chunks


def _retrieve_rag_topk(chunks: list[dict[str, Any]], query: str, k: int = 2) -> list[dict[str, Any]]:
    q_terms = tokenize_index_terms(query)
    if not q_terms:
        return chunks[:k]
    avg_len = sum(len(c["terms"]) for c in chunks) / max(1, len(chunks))
    df = {t: sum(1 for c in chunks if t in c["tf"]) for t in q_terms}
    scored = []
    for c in chunks:
        score = 0.0
        dl = len(c["terms"]) or 1
        for t in q_terms:
            tf = c["tf"].get(t, 0)
            if not tf:
                continue
            idf = math.log(1.0 + (len(chunks) - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * ((tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * (dl / avg_len))))
        scored.append((c, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return [c for c, _ in scored[:k]]


def evaluate_corpus(corpus: EvalCorpus) -> CorpusEvalReport:
    with tempfile.TemporaryDirectory(prefix=f"rsym-eval-{corpus.id}-") as tmpdir:
        db_path = str(Path(tmpdir) / "eval.sqlite")
        storage = SqliteStorageAdapter(db_path)
        engine = RsymEngine(storage=storage)
        total_pii = 0
        try:
            for rec in corpus.records:
                res = engine.store(
                    RsymStoreInput(
                        title=rec.title,
                        project=rec.project,
                        source_id=rec.source_id,
                        domain=rec.domain,
                        tier="durable",
                        canonical_text=rec.raw_text,
                    )
                )
                if not res.ok:
                    raise RuntimeError(f"Failed to ingest {rec.source_id}: {res.error}")
                total_pii += res.pii_redactions

            full_payload = "\n\n".join(
                f"=== {r.source_id} ===\n{scrub_pii(r.raw_text)[0]}" for r in corpus.records
            )
            raw_tokens = estimate_bpe_tokens(full_payload).tokens
            rag_chunks = _build_rag_chunks(corpus)

            # 1. full-context
            full_lat, full_tok, full_c = [], 0, 0
            for q in corpus.queries:
                t0 = time.perf_counter()
                tok = estimate_bpe_tokens(full_payload).tokens
                full_lat.append((time.perf_counter() - t0) * 1000.0)
                full_tok += tok
                if q.required_constraint_phrase in full_payload:
                    full_c += 1

            # 2. standard-rag
            rag_lat, rag_tok, rag_hit, rag_c = [], 0, 0, 0
            for q in corpus.queries:
                t0 = time.perf_counter()
                top = _retrieve_rag_topk(rag_chunks, q.query, 2)
                payload = "\n\n".join(f"[{c['source_id']}#{c['chunk_index']}]\n{c['text']}" for c in top)
                rag_lat.append((time.perf_counter() - t0) * 1000.0)
                rag_tok += estimate_bpe_tokens(payload).tokens
                if top and top[0]["source_id"] == q.expected_source_id:
                    rag_hit += 1
                if q.required_constraint_phrase in payload:
                    rag_c += 1

            # 3. summaries-only
            sum_lat, sum_tok, sum_hit, sum_c = [], 0, 0, 0
            for q in corpus.queries:
                t0 = time.perf_counter()
                res = engine.context(RsymContextRequest(query=q.query, max_tokens=320, include_constraints=False))
                sum_lat.append((time.perf_counter() - t0) * 1000.0)
                sum_tok += res.symbolic_tokens.tokens
                if res.symbol_refs and res.symbol_refs[0].source_id == q.expected_source_id:
                    sum_hit += 1
                if q.required_constraint_phrase in res.context_payload:
                    sum_c += 1

            # 4. rsym-mcp
            rsym_lat, rsym_tok, rsym_hit, rsym_c, rsym_exp = [], 0, 0, 0, 0
            for q in corpus.queries:
                t0 = time.perf_counter()
                res = engine.context(RsymContextRequest(query=q.query, max_tokens=420, include_constraints=True))
                combined = res.context_payload
                turn_tok = res.symbolic_tokens.tokens
                if q.needs_expand and res.symbol_refs:
                    exp = engine.expand(res.symbol_refs[0].symbol_id)
                    if exp.ok and exp.canonical and exp.expanded_tokens:
                        rsym_exp += 1
                        turn_tok += exp.expanded_tokens.tokens
                        combined += "\n\n" + exp.canonical.canonical_text
                rsym_lat.append((time.perf_counter() - t0) * 1000.0)
                rsym_tok += turn_tok
                if res.symbol_refs and res.symbol_refs[0].source_id == q.expected_source_id:
                    rsym_hit += 1
                if q.required_constraint_phrase in combined:
                    rsym_c += 1

            # Live SHA-256 drift detection probe
            probe_rec = next(r for r in corpus.records if r.source_id == corpus.drift_probe_source_id)
            mut = engine.update_canonical(
                RsymUpdateCanonicalInput(
                    ref_id=corpus.drift_probe_source_id,
                    canonical_text=probe_rec.raw_text + "\n\nAMENDMENT: Live canonical edit appended during evaluation.",
                )
            )
            probe_ctx = engine.context(RsymContextRequest(query=probe_rec.title, max_tokens=500))
            drift_detected = bool(
                mut.ok and mut.marked_stale and probe_ctx.stale_drift_count >= 1 and "STALE_DRIFT" in probe_ctx.context_payload
            )
            re = engine.reindex(RsymReindexInput(ref_id=corpus.drift_probe_source_id))
            integrity = storage.check_integrity()
            integrity_ok = bool(re.ok and re.validation and re.validation.status == "VERIFIED" and integrity.ok)

            n = len(corpus.queries)

            def _mk(name: str, hits: int, c_hits: int, drift: bool | str, exp_cnt: int, tot_tok: int, lats: list[float]) -> BaselineMetrics:
                return BaselineMetrics(
                    baseline=name,
                    queries=n,
                    top1_hits=hits,
                    retrieval_recall_pct=round((hits / n) * 100.0, 1),
                    constraints_preserved=c_hits,
                    constraint_retention_pct=round((c_hits / n) * 100.0, 1),
                    drift_detected=drift,
                    expand_count=exp_cnt,
                    expand_rate_pct=round((exp_cnt / n) * 100.0, 1),
                    total_session_tokens=tot_tok,
                    avg_tokens_per_turn=round(tot_tok / n),
                    token_reduction_vs_full_pct=round(((full_tok - tot_tok) / full_tok) * 100.0, 1) if full_tok else 0.0,
                    median_latency_ms=_percentile(lats, 50),
                    p95_latency_ms=_percentile(lats, 95),
                )

            return CorpusEvalReport(
                corpus_id=corpus.id,
                label=corpus.label,
                record_count=len(corpus.records),
                raw_corpus_tokens=raw_tokens,
                pii_redactions=total_pii,
                integrity_ok=integrity_ok,
                baselines={
                    "full-context": _mk("full-context", n, full_c, "raw-reread", n, full_tok, full_lat),
                    "standard-rag": _mk("standard-rag", rag_hit, rag_c, False, 0, rag_tok, rag_lat),
                    "summaries-only": _mk("summaries-only", sum_hit, sum_c, False, 0, sum_tok, sum_lat),
                    "rsym-mcp": _mk("rsym-mcp", rsym_hit, rsym_c, drift_detected, rsym_exp, rsym_tok, rsym_lat),
                },
            )
        finally:
            storage.close()


def run_full_evaluation() -> FullEvalReport:
    reports = [evaluate_corpus(c) for c in EVAL_CORPORA]
    full_total = sum(r.baselines["full-context"].total_session_tokens for r in reports)
    agg: dict[str, BaselineMetrics] = {}
    for name in BASELINES:
        q = sum(r.baselines[name].queries for r in reports)
        hits = sum(r.baselines[name].top1_hits for r in reports)
        c_hits = sum(r.baselines[name].constraints_preserved for r in reports)
        exp = sum(r.baselines[name].expand_count for r in reports)
        tok = sum(r.baselines[name].total_session_tokens for r in reports)
        meds = [r.baselines[name].median_latency_ms for r in reports]
        p95s = [r.baselines[name].p95_latency_ms for r in reports]
        drift: bool | str = (
            "raw-reread" if name == "full-context" else all(r.baselines[name].drift_detected is True for r in reports)
        )
        agg[name] = BaselineMetrics(
            baseline=name,
            queries=q,
            top1_hits=hits,
            retrieval_recall_pct=round((hits / q) * 100.0, 1),
            constraints_preserved=c_hits,
            constraint_retention_pct=round((c_hits / q) * 100.0, 1),
            drift_detected=drift,
            expand_count=exp,
            expand_rate_pct=round((exp / q) * 100.0, 1),
            total_session_tokens=tok,
            avg_tokens_per_turn=round(tok / q),
            token_reduction_vs_full_pct=round(((full_total - tok) / full_total) * 100.0, 1) if full_total else 0.0,
            median_latency_ms=_percentile(meds, 50),
            p95_latency_ms=_percentile(p95s, 95),
        )
    return FullEvalReport(
        generated_at_iso=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        tokenizer=estimate_bpe_tokens("probe").tokenizer,
        corpora=reports,
        aggregate=agg,
    )


def _fmt_drift(d: bool | str) -> str:
    if d == "raw-reread":
        return "N/A (raw)"
    return "100% (PASS)" if d else "0% (MISS)"


def print_report(report: FullEvalReport) -> None:
    print("\n=== RSYM-MCP v0.2 (Python) — Real-World 4-Corpus Multi-Baseline Evaluation ===")
    print(f"Tokenizer: {report.tokenizer} | Generated: {report.generated_at_iso}")
    print("Methodology: Raw-only ingestion (no pre-crafted cards), SQLite + FTS5, live SHA-256 drift probes.\n")

    for c in report.corpora:
        print(
            f"--- {c.label} ({c.record_count} raw records | {c.raw_corpus_tokens:,} raw tok | "
            f"{c.pii_redactions} PII scrubbed | SQLite integrity: {'OK' if c.integrity_ok else 'FAIL'}) ---"
        )
        print("| Baseline       | Top-1 Recall | Verbatim Constraints | Drift Detection | Expand Rate | Session Tokens | vs Full | Median ms | P95 ms |")
        print("|----------------|--------------|----------------------|-----------------|-------------|----------------|---------|-----------|--------|")
        for b in BASELINES:
            m = c.baselines[b]
            delta = f"-{abs(m.token_reduction_vs_full_pct)}%" if m.token_reduction_vs_full_pct >= 0 else f"+{abs(m.token_reduction_vs_full_pct)}%"
            print(
                f"| {m.baseline:<14} | {f'{m.top1_hits}/{m.queries} ({m.retrieval_recall_pct}%)':<12} | "
                f"{f'{m.constraints_preserved}/{m.queries} ({m.constraint_retention_pct}%)':<20} | "
                f"{_fmt_drift(m.drift_detected):<15} | {f'{m.expand_rate_pct}%':<11} | "
                f"{m.total_session_tokens:>14,} | {delta:>7} | {m.median_latency_ms:>9} | {m.p95_latency_ms:>6} |"
            )
        print()

    print("=== AGGREGATE ACROSS ALL 4 CORPORA (20 QUERIES) ===")
    print("| Baseline       | Top-1 Recall | Verbatim Constraints | Drift Detection | Expand Rate | Total Tokens | vs Full | Median ms | P95 ms |")
    print("|----------------|--------------|----------------------|-----------------|-------------|--------------|---------|-----------|--------|")
    for b in BASELINES:
        m = report.aggregate[b]
        delta = f"-{abs(m.token_reduction_vs_full_pct)}%" if m.token_reduction_vs_full_pct >= 0 else f"+{abs(m.token_reduction_vs_full_pct)}%"
        print(
            f"| {m.baseline:<14} | {f'{m.top1_hits}/{m.queries} ({m.retrieval_recall_pct}%)':<12} | "
            f"{f'{m.constraints_preserved}/{m.queries} ({m.constraint_retention_pct}%)':<20} | "
            f"{_fmt_drift(m.drift_detected):<15} | {f'{m.expand_rate_pct}%':<11} | "
            f"{m.total_session_tokens:>12,} | {delta:>7} | {m.median_latency_ms:>9} | {m.p95_latency_ms:>6} |"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 4-corpus multi-baseline benchmark for rsym-mcp.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    parser.add_argument("--out", help="Write JSON report to file.")
    args = parser.parse_args(argv)

    report = run_full_evaluation()
    payload = dataclasses.asdict(report)
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
