#!/usr/bin/env python3
"""
Standard Public Memory Benchmark Adapters for rsym-mcp (LongMemEval & LoCoMo).

Supports BOTH:
  1. Official external dataset files (`--input /path/to/longmemeval_s.json` or `locomo10.json`)
     matching the exact JSON schemas published by:
       - LongMemEval (Wu et al., ICLR 2025 / Hugging Face `xiaowu0162/longmemeval-cleaned`)
       - LoCoMo (Maharana et al., ACL 2024 / `snap-research/locomo`)
  2. Built-in minimal schema-smoke fixtures (`--suite all` with no `--input`) explicitly labeled
     `schema-smoke-builtin` for offline CI verification.

Measures:
  - Session Recall@k (whether the ground-truth evidence session appears in top-k retrieved symbols)
  - Answer Evidence Hit Rate (whether the gold answer span is surfaced after optional `rsym_expand`)
  - Token Reduction vs Full-History Replay
  - Median & P95 local retrieval latency (ms)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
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

from rsym_mcp.dsl import estimate_bpe_tokens  # noqa: E402
from rsym_mcp.engine import RsymEngine  # noqa: E402
from rsym_mcp.storage_sqlite import SqliteStorageAdapter  # noqa: E402
from rsym_mcp.types import RsymContextRequest, RsymStoreInput  # noqa: E402

# Minimal schema-faithful smoke fixtures (clearly labeled `schema-smoke-builtin`, NOT full datasets).
BUILTIN_LONGMEMEVAL_SMOKE: list[dict[str, Any]] = [
    {
        "question_id": "lme_smoke_01",
        "question_type": "knowledge-update",
        "question": "What is my current staging database port and backup rule?",
        "answer": "5439",
        "answer_session_ids": ["sess_03"],
        "haystack_session_ids": ["sess_01", "sess_02", "sess_03", "sess_04"],
        "haystack_dates": ["2025/01/10", "2025/01/18", "2025/02/04", "2025/02/15"],
        "haystack_sessions": [
            [
                {"role": "user", "content": "We initially configured our staging PostgreSQL database on port 5432 in January."},
                {"role": "assistant", "content": "Noted: initial staging Postgres on port 5432."},
            ],
            [
                {"role": "user", "content": "Let's plan the quarterly frontend typography cleanup and dark mode tokens."},
                {"role": "assistant", "content": "We can standardize typography scale and contrast ratios next sprint."},
            ],
            [
                {
                    "role": "user",
                    "content": (
                        "Update: we migrated the staging PostgreSQL database to port 5439 on 2025/02/04. "
                        "CONSTRAINT: NEVER run pg_dump against the primary node during business hours; always use port 5439 replica."
                    ),
                },
                {"role": "assistant", "content": "Recorded updated staging database port 5439 and replica-only backup rule."},
            ],
            [
                {"role": "user", "content": "Remember to order extra USB-C hubs and display cables for the onboarding desk."},
                {"role": "assistant", "content": "Added USB-C hubs and display cables to office hardware checklist."},
            ],
        ],
    },
    {
        "question_id": "lme_smoke_02",
        "question_type": "single-session-preference",
        "question": "Which allergy restriction must be respected when ordering team lunch?",
        "answer": "shellfish",
        "answer_session_ids": ["sess_b2"],
        "haystack_session_ids": ["sess_b1", "sess_b2", "sess_b3"],
        "haystack_dates": ["2025/03/01", "2025/03/05", "2025/03/12"],
        "haystack_sessions": [
            [
                {"role": "user", "content": "We booked conference room B for the distributed tracing design review."},
                {"role": "assistant", "content": "Great, room B is reserved for the tracing review."},
            ],
            [
                {
                    "role": "user",
                    "content": "Team lunch catering note: CONSTRAINT: NEVER include shellfish or sesame oil in any team lunch order due to severe allergies.",
                },
                {"role": "assistant", "content": "Saved strict allergy rule: no shellfish or sesame oil for team lunches."},
            ],
            [
                {"role": "user", "content": "Our CI runner cache hit rate improved to 91% after pinning wheel hashes."},
                {"role": "assistant", "content": "Nice improvement on CI wheel caching."},
            ],
        ],
    },
]

BUILTIN_LOCOMO_SMOKE: list[dict[str, Any]] = [
    {
        "sample_id": "locomo_smoke_01",
        "conversation": {
            "speaker_a": "Maya",
            "speaker_b": "Liam",
            "session_1_date_time": "1:15 pm on 8 May, 2024",
            "session_1": [
                {"speaker": "Maya", "dia_id": "D1:1", "text": "I finally adopted a three-legged rescue greyhound named Orbit!"},
                {"speaker": "Liam", "dia_id": "D1:2", "text": "Orbit is an awesome name. How is he settling into the apartment?"},
                {"speaker": "Maya", "dia_id": "D1:3", "text": "Great, though vet CONSTRAINT: NEVER feed Orbit grapes or xylitol treats."},
            ],
            "session_2_date_time": "6:40 pm on 19 May, 2024",
            "session_2": [
                {"speaker": "Liam", "dia_id": "D2:1", "text": "Did you finish rebuilding the bicycle wheel hub for the coastal ride?"},
                {"speaker": "Maya", "dia_id": "D2:2", "text": "Yes, trued the 32-spoke rear rim and swapped in ceramic bearings."},
            ],
            "session_3_date_time": "9:05 am on 2 June, 2024",
            "session_3": [
                {"speaker": "Maya", "dia_id": "D3:1", "text": "Booked my autumn pottery workshop in Kyoto for October 14 through October 22."},
                {"speaker": "Liam", "dia_id": "D3:2", "text": "That sounds unforgettable—don't forget to ship the stoneware home safely."},
            ],
        },
        "qa": [
            {
                "question": "What is the name of Maya's rescue greyhound and what food constraint did the vet give?",
                "answer": "Orbit",
                "evidence": ["D1:1", "D1:3"],
                "category": 1,
            },
            {
                "question": "When is Maya's Kyoto pottery workshop scheduled?",
                "answer": "October 14",
                "evidence": ["D3:1"],
                "category": 2,
            },
        ],
    }
]


@dataclasses.dataclass
class PublicBenchmarkSummary:
    suite: str  # "longmemeval" | "locomo"
    mode: str  # "external-dataset" | "schema-smoke-builtin"
    dataset_path: str | None
    questions: int
    session_recall_at_k_pct: float
    evidence_hit_pct: float
    total_full_history_tokens: int
    total_rsym_tokens: int
    token_reduction_pct: float
    median_latency_ms: float
    p95_latency_ms: float


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return round(s[idx], 3)


def _format_longmemeval_session(session_id: str, date_str: str, turns: list[dict[str, Any]]) -> str:
    header = f"SESSION_ID: {session_id}\nSESSION_DATE: {date_str}"
    body = "\n".join(f"{str(t.get('role', 'user')).upper()}: {str(t.get('content', '')).strip()}" for t in turns)
    return f"{header}\n{body}"


def evaluate_longmemeval(
    items: list[dict[str, Any]],
    *,
    mode: str = "schema-smoke-builtin",
    dataset_path: str | None = None,
    top_k: int = 3,
    max_items: int | None = None,
    expand_top_k: int = 1,
) -> PublicBenchmarkSummary:
    subset = items[:max_items] if max_items else items
    recall_hits = 0
    evidence_hits = 0
    full_tokens_total = 0
    rsym_tokens_total = 0
    latencies: list[float] = []

    for item in subset:
        with tempfile.TemporaryDirectory(prefix="rsym-lme-") as tmp:
            storage = SqliteStorageAdapter(str(Path(tmp) / "lme.sqlite"))
            engine = RsymEngine(storage=storage)
            try:
                sess_ids = item.get("haystack_session_ids") or []
                dates = item.get("haystack_dates") or [""] * len(sess_ids)
                sessions = item.get("haystack_sessions") or []

                full_parts: list[str] = []
                for idx, turns in enumerate(sessions):
                    sid = str(sess_ids[idx]) if idx < len(sess_ids) else f"session_{idx + 1}"
                    dt = str(dates[idx]) if idx < len(dates) else ""
                    text = _format_longmemeval_session(sid, dt, turns)
                    if len(text) < 16:
                        text = text + " (empty session)"
                    full_parts.append(text)
                    engine.store(
                        RsymStoreInput(
                            title=f"Session {sid} ({dt})".strip(),
                            project="LONGMEMEVAL",
                            source_id=sid,
                            domain="dialogue",
                            canonical_text=text,
                        )
                    )

                full_tok = estimate_bpe_tokens("\n\n".join(full_parts)).tokens
                full_tokens_total += full_tok

                q = str(item.get("question", ""))
                gold_answer = str(item.get("answer", "")).strip().lower()
                gold_sessions = {str(s) for s in (item.get("answer_session_ids") or [])}

                t0 = time.perf_counter()
                ctx = engine.context(RsymContextRequest(query=q, max_tokens=600, include_constraints=True))
                retrieved_refs = ctx.symbol_refs[: max(1, top_k)]
                retrieved_sources = {r.source_id for r in retrieved_refs}
                combined_text = ctx.context_payload
                turn_tok = ctx.symbolic_tokens.tokens

                for ref in retrieved_refs[: max(0, expand_top_k)]:
                    exp = engine.expand(ref.symbol_id)
                    if exp.ok and exp.canonical and exp.expanded_tokens:
                        combined_text += "\n\n" + exp.canonical.canonical_text
                        turn_tok += exp.expanded_tokens.tokens

                latencies.append((time.perf_counter() - t0) * 1000.0)
                rsym_tokens_total += turn_tok

                if gold_sessions and (retrieved_sources & gold_sessions):
                    recall_hits += 1
                elif not gold_sessions and retrieved_sources:
                    recall_hits += 1

                if gold_answer and gold_answer in combined_text.lower():
                    evidence_hits += 1
            finally:
                storage.close()

    n = max(1, len(subset))
    red = round(((full_tokens_total - rsym_tokens_total) / full_tokens_total) * 100.0, 1) if full_tokens_total else 0.0
    return PublicBenchmarkSummary(
        suite="longmemeval",
        mode=mode,
        dataset_path=dataset_path,
        questions=len(subset),
        session_recall_at_k_pct=round((recall_hits / n) * 100.0, 1),
        evidence_hit_pct=round((evidence_hits / n) * 100.0, 1),
        total_full_history_tokens=full_tokens_total,
        total_rsym_tokens=rsym_tokens_total,
        token_reduction_pct=red,
        median_latency_ms=_pct(latencies, 50),
        p95_latency_ms=_pct(latencies, 95),
    )


def _extract_locomo_sessions(conversation: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return list of (session_key, date_time, formatted_text) sorted by session number."""
    numbered: list[tuple[int, str, str, str]] = []
    for key, val in conversation.items():
        m = re.fullmatch(r"session_(\d+)", key)
        if not m or not isinstance(val, list):
            continue
        num = int(m.group(1))
        dt = str(conversation.get(f"session_{num}_date_time", ""))
        lines = [f"SESSION: session_{num} ({dt})"]
        for turn in val:
            if isinstance(turn, dict):
                dia = str(turn.get("dia_id", ""))
                spk = str(turn.get("speaker", "Speaker"))
                txt = str(turn.get("text", "")).strip()
                lines.append(f"[{dia}] {spk}: {txt}")
        numbered.append((num, f"session_{num}", dt, "\n".join(lines)))
    numbered.sort(key=lambda row: row[0])
    return [(k, dt, body) for _, k, dt, body in numbered]


def _locomo_evidence_to_session_ids(evidence_list: list[str]) -> set[str]:
    out: set[str] = set()
    for ev in evidence_list:
        m = re.match(r"D(\d+):", str(ev).strip(), flags=re.IGNORECASE)
        if m:
            out.add(f"session_{m.group(1)}")
    return out


def evaluate_locomo(
    samples: list[dict[str, Any]],
    *,
    mode: str = "schema-smoke-builtin",
    dataset_path: str | None = None,
    top_k: int = 3,
    max_questions: int | None = None,
    expand_top_k: int = 1,
) -> PublicBenchmarkSummary:
    total_q = 0
    recall_hits = 0
    evidence_hits = 0
    full_tokens_total = 0
    rsym_tokens_total = 0
    latencies: list[float] = []

    for sample in samples:
        conv = sample.get("conversation") or {}
        sessions = _extract_locomo_sessions(conv)
        if not sessions:
            continue

        with tempfile.TemporaryDirectory(prefix="rsym-locomo-") as tmp:
            storage = SqliteStorageAdapter(str(Path(tmp) / "locomo.sqlite"))
            engine = RsymEngine(storage=storage)
            try:
                full_parts: list[str] = []
                for skey, dt, body in sessions:
                    full_parts.append(body)
                    engine.store(
                        RsymStoreInput(
                            title=f"LoCoMo {skey} ({dt})".strip(),
                            project="LOCOMO",
                            source_id=skey,
                            domain="dialogue",
                            canonical_text=body,
                        )
                    )
                full_tok = estimate_bpe_tokens("\n\n".join(full_parts)).tokens

                for qa in sample.get("qa") or []:
                    if max_questions is not None and total_q >= max_questions:
                        break
                    total_q += 1
                    full_tokens_total += full_tok

                    q = str(qa.get("question", ""))
                    gold_answer = str(qa.get("answer", "")).strip().lower()
                    gold_sessions = _locomo_evidence_to_session_ids(qa.get("evidence") or [])

                    t0 = time.perf_counter()
                    ctx = engine.context(RsymContextRequest(query=q, max_tokens=600, include_constraints=True))
                    retrieved_refs = ctx.symbol_refs[: max(1, top_k)]
                    retrieved_sources = {r.source_id for r in retrieved_refs}
                    combined_text = ctx.context_payload
                    turn_tok = ctx.symbolic_tokens.tokens

                    for ref in retrieved_refs[: max(0, expand_top_k)]:
                        exp = engine.expand(ref.symbol_id)
                        if exp.ok and exp.canonical and exp.expanded_tokens:
                            combined_text += "\n\n" + exp.canonical.canonical_text
                            turn_tok += exp.expanded_tokens.tokens

                    latencies.append((time.perf_counter() - t0) * 1000.0)
                    rsym_tokens_total += turn_tok

                    if gold_sessions and (retrieved_sources & gold_sessions):
                        recall_hits += 1
                    elif not gold_sessions and retrieved_sources:
                        recall_hits += 1

                    if gold_answer and gold_answer in combined_text.lower():
                        evidence_hits += 1
            finally:
                storage.close()

    n = max(1, total_q)
    red = round(((full_tokens_total - rsym_tokens_total) / full_tokens_total) * 100.0, 1) if full_tokens_total else 0.0
    return PublicBenchmarkSummary(
        suite="locomo",
        mode=mode,
        dataset_path=dataset_path,
        questions=total_q,
        session_recall_at_k_pct=round((recall_hits / n) * 100.0, 1),
        evidence_hit_pct=round((evidence_hits / n) * 100.0, 1),
        total_full_history_tokens=full_tokens_total,
        total_rsym_tokens=rsym_tokens_total,
        token_reduction_pct=red,
        median_latency_ms=_pct(latencies, 50),
        p95_latency_ms=_pct(latencies, 95),
    )


def _load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON array in {path}")
        return data
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def print_public_summary(summaries: list[PublicBenchmarkSummary]) -> None:
    print("\n=== RSYM-MCP v0.2 (Python) — Public Benchmark Adapters (LongMemEval & LoCoMo) ===")
    print("| Suite       | Mode                 | Questions | Session Recall@k | Evidence Hit | Full Tokens | RSYM Tokens | vs Full | Median ms | P95 ms |")
    print("|-------------|----------------------|-----------|------------------|--------------|-------------|-------------|---------|-----------|--------|")
    for s in summaries:
        delta = f"-{abs(s.token_reduction_pct)}%" if s.token_reduction_pct >= 0 else f"+{abs(s.token_reduction_pct)}%"
        print(
            f"| {s.suite:<11} | {s.mode:<20} | {s.questions:>9} | {f'{s.session_recall_at_k_pct}%':>16} | "
            f"{f'{s.evidence_hit_pct}%':>12} | {s.total_full_history_tokens:>11,} | {s.total_rsym_tokens:>11,} | "
            f"{delta:>7} | {s.median_latency_ms:>9} | {s.p95_latency_ms:>6} |"
        )
    print("\nTip: Pass --suite longmemeval --input /path/to/longmemeval_s.json or --suite locomo --input /path/to/locomo10.json for full public dataset runs.\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run LongMemEval and/or LoCoMo memory benchmark adapters.")
    parser.add_argument("--suite", choices=("all", "longmemeval", "locomo"), default="all")
    parser.add_argument("--input", help="Path to external official LongMemEval or LoCoMo JSON/JSONL dataset file.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--expand-top-k", type=int, default=1)
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap on evaluated items/questions.")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", help="Write JSON report to file.")
    args = parser.parse_args(argv)

    summaries: list[PublicBenchmarkSummary] = []
    if args.suite in ("all", "longmemeval"):
        if args.input and args.suite == "longmemeval":
            data = _load_json_or_jsonl(Path(args.input))
            summaries.append(
                evaluate_longmemeval(
                    data,
                    mode="external-dataset",
                    dataset_path=args.input,
                    top_k=args.top_k,
                    max_items=args.max_items,
                    expand_top_k=args.expand_top_k,
                )
            )
        else:
            summaries.append(
                evaluate_longmemeval(
                    BUILTIN_LONGMEMEVAL_SMOKE,
                    mode="schema-smoke-builtin",
                    top_k=args.top_k,
                    max_items=args.max_items,
                    expand_top_k=args.expand_top_k,
                )
            )

    if args.suite in ("all", "locomo"):
        if args.input and args.suite == "locomo":
            data = _load_json_or_jsonl(Path(args.input))
            summaries.append(
                evaluate_locomo(
                    data,
                    mode="external-dataset",
                    dataset_path=args.input,
                    top_k=args.top_k,
                    max_questions=args.max_items,
                    expand_top_k=args.expand_top_k,
                )
            )
        else:
            summaries.append(
                evaluate_locomo(
                    BUILTIN_LOCOMO_SMOKE,
                    mode="schema-smoke-builtin",
                    top_k=args.top_k,
                    max_questions=args.max_items,
                    expand_top_k=args.expand_top_k,
                )
            )

    payload = {
        "generated_at_iso": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "summaries": [dataclasses.asdict(s) for s in summaries],
    }
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print_public_summary(summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
