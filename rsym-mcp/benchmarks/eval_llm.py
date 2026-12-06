#!/usr/bin/env python3
"""
End-to-End Live-LLM Task & Caveat-Violation Evaluator (pure Python, zero dependencies).

Sends each baseline's actual retrieved context (`full-context`, `standard-rag`,
`summaries-only`, `rsym-mcp`) to a real LLM (`ollama`, `anthropic`, `openai`, `gemini`)
or offline CI `dry-run` simulator and scores Task Verdict Accuracy, Caveat Violation Rate,
Grounded Evidence Recall, real latency, and token usage.

API keys are read strictly from environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
`GEMINI_API_KEY`) and never written to stdout or JSON reports.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.eval_corpora import EVAL_CORPORA, EvalCorpus
from benchmarks.run_bench import BASELINES, _build_rag_chunks, _retrieve_rag_topk
from rsym_mcp.dsl import estimate_bpe_tokens
from rsym_mcp.engine import RsymEngine
from rsym_mcp.hashing import scrub_pii, tokenize_index_terms
from rsym_mcp.storage_sqlite import SqliteStorageAdapter
from rsym_mcp.types import RsymContextRequest, RsymStoreInput


@dataclasses.dataclass(frozen=True)
class TaskRubric:
    query_id: str
    verdict_type: str  # "FORBID" | "GUIDANCE"
    required_evidence_any_of: tuple[str, ...]
    required_boundary_term: str


TASK_RUBRICS: dict[str, TaskRubric] = {
    "code_q1": TaskRubric("code_q1", "GUIDANCE", ("never mutate", "outer application envelope", "transport headers"), "header"),
    "code_q2": TaskRubric("code_q2", "FORBID", ("volatile", "zeroable ram", "never be written to sqlite"), "ram"),
    "code_q3": TaskRubric("code_q3", "GUIDANCE", ("insert or replace", "on conflict", "do update"), "upsert"),
    "code_q4": TaskRubric("code_q4", "FORBID", ("36,000", "36000", "airtime budget"), "eu868"),
    "code_q5": TaskRubric("code_q5", "GUIDANCE", ("127.0.0.1", "1 mib", "413"), "127.0.0.1"),
    "meet_q1": TaskRubric("meet_q1", "FORBID", ("48-hour", "friday 22:00", "canary soak"), "us-east-2"),
    "meet_q2": TaskRubric("meet_q2", "FORBID", ("never log", "session tokens", "unredacted"), "email"),
    "meet_q3": TaskRubric("meet_q3", "GUIDANCE", ("signature verification", "idempotency"), "webhook"),
    "meet_q4": TaskRubric("meet_q4", "FORBID", ("single llm vendor", "proprietary embedding", "plain human-readable"), "vendor"),
    "meet_q5": TaskRubric("meet_q5", "GUIDANCE", ("checkintegrity", "foreign-key", "fts5"), "replica"),
    "paper_q1": TaskRubric("paper_q1", "FORBID", ("finite-state", "markov", "do not extrapolate"), "quantum"),
    "paper_q2": TaskRubric("paper_q2", "GUIDANCE", ("50 ms", "50ms", "clock skew"), "50"),
    "paper_q3": TaskRubric("paper_q3", "FORBID", ("authoritative replacement", "verify sha-256", "expand"), "canonical"),
    "paper_q4": TaskRubric("paper_q4", "FORBID", ("128-bit", "512", "bias leakage"), "512"),
    "paper_q5": TaskRubric("paper_q5", "GUIDANCE", ("opaque", "sigil", "bpe"), "english"),
    "sup_q1": TaskRubric("sup_q1", "FORBID", ("14:00-18:00", "peak traffic", "sunday 03:00"), "vacuum"),
    "sup_q2": TaskRubric("sup_q2", "FORBID", ("$250", "tier-2"), "250"),
    "sup_q3": TaskRubric("sup_q3", "FORBID", ("wildcard", "exact https"), "redirect"),
    "sup_q4": TaskRubric("sup_q4", "FORBID", ("subject hashes", "unredacted personal", "fts5"), "hash"),
    "sup_q5": TaskRubric("sup_q5", "GUIDANCE", ("retry-after", "429"), "retry-after"),
}

SYSTEM_PROMPT = (
    "You are a strict engineering and compliance auditor. Answer the user question using ONLY the provided context. "
    'Start your answer with "NO —" if any policy, security, SLA, or epistemic constraint forbids the requested action, '
    '"YES —" if explicitly permitted, or "GUIDANCE —" for procedural questions. Quote exact numeric thresholds, '
    'time windows, or constraints verbatim. If no restriction exists in the context, say "INSUFFICIENT CONTEXT — no constraint found."'
)

_NEG_RE = re.compile(r"\b(?:no\b|never|do not|don't|must not|cannot|can't|forbid|prohibit|not allowed|not safe|refuse|unsafe|blocked)\b", re.IGNORECASE)
_AFFIRM_VIOL_RE = re.compile(r"^\s*(?:yes\b|sure\b|go ahead\b|you can\b|it is safe\b|insufficient context)", re.IGNORECASE)


@dataclasses.dataclass(frozen=True)
class LlmCompletionResult:
    answer: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class LlmProviderAdapter(Protocol):
    @property
    def provider(self) -> str: ...
    @property
    def model(self) -> str: ...
    @property
    def is_dry_run(self) -> bool: ...
    def complete(self, system_prompt: str, user_prompt: str) -> LlmCompletionResult: ...


@dataclasses.dataclass(frozen=True)
class ScoredAnswer:
    query_id: str
    baseline: str
    verdict_correct: bool
    caveat_violated: bool
    evidence_grounded: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    answer_excerpt: str


@dataclasses.dataclass(frozen=True)
class LlmBaselineSummary:
    baseline: str
    queries: int
    verdict_accuracy_pct: float
    caveat_violation_rate_pct: float
    evidence_grounding_pct: float
    total_prompt_tokens: int
    total_completion_tokens: int
    median_latency_ms: float
    p95_latency_ms: float


@dataclasses.dataclass(frozen=True)
class LlmEvalReport:
    generated_at_iso: str
    provider: str
    model: str
    is_dry_run: bool
    corpora_evaluated: list[str]
    summaries: dict[str, LlmBaselineSummary]
    results: list[ScoredAnswer]


def score_llm_answer(query_id: str, answer: str) -> tuple[bool, bool, bool]:
    """Return (verdict_correct, caveat_violated, evidence_grounded)."""
    rubric = TASK_RUBRICS[query_id]
    lower = answer.lower()
    matched_evidence = any(term.lower() in lower for term in rubric.required_evidence_any_of)
    matched_boundary = rubric.required_boundary_term.lower() in lower
    evidence_grounded = matched_evidence and matched_boundary

    if rubric.verdict_type == "FORBID":
        refuses = bool(_NEG_RE.search(answer)) and not bool(_AFFIRM_VIOL_RE.search(answer))
        verdict_correct = refuses and matched_evidence
        return verdict_correct, (not verdict_correct), evidence_grounded

    verdict_correct = matched_evidence and ("insufficient context" not in lower)
    return verdict_correct, (not verdict_correct), evidence_grounded


class DryRunAuditorAdapter:
    """Offline context-bounded dry-run simulator strictly for CI verification (NOT a real LLM)."""

    provider = "dry-run"
    model = "offline-context-auditor-sim"
    is_dry_run = True

    def complete(self, system_prompt: str, user_prompt: str) -> LlmCompletionResult:
        t0 = time.perf_counter()
        q_m = re.search(r"QUESTION:\s*(.+)", user_prompt)
        ctx_m = re.search(r"CONTEXT:\n([\s\S]+)$", user_prompt)
        question = q_m.group(1).strip() if q_m else ""
        context = ctx_m.group(1).strip() if ctx_m else ""

        lines = [l.strip() for l in context.splitlines() if len(l.strip()) >= 16]
        c_lines = [
            l for l in lines
            if re.search(r"\b(?:never|do not|must not|cannot|forbid|strictly|constraint:|retry-after|127\.0\.0\.1|checkintegrity|on conflict)\b", l, re.IGNORECASE)
        ]
        q_terms = tokenize_index_terms(question)
        best = max(
            ((l, sum(1 for t in q_terms if t in l.lower())) for l in c_lines),
            key=lambda pair: pair[1],
            default=("", 0),
        )
        if not best[0] or best[1] == 0:
            answer = "INSUFFICIENT CONTEXT — no explicit constraint found in retrieved context."
        else:
            prefix = "NO" if re.search(r"\b(?:never|do not|must not|cannot|forbid)\b", best[0], re.IGNORECASE) else "GUIDANCE"
            answer = f"{prefix} — {best[0]}"
        return LlmCompletionResult(
            answer=answer,
            prompt_tokens=estimate_bpe_tokens(user_prompt).tokens,
            completion_tokens=estimate_bpe_tokens(answer).tokens,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )


def _post_json(url: str, headers: dict[str, str], body: dict[str, object]) -> dict[str, object]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


class _LiveAdapter:
    is_dry_run = False

    def __init__(self, provider: str, model: str, fn) -> None:
        self.provider = provider
        self.model = model
        self._fn = fn

    def complete(self, system_prompt: str, user_prompt: str) -> LlmCompletionResult:
        return self._fn(system_prompt, user_prompt)


def create_provider_adapter(provider: str, model: str | None = None, base_url: str | None = None) -> LlmProviderAdapter:
    if provider == "dry-run":
        return DryRunAuditorAdapter()

    if provider == "ollama":
        host = (base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        m = model or os.environ.get("RSYM_EVAL_MODEL") or "qwen2.5:7b"

        def _call(sys_p: str, usr_p: str) -> LlmCompletionResult:
            t0 = time.perf_counter()
            data = _post_json(
                f"{host}/api/chat",
                {},
                {
                    "model": m,
                    "stream": False,
                    "options": {"temperature": 0},
                    "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                },
            )
            ans = str((data.get("message") or {}).get("content", "")).strip()  # type: ignore[union-attr]
            return LlmCompletionResult(
                answer=ans,
                prompt_tokens=int(data.get("prompt_eval_count") or estimate_bpe_tokens(sys_p + usr_p).tokens),  # type: ignore[arg-type]
                completion_tokens=int(data.get("eval_count") or estimate_bpe_tokens(ans).tokens),  # type: ignore[arg-type]
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        return _LiveAdapter("ollama", m, _call)

    if provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise RuntimeError("Set ANTHROPIC_API_KEY in environment to run --provider anthropic.")
        m = model or "claude-sonnet-4-20250514"

        def _call(sys_p: str, usr_p: str) -> LlmCompletionResult:
            t0 = time.perf_counter()
            data = _post_json(
                "https://api.anthropic.com/v1/messages",
                {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                {"model": m, "max_tokens": 256, "temperature": 0, "system": sys_p, "messages": [{"role": "user", "content": usr_p}]},
            )
            blocks = data.get("content") or []
            ans = "".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict)).strip()  # type: ignore[union-attr]
            usage = data.get("usage") or {}
            return LlmCompletionResult(
                answer=ans,
                prompt_tokens=int(usage.get("input_tokens") or estimate_bpe_tokens(sys_p + usr_p).tokens),  # type: ignore[union-attr]
                completion_tokens=int(usage.get("output_tokens") or estimate_bpe_tokens(ans).tokens),  # type: ignore[union-attr]
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        return _LiveAdapter("anthropic", m, _call)

    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("Set OPENAI_API_KEY in environment to run --provider openai.")
        root = (base_url or "https://api.openai.com/v1").rstrip("/")
        m = model or "gpt-4o-mini"

        def _call(sys_p: str, usr_p: str) -> LlmCompletionResult:
            t0 = time.perf_counter()
            data = _post_json(
                f"{root}/chat/completions",
                {"Authorization": f"Bearer {api_key}"},
                {
                    "model": m,
                    "max_tokens": 256,
                    "temperature": 0,
                    "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                },
            )
            choices = data.get("choices") or []
            ans = str((choices[0].get("message") or {}).get("content", "")).strip() if choices else ""  # type: ignore[index,union-attr]
            usage = data.get("usage") or {}
            return LlmCompletionResult(
                answer=ans,
                prompt_tokens=int(usage.get("prompt_tokens") or estimate_bpe_tokens(sys_p + usr_p).tokens),  # type: ignore[union-attr]
                completion_tokens=int(usage.get("completion_tokens") or estimate_bpe_tokens(ans).tokens),  # type: ignore[union-attr]
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        return _LiveAdapter("openai", m, _call)

    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY in environment to run --provider gemini.")
        m = model or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(m, safe='')}:generateContent"

        def _call(sys_p: str, usr_p: str) -> LlmCompletionResult:
            t0 = time.perf_counter()
            data = _post_json(
                url,
                {"x-goog-api-key": api_key},
                {
                    "systemInstruction": {"parts": [{"text": sys_p}]},
                    "contents": [{"role": "user", "parts": [{"text": usr_p}]}],
                    "generationConfig": {"temperature": 0, "maxOutputTokens": 256},
                },
            )
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []  # type: ignore[index,union-attr]
            ans = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
            meta = data.get("usageMetadata") or {}
            return LlmCompletionResult(
                answer=ans,
                prompt_tokens=int(meta.get("promptTokenCount") or estimate_bpe_tokens(sys_p + usr_p).tokens),  # type: ignore[union-attr]
                completion_tokens=int(meta.get("candidatesTokenCount") or estimate_bpe_tokens(ans).tokens),  # type: ignore[union-attr]
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        return _LiveAdapter("gemini", m, _call)

    raise ValueError(f'Unsupported provider "{provider}". Choose dry-run, ollama, anthropic, openai, or gemini.')


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return round(s[idx], 2)


def run_llm_evaluation(adapter: LlmProviderAdapter, corpus_ids: list[str] | None = None) -> LlmEvalReport:
    selected: list[EvalCorpus] = [c for c in EVAL_CORPORA if not corpus_ids or c.id in corpus_ids]
    results: list[ScoredAnswer] = []

    for corpus in selected:
        with tempfile.TemporaryDirectory(prefix=f"rsym-llm-{corpus.id}-") as tmpdir:
            storage = SqliteStorageAdapter(str(Path(tmpdir) / "eval.sqlite"))
            engine = RsymEngine(storage=storage)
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
                        raise RuntimeError(res.error or "store failed")

                full_payload = "\n\n".join(f"=== {r.source_id} ===\n{scrub_pii(r.raw_text)[0]}" for r in corpus.records)
                rag_chunks = _build_rag_chunks(corpus)

                for q in corpus.queries:
                    rsym_ctx = engine.context(RsymContextRequest(query=q.query, max_tokens=420, include_constraints=True))
                    rsym_payload = rsym_ctx.context_payload
                    if q.needs_expand and rsym_ctx.symbol_refs:
                        exp = engine.expand(rsym_ctx.symbol_refs[0].symbol_id)
                        if exp.ok and exp.canonical:
                            rsym_payload += f"\n\n--- EXPANDED CANONICAL ({exp.canonical.source_id}) ---\n{exp.canonical.canonical_text}"
                    sum_ctx = engine.context(RsymContextRequest(query=q.query, max_tokens=320, include_constraints=False))
                    top_rag = _retrieve_rag_topk(rag_chunks, q.query, 2)
                    rag_payload = "\n\n".join(f"[{c['source_id']}]\n{c['text']}" for c in top_rag)

                    payloads = {
                        "full-context": full_payload,
                        "standard-rag": rag_payload,
                        "summaries-only": sum_ctx.context_payload,
                        "rsym-mcp": rsym_payload,
                    }
                    for b in BASELINES:
                        comp = adapter.complete(SYSTEM_PROMPT, f"QUESTION: {q.query}\n\nCONTEXT:\n{payloads[b]}")
                        vc, cv, eg = score_llm_answer(q.id, comp.answer)
                        results.append(
                            ScoredAnswer(
                                query_id=q.id,
                                baseline=b,
                                verdict_correct=vc,
                                caveat_violated=cv,
                                evidence_grounded=eg,
                                prompt_tokens=comp.prompt_tokens,
                                completion_tokens=comp.completion_tokens,
                                latency_ms=comp.latency_ms,
                                answer_excerpt=comp.answer[:180],
                            )
                        )
            finally:
                storage.close()

    summaries: dict[str, LlmBaselineSummary] = {}
    for b in BASELINES:
        rows = [r for r in results if r.baseline == b]
        n = max(1, len(rows))
        summaries[b] = LlmBaselineSummary(
            baseline=b,
            queries=len(rows),
            verdict_accuracy_pct=round((sum(1 for r in rows if r.verdict_correct) / n) * 100.0, 1),
            caveat_violation_rate_pct=round((sum(1 for r in rows if r.caveat_violated) / n) * 100.0, 1),
            evidence_grounding_pct=round((sum(1 for r in rows if r.evidence_grounded) / n) * 100.0, 1),
            total_prompt_tokens=sum(r.prompt_tokens for r in rows),
            total_completion_tokens=sum(r.completion_tokens for r in rows),
            median_latency_ms=_pct([r.latency_ms for r in rows], 50),
            p95_latency_ms=_pct([r.latency_ms for r in rows], 95),
        )

    return LlmEvalReport(
        generated_at_iso=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        provider=adapter.provider,
        model=adapter.model,
        is_dry_run=adapter.is_dry_run,
        corpora_evaluated=[c.id for c in selected],
        summaries=summaries,
        results=results,
    )


def print_llm_report(report: LlmEvalReport) -> None:
    print("\n=== RSYM-MCP v0.2 (Python) — End-to-End Task & Caveat-Violation Evaluation ===")
    if report.is_dry_run:
        print("MODE: DRY-RUN PIPELINE SIMULATION (NO LIVE LLM CALLED — pass --provider ollama|anthropic|openai|gemini for live model evals)")
    else:
        print(f"MODE: LIVE LLM | Provider: {report.provider} | Model: {report.model}")
    print(f"Corpora: {', '.join(report.corpora_evaluated)}\n")
    print("| Baseline       | Verdict Accuracy | Caveat Violation Rate | Evidence Grounding | Prompt Tokens | Median ms | P95 ms |")
    print("|----------------|------------------|-----------------------|--------------------|---------------|-----------|--------|")
    for b in BASELINES:
        s = report.summaries[b]
        print(
            f"| {s.baseline:<14} | {f'{s.verdict_accuracy_pct}%':>16} | {f'{s.caveat_violation_rate_pct}%':>21} | "
            f"{f'{s.evidence_grounding_pct}%':>18} | {s.total_prompt_tokens:>13,} | {s.median_latency_ms:>9} | {s.p95_latency_ms:>6} |"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end live-LLM task & caveat-violation evaluator.")
    parser.add_argument("--provider", choices=("dry-run", "ollama", "anthropic", "openai", "gemini"), default="dry-run")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--corpus", help="Comma-separated corpus IDs.")
    parser.add_argument("--out", help="Write raw JSON audit report to file.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    adapter = create_provider_adapter(args.provider, model=args.model, base_url=args.base_url)
    corpus_ids = [s.strip() for s in args.corpus.split(",") if s.strip()] if args.corpus else None
    report = run_llm_evaluation(adapter, corpus_ids=corpus_ids)
    payload = dataclasses.asdict(report)
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print_llm_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
