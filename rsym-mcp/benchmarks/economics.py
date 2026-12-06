#!/usr/bin/env python3
"""
Prompt-Caching Economics, Break-Even & Failure-Mode Analysis for rsym-mcp (pure Python).

Conservatively bills rsym-mcp at 100% uncached standard input rates while giving full-context
full provider prompt-caching discounts (50–90%), and explicitly reports where rsym-mcp LOSES.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class PricingProfile:
    id: str
    label: str
    input_per_million_usd: float
    cache_write_per_million_usd: float
    cache_read_per_million_usd: float
    prefill_tok_per_sec: int
    cached_prefill_speedup: float
    expand_hop_overhead_ms: int


PRICING_PROFILES: list[PricingProfile] = [
    PricingProfile(
        id="claude-sonnet-class",
        label="Anthropic Sonnet-class ($3.00/M in | $3.75/M cache-write | $0.30/M cache-read, 90% off)",
        input_per_million_usd=3.0,
        cache_write_per_million_usd=3.75,
        cache_read_per_million_usd=0.30,
        prefill_tok_per_sec=18_000,
        cached_prefill_speedup=0.35,
        expand_hop_overhead_ms=280,
    ),
    PricingProfile(
        id="gpt-4o-class",
        label="OpenAI GPT-4o-class ($2.50/M in | $2.50/M cache-write | $1.25/M cache-read, 50% off)",
        input_per_million_usd=2.5,
        cache_write_per_million_usd=2.5,
        cache_read_per_million_usd=1.25,
        prefill_tok_per_sec=25_000,
        cached_prefill_speedup=0.50,
        expand_hop_overhead_ms=240,
    ),
    PricingProfile(
        id="gemini-flash-class",
        label="Gemini Flash-class ($0.30/M in | $0.30/M cache-write | $0.075/M cache-read, 75% off)",
        input_per_million_usd=0.30,
        cache_write_per_million_usd=0.30,
        cache_read_per_million_usd=0.075,
        prefill_tok_per_sec=45_000,
        cached_prefill_speedup=0.40,
        expand_hop_overhead_ms=180,
    ),
]


@dataclasses.dataclass(frozen=True)
class ScenarioInput:
    label: str
    corpus_tokens: int
    record_count: int
    turns: int
    expand_rate: float
    avg_card_tokens: int = 310
    edit_interval_turns: int = 5


@dataclasses.dataclass(frozen=True)
class RegimeCostResult:
    regime: str
    total_input_tokens: int
    total_usd: float
    avg_ttft_ms: int


@dataclasses.dataclass(frozen=True)
class ScenarioAnalysis:
    scenario: ScenarioInput
    profile_id: str
    regimes: dict[str, RegimeCostResult]
    rsym_beats_uncached: bool
    rsym_beats_static_cache: bool
    rsym_beats_mutating_cache: bool
    savings_vs_static_cache_pct: float
    savings_vs_mutating_cache_pct: float
    verdict: str


@dataclasses.dataclass(frozen=True)
class EconomicsReport:
    generated_at_iso: str
    note: str
    corpus_size_sweep: list[ScenarioAnalysis]
    expand_rate_sweep: list[ScenarioAnalysis]
    provider_comparison_at_15k: list[ScenarioAnalysis]
    explicit_failure_modes: list[str]


def analyze_scenario(scenario: ScenarioInput, profile: PricingProfile) -> ScenarioAnalysis:
    turns = max(1, scenario.turns)
    avg_record_tokens = max(80, round(scenario.corpus_tokens / max(1, scenario.record_count)))
    edit_interval = max(1, scenario.edit_interval_turns)
    query_overhead = 60
    full_per_turn = scenario.corpus_tokens + query_overhead

    uncached_tokens = full_per_turn * turns
    uncached_usd = (uncached_tokens / 1_000_000.0) * profile.input_per_million_usd
    uncached_ttft = round((full_per_turn / profile.prefill_tok_per_sec) * 1000.0)

    static_usd = (
        (full_per_turn / 1_000_000.0) * profile.cache_write_per_million_usd
        + ((scenario.corpus_tokens * (turns - 1)) / 1_000_000.0) * profile.cache_read_per_million_usd
        + ((query_overhead * (turns - 1)) / 1_000_000.0) * profile.input_per_million_usd
    )
    static_ttft = round(
        (uncached_ttft + (turns - 1) * uncached_ttft * profile.cached_prefill_speedup) / turns
    )

    mut_writes = sum(1 for t in range(turns) if t == 0 or t % edit_interval == 0)
    mut_reads = turns - mut_writes
    mut_usd = (
        ((mut_writes * full_per_turn) / 1_000_000.0) * profile.cache_write_per_million_usd
        + ((mut_reads * scenario.corpus_tokens) / 1_000_000.0) * profile.cache_read_per_million_usd
        + ((mut_reads * query_overhead) / 1_000_000.0) * profile.input_per_million_usd
    )
    mut_ttft = round(
        (mut_writes * uncached_ttft + mut_reads * uncached_ttft * profile.cached_prefill_speedup) / turns
    )

    clamped_rate = max(0.0, min(1.0, scenario.expand_rate))
    expand_turns = round(turns * clamped_rate)
    rsym_tokens = turns * (scenario.avg_card_tokens + query_overhead) + expand_turns * avg_record_tokens
    rsym_usd = (rsym_tokens / 1_000_000.0) * profile.input_per_million_usd
    rsym_ttft = round(
        ((rsym_tokens / turns) / profile.prefill_tok_per_sec) * 1000.0
        + clamped_rate * profile.expand_hop_overhead_ms
    )

    regimes = {
        "full-context-uncached": RegimeCostResult("full-context-uncached", uncached_tokens, round(uncached_usd, 6), uncached_ttft),
        "full-context-cached-static": RegimeCostResult("full-context-cached-static", uncached_tokens, round(static_usd, 6), static_ttft),
        "full-context-cached-mutating": RegimeCostResult("full-context-cached-mutating", uncached_tokens, round(mut_usd, 6), mut_ttft),
        "rsym-mcp": RegimeCostResult("rsym-mcp", rsym_tokens, round(rsym_usd, 6), rsym_ttft),
    }

    beats_uncached = rsym_usd < uncached_usd
    beats_static = rsym_usd < static_usd
    beats_mut = rsym_usd < mut_usd
    sav_static = round(((static_usd - rsym_usd) / static_usd) * 100.0, 1) if static_usd > 0 else 0.0
    sav_mut = round(((mut_usd - rsym_usd) / mut_usd) * 100.0, 1) if mut_usd > 0 else 0.0

    if not beats_uncached:
        verdict = "FULL_CONTEXT_CHEAPER"
    elif beats_static and beats_mut:
        verdict = "RSYM_WINS_ALL"
    elif beats_mut:
        verdict = "RSYM_WINS_MUTATING_ONLY"
    else:
        verdict = "STATIC_CACHE_CHEAPER"

    return ScenarioAnalysis(
        scenario=scenario,
        profile_id=profile.id,
        regimes=regimes,
        rsym_beats_uncached=beats_uncached,
        rsym_beats_static_cache=beats_static,
        rsym_beats_mutating_cache=beats_mut,
        savings_vs_static_cache_pct=sav_static,
        savings_vs_mutating_cache_pct=sav_mut,
        verdict=verdict,
    )


def build_economics_report() -> EconomicsReport:
    sonnet = PRICING_PROFILES[0]
    corpus_scenarios = [
        ScenarioInput("Tiny note (500 tok, 2 files)", 500, 2, 20, 0.25),
        ScenarioInput("Small spec (1,500 tok, 4 files)", 1_500, 4, 20, 0.25),
        ScenarioInput("Sample repo (3,565 tok, 6 files)", 3_565, 6, 20, 0.25),
        ScenarioInput("Medium repo (15,000 tok, 15 files)", 15_000, 15, 20, 0.25),
        ScenarioInput("Large paper/docs (50,000 tok, 25 files)", 50_000, 25, 20, 0.25),
        ScenarioInput("Enterprise corpus (200,000 tok, 60 files)", 200_000, 60, 20, 0.25),
    ]
    expand_scenarios = [
        ScenarioInput(f"15k corpus @ {int(rate * 100)}% expand rate", 15_000, 15, 20, rate)
        for rate in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    ]
    mid = ScenarioInput("15k corpus (20 turns, 25% expand, edit every 5 turns)", 15_000, 15, 20, 0.25, edit_interval_turns=5)

    return EconomicsReport(
        generated_at_iso=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        note="Conservative model: RSYM tokens billed at 100% uncached standard input rates, while full-context receives full provider prompt-caching discounts (50–90%).",
        corpus_size_sweep=[analyze_scenario(s, sonnet) for s in corpus_scenarios],
        expand_rate_sweep=[analyze_scenario(s, sonnet) for s in expand_scenarios],
        provider_comparison_at_15k=[analyze_scenario(mid, p) for p in PRICING_PROFILES],
        explicit_failure_modes=[
            "Tiny corpora (<= ~1,000 tokens): Symbolic framing overhead (~310 tok/card) approaches or exceeds raw text; use auto_expand_if_under_tokens or plain full-context.",
            "Static read-only single-doc Q&A under 90% prompt caching (<= 1,500 tokens): Static cache reads ($0.30/M) beat uncached RSYM on pure dollar cost.",
            "Tight line-by-line refactoring loops (>= 80-100% expand rate): Calling rsym_expand nearly every turn adds ~180-280 ms round-trip latency and crosses above cached full-context TTFT.",
            "Where RSYM decisively wins: Active mutating repos where edits invalidate cache prefixes, large corpora (15k-200k+ tok), 50%-discount caching tiers, and workflows needing STALE_DRIFT + verbatim constraints.",
        ],
    )


def _fmt_delta(pct: float) -> str:
    return f"-{pct}%" if pct >= 0 else f"+{abs(pct)}% (RSYM costs more)"


def print_economics_report(report: EconomicsReport) -> None:
    print("\n=== RSYM-MCP v0.2 (Python) — Prompt-Caching Economics, Break-Even & Failure Modes ===")
    print(f"{report.note}\n")

    print("--- 1. Corpus Size Break-Even Sweep (Sonnet-class 90% cache off | 20 turns | 25% expand) ---")
    print("| Scenario                                  | Uncached $ | Static Cache $ | Mutating Cache $ | RSYM-MCP $ | vs Static Cache          | vs Mutating Cache        | Verdict                 |")
    print("|-------------------------------------------|------------|----------------|------------------|------------|--------------------------|--------------------------|-------------------------|")
    for r in report.corpus_size_sweep:
        print(
            f"| {r.scenario.label:<41} | ${r.regimes['full-context-uncached'].total_usd:>9.4f} | "
            f"${r.regimes['full-context-cached-static'].total_usd:>13.4f} | "
            f"${r.regimes['full-context-cached-mutating'].total_usd:>15.4f} | "
            f"${r.regimes['rsym-mcp'].total_usd:>9.4f} | {_fmt_delta(r.savings_vs_static_cache_pct):<24} | "
            f"{_fmt_delta(r.savings_vs_mutating_cache_pct):<24} | {r.verdict:<23} |"
        )

    print("\n--- 2. Expand-Rate Failure Curve (15k corpus, 15 files | Sonnet-class | 20 turns) ---")
    print("| Scenario                         | RSYM Tokens | Static Cache $ | Mutating Cache $ | RSYM-MCP $ | Avg TTFT (RSYM vs Static) | Verdict                 |")
    print("|----------------------------------|-------------|----------------|------------------|------------|---------------------------|-------------------------|")
    for r in report.expand_rate_sweep:
        ttft = f"{r.regimes['rsym-mcp'].avg_ttft_ms} ms vs {r.regimes['full-context-cached-static'].avg_ttft_ms} ms"
        print(
            f"| {r.scenario.label:<32} | {r.regimes['rsym-mcp'].total_input_tokens:>11,} | "
            f"${r.regimes['full-context-cached-static'].total_usd:>13.4f} | "
            f"${r.regimes['full-context-cached-mutating'].total_usd:>15.4f} | "
            f"${r.regimes['rsym-mcp'].total_usd:>9.4f} | {ttft:<25} | {r.verdict:<23} |"
        )

    print("\n--- 3. Cross-Provider Cache Comparison at 15,000 Tokens (20 turns | 25% expand | edit every 5 turns) ---")
    print("| Provider Profile    | Uncached $ | Static Cache $ | Mutating Cache $ | RSYM-MCP $ | vs Static Cache          | vs Mutating Cache        |")
    print("|---------------------|------------|----------------|------------------|------------|--------------------------|--------------------------|")
    for r in report.provider_comparison_at_15k:
        print(
            f"| {r.profile_id:<19} | ${r.regimes['full-context-uncached'].total_usd:>9.4f} | "
            f"${r.regimes['full-context-cached-static'].total_usd:>13.4f} | "
            f"${r.regimes['full-context-cached-mutating'].total_usd:>15.4f} | "
            f"${r.regimes['rsym-mcp'].total_usd:>9.4f} | {_fmt_delta(r.savings_vs_static_cache_pct):<24} | "
            f"{_fmt_delta(r.savings_vs_mutating_cache_pct):<24} |"
        )

    print("\n--- 4. Explicit Failure Modes (Where RSYM-MCP Loses) ---")
    for f in report.explicit_failure_modes:
        print(f"- {f}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prompt-caching economics & break-even analysis.")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", help="Write JSON report to file.")
    args = parser.parse_args(argv)

    report = build_economics_report()
    payload = dataclasses.asdict(report)
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print_economics_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
