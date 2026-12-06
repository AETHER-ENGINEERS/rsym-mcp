"""Render a whole-document / whole-project brief (the MCP `rsym_index` tool).

Modelled on the web workbench's "Copy Full AI Index" pack: a header with the protocol,
then one card per record. When full cards exceed the token budget it falls back to one
line per record, then truncates with a note on how to narrow the scope.
"""

from __future__ import annotations

from .dsl import estimate_bpe_tokens
from .engine import RsymEngine
from .prose import shorten

PROTOCOL_LINE = (
    "PROTOCOL: Reason from these cards; CONSTRAINT lines are verbatim from the source. "
    "Call rsym_expand <SYMBOL_REF> for exact text of one record, or rsym_context <question> to search."
)


def build_brief(
    engine: RsymEngine,
    *,
    project: str | None = None,
    source_prefix: str | None = None,
    max_tokens: int = 2000,
) -> str:
    rows = engine.index(project=project, source_prefix=source_prefix)
    scope = " ".join(p for p in (f"project={project}" if project else "", f"source={source_prefix}" if source_prefix else "") if p) or "all records"
    if not rows:
        return f"# RSYM_BRIEF\nSCOPE: {scope}\nNo records found. Ingest first with rsym_ingest <path>."

    raw_tokens = sum(estimate_bpe_tokens(can.canonical_text).tokens for can, _s, _v in rows)
    stale = sum(1 for _c, _s, v in rows if v.status != "VERIFIED")

    def header(mode: str, body_tokens: int) -> str:
        lines = [
            f"# RSYM_BRIEF ({mode})",
            f"SCOPE: {scope} · {len(rows)} records · ~{body_tokens:,} tok here vs ~{raw_tokens:,} tok raw",
            PROTOCOL_LINE,
        ]
        if stale:
            lines.append(f"WARNING: {stale} record(s) not VERIFIED (source changed); rsym_expand them or re-ingest.")
        return "\n".join(lines) + "\n"

    cards = []
    for can, sym, val in rows:
        block = sym.rendered_block
        if val.status != "VERIFIED":
            block = f"STATUS: {val.status}\n{block}"
        cards.append(block)
    full = "\n\n".join(cards)
    full_tok = estimate_bpe_tokens(full).tokens
    if full_tok <= max_tokens:
        return header("full cards", full_tok) + "\n" + full

    lines: list[str] = []
    used = 0
    for i, (can, sym, val) in enumerate(rows):
        meta = can.metadata
        where = meta.get("FILE", can.source_id)
        if meta.get("SECTION"):
            where += f" › {meta['SECTION']}"
        gist = sym.observations[0] if sym.observations else (sym.constraints[0] if sym.constraints else "")
        flag = "" if val.status == "VERIFIED" else f" [{val.status}]"
        extra = f" · {len(sym.constraints)} constraint(s)" if sym.constraints else ""
        line = f"[{sym.symbol_id}] {shorten(where, 120)}{flag} — {shorten(gist, 110)}{extra}"
        cost = estimate_bpe_tokens(line).tokens
        if used + cost > max_tokens:
            lines.append(
                f"... {len(rows) - i} more record(s) not shown; narrow with project= or source_prefix=, or raise max_tokens."
            )
            break
        lines.append(line)
        used += cost
    return header("one line per record", used) + "\n" + "\n".join(lines)
