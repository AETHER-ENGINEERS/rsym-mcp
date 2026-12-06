"""Tokenizer-friendly symbolic card rendering and BPE token estimation."""

from __future__ import annotations

import math
import re
from typing import Any

from .types import SymbolicRecord, TokenEstimate

_TIKTOKEN_ENC: Any | None = None
_TIKTOKEN_CHECKED = False


def _load_tiktoken() -> Any | None:
    global _TIKTOKEN_ENC, _TIKTOKEN_CHECKED
    if not _TIKTOKEN_CHECKED:
        _TIKTOKEN_CHECKED = True
        try:
            import tiktoken  # type: ignore

            _TIKTOKEN_ENC = tiktoken.get_encoding("o200k_base")
        except Exception:
            _TIKTOKEN_ENC = None
    return _TIKTOKEN_ENC


def estimate_bpe_tokens(text: str) -> TokenEstimate:
    """Estimate BPE token count using tiktoken (o200k_base) when installed, else a BPE-calibrated heuristic."""
    trimmed = text.strip()
    if not trimmed:
        return TokenEstimate(
            tokens=0,
            chars=0,
            words=0,
            pieces_per_word=0.0,
            tokenizer="bpe-heuristic",
            fragmentation_warning=None,
        )

    words = [w for w in trimmed.split() if w]
    enc = _load_tiktoken()
    if enc is not None:
        token_count = len(enc.encode(trimmed))
        tokenizer_name = "tiktoken-o200k"
    else:
        token_count = 0
        for raw_word in words:
            if re.fullmatch(r"[A-Za-z]{1,12}[.,:;!?]?", raw_word):
                token_count += 1
            elif re.fullmatch(r"[A-Za-z0-9_]{1,14}", raw_word):
                token_count += 2 if "_" in raw_word else 1
            else:
                runs = re.findall(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]", raw_word)
                for r in runs:
                    token_count += 1 if len(r) <= 6 else math.ceil(len(r) / 4)
        tokenizer_name = "bpe-heuristic"

    pieces_per_word = round(token_count / max(1, len(words)), 2)
    warning = (
        f"High BPE fragmentation ({pieces_per_word} tok/word): dense custom symbols split into extra subwords."
        if pieces_per_word >= 2.15
        else None
    )
    return TokenEstimate(
        tokens=token_count,
        chars=len(trimmed),
        words=len(words),
        pieces_per_word=pieces_per_word,
        tokenizer=tokenizer_name,  # type: ignore[arg-type]
        fragmentation_warning=warning,
    )


def render_structured_symbolic_block(
    *,
    symbol_id: str,
    header_fields: list[dict[str, str]],
    observations: list[str],
    constraints: list[str],
    open_tasks: list[str],
    source_id: str,
    include_constraints: bool = True,
    drift_warning: str | None = None,
) -> str:
    """Render a plain-English structured symbolic card (BPE-friendly, verbatim constraints)."""
    lines: list[str] = [f"SYMBOL_REF: {symbol_id}"]
    if drift_warning:
        lines.append(f"WARNING: {drift_warning}")
    for h in header_fields:
        lines.append(f"{h['key']}: {h['value']}")

    if observations:
        lines.append("OBSERVATIONS:")
        for obs in observations:
            lines.append(f"  {obs}")

    if include_constraints and constraints:
        lines.append("CONSTRAINT:")
        for c in constraints:
            lines.append(f"  {c}")

    if open_tasks:
        lines.append("OPEN_TASK:")
        for t in open_tasks:
            lines.append(f"  {t}")

    lines.append(f"SOURCE: {source_id}")
    return "\n".join(lines)


def render_opaque_antipattern_block(sym: SymbolicRecord) -> str:
    """Intentionally opaque sigil notation used only as a negative benchmark anti-pattern."""
    obs_code = "|".join(
        f"O{i+1}::{re.sub(r'[^A-Za-z0-9]', '', o)[:12].upper()}" for i, o in enumerate(sym.observations)
    )
    return f"@RSYM#{sym.symbol_id}|P:{sym.project}|{obs_code}|SRC:{sym.source_id}"
