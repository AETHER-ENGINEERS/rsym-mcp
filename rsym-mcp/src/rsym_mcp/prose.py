"""
Statement extraction for symbolic cards.

Turns canonical text into whole-statement candidates before anything is picked for a card:

* hard-wrapped lines are rejoined, so a rule that wraps onto a second line is not cut
  ("Let the player" + "test it." -> one sentence);
* a lead-in line ending in ":" carries the list items that follow it;
* headings, front matter, file banners, fences, table rules and link syntax are dropped;
* long paragraphs are split into sentences.

Observation scoring follows the web workbench's corpusIngestor.ts (numbers, verbs of
evidence, punctuation, length), so cards favour concrete, self-contained statements.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_FENCE = re.compile(r"^\s*(```|~~~)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+\S")
_RULE = re.compile(r"^\s*([-=*_])\s*(?:\1\s*){2,}$")
_TABLE_RULE = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")
_FILE_BANNER = re.compile(r"^===\s.*\s===$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+•]|\d{1,3}[.)])\s+")
_QUOTE = re.compile(r"^\s*>\s?")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`(\"'“*])")
_ENDS_OPEN = re.compile(r"(?:[A-Za-z0-9,;\-–—(\[/'’\"“+&=]|→|->|\*\*)$")

LEAD_IN_MAX_ITEMS = 4
MAX_CANDIDATE_CHARS = 320


@dataclass
class Statement:
    text: str  # cleaned, single-line
    is_list_item: bool = False
    is_lead_in: bool = False


def clean_inline(raw: str) -> str:
    """Strip Markdown decoration while keeping the words in order."""
    s = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", raw)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])", r"\1", s)
    s = re.sub(r"\\$", "", s.rstrip())  # Markdown hard-break backslash
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _strip_front_matter(lines: list[str]) -> list[str]:
    if lines and lines[0].strip() == "---":
        for i in range(1, min(len(lines), 60)):
            if lines[i].strip() == "---":
                return lines[i + 1 :]
    return lines


def _is_table_row(line: str) -> bool:
    return line.count("|") >= 2 and line.strip().startswith("|")


def statements(text: str, *, join_wrapped: bool = True) -> list[Statement]:
    """Split text into whole statements (see module docstring)."""
    lines = _strip_front_matter(text.splitlines())
    units: list[Statement] = []
    buf: list[str] = []
    buf_is_item = False
    in_fence = False

    def flush() -> None:
        nonlocal buf, buf_is_item
        if buf:
            joined = clean_inline(" ".join(buf))
            if joined:
                units.append(Statement(joined, is_list_item=buf_is_item, is_lead_in=joined.endswith(":")))
        buf = []
        buf_is_item = False

    fence_feeds_lead_in = False
    for raw in lines:
        if _FENCE.match(raw):
            flush()
            in_fence = not in_fence
            # A short code block right after "...such as:" is the list that lead-in introduces.
            fence_feeds_lead_in = in_fence and bool(units) and units[-1].is_lead_in
            continue
        if in_fence:
            item = raw.strip()
            if fence_feeds_lead_in and len(item) <= 100 and len(re.findall(r"[A-Za-z]", item)) >= 3:
                units.append(Statement(item, is_list_item=True))
            continue
        line = _QUOTE.sub("", raw) if _QUOTE.match(raw) else raw
        stripped = line.strip()
        if (
            not stripped
            or _HEADING.match(stripped)
            or _RULE.match(stripped)
            or _TABLE_RULE.match(stripped)
            or _FILE_BANNER.match(stripped)
            or stripped in {"[!NOTE]", "[!WARNING]", "[!TIP]", "[!IMPORTANT]", "[!CAUTION]"}
        ):
            flush()
            continue
        if _is_table_row(stripped):
            flush()
            cells = [clean_inline(c) for c in stripped.strip("|").split("|")]
            row = " · ".join(c for c in cells if c)
            if row:
                units.append(Statement(row))
            continue

        item = bool(_LIST_ITEM.match(stripped))
        if item:
            flush()
            buf = [_LIST_ITEM.sub("", stripped)]
            buf_is_item = True
            continue

        continues = (
            join_wrapped
            and buf
            and (
                _ENDS_OPEN.search(buf[-1].rstrip()) is not None
                or stripped[:1].islower()
            )
            and not buf[-1].rstrip().endswith(":")
        )
        if continues:
            buf.append(stripped)
        else:
            flush()
            buf = [stripped]
    flush()

    # Attach list items to the lead-in line that introduces them.
    out: list[Statement] = []
    i = 0
    while i < len(units):
        u = units[i]
        if u.is_lead_in:
            items: list[str] = []
            j = i + 1
            while j < len(units) and units[j].is_list_item and len(items) < LEAD_IN_MAX_ITEMS:
                items.append(units[j].text.rstrip(".;"))
                j += 1
            if not items:
                # Lead-in followed by a single statement (e.g. a quote): absorb it once.
                if j < len(units) and not units[j].is_lead_in and len(units[j].text) <= 200:
                    items.append(units[j].text)
                    j += 1
            if items:
                out.append(Statement(f"{u.text} {'; '.join(items)}", is_list_item=u.is_list_item))
                out.extend(units[i + 1 : j])
                i = j
                continue
        out.append(u)
        i += 1

    # Split long paragraphs into sentences.
    final: list[Statement] = []
    for u in out:
        if len(u.text) > 240 and not u.is_lead_in:
            for s in _SENTENCE_SPLIT.split(u.text):
                s = s.strip()
                if len(s) >= 20:
                    final.append(Statement(s, is_list_item=u.is_list_item))
        else:
            final.append(u)
    return final


def shorten(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 3]
    space = cut.rfind(" ")
    return (cut[:space] if space > max_len // 3 else cut).rstrip(" ,;:") + "..."


_SCORE_UNITS = re.compile(r"\d+(?:\.\d+)?\s?(?:%|x|×|ms|us|µs|MB|KB|GB|Hz|RPM|tok|tests?|files?|B\b)", re.IGNORECASE)
_SCORE_VERBS = re.compile(
    r"\b(?:verified|fixed|caught|proved|proves|implements|requires|enforces|matches|agrees|classifies|"
    r"computes|measures|caps|reduces|separates|defines|means|is|are|becomes|uses|stores|returns)\b",
    re.IGNORECASE,
)


def observation_score(text: str) -> int:
    """Heuristic from corpusIngestor.ts: prefer concrete, self-contained statements."""
    score = 0
    if _SCORE_UNITS.search(text):
        score += 4
    if re.search(r"\d+/\d+", text):
        score += 3
    if _SCORE_VERBS.search(text):
        score += 3
    if re.search(r"[:—–]", text):
        score += 1
    if 45 <= len(text) <= 210:
        score += 2
    if len(text) < 30 or len(text) > 360:
        score -= 2
    if text.endswith(":"):
        score -= 4  # a lead-in whose list did not follow carries no content
    if text.endswith(("...", "—", ",")):
        score -= 2
    return score
