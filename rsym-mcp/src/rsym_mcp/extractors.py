"""Write-time extractors: deterministic zero-LLM default + optional local Ollama adapter."""

from __future__ import annotations

import json
import os
import re
import urllib.request

from .hashing import scrub_pii
from .prose import MAX_CANDIDATE_CHARS, observation_score, shorten, statements
from .types import ExtractedSummary, RsymStoreInput

# Store inputs with this domain are treated as source code: line-based extraction, no rejoining.
CODE_DOMAIN = "code"

_EXPLICIT_CONSTRAINT_PREFIX = re.compile(
    r"^(?:[A-Z][A-Z0-9_-]*\s+){0,2}(?:CONSTRAINT|INVARIANT|EPISTEMIC BOUNDARY|BOUNDARY|WARNING|CAVEAT|SAFETY RULE|POLICY)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_STRONG_CONSTRAINT_REGEX = re.compile(
    r"\b(?:never|must not|do not|cannot|forbid|prohibit|strictly|zero persistence)\b|(?:!=|<=|>=|\b(?:MUST|DO|SHALL|CAN)\s+NOT\b)",
    re.IGNORECASE,
)
_QUANTUM_NOT_GATE_REGEX = re.compile(r"(?:controlled[-\s]*|\b)NOT\s*(?:gates?|,?\s*Hadamard)", re.IGNORECASE)
_EXPLICIT_TASK_PREFIX = re.compile(
    r"^(?:OPEN[_\s-]?TASK|TODO|FIXME|NEXT[_\s-]?STEP|ACTION[_\s-]?ITEM)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_COMMENT_OR_BULLET_PREFIX = re.compile(r"^(?://+|/\*+|\*+|#+|[-*•])\s*")
_SIGNAL_LINE_REGEX = re.compile(
    r"(<->|->|correlat|lemma|theorem|shell\s*\d|drift|spike|variance|latency|channel|ch\d|null control|mtu|sla|sha-?256|root cause|decision|p95|throughput|timeout|incident|rollback|invariant)",
    re.IGNORECASE,
)


def _dedupe_verbatim(items: list[str], max_items: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        clean = re.sub(r"\s+", " ", raw).strip()
        if len(clean) < 8:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(clean)
        if len(out) >= max_items:
            break
    return out


def _is_constraint(text: str) -> bool:
    return bool(_STRONG_CONSTRAINT_REGEX.search(text)) and not _QUANTUM_NOT_GATE_REGEX.search(text)


def extract_constraints_from_canonical(
    cleaned_canonical_text: str, max_items: int = 6, *, prose: bool = True
) -> list[str]:
    """Deterministically extract constraints from PII-scrubbed canonical text.

    Explicit `CONSTRAINT:` / `INVARIANT:` lines are always taken line by line. Inferred
    constraints ("never", "must not", ...) come from whole statements in prose (wrapped
    lines rejoined, lead-ins carrying their list), or from single lines in code.
    """
    explicit: list[str] = []
    inferred: list[str] = []

    for raw_line in cleaned_canonical_text.splitlines():
        stripped = raw_line.strip()
        if len(stripped) < 12:
            continue
        clean_bullet = _COMMENT_OR_BULLET_PREFIX.sub("", stripped).strip()
        m = _EXPLICIT_CONSTRAINT_PREFIX.match(clean_bullet)
        if m and len(m.group(1).strip()) >= 8:
            explicit.append(m.group(1).strip())
            continue
        if not prose and len(clean_bullet) <= 280 and _is_constraint(clean_bullet):
            inferred.append(clean_bullet)

    if prose:
        for st in statements(cleaned_canonical_text):
            if _EXPLICIT_CONSTRAINT_PREFIX.match(st.text):
                continue
            if len(st.text) <= MAX_CANDIDATE_CHARS and _is_constraint(st.text):
                inferred.append(st.text)

    return _dedupe_verbatim(explicit + inferred, max_items)


def extract_observations(text: str, exclude: list[str], max_items: int = 3) -> list[str]:
    """Pick the best-scoring whole statements (kept in document order) that are not constraints."""
    taken = {e.lower() for e in exclude}
    scored: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for idx, st in enumerate(statements(text)):
        line = shorten(st.text, 200)
        key = re.sub(r"[^a-z0-9 ]", "", line.lower())[:64]
        # Constraint-like statements live only under CONSTRAINT, never as observations.
        if len(line) < 18 or key in seen or st.text.lower() in taken or _is_constraint(st.text):
            continue
        seen.add(key)
        scored.append((observation_score(st.text), idx, line))
    best: list[tuple[int, int, str]] = []
    for cand in sorted(scored, key=lambda t: (-t[0], t[1])):
        low = cand[2].lower().rstrip(".")
        if any(low in b[2].lower() or b[2].lower().rstrip(".") in low for b in best):
            continue  # same statement already taken (e.g. inside a lead-in)
        best.append(cand)
        if len(best) >= max_items:
            break
    return [line for _score, _idx, line in sorted(best, key=lambda t: t[1])]


def extract_open_tasks_from_canonical(cleaned_canonical_text: str, max_items: int = 4) -> list[str]:
    """Deterministically extract explicit TODO / OPEN_TASK lines while ignoring math prose."""
    tasks: list[str] = []
    for raw_line in cleaned_canonical_text.splitlines():
        clean_bullet = _COMMENT_OR_BULLET_PREFIX.sub("", raw_line.strip()).strip()
        if len(clean_bullet) < 10:
            continue
        m = _EXPLICIT_TASK_PREFIX.match(clean_bullet)
        if m and len(m.group(1).strip()) >= 8:
            tasks.append(m.group(1).strip())
    return _dedupe_verbatim(tasks, max_items)


class DeterministicExtractor:
    """Default zero-LLM extractor. Never trusts callers blindly; extracts and merges verbatim constraints."""

    @property
    def name(self) -> str:
        return "deterministic-v3"

    def extract(self, inp: RsymStoreInput, cleaned_canonical_text: str) -> ExtractedSummary:
        prose = (inp.domain or "").lower() != CODE_DOMAIN
        caller_constraints = [scrub_pii(c.strip())[0] for c in (inp.constraints or []) if c.strip()]
        derived_constraints = extract_constraints_from_canonical(cleaned_canonical_text, prose=prose)
        constraints = _dedupe_verbatim(caller_constraints + derived_constraints, 8)

        if inp.observations:
            observations = [scrub_pii(o.strip())[0] for o in inp.observations if o.strip()]
        elif prose:
            observations = extract_observations(cleaned_canonical_text, exclude=constraints)
        else:
            observations = self._extract_signal_lines(cleaned_canonical_text)

        caller_tasks = [scrub_pii(t.strip())[0] for t in (inp.open_tasks or []) if t.strip()]
        derived_tasks = extract_open_tasks_from_canonical(cleaned_canonical_text)
        open_tasks = _dedupe_verbatim(caller_tasks + derived_tasks, 5)

        return ExtractedSummary(
            observations=observations,
            constraints=constraints,
            open_tasks=open_tasks,
            derived_by=self.name,
        )

    def _extract_signal_lines(self, text: str) -> list[str]:
        candidates: list[str] = []
        for raw in text.splitlines():
            clean = _COMMENT_OR_BULLET_PREFIX.sub("", raw.strip()).strip()
            if len(clean) < 16 or _EXPLICIT_CONSTRAINT_PREFIX.match(clean) or clean.startswith("=== FILE:"):
                continue
            candidates.append(clean)

        signal = [l for l in candidates if _SIGNAL_LINE_REGEX.search(l)]
        chosen = (signal or candidates)[:4]
        return [l if len(l) <= 160 else l[:157].rstrip() + "..." for l in chosen]


class OllamaExtractor:
    """Optional local-Ollama extractor that always preserves deterministic verbatim constraints."""

    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        self._base_url = (base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        self._model = model or os.environ.get("RSYM_EXTRACTOR_MODEL") or "qwen2.5:7b"
        self._fallback = DeterministicExtractor()

    @property
    def name(self) -> str:
        return f"ollama:{self._model}"

    def extract(self, inp: RsymStoreInput, cleaned_canonical_text: str) -> ExtractedSummary:
        if inp.observations:
            return self._fallback.extract(inp, cleaned_canonical_text)

        baseline = self._fallback.extract(inp, cleaned_canonical_text)
        prompt = "\n".join(
            [
                "Extract compact structured memory JSON from the canonical record below.",
                'Return ONLY valid JSON with keys: "observations" (max 4 short factual strings), "constraints", "openTasks".',
                "Never invent facts not present in the canonical text.",
                "",
                cleaned_canonical_text[:12000],
            ]
        )
        payload = json.dumps(
            {
                "model": self._model,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parsed = json.loads(data.get("response", "{}"))
            obs = [
                scrub_pii(s.strip())[0]
                for s in parsed.get("observations", [])
                if isinstance(s, str) and s.strip()
            ][:5]
            if not obs:
                return baseline
            extra_c = [
                scrub_pii(s.strip())[0]
                for s in parsed.get("constraints", [])
                if isinstance(s, str) and s.strip()
            ][:5]
            extra_t = [
                scrub_pii(s.strip())[0]
                for s in parsed.get("openTasks", [])
                if isinstance(s, str) and s.strip()
            ][:5]
            return ExtractedSummary(
                observations=obs,
                constraints=_dedupe_verbatim(baseline.constraints + extra_c, 8),
                open_tasks=_dedupe_verbatim(baseline.open_tasks + extra_t, 5),
                derived_by=self.name,
            )
        except Exception:
            return baseline
