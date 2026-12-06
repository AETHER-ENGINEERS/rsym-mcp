"""
Corpus ingester: load a file or folder into durable RSYM memory.

Python port of the web workbench's `corpusIngestor.ts`, adapted for persistent memory.
The browser version squeezes a whole upload into at most 14 clusters, which suits a
one-off demo. Here every file becomes its own record (large files are split into
sections at paragraph/heading boundaries), so `rsym_expand` returns a bounded slice and
re-ingesting the same folder updates records in place instead of duplicating them.

Each record's source_id is `<project>:<relative/path>` (plus `#<part>` when split), which
makes ingestion idempotent: unchanged files are skipped by comparing SHA-256 digests.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .dsl import estimate_bpe_tokens
from .engine import RsymEngine
from .hashing import scrub_pii, sha256_hex
from .types import EVIDENCE_CLASSES, RsymStoreInput, StorageAdapter

SKIP_DIRS = frozenset(
    {
        ".git", "node_modules", "dist", "build", ".next", ".venv", "venv", "__pycache__",
        "target", "coverage", ".turbo", ".cache", ".rsym", ".playwright-cli", ".pytest_cache",
        ".mypy_cache", ".idea", ".vscode", ".claude",
    }
)
SKIP_FILES = frozenset(
    {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "cargo.lock", "bun.lock", ".ds_store"}
)
BINARY_EXTS = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".svg", ".mp3", ".mp4", ".wav",
        ".mov", ".avi", ".zip", ".tar", ".gz", ".7z", ".rar", ".pdf", ".exe", ".dll", ".so",
        ".dylib", ".wasm", ".ttf", ".otf", ".woff", ".woff2", ".pyc", ".class", ".o", ".a",
        ".sqlite", ".db", ".lock", ".bin", ".pkl", ".npy", ".parquet",
    }
)
# Never read these: the PII scrubber only recognises some secret formats.
SECRET_FILES = frozenset(
    {"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", ".npmrc", ".pypirc", ".netrc", "credentials.json", "secrets.json"}
)
SECRET_EXTS = frozenset({".pem", ".key", ".p12", ".pfx", ".keystore", ".jks"})
DEFAULT_MAX_SECTION_CHARS = 6000
DEFAULT_MAX_FILE_BYTES = 512 * 1024
MIN_CANONICAL_CHARS = 16

_PARA_SPLIT = re.compile(r"(\n[ \t]*\n)")
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+\S")


@dataclass
class IngestRecord:
    source_id: str
    rel_path: str
    part: int
    parts: int
    action: str  # "stored" | "updated" | "unchanged" | "failed" | "planned"
    symbol_id: str | None = None
    raw_tokens: int = 0
    card_tokens: int = 0
    error: str | None = None


@dataclass
class IngestReport:
    root: str
    project: str
    evidence: str
    dry_run: bool
    files_ingested: int = 0
    skipped: list[str] = field(default_factory=list)
    records: list[IngestRecord] = field(default_factory=list)
    pruned: list[str] = field(default_factory=list)

    def count(self, action: str) -> int:
        return sum(1 for r in self.records if r.action == action)

    @property
    def raw_tokens(self) -> int:
        return sum(r.raw_tokens for r in self.records)

    @property
    def card_tokens(self) -> int:
        return sum(r.card_tokens for r in self.records)


def project_key(project: str) -> str:
    """Normalise a project label the same way the engine does (upper, underscores)."""
    return "_".join(project.strip().upper().split())


def _looks_secret(base: str) -> bool:
    lower = base.lower()
    if lower.startswith(".env") and not lower.endswith((".example", ".sample", ".template")):
        return True
    return lower in SECRET_FILES or os.path.splitext(lower)[1] in SECRET_EXTS


def skip_reason(rel_path: str, size_bytes: int, max_file_bytes: int) -> str | None:
    parts = rel_path.replace("\\", "/").split("/")
    for seg in parts[:-1]:
        if seg in SKIP_DIRS:
            return f"ignored directory ({seg})"
    base = parts[-1]
    if base in SKIP_DIRS:  # e.g. the `.git` pointer file in a git worktree
        return f"ignored name ({base})"
    if base.lower() in SKIP_FILES:
        return "lockfile"
    if _looks_secret(base):
        return "may contain secrets"
    ext = os.path.splitext(base)[1].lower()
    if ext in BINARY_EXTS:
        return f"binary/unsupported extension ({ext})"
    if size_bytes > max_file_bytes:
        return f"too large ({size_bytes:,} bytes > {max_file_bytes:,})"
    return None


def looks_binary(raw: bytes) -> bool:
    sample = raw[:2048]
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    ctrl = sum(1 for b in sample if b < 9 or 13 < b < 32)
    return ctrl / len(sample) > 0.12


def collect_files(target: Path, max_file_bytes: int) -> tuple[list[tuple[str, str]], list[str]]:
    """Return ([(relative_posix_path, text)], [skip notes]) for a file or directory."""
    files: list[tuple[str, str]] = []
    skipped: list[str] = []

    def consider(path: Path, rel: str) -> None:
        try:
            size = path.stat().st_size
        except OSError as exc:
            skipped.append(f"{rel}: unreadable ({exc.strerror})")
            return
        reason = skip_reason(rel, size, max_file_bytes)
        if reason:
            skipped.append(f"{rel}: {reason}")
            return
        try:
            raw = path.read_bytes()
        except OSError as exc:
            skipped.append(f"{rel}: unreadable ({exc.strerror})")
            return
        if looks_binary(raw):
            skipped.append(f"{rel}: binary bytes detected")
            return
        text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
        if len(text.strip()) < MIN_CANONICAL_CHARS:
            skipped.append(f"{rel}: empty or < {MIN_CANONICAL_CHARS} chars")
            return
        files.append((rel, text))

    if target.is_file():
        consider(target, target.name)
        return files, skipped

    for root, dirs, names in os.walk(target):
        kept = []
        for d in sorted(dirs):
            if d in SKIP_DIRS:
                rel_dir = (Path(root) / d).relative_to(target).as_posix()
                skipped.append(f"{rel_dir}/: ignored directory ({d})")
            else:
                kept.append(d)
        dirs[:] = kept
        for name in sorted(names):
            path = Path(root) / name
            consider(path, path.relative_to(target).as_posix())
    return files, skipped


def split_sections(text: str, max_chars: int) -> list[str]:
    """Split text into parts of at most ~max_chars, cutting at blank lines and preferring
    Markdown headings. Concatenating the parts reproduces the text (minus edge whitespace)."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    # Paragraphs keep their trailing separator so joins stay byte-exact.
    pieces = _PARA_SPLIT.split(text)
    paragraphs: list[str] = []
    for i in range(0, len(pieces), 2):
        sep = pieces[i + 1] if i + 1 < len(pieces) else ""
        paragraphs.append(pieces[i] + sep)

    # Break any paragraph that alone exceeds the budget into line-sized, then char-sized runs.
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            units.append(para)
            continue
        buf = ""
        for line in para.splitlines(keepends=True):
            while len(line) > max_chars:
                if buf:
                    units.append(buf)
                    buf = ""
                units.append(line[:max_chars])
                line = line[max_chars:]
            if buf and len(buf) + len(line) > max_chars:
                units.append(buf)
                buf = ""
            buf += line
        if buf:
            units.append(buf)

    parts: list[str] = []
    cur = ""
    for unit in units:
        starts_heading = bool(_MD_HEADING.match(unit))
        overflow = len(cur) + len(unit) > max_chars
        heading_break = starts_heading and len(cur) >= max_chars // 2
        if cur and (overflow or heading_break):
            parts.append(cur)
            cur = ""
        cur += unit
    if cur:
        parts.append(cur)

    return [p.strip() for p in parts if len(p.strip()) >= MIN_CANONICAL_CHARS] or [text[:max_chars]]


def _part_label(part_text: str) -> str:
    for line in part_text.splitlines():
        s = line.strip()
        if _MD_HEADING.match(s):
            return re.sub(r"^#+\s*", "", s)[:70]
    for line in part_text.splitlines():
        s = line.strip().lstrip("/#*-• ").strip()
        if len(s) >= 8:
            return s[:70]
    return ""


def _canonical_digest(canonical_text: str) -> str:
    # Mirror RsymEngine.store: strip, then PII-scrub, then hash.
    cleaned, _ = scrub_pii(canonical_text.strip())
    return sha256_hex(cleaned)


def ingest_path(
    engine: RsymEngine,
    target: str | Path,
    *,
    project: str | None = None,
    evidence: str = "source",
    max_section_chars: int = DEFAULT_MAX_SECTION_CHARS,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    dry_run: bool = False,
    prune: bool = False,
    storage: StorageAdapter | None = None,
) -> IngestReport:
    """Ingest a file or folder into `engine`'s durable memory.

    `prune=True` deletes records under this project's `<project>:` source_id prefix whose
    file/part no longer exists; it needs the `storage` adapter the engine writes to.
    """
    root = Path(target).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Path not found: {root}")
    if evidence not in EVIDENCE_CLASSES:
        raise ValueError(f"evidence must be one of {', '.join(EVIDENCE_CLASSES)}")
    if prune and storage is None:
        raise ValueError("prune=True requires the storage adapter")
    max_section_chars = max(500, int(max_section_chars))

    label = project or (root.name if root.is_dir() else root.stem)
    key = project_key(label)
    if not key:
        raise ValueError("project label is empty")
    prefix = f"{key.lower()}:"

    report = IngestReport(root=str(root), project=key, evidence=evidence, dry_run=dry_run)
    files, report.skipped = collect_files(root, max_file_bytes)
    report.files_ingested = len(files)
    seen: set[str] = set()

    for rel, text in files:
        sections = split_sections(text, max_section_chars)
        n = len(sections)
        for i, body in enumerate(sections, start=1):
            source_id = f"{prefix}{rel}" if n == 1 else f"{prefix}{rel}#{i}"
            seen.add(source_id.lower())
            header = f"=== FILE: {rel} ===" if n == 1 else f"=== FILE: {rel} (part {i}/{n}) ==="
            canonical_text = f"{header}\n{body}"
            raw_tok = estimate_bpe_tokens(canonical_text).tokens
            rec = IngestRecord(source_id=source_id, rel_path=rel, part=i, parts=n, action="planned", raw_tokens=raw_tok)
            report.records.append(rec)

            existing = engine.expand(source_id)
            if (
                existing.ok
                and existing.canonical is not None
                and existing.canonical.source_id == source_id
                and existing.canonical.sha256 == _canonical_digest(canonical_text)
                and existing.canonical.metadata.get("EVIDENCE") == evidence
            ):
                rec.action = "unchanged"
                rec.symbol_id = existing.symbolic.symbol_id if existing.symbolic else None
                if existing.symbolic is not None:
                    rec.card_tokens = estimate_bpe_tokens(existing.symbolic.rendered_block).tokens
                continue
            if dry_run:
                continue

            label_text = _part_label(body) if n > 1 else ""
            title = rel if n == 1 else f"{rel} [{i}/{n}]" + (f" {label_text}" if label_text else "")
            metadata = {"FILE": rel, "RAW_SIZE": f"{raw_tok} tok"}
            if n > 1:
                metadata["PART"] = f"{i}/{n}"
            res = engine.store(
                RsymStoreInput(
                    title=title,
                    project=key,
                    source_id=source_id,
                    canonical_text=canonical_text,
                    metadata=metadata,
                    evidence=evidence,
                )
            )
            if not res.ok or res.symbolic is None:
                rec.action = "failed"
                rec.error = res.error or "store failed"
                continue
            rec.action = "updated" if existing.ok else "stored"
            rec.symbol_id = res.symbolic.symbol_id
            rec.card_tokens = estimate_bpe_tokens(res.symbolic.rendered_block).tokens

    if prune and storage is not None:
        for can in storage.list_canonical():
            sid = can.source_id.lower()
            if can.project == key and sid.startswith(prefix) and sid not in seen:
                report.pruned.append(can.source_id)
                if not dry_run:
                    storage.delete_by_canonical_id(can.id)

    return report


def format_report(report: IngestReport, max_skips: int = 12) -> str:
    verb = "Would ingest" if report.dry_run else "Ingested"
    lines = [
        f"{verb} {report.root} as project {report.project} (evidence={report.evidence})",
        f"  files: {report.files_ingested} read, {len(report.skipped)} skipped",
        (
            f"  records: {report.count('stored')} new, {report.count('updated')} updated, "
            f"{report.count('unchanged')} unchanged, {report.count('failed')} failed"
            + (f", {report.count('planned')} to write" if report.dry_run else "")
        ),
    ]
    if report.pruned:
        lines.append(f"  pruned: {len(report.pruned)} records for files that no longer exist")
    if report.raw_tokens:
        lines.append(
            f"  tokens: ~{report.raw_tokens:,} raw text vs ~{report.card_tokens:,} in cards "
            "(cards are what rsym_context returns; rsym_expand returns one raw record)"
        )
    for r in report.records:
        if r.action == "failed":
            lines.append(f"  FAILED {r.source_id}: {r.error}")
    if report.skipped:
        lines.append("  skipped:")
        for s in report.skipped[:max_skips]:
            lines.append(f"    {s}")
        if len(report.skipped) > max_skips:
            lines.append(f"    ... and {len(report.skipped) - max_skips} more")
    return "\n".join(lines)
