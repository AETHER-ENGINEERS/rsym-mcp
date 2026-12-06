"""CLI entry point for `rsym-pack` / `python -m rsym_mcp.pack_cli`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .packer import PackCluster, PackResult, pack_path

__all__ = ["PackCluster", "PackResult", "main", "pack_path"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rsym-pack",
        description="Compress a local file or folder into a hash-verified RSYM_LLM_HANDOFF_PACK.",
    )
    parser.add_argument("target", help="File or directory path to pack.")
    parser.add_argument("--max-clusters", type=int, default=8, help="Maximum clusters (default: 8).")
    parser.add_argument("--out", help="Write handoff pack markdown to this file instead of stdout.")
    args = parser.parse_args(argv)

    result = pack_path(args.target, max_clusters=args.max_clusters)
    if args.out:
        Path(args.out).write_text(result.handoff_markdown, encoding="utf-8")
        sys.stderr.write(
            f"[rsym-pack] Wrote {args.out} ({len(result.clusters)} clusters | "
            f"{result.pack_tokens:,} vs {result.raw_tokens:,} raw tok | -{result.reduction_pct:.2f}%)\n"
        )
    else:
        sys.stdout.write(result.handoff_markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
