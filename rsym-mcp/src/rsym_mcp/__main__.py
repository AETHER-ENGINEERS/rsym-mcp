"""Allow running `python -m rsym_mcp` directly."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
