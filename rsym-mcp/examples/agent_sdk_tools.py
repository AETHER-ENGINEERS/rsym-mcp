"""Example: Drop rsym-mcp directly into OpenAI, Anthropic, or Gemini Python SDK tool loops."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rsym_mcp import (  # noqa: E402
    RsymEngine,
    SqliteStorageAdapter,
    execute_tool_call,
    get_anthropic_tools,
    get_gemini_tools,
    get_openai_tools,
)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="rsym-sdk-example-") as tmp:
        storage = SqliteStorageAdapter(str(Path(tmp) / "memory.sqlite"))
        engine = RsymEngine(storage=storage)
        try:
            print(f"OpenAI tools exported:    {len(get_openai_tools())}")
            print(f"Anthropic tools exported: {len(get_anthropic_tools())}")
            print(f"Gemini declarations:      {len(get_gemini_tools()[0]['function_declarations'])}")

            # Simulate an SDK tool_call response (JSON string arguments)
            ok, stored_json = execute_tool_call(
                engine,
                "rsym_store",
                json.dumps(
                    {
                        "title": "Deployment Freeze Policy",
                        "project": "RELEASE",
                        "source_id": "ops/freeze.md",
                        "canonical_text": (
                            "Release calendar for Q4.\n"
                            "CONSTRAINT: NEVER push schema migrations to us-east-1 on Fridays after 16:00 UTC.\n"
                            "TODO: Automate canary rollback check."
                        ),
                    }
                ),
            )
            assert ok
            print("\n[rsym_store]\n" + stored_json)

            ok, ctx_text = execute_tool_call(
                engine,
                "rsym_context",
                {"query": "schema migrations Friday us-east-1", "max_tokens": 300},
            )
            assert ok
            print("\n[rsym_context]\n" + ctx_text)
        finally:
            storage.close()


if __name__ == "__main__":
    main()
