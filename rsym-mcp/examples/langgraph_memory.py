"""Example: Use rsym-mcp tools inside a LangGraph / LangChain or CrewAI Python workflow."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rsym_mcp import (  # noqa: E402
    RsymEngine,
    SqliteStorageAdapter,
    as_crewai_tools,
    as_langchain_tools,
)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="rsym-langgraph-example-") as tmp:
        storage = SqliteStorageAdapter(str(Path(tmp) / "agent_memory.sqlite"))
        engine = RsymEngine(storage=storage)
        try:
            # Drop directly into LangGraph ToolNode(as_langchain_tools(engine))
            lc_tools = {t.name: t for t in as_langchain_tools(engine)}
            crew_tools = {t.name: t for t in as_crewai_tools(engine)}

            stored = lc_tools["rsym_store"].invoke(
                {
                    "title": "EU868 LoRa Airtime Budget",
                    "project": "EDGE_RADIO",
                    "source_id": "firmware/radio.py",
                    "canonical_text": (
                        "EU868 telemetry transmitter settings.\n"
                        "SECURITY CONSTRAINT: NEVER exceed the 1% duty cycle (36,000 ms/hour) on EU868 sub-band g1.\n"
                    ),
                }
            )
            print("[LangGraph Tool -> rsym_store]\n" + stored)

            retrieved = crew_tools["rsym_context"]._run(
                query="EU868 duty cycle airtime",
                max_tokens=280,
            )
            print("\n[CrewAI Tool -> rsym_context]\n" + retrieved)
        finally:
            storage.close()


if __name__ == "__main__":
    main()
