"""rsym-mcp: Pure-Python progressive-disclosure MCP memory layer."""

from .dsl import estimate_bpe_tokens, render_opaque_antipattern_block, render_structured_symbolic_block
from .engine import RsymEngine, validate_symbolic_against_canonical
from .extractors import (
    DeterministicExtractor,
    OllamaExtractor,
    extract_constraints_from_canonical,
    extract_open_tasks_from_canonical,
)
from .hashing import scrub_pii, sha256_hex, tokenize_index_terms
from .http_server import RsymHttpServerHandle, start_rsym_http_server
from .integrations import (
    RsymToolAdapter,
    as_crewai_tools,
    as_langchain_tools,
    execute_tool_call,
    get_anthropic_tools,
    get_gemini_tools,
    get_openai_tools,
)
from .ingest import IngestRecord, IngestReport, ingest_path
from .packer import PackCluster, PackResult, pack_path
from .protocol import TOOL_DEFINITIONS, dispatch_tool_call, handle_jsonrpc_message
from .stdio_server import serve_stdio
from .storage_ram import VolatileRamStorageAdapter
from .storage_sqlite import SQLITE_SCHEMA_VERSION, SqliteStorageAdapter
from .types import (
    EVIDENCE_CLASSES,
    CanonicalRecord,
    ExtractedSummary,
    RsymContextRef,
    RsymContextRequest,
    RsymContextResult,
    RsymExpandResult,
    RsymReindexInput,
    RsymReindexResult,
    RsymStoreInput,
    RsymStoreResult,
    RsymUpdateCanonicalInput,
    RsymUpdateCanonicalResult,
    StorageIntegrityReport,
    SymbolicRecord,
    TokenEstimate,
    ValidationReport,
)

__all__ = [
    "CanonicalRecord",
    "DeterministicExtractor",
    "ExtractedSummary",
    "OllamaExtractor",
    "PackCluster",
    "PackResult",
    "EVIDENCE_CLASSES",
    "IngestRecord",
    "IngestReport",
    "ingest_path",
    "RsymContextRef",
    "RsymContextRequest",
    "RsymContextResult",
    "RsymEngine",
    "RsymExpandResult",
    "RsymHttpServerHandle",
    "RsymReindexInput",
    "RsymReindexResult",
    "RsymStoreInput",
    "RsymStoreResult",
    "RsymToolAdapter",
    "RsymUpdateCanonicalInput",
    "RsymUpdateCanonicalResult",
    "SQLITE_SCHEMA_VERSION",
    "SqliteStorageAdapter",
    "StorageIntegrityReport",
    "SymbolicRecord",
    "TOOL_DEFINITIONS",
    "TokenEstimate",
    "ValidationReport",
    "VolatileRamStorageAdapter",
    "as_crewai_tools",
    "as_langchain_tools",
    "dispatch_tool_call",
    "estimate_bpe_tokens",
    "execute_tool_call",
    "extract_constraints_from_canonical",
    "extract_open_tasks_from_canonical",
    "get_anthropic_tools",
    "get_gemini_tools",
    "get_openai_tools",
    "handle_jsonrpc_message",
    "pack_path",
    "render_opaque_antipattern_block",
    "render_structured_symbolic_block",
    "scrub_pii",
    "serve_stdio",
    "sha256_hex",
    "start_rsym_http_server",
    "tokenize_index_terms",
    "validate_symbolic_against_canonical",
]
