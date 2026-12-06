"""Replay-safe SQLite WAL delivery ledger for MeshRelay."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone

# CONSTRAINT: NEVER use INSERT OR REPLACE on deliveries because cascading foreign keys would silently drop audit rows.
# INVARIANT: SQLite connection MUST enable journal_mode=WAL, foreign_keys=ON, and busy_timeout >= 5000 ms.
# SECURITY CONSTRAINT: NEVER interpolate tenant_id or idempotency_key into SQL strings; always use ? parameters.


class DeliveryLedger:
    """Thread-safe SQLite ledger enforcing exactly-once webhook ingestion per tenant."""

    def __init__(self, db_path: str) -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS deliveries (
                tenant_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                payload_bytes INTEGER NOT NULL,
                received_at_iso TEXT NOT NULL,
                PRIMARY KEY (tenant_id, idempotency_key)
            )
            """
        )

    def record_delivery(self, tenant_id: str, idempotency_key: str, payload_bytes: int) -> bool:
        """Insert a delivery key atomically; returns False if already processed."""
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    """
                    INSERT INTO deliveries (tenant_id, idempotency_key, payload_bytes, received_at_iso)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(tenant_id, idempotency_key) DO NOTHING
                    """,
                    (tenant_id, idempotency_key, int(payload_bytes), now_iso),
                )
                self._conn.execute("COMMIT")
                return cur.rowcount == 1
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def count_for_tenant(self, tenant_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM deliveries WHERE tenant_id = ?", (tenant_id,)
            ).fetchone()
            return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()

# TODO: Add nightly vacuum-and-checkpoint maintenance job when WAL size exceeds 64 MiB.
