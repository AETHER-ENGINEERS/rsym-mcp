import { DatabaseSync } from 'node:sqlite';
import { tokenizeIndexTerms } from '../core/hash.js';
import type { CanonicalRecord, StorageAdapter, SymbolicRecord } from '../core/types.js';

/**
 * Durable SQLite + FTS5 storage adapter built on Node 22+'s native `node:sqlite`
 * (zero C++ node-gyp compilation required).
 *
 * Security / Persistence Invariant:
 *   `allowsVolatile = false` — strictly refuses `tier === 'volatile'` records so
 *   sensitive edge/biometric timing data can NEVER accidentally persist to disk.
 */
export class SqliteStorageAdapter implements StorageAdapter {
  readonly kind = 'sqlite' as const;
  readonly allowsDurable = true;
  readonly allowsVolatile = false;

  private readonly db: DatabaseSync;

  constructor(dbPath: string) {
    this.db = new DatabaseSync(dbPath);
    this.db.exec('PRAGMA journal_mode = WAL;');
    this.db.exec('PRAGMA foreign_keys = ON;');
    this.initSchema();
  }

  private initSchema(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS rsym_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS canonical_records (
        id TEXT PRIMARY KEY,
        source_id TEXT NOT NULL UNIQUE,
        title TEXT NOT NULL,
        project TEXT NOT NULL,
        domain TEXT NOT NULL,
        tier TEXT NOT NULL CHECK (tier = 'durable'),
        created_at_iso TEXT NOT NULL,
        updated_at_iso TEXT NOT NULL,
        canonical_text TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        constraints_json TEXT NOT NULL,
        open_tasks_json TEXT NOT NULL,
        sha256 TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS symbolic_records (
        symbol_id TEXT PRIMARY KEY,
        canonical_id TEXT NOT NULL REFERENCES canonical_records(id) ON DELETE CASCADE,
        source_id TEXT NOT NULL,
        project TEXT NOT NULL,
        tier TEXT NOT NULL CHECK (tier = 'durable'),
        header_fields_json TEXT NOT NULL,
        observations_json TEXT NOT NULL,
        constraints_json TEXT NOT NULL,
        open_tasks_json TEXT NOT NULL,
        rendered_block TEXT NOT NULL,
        verified_canonical_sha256 TEXT NOT NULL,
        index_terms_json TEXT NOT NULL,
        derived_by TEXT NOT NULL
      );

      CREATE VIRTUAL TABLE IF NOT EXISTS symbolic_fts USING fts5(
        symbol_id UNINDEXED,
        project,
        source_id,
        title,
        rendered_block,
        index_terms
      );
    `);

    const row = this.db.prepare("SELECT value FROM rsym_meta WHERE key = 'next_seq'").get() as
      | { value: string }
      | undefined;
    if (!row) {
      this.db.prepare("INSERT INTO rsym_meta (key, value) VALUES ('next_seq', '0')").run();
    }
  }

  nextSequence(): number {
    const row = this.db.prepare("SELECT value FROM rsym_meta WHERE key = 'next_seq'").get() as {
      value: string;
    };
    const next = Number(row?.value ?? '0') + 1;
    this.db.prepare("UPDATE rsym_meta SET value = ? WHERE key = 'next_seq'").run(String(next));
    return next;
  }

  savePair(canonical: CanonicalRecord, symbolic: SymbolicRecord): void {
    if (canonical.tier !== 'durable' || symbolic.tier !== 'durable') {
      throw new Error(
        `SqliteStorageAdapter refused volatile record "${canonical.sourceId}". Route volatile/biometric records to VolatileRamStorageAdapter.`
      );
    }

    this.db
      .prepare(
        `INSERT OR REPLACE INTO canonical_records (
          id, source_id, title, project, domain, tier, created_at_iso, updated_at_iso,
          canonical_text, metadata_json, constraints_json, open_tasks_json, sha256
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        canonical.id,
        canonical.sourceId,
        canonical.title,
        canonical.project,
        canonical.domain,
        canonical.tier,
        canonical.createdAtIso,
        canonical.updatedAtIso,
        canonical.canonicalText,
        JSON.stringify(canonical.metadata),
        JSON.stringify(canonical.constraints),
        JSON.stringify(canonical.openTasks),
        canonical.sha256
      );

    this.db
      .prepare(
        `INSERT OR REPLACE INTO symbolic_records (
          symbol_id, canonical_id, source_id, project, tier,
          header_fields_json, observations_json, constraints_json, open_tasks_json,
          rendered_block, verified_canonical_sha256, index_terms_json, derived_by
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        symbolic.symbolId,
        symbolic.canonicalId,
        symbolic.sourceId,
        symbolic.project,
        symbolic.tier,
        JSON.stringify(symbolic.headerFields),
        JSON.stringify(symbolic.observations),
        JSON.stringify(symbolic.constraints),
        JSON.stringify(symbolic.openTasks),
        symbolic.renderedBlock,
        symbolic.verifiedCanonicalSha256,
        JSON.stringify(symbolic.indexTerms),
        symbolic.derivedBy
      );

    this.db.prepare('DELETE FROM symbolic_fts WHERE symbol_id = ?').run(symbolic.symbolId);
    this.db
      .prepare(
        `INSERT INTO symbolic_fts (symbol_id, project, source_id, title, rendered_block, index_terms)
         VALUES (?, ?, ?, ?, ?, ?)`
      )
      .run(
        symbolic.symbolId,
        symbolic.project,
        symbolic.sourceId,
        canonical.title,
        symbolic.renderedBlock,
        symbolic.indexTerms.join(' ')
      );
  }

  listCanonical(): CanonicalRecord[] {
    const rows = this.db.prepare('SELECT * FROM canonical_records ORDER BY created_at_iso ASC').all() as Array<
      Record<string, string>
    >;
    return rows.map((r) => this.rowToCanonical(r));
  }

  listSymbolic(): SymbolicRecord[] {
    const rows = this.db.prepare('SELECT * FROM symbolic_records').all() as Array<Record<string, string>>;
    return rows.map((r) => this.rowToSymbolic(r));
  }

  getCanonicalById(id: string): CanonicalRecord | null {
    const row = this.db.prepare('SELECT * FROM canonical_records WHERE id = ?').get(id) as
      | Record<string, string>
      | undefined;
    return row ? this.rowToCanonical(row) : null;
  }

  findSymbolicByRef(refId: string): SymbolicRecord | null {
    const lower = refId.toLowerCase();
    const row = this.db
      .prepare(
        `SELECT * FROM symbolic_records
         WHERE lower(symbol_id) = ? OR lower(source_id) = ? OR lower(canonical_id) = ?
         LIMIT 1`
      )
      .get(lower, lower, lower) as Record<string, string> | undefined;
    return row ? this.rowToSymbolic(row) : null;
  }

  searchSymbolic(query: string, limit = 24): Array<{ symbolic: SymbolicRecord; score: number }> {
    const terms = tokenizeIndexTerms(query);
    if (terms.length === 0) {
      return this.listSymbolic()
        .slice(0, limit)
        .map((symbolic) => ({ symbolic, score: 1 }));
    }

    // FTS5 OR query with prefix matching for fast BM25 ranking
    const ftsQuery = terms.map((t) => `"${t.replace(/"/g, '')}"*`).join(' OR ');
    const rows = this.db
      .prepare(
        `SELECT s.*, (-bm25(symbolic_fts, 0.0, 4.0, 4.0, 3.0, 2.0, 1.0)) AS rank_score
         FROM symbolic_fts
         JOIN symbolic_records s ON s.symbol_id = symbolic_fts.symbol_id
         WHERE symbolic_fts MATCH ?
         ORDER BY rank_score DESC
         LIMIT ?`
      )
      .all(ftsQuery, limit) as Array<Record<string, string | number>>;

    return rows.map((r) => ({
      symbolic: this.rowToSymbolic(r as Record<string, string>),
      score: Math.max(0.1, Number(r.rank_score ?? 1)),
    }));
  }

  /** Helper used in tests to simulate external canonical edit & verify STALE_DRIFT detection. */
  mutateCanonicalTextForDriftTest(canonicalId: string, newText: string): void {
    this.db
      .prepare('UPDATE canonical_records SET canonical_text = ? WHERE id = ?')
      .run(newText, canonicalId);
  }

  purgeVolatile(): void {
    // No-op: volatile records are never persisted to SQLite by design.
  }

  close(): void {
    this.db.close();
  }

  private rowToCanonical(r: Record<string, string>): CanonicalRecord {
    return {
      id: r.id,
      sourceId: r.source_id,
      title: r.title,
      project: r.project,
      domain: r.domain,
      tier: 'durable',
      createdAtIso: r.created_at_iso,
      updatedAtIso: r.updated_at_iso,
      canonicalText: r.canonical_text,
      metadata: JSON.parse(r.metadata_json) as Record<string, string>,
      constraints: JSON.parse(r.constraints_json) as string[],
      openTasks: JSON.parse(r.open_tasks_json) as string[],
      sha256: r.sha256,
    };
  }

  private rowToSymbolic(r: Record<string, string>): SymbolicRecord {
    return {
      symbolId: r.symbol_id,
      canonicalId: r.canonical_id,
      sourceId: r.source_id,
      project: r.project,
      tier: 'durable',
      headerFields: JSON.parse(r.header_fields_json) as Array<{ key: string; value: string }>,
      observations: JSON.parse(r.observations_json) as string[],
      constraints: JSON.parse(r.constraints_json) as string[],
      openTasks: JSON.parse(r.open_tasks_json) as string[],
      renderedBlock: r.rendered_block,
      verifiedCanonicalSha256: r.verified_canonical_sha256,
      indexTerms: JSON.parse(r.index_terms_json) as string[],
      derivedBy: r.derived_by,
    };
  }
}
