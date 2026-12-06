import { tokenizeIndexTerms } from '../core/hash.js';
import type {
  CanonicalRecord,
  StorageAdapter,
  StorageIntegrityReport,
  SymbolicRecord,
} from '../core/types.js';

/**
 * Zero-persistence in-memory storage adapter.
 * Safe for sensitive edge/biometric streams and fast unit benchmarks.
 * Supports explicit purgeVolatile() zeroing.
 */
export class VolatileRamStorageAdapter implements StorageAdapter {
  readonly kind = 'volatile_ram' as const;
  readonly allowsDurable: boolean;
  readonly allowsVolatile = true;

  private canonical = new Map<string, CanonicalRecord>();
  private symbolic = new Map<string, SymbolicRecord>();
  private seq = 0;

  constructor(opts?: { allowsDurable?: boolean }) {
    this.allowsDurable = opts?.allowsDurable ?? true;
  }

  nextSequence(): number {
    this.seq += 1;
    return this.seq;
  }

  savePair(canonical: CanonicalRecord, symbolic: SymbolicRecord): void {
    // Keep sourceId unique: drop any older canonical record (and its cards) for the same source.
    for (const [oldId, rec] of this.canonical.entries()) {
      if (rec.sourceId === canonical.sourceId && oldId !== canonical.id) {
        this.deleteByCanonicalId(oldId);
      }
    }
    this.canonical.set(canonical.id, canonical);
    this.symbolic.set(symbolic.symbolId, symbolic);
  }

  updateCanonicalRecord(canonical: CanonicalRecord): void {
    if (!this.canonical.has(canonical.id)) {
      throw new Error(`Canonical record "${canonical.id}" not found in volatile RAM.`);
    }
    this.canonical.set(canonical.id, canonical);
  }

  deleteByCanonicalId(canonicalId: string): boolean {
    const existed = this.canonical.delete(canonicalId);
    for (const [symId, sym] of this.symbolic.entries()) {
      if (sym.canonicalId === canonicalId) {
        this.symbolic.delete(symId);
      }
    }
    return existed;
  }

  checkIntegrity(): StorageIntegrityReport {
    const issues: string[] = [];
    let orphans = 0;
    let stale = 0;
    for (const sym of this.symbolic.values()) {
      const can = this.canonical.get(sym.canonicalId);
      if (!can) {
        orphans += 1;
        issues.push(`Orphan symbolic "${sym.symbolId}" missing canonical "${sym.canonicalId}".`);
      } else if (sym.verifiedCanonicalSha256 !== can.sha256) {
        stale += 1;
      }
    }
    return {
      ok: orphans === 0,
      kind: 'volatile_ram',
      schemaVersion: 2,
      sqliteIntegrity: 'n/a (volatile_ram)',
      canonicalCount: this.canonical.size,
      symbolicCount: this.symbolic.size,
      ftsCount: this.symbolic.size,
      orphanSymbolicCount: orphans,
      staleDriftCount: stale,
      issues,
    };
  }

  listCanonical(): CanonicalRecord[] {
    return Array.from(this.canonical.values());
  }

  listSymbolic(): SymbolicRecord[] {
    return Array.from(this.symbolic.values());
  }

  getCanonicalById(id: string): CanonicalRecord | null {
    return this.canonical.get(id) ?? null;
  }

  findSymbolicByRef(refId: string): SymbolicRecord | null {
    const lower = refId.toLowerCase();
    for (const sym of this.symbolic.values()) {
      if (
        sym.symbolId.toLowerCase() === lower ||
        sym.sourceId.toLowerCase() === lower ||
        sym.canonicalId.toLowerCase() === lower
      ) {
        return sym;
      }
    }
    return null;
  }

  searchSymbolic(query: string, limit = 24): Array<{ symbolic: SymbolicRecord; score: number }> {
    const queryTerms = tokenizeIndexTerms(query);
    const results: Array<{ symbolic: SymbolicRecord; score: number }> = [];

    for (const sym of this.symbolic.values()) {
      const can = this.canonical.get(sym.canonicalId);
      if (!can) continue;

      let score = 0;
      if (queryTerms.length === 0) {
        score = 1;
      } else {
        const lowerTitle = can.title.toLowerCase();
        const lowerProj = sym.project.toLowerCase();
        const lowerSource = sym.sourceId.toLowerCase();
        const termSet = new Set(sym.indexTerms);

        for (const qt of queryTerms) {
          if (lowerProj.includes(qt) || lowerSource.includes(qt)) {
            score += 4;
          } else if (lowerTitle.includes(qt)) {
            score += 3;
          } else if (termSet.has(qt)) {
            score += 2;
          } else if (sym.indexTerms.some((t) => t.startsWith(qt) || qt.startsWith(t))) {
            score += 1;
          }
        }
      }

      if (score > 0) {
        results.push({ symbolic: sym, score });
      }
    }

    return results.sort((a, b) => b.score - a.score).slice(0, limit);
  }

  purgeVolatile(): void {
    for (const [id, rec] of this.canonical.entries()) {
      if (rec.tier === 'volatile') {
        this.canonical.delete(id);
      }
    }
    for (const [symId, sym] of this.symbolic.entries()) {
      if (sym.tier === 'volatile') {
        this.symbolic.delete(symId);
      }
    }
  }
}
