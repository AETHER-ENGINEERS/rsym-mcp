import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { RsymEngine } from '../src/core/engine.js';
import { SqliteStorageAdapter } from '../src/storage/sqlite.js';
import { VolatileRamStorageAdapter } from '../src/storage/volatileRam.js';
import { packPathToHandoffMarkdown, shouldSkipPackPath } from '../src/server/packCli.js';
import { WOLPERT_2025_BENCHMARK_DATASET } from '../benchmarks/datasets.js';

test('SQLite durable storage persists across restarts and strictly blocks volatile/biometric records', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'rsym-mcp-test-'));
  const dbPath = join(dir, 'memory.db');

  try {
    const sqlite = new SqliteStorageAdapter(dbPath);
    const ram = new VolatileRamStorageAdapter({ allowsDurable: false });
    const engine = new RsymEngine({ storage: sqlite, volatileStorage: ram });

    // 1. Durable research record persists to SQLite
    const durableRes = await engine.store({
      title: 'Project ENOKI — 7-Channel Extracellular Voltage',
      project: 'ENOKI',
      sourceId: 'dataset_001',
      domain: 'bioelectric',
      tier: 'durable',
      observations: ['CH5_6 <-> CH7_8: positive correlation'],
      constraints: ['electrical activity != proof of awareness'],
      canonicalText:
        'Canonical lab record for Flammulina velutipes extracellular differential voltage recording across 7 channels.',
    });
    assert.equal(durableRes.ok, true);
    if (!durableRes.ok) return;
    assert.equal(durableRes.storedInTier, 'durable');

    // 2. Biometric record is automatically routed to volatile RAM (never SQLite)
    const bioRes = await engine.store({
      title: 'Operator Keystroke Cadence Window',
      project: 'EDGE_BIO',
      sourceId: 'cadence_001',
      domain: 'biometric',
      canonicalText:
        'Inter-keystroke timing burst detected at 42ms variance; behavioral biometric must stay strictly in RAM.',
    });
    assert.equal(bioRes.ok, true);
    if (!bioRes.ok) return;
    assert.equal(bioRes.storedInTier, 'volatile');
    assert.equal(sqlite.listCanonical().length, 1);
    assert.equal(ram.listCanonical().length, 1);

    // 3. Direct SQLite-only engine MUST refuse volatile writes instead of silently persisting
    const sqliteOnlyEngine = new RsymEngine({ storage: sqlite });
    const blocked = await sqliteOnlyEngine.store({
      title: 'Blocked Biometric Record',
      project: 'BLOCK_TEST',
      sourceId: 'cadence_002',
      domain: 'biometric',
      canonicalText: 'Sensitive behavioral timing stream that must never land in SQLite.',
    });
    assert.equal(blocked.ok, false);

    // 4. Purge RAM deletes biometric record while durable SQLite record survives reconnect
    engine.purgeVolatileMemory();
    assert.equal(ram.listCanonical().length, 0);
    sqlite.close();

    const reopened = new SqliteStorageAdapter(dbPath);
    const engine2 = new RsymEngine({ storage: reopened });
    const expanded = engine2.expand('dataset_001');
    assert.equal(expanded.ok, true);
    if (expanded.ok) {
      assert.equal(expanded.validation.status, 'VERIFIED');
      assert.equal(expanded.canonical.sourceId, 'dataset_001');
    }

    // 5. External canonical mutation triggers STALE_DRIFT on read
    reopened.mutateCanonicalTextForDriftTest(
      durableRes.canonical.id,
      'Externally modified canonical record without re-indexing symbolic summary.'
    );
    const drifted = engine2.context({ query: 'ENOKI dataset_001' });
    assert.equal(drifted.staleDriftCount, 1);
    assert.equal(drifted.symbolRefs[0].validation.status, 'STALE_DRIFT');
    assert.ok(drifted.contextPayload.includes('STALE_DRIFT'));
    reopened.close();
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('Two-hop mitigation: autoExpandIfUnderTokens returns canonical evidence in 1 hop for single small match', async () => {
  const engine = new RsymEngine({ storage: new VolatileRamStorageAdapter() });
  await engine.store({
    title: 'Compact Decision Record',
    project: 'ARCH',
    sourceId: 'adr_007',
    observations: ['Use SQLite WAL + FTS5 for local canonical store'],
    constraints: ['never persist biometric timing streams to disk'],
    canonicalText:
      'ADR-007: Local AgentBase MCP servers use SQLite WAL mode with FTS5 for durable research memory while enforcing a separate volatile RAM tier for behavioral timing signals.',
  });

  const oneHop = engine.context({
    query: 'ADR-007 SQLite WAL',
    maxTokens: 350,
    autoExpandIfUnderTokens: 200,
  });

  assert.equal(oneHop.matchedCount, 1);
  assert.equal(oneHop.autoExpandedCount, 1);
  assert.equal(oneHop.symbolRefs[0].autoExpanded, true);
  assert.ok(oneHop.contextPayload.includes('AUTO_EXPANDED_CANONICAL'));
});

test('Wolpert (2025) 37-page paper benchmark achieves 5/5 top-1 hits, 100% constraints, and >99% full-PDF reduction', async () => {
  const engine = new RsymEngine({ storage: new VolatileRamStorageAdapter() });
  for (const rec of WOLPERT_2025_BENCHMARK_DATASET.records) {
    const res = await engine.store(rec);
    assert.equal(res.ok, true);
  }

  for (const q of WOLPERT_2025_BENCHMARK_DATASET.queries) {
    const ctx = engine.context({
      query: q.query,
      maxTokens: 260,
      includeConstraints: true,
      compressionStyle: 'structured',
    });

    assert.ok(ctx.matchedCount >= 1);
    assert.equal(ctx.symbolRefs[0].sourceId, q.expectedSourceId);
    assert.equal(ctx.constraintRetentionPct, 100);
    assert.equal(ctx.staleDriftCount, 0);
    assert.equal(ctx.symbolicTokens.fragmentationWarning, null);

    const vsFullPdf =
      ((WOLPERT_2025_BENCHMARK_DATASET.fullRawSourceTokens - ctx.symbolicTokens.tokens) /
        WOLPERT_2025_BENCHMARK_DATASET.fullRawSourceTokens) *
      100;
    assert.ok(vsFullPdf > 99, `Expected >99% reduction vs 37-page PDF, got ${vsFullPdf.toFixed(2)}%`);

    const opaque = engine.context({
      query: q.query,
      maxTokens: 260,
      compressionStyle: 'opaque',
    });
    assert.ok(opaque.symbolicTokens.fragmentationWarning !== null);
    assert.equal(opaque.constraintRetentionPct, 0);
  }
});

test('rsym-pack skips .git/node_modules/binaries, preserves constraints & SHA-256, and SQLite FTS5 BM25 ranks exact matches', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'rsym-pack-test-'));
  const dbPath = join(dir, 'fts-rank.db');

  try {
    mkdirSync(join(dir, '.git'), { recursive: true });
    mkdirSync(join(dir, 'node_modules', 'pkg'), { recursive: true });
    mkdirSync(join(dir, 'docs'), { recursive: true });
    mkdirSync(join(dir, 'src'), { recursive: true });

    writeFileSync(join(dir, '.git', 'HEAD'), 'ref: refs/heads/main\n', 'utf8');
    writeFileSync(join(dir, 'node_modules', 'pkg', 'index.js'), 'module.exports = { noisy: true };', 'utf8');
    writeFileSync(join(dir, 'package-lock.json'), '{"lockfileVersion":3}', 'utf8');
    writeFileSync(join(dir, 'docs', 'logo.png'), Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x00, 0x01]));

    writeFileSync(
      join(dir, 'docs', 'architecture.md'),
      [
        '# Neuro-Symbolic Architecture',
        'Canonical memory holds verbatim records while symbolic cards carry compact references.',
        'Constraint: Never persist biometric timing streams to SQLite disk storage.',
        'All retrieval queries verify SHA-256 digests before returning cards to an LLM.',
      ].join('\n'),
      'utf8'
    );
    writeFileSync(
      join(dir, 'src', 'worker.ts'),
      [
        'export function computeDelta(samples: number[]): number {',
        '  // Must remain strictly inside volatile RAM without writing to localStorage.',
        '  return samples.reduce((acc, v) => acc + v, 0) / Math.max(1, samples.length);',
        '}',
      ].join('\n'),
      'utf8'
    );

    assert.equal(shouldSkipPackPath('.git/HEAD'), true);
    assert.equal(shouldSkipPackPath('node_modules/pkg/index.js'), true);
    assert.equal(shouldSkipPackPath('docs/logo.png'), true);
    assert.equal(shouldSkipPackPath('docs/architecture.md'), false);

    const packed = await packPathToHandoffMarkdown(dir, { maxClusters: 6 });
    assert.equal(packed.filesProcessed, 2);
    assert.ok(packed.filesSkipped >= 3);
    assert.equal(packed.clustersCreated, 2);
    assert.ok(packed.markdown.includes('# RSYM_LLM_HANDOFF_PACK'));
    assert.ok(packed.markdown.includes('CANONICAL_SHA256:'));
    assert.ok(packed.markdown.toLowerCase().includes('never persist biometric timing streams'));
    assert.equal(packed.markdown.includes('refs/heads/main'), false);
    assert.equal(packed.markdown.includes('lockfileVersion'), false);

    // Verify SQLite FTS5 BM25 6-column weights rank exact title/project/observation hits cleanly
    const sqlite = new SqliteStorageAdapter(dbPath);
    const engine = new RsymEngine({ storage: sqlite });
    await engine.store({
      title: 'Bioelectric Voltage Protocol',
      project: 'ENOKI',
      sourceId: 'proto_bio',
      observations: ['Measured 7-channel extracellular microvolts in mycelium'],
      constraints: ['electrical activity != proof of awareness'],
      canonicalText: 'Detailed protocol for extracellular microvolt acquisition on Flammulina velutipes.',
    });
    await engine.store({
      title: 'Simulation Hypothesis Boundaries',
      project: 'WOLPERT',
      sourceId: 'proto_sim',
      observations: ['Kleene recursion theorem prevents self-verification'],
      constraints: ['simulation equivalence != consciousness proof'],
      canonicalText: 'Mathematical limits of simulation equivalence and Turing computation.',
    });

    const hits = sqlite.searchSymbolic('ENOKI mycelium microvolts', 5);
    assert.ok(hits.length >= 1);
    assert.equal(hits[0].symbolic.sourceId, 'proto_bio');
    assert.ok(hits[0].score > 0);
    sqlite.close();
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
