import { registerTiktokenEncoder } from '../src/core/dsl.js';
import { RsymEngine } from '../src/core/engine.js';
import { VolatileRamStorageAdapter } from '../src/storage/volatileRam.js';
import {
  ENOKI_BENCHMARK_DATASET,
  WOLPERT_2025_BENCHMARK_DATASET,
  type BenchmarkDataset,
} from './datasets.js';

async function tryWireRealTiktoken(): Promise<string> {
  try {
    const modName = 'js-tiktoken';
    const tiktoken = (await import(modName)) as {
      getEncoding: (name: string) => { encode: (s: string) => number[] };
    };
    const enc = tiktoken.getEncoding('o200k_base');
    registerTiktokenEncoder((text: string) => enc.encode(text).length);
    return 'tiktoken (o200k_base)';
  } catch {
    registerTiktokenEncoder(null);
    return 'bpe-heuristic (install js-tiktoken for exact o200k_base counts)';
  }
}

async function runDatasetBenchmark(dataset: BenchmarkDataset): Promise<void> {
  const engine = new RsymEngine({ storage: new VolatileRamStorageAdapter() });
  for (const rec of dataset.records) {
    const res = await engine.store(rec);
    if (!res.ok) {
      throw new Error(`Failed to store benchmark record ${rec.sourceId}: ${res.error}`);
    }
  }

  console.log(`\n=== ${dataset.label} ===`);
  console.log(`Full Raw Source Baseline: ${dataset.fullRawSourceTokens.toLocaleString()} tokens`);

  let hits = 0;
  let totalRsymContextTokens = 0;
  let totalWithRealisticExpands = 0;
  let expandCalls = 0;
  let structuredWarnings = 0;
  let opaqueWarnings = 0;
  let opaqueConstraintDrop = 0;

  for (const q of dataset.queries) {
    const ctx = engine.context({
      query: q.query,
      maxTokens: 260,
      includeConstraints: true,
      compressionStyle: 'structured',
    });
    const opaque = engine.context({
      query: q.query,
      maxTokens: 260,
      includeConstraints: true,
      compressionStyle: 'opaque',
    });

    const top1 = ctx.symbolRefs[0];
    const hit = top1?.sourceId === q.expectedSourceId;
    if (hit) hits += 1;
    if (ctx.symbolicTokens.fragmentationWarning) structuredWarnings += 1;
    if (opaque.symbolicTokens.fragmentationWarning) opaqueWarnings += 1;
    if (opaque.constraintRetentionPct < 100) opaqueConstraintDrop += 1;

    totalRsymContextTokens += ctx.symbolicTokens.tokens;
    let turnTokens = ctx.symbolicTokens.tokens;

    if (q.needsExpandInPractice && top1) {
      const exp = engine.expand(top1.symbolId);
      if (exp.ok) {
        expandCalls += 1;
        turnTokens += exp.expandedTokens.tokens;
      }
    }
    totalWithRealisticExpands += turnTokens;

    const vsRawPct = (
      ((dataset.fullRawSourceTokens - ctx.symbolicTokens.tokens) / dataset.fullRawSourceTokens) *
      100
    ).toFixed(2);

    console.log(
      `  [${hit ? 'HIT ' : 'MISS'}] ${q.label.padEnd(26)} | rsym=${String(ctx.symbolicTokens.tokens).padStart(3)} tok (${ctx.symbolicTokens.piecesPerWord} tok/w) | vs_canon=-${ctx.reductionPct}% | vs_raw=-${vsRawPct}% | constraints=${ctx.constraintRetentionPct}%${q.needsExpandInPractice ? ' (+expand)' : ''}`
    );
  }

  const turns = dataset.queries.length;
  const naiveSessionTokens = dataset.fullRawSourceTokens * turns;
  const expandRatePct = ((expandCalls / turns) * 100).toFixed(1);
  const netSessionReduction = (
    ((naiveSessionTokens - totalWithRealisticExpands) / naiveSessionTokens) *
    100
  ).toFixed(2);

  console.log(
    `  Summary: top1=${hits}/${turns} | expand_rate=${expandRatePct}% (${expandCalls}/${turns} turns) | naive_session=${naiveSessionTokens.toLocaleString()} tok | rsym_context_only=${totalRsymContextTokens.toLocaleString()} tok | rsym_with_expands=${totalWithRealisticExpands.toLocaleString()} tok (-${netSessionReduction}%)`
  );
  console.log(
    `  Tokenizer Hygiene: structured_warnings=${structuredWarnings}/${turns} | opaque_warnings=${opaqueWarnings}/${turns} | opaque_dropped_constraints=${opaqueConstraintDrop}/${turns}`
  );
}

async function main(): Promise<void> {
  const tokenizerLabel = await tryWireRealTiktoken();
  console.log(`RSYM-MCP Reproducible Benchmark Runner | Tokenizer: ${tokenizerLabel}`);
  await runDatasetBenchmark(ENOKI_BENCHMARK_DATASET);
  await runDatasetBenchmark(WOLPERT_2025_BENCHMARK_DATASET);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
