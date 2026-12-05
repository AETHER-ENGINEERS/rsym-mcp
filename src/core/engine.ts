import {
  estimateBpeTokens,
  renderOpaqueAntipatternBlock,
  renderStructuredSymbolicBlock,
} from './dsl.js';
import { DeterministicExtractor } from './extractors.js';
import { scrubPii, sha256Hex, tokenizeIndexTerms } from './hash.js';
import type {
  CanonicalRecord,
  ExtractorAdapter,
  MemoryTier,
  RsymContextRef,
  RsymContextRequest,
  RsymContextResult,
  RsymExpandError,
  RsymExpandResult,
  RsymStoreError,
  RsymStoreInput,
  RsymStoreResult,
  StorageAdapter,
  SymbolicRecord,
  ValidationReport,
} from './types.js';

export interface RsymEngineOptions {
  /** Primary durable storage (e.g. SQLite + FTS5) or volatile RAM store. */
  storage: StorageAdapter;
  /**
   * Optional dedicated volatile RAM store for sensitive/biometric records when
   * `storage` is durable SQLite. Guarantees biometric data never touches disk.
   */
  volatileStorage?: StorageAdapter;
  extractor?: ExtractorAdapter;
}

const SENSITIVE_DOMAINS = new Set(['biometric', 'keystroke', 'pointer', 'ephemeral']);

export function validateSymbolicAgainstCanonical(
  symbolic: SymbolicRecord,
  canonical: CanonicalRecord
): ValidationReport {
  const liveSha = sha256Hex(canonical.canonicalText);
  const canonicalDigestMatch =
    symbolic.verifiedCanonicalSha256 === canonical.sha256 && canonical.sha256 === liveSha;

  const normalizedRendered = symbolic.renderedBlock.toLowerCase();
  const missingConstraints = canonical.constraints.filter(
    (c) => !normalizedRendered.includes(c.toLowerCase())
  );
  const constraintsPreserved = missingConstraints.length === 0;
  const sourceLinkPresent =
    symbolic.sourceId === canonical.sourceId &&
    symbolic.canonicalId === canonical.id &&
    symbolic.renderedBlock.includes(`SOURCE: ${canonical.sourceId}`);

  if (!canonicalDigestMatch) {
    return {
      valid: false,
      status: 'STALE_DRIFT',
      canonicalDigestMatch: false,
      constraintsPreserved,
      missingConstraints,
      sourceLinkPresent,
      notes: 'STALE_DRIFT: canonical SHA-256 changed since symbolic summary was derived; re-index required.',
    };
  }

  if (!constraintsPreserved) {
    return {
      valid: false,
      status: 'CONSTRAINT_LOSS',
      canonicalDigestMatch: true,
      constraintsPreserved: false,
      missingConstraints,
      sourceLinkPresent,
      notes: `CONSTRAINT_LOSS: missing constraint(s): ${missingConstraints.join('; ')}`,
    };
  }

  if (!sourceLinkPresent) {
    return {
      valid: false,
      status: 'BROKEN_LINK',
      canonicalDigestMatch: true,
      constraintsPreserved: true,
      missingConstraints: [],
      sourceLinkPresent: false,
      notes: 'BROKEN_LINK: symbolic record lacks canonical source provenance pointer.',
    };
  }

  return {
    valid: true,
    status: 'VERIFIED',
    canonicalDigestMatch: true,
    constraintsPreserved: true,
    missingConstraints: [],
    sourceLinkPresent: true,
    notes: 'Canonical SHA-256 verified; all constraints and source provenance intact.',
  };
}

export class RsymEngine {
  private readonly primaryStorage: StorageAdapter;
  private readonly volatileStorage: StorageAdapter | null;
  private readonly extractor: ExtractorAdapter;

  constructor(options: RsymEngineOptions) {
    this.primaryStorage = options.storage;
    this.volatileStorage = options.volatileStorage ?? null;
    this.extractor = options.extractor ?? new DeterministicExtractor();
  }

  /**
   * MCP Tool 3: `rsym_store`
   * Persists canonical text (scrubbing PII), enforces durable vs. volatile-RAM
   * storage tier isolation, derives the linked symbolic card, and validates SHA-256.
   */
  async store(input: RsymStoreInput): Promise<RsymStoreResult | RsymStoreError> {
    const title = input.title.trim();
    const project = input.project.trim().toUpperCase().replace(/\s+/g, '_');
    const sourceId = input.sourceId.trim();
    const rawCanonical = input.canonicalText.trim();
    const domain = (input.domain?.trim() || 'general').toLowerCase();

    if (!title || !project || !sourceId || rawCanonical.length < 16) {
      return {
        ok: false,
        error:
          'rsym_store requires title, project, sourceId, and canonicalText (>= 16 chars).',
      };
    }

    // Hard persistence boundary: sensitive/biometric records are ALWAYS forced to volatile RAM.
    const tier: MemoryTier =
      input.tier === 'volatile' || SENSITIVE_DOMAINS.has(domain) ? 'volatile' : 'durable';

    const targetStore = this.resolveStoreForTier(tier);
    if (!targetStore) {
      return {
        ok: false,
        error:
          `Persistence policy blocked write: record "${sourceId}" requires tier="${tier}" (domain="${domain}"), ` +
          `which is not permitted by storage adapter "${this.primaryStorage.kind}". Configure a volatileStorage adapter for sensitive data.`,
      };
    }

    const scrubbedCanonical = scrubPii(rawCanonical);
    const scrubbedTitle = scrubPii(title);
    const canonicalText = scrubbedCanonical.cleaned;
    const digest = sha256Hex(canonicalText);

    const seq = targetStore.nextSequence();
    const seqPad = String(seq).padStart(2, '0');
    const canonicalId = `CAN_${project.slice(0, 10)}_${seqPad}`;
    const symbolId = `SYM_${project.slice(0, 10)}_${seqPad}`;
    const nowIso = new Date().toISOString();

    const metadata: Record<string, string> = {};
    if (input.metadata) {
      for (const [k, v] of Object.entries(input.metadata)) {
        const cleanK = k.trim().toUpperCase();
        const cleanV = scrubPii(v.trim()).cleaned;
        if (cleanK && cleanV) metadata[cleanK] = cleanV;
      }
    }

    const extracted = await this.extractor.extract(input, canonicalText);

    const canonical: CanonicalRecord = {
      id: canonicalId,
      sourceId,
      title: scrubbedTitle.cleaned,
      project,
      domain,
      tier,
      createdAtIso: nowIso,
      updatedAtIso: nowIso,
      canonicalText,
      metadata,
      constraints: extracted.constraints,
      openTasks: extracted.openTasks,
      sha256: digest,
    };

    const headerFields: Array<{ key: string; value: string }> = [
      { key: 'PROJECT', value: project },
      ...Object.entries(metadata).map(([key, value]) => ({ key, value })),
    ];

    const renderedBlock = renderStructuredSymbolicBlock({
      symbolId,
      headerFields,
      observations: extracted.observations,
      constraints: extracted.constraints,
      openTasks: extracted.openTasks,
      sourceId,
      includeConstraints: true,
    });

    const indexTerms = tokenizeIndexTerms(
      [
        project,
        sourceId,
        canonical.title,
        canonical.domain,
        ...Object.values(metadata),
        ...extracted.observations,
        ...extracted.constraints,
        ...extracted.openTasks,
        canonicalText,
      ].join(' ')
    );

    const symbolic: SymbolicRecord = {
      symbolId,
      canonicalId,
      sourceId,
      project,
      tier,
      headerFields,
      observations: extracted.observations,
      constraints: extracted.constraints,
      openTasks: extracted.openTasks,
      renderedBlock,
      verifiedCanonicalSha256: digest,
      indexTerms,
      derivedBy: extracted.derivedBy,
    };

    const validation = validateSymbolicAgainstCanonical(symbolic, canonical);
    targetStore.savePair(canonical, symbolic);

    return {
      ok: true,
      canonical,
      symbolic,
      validation,
      piiRedactions: scrubbedCanonical.redactionCount + scrubbedTitle.redactionCount,
      storedInTier: tier,
    };
  }

  /**
   * MCP Tool 1: `rsym_context`
   * Retrieves compact symbolic context within `maxTokens`, flags any `STALE_DRIFT`,
   * supports 1-hop `autoExpandIfUnderTokens` mitigation for small single-match queries,
   * and returns exact token reduction + constraint retention telemetry.
   */
  context(request: RsymContextRequest): RsymContextResult {
    const query = request.query.trim();
    const maxTokens = Math.max(60, request.maxTokens ?? 400);
    const includeConstraints = request.includeConstraints ?? true;
    const compressionStyle = request.compressionStyle ?? 'structured';
    const autoExpandThreshold = request.autoExpandIfUnderTokens ?? 0;

    const allStores = this.getActiveStores();
    const allCanonical = allStores.flatMap((s) => s.listCanonical());
    const canonicalById = new Map(allCanonical.map((c) => [c.id, c]));

    const ranked = allStores
      .flatMap((s) => s.searchSymbolic(query, 24))
      .sort((a, b) => b.score - a.score);

    // Deduplicate by symbolId across primary + volatile stores
    const seen = new Set<string>();
    const scored = ranked.filter((item) => {
      if (seen.has(item.symbolic.symbolId)) return false;
      seen.add(item.symbolic.symbolId);
      return canonicalById.has(item.symbolic.canonicalId);
    });

    const selectedBlocks: string[] = [];
    const symbolRefs: RsymContextRef[] = [];
    let runningTokens = 0;
    let totalConstraints = 0;
    let preservedConstraints = 0;
    let staleDriftCount = 0;
    let autoExpandedCount = 0;

    for (const item of scored) {
      const can = canonicalById.get(item.symbolic.canonicalId);
      if (!can) continue;

      const validation = validateSymbolicAgainstCanonical(item.symbolic, can);
      if (validation.status === 'STALE_DRIFT') {
        staleDriftCount += 1;
      }

      const driftWarning =
        validation.status === 'STALE_DRIFT'
          ? 'STALE_DRIFT detected — canonical record modified; call rsym_expand for authoritative text.'
          : null;

      // Two-hop mitigation: if this is the top-1 single match and canonical text fits under threshold
      const canTokens = estimateBpeTokens(can.canonicalText).tokens;
      const shouldAutoExpand =
        autoExpandThreshold > 0 &&
        scored.length === 1 &&
        compressionStyle === 'structured' &&
        canTokens <= autoExpandThreshold &&
        canTokens + 40 <= maxTokens;

      const block = shouldAutoExpand
        ? [
            renderStructuredSymbolicBlock({
              symbolId: item.symbolic.symbolId,
              headerFields: item.symbolic.headerFields,
              observations: item.symbolic.observations,
              constraints: item.symbolic.constraints,
              openTasks: item.symbolic.openTasks,
              sourceId: item.symbolic.sourceId,
              includeConstraints,
              driftWarning,
            }),
            `AUTO_EXPANDED_CANONICAL (${can.id}):`,
            can.canonicalText,
          ].join('\n')
        : compressionStyle === 'opaque'
          ? renderOpaqueAntipatternBlock(item.symbolic)
          : renderStructuredSymbolicBlock({
              symbolId: item.symbolic.symbolId,
              headerFields: item.symbolic.headerFields,
              observations: item.symbolic.observations,
              constraints: item.symbolic.constraints,
              openTasks: item.symbolic.openTasks,
              sourceId: item.symbolic.sourceId,
              includeConstraints,
              driftWarning,
            });

      const blockTokens = estimateBpeTokens(block).tokens;
      if (selectedBlocks.length > 0 && runningTokens + blockTokens > maxTokens) {
        continue;
      }

      if (shouldAutoExpand) {
        autoExpandedCount += 1;
      }

      selectedBlocks.push(block);
      symbolRefs.push({
        symbolId: item.symbolic.symbolId,
        canonicalId: can.id,
        sourceId: can.sourceId,
        project: item.symbolic.project,
        tier: can.tier,
        score: item.score,
        autoExpanded: shouldAutoExpand,
        validation,
      });
      runningTokens += blockTokens;

      for (const c of can.constraints) {
        totalConstraints += 1;
        if (block.toLowerCase().includes(c.toLowerCase())) {
          preservedConstraints += 1;
        }
      }
    }

    const contextPayload =
      selectedBlocks.length > 0
        ? selectedBlocks.join('\n\n---\n\n')
        : `# RSYM_CONTEXT_EMPTY\nQUERY: ${query || '(empty)'}\nMATCHED: 0 records`;

    const fullCanonicalPayload =
      selectedBlocks.length > 0
        ? allCanonical
            .map((c) => `=== CANONICAL ${c.id} (${c.sourceId}) ===\n${c.canonicalText}`)
            .join('\n\n')
        : '';

    const canonicalTokens = estimateBpeTokens(fullCanonicalPayload);
    const symbolicTokens = estimateBpeTokens(contextPayload);
    const tokensSaved = Math.max(0, canonicalTokens.tokens - symbolicTokens.tokens);
    const reductionPct =
      canonicalTokens.tokens > 0
        ? Number(((tokensSaved / canonicalTokens.tokens) * 100).toFixed(1))
        : 0;
    const constraintRetentionPct =
      totalConstraints > 0 ? Math.round((preservedConstraints / totalConstraints) * 100) : 100;

    return {
      query,
      matchedCount: symbolRefs.length,
      totalRecords: allCanonical.length,
      symbolRefs,
      contextPayload,
      canonicalTokens,
      symbolicTokens,
      tokensSaved,
      reductionPct,
      constraintRetentionPct,
      staleDriftCount,
      autoExpandedCount,
    };
  }

  /**
   * MCP Tool 2: `rsym_expand`
   * Recovers full verbatim canonical evidence + live SHA-256 validation proof.
   */
  expand(refId: string): RsymExpandResult | RsymExpandError {
    const cleanRef = refId.trim();
    if (!cleanRef) {
      return {
        ok: false,
        requestedRef: refId,
        error: 'Provide a symbolId (e.g. SYM_ENOKI_01) or sourceId (e.g. dataset_001).',
      };
    }

    for (const store of this.getActiveStores()) {
      const symbolic = store.findSymbolicByRef(cleanRef);
      if (!symbolic) continue;

      const canonical = store.getCanonicalById(symbolic.canonicalId);
      if (!canonical) {
        return {
          ok: false,
          requestedRef: cleanRef,
          error: `Canonical record "${symbolic.canonicalId}" missing for symbol "${symbolic.symbolId}".`,
        };
      }

      const validation = validateSymbolicAgainstCanonical(symbolic, canonical);
      return {
        ok: true,
        requestedRef: cleanRef,
        canonical,
        symbolic,
        validation,
        expandedTokens: estimateBpeTokens(canonical.canonicalText),
      };
    }

    return {
      ok: false,
      requestedRef: cleanRef,
      error: `Reference "${cleanRef}" not found in RSYM memory.`,
    };
  }

  purgeVolatileMemory(): void {
    this.primaryStorage.purgeVolatile();
    this.volatileStorage?.purgeVolatile();
  }

  private resolveStoreForTier(tier: MemoryTier): StorageAdapter | null {
    if (tier === 'volatile') {
      if (this.volatileStorage?.allowsVolatile) return this.volatileStorage;
      if (this.primaryStorage.allowsVolatile) return this.primaryStorage;
      return null;
    }
    return this.primaryStorage.allowsDurable ? this.primaryStorage : null;
  }

  private getActiveStores(): StorageAdapter[] {
    return this.volatileStorage && this.volatileStorage !== this.primaryStorage
      ? [this.primaryStorage, this.volatileStorage]
      : [this.primaryStorage];
  }
}
