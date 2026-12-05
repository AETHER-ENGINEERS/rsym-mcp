import { scrubPii } from './hash.js';
import type { ExtractedSummary, ExtractorAdapter, RsymStoreInput } from './types.js';

/**
 * Default write-time extractor: schema-first & deterministic.
 * Zero LLM cost, zero hallucination, preserves caller-supplied observations,
 * constraints, and open tasks verbatim.
 */
export class DeterministicExtractor implements ExtractorAdapter {
  readonly name = 'deterministic-v1';

  extract(input: RsymStoreInput, cleanedCanonicalText: string): ExtractedSummary {
    const observations =
      input.observations && input.observations.length > 0
        ? input.observations.map((o) => scrubPii(o.trim()).cleaned).filter(Boolean)
        : this.extractSignalLines(cleanedCanonicalText);

    const constraints = (input.constraints ?? [])
      .map((c) => scrubPii(c.trim()).cleaned)
      .filter(Boolean);

    const openTasks = (input.openTasks ?? [])
      .map((t) => scrubPii(t.trim()).cleaned)
      .filter(Boolean);

    return {
      observations,
      constraints,
      openTasks,
      derivedBy: this.name,
    };
  }

  private extractSignalLines(text: string): string[] {
    const lines = text
      .split(/\r?\n/)
      .map((l) => l.trim().replace(/^[-*•]\s*/, ''))
      .filter((l) => l.length >= 12);

    const signalLines = lines.filter((l) =>
      /(<->|->|correlat|lemma|theorem|constraint|warning|shell\s*\d|drift|spike|variance|latency|channel|ch\d|null control)/i.test(
        l
      )
    );

    const chosen = (signalLines.length > 0 ? signalLines : lines).slice(0, 4);
    return chosen.map((line) => (line.length > 130 ? line.slice(0, 127).trimEnd() + '...' : line));
  }
}

/**
 * Optional local-LLM write-time extractor (e.g. Ollama qwen2.5:7b / llama3.2)
 * for messy 50k-token unstructured transcripts when callers don't supply
 * pre-structured observations. Always merges caller-supplied constraints verbatim
 * so an extractor model can never drop explicit invariants.
 */
export class OllamaExtractor implements ExtractorAdapter {
  readonly name: string;
  private readonly baseUrl: string;
  private readonly model: string;
  private readonly fallback = new DeterministicExtractor();

  constructor(opts?: { baseUrl?: string; model?: string }) {
    this.baseUrl = (opts?.baseUrl ?? process.env.OLLAMA_HOST ?? 'http://127.0.0.1:11434').replace(
      /\/$/,
      ''
    );
    this.model = opts?.model ?? process.env.RSYM_EXTRACTOR_MODEL ?? 'qwen2.5:7b';
    this.name = `ollama:${this.model}`;
  }

  async extract(input: RsymStoreInput, cleanedCanonicalText: string): Promise<ExtractedSummary> {
    // If caller already supplied structured observations, skip LLM extraction entirely.
    if (input.observations && input.observations.length > 0) {
      return this.fallback.extract(input, cleanedCanonicalText);
    }

    try {
      const prompt = [
        'Extract compact structured memory JSON from the canonical record below.',
        'Return ONLY valid JSON with keys: "observations" (max 4 short factual strings), "constraints" (epistemic caveats/boundaries), "openTasks" (next unresolved tasks).',
        'Never invent facts not present in the canonical text.',
        '',
        cleanedCanonicalText.slice(0, 12000),
      ].join('\n');

      const res = await fetch(`${this.baseUrl}/api/generate`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          model: this.model,
          prompt,
          format: 'json',
          stream: false,
          options: { temperature: 0 },
        }),
      });

      if (!res.ok) {
        return this.fallback.extract(input, cleanedCanonicalText);
      }

      const data = (await res.json()) as { response?: string };
      const parsed = JSON.parse(data.response ?? '{}') as {
        observations?: unknown;
        constraints?: unknown;
        openTasks?: unknown;
      };

      const toCleanStrings = (val: unknown): string[] =>
        Array.isArray(val)
          ? val
              .filter((x): x is string => typeof x === 'string')
              .map((s) => scrubPii(s.trim()).cleaned)
              .filter(Boolean)
              .slice(0, 5)
          : [];

      const extractedObs = toCleanStrings(parsed.observations);
      const callerConstraints = (input.constraints ?? []).map((c) => scrubPii(c.trim()).cleaned);
      const extractedConstraints = toCleanStrings(parsed.constraints);
      const mergedConstraints = Array.from(new Set([...callerConstraints, ...extractedConstraints]));

      const callerTasks = (input.openTasks ?? []).map((t) => scrubPii(t.trim()).cleaned);
      const extractedTasks = toCleanStrings(parsed.openTasks);
      const mergedTasks = Array.from(new Set([...callerTasks, ...extractedTasks]));

      if (extractedObs.length === 0) {
        return this.fallback.extract(input, cleanedCanonicalText);
      }

      return {
        observations: extractedObs,
        constraints: mergedConstraints,
        openTasks: mergedTasks,
        derivedBy: this.name,
      };
    } catch {
      return this.fallback.extract(input, cleanedCanonicalText);
    }
  }
}
