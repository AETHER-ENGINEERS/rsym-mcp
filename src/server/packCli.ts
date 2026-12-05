#!/usr/bin/env node
import { readdirSync, readFileSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { basename, extname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { estimateBpeTokens } from '../core/dsl.js';
import { RsymEngine } from '../core/engine.js';
import { VolatileRamStorageAdapter } from '../storage/volatileRam.js';

const SKIP_DIRS = new Set([
  '.git',
  'node_modules',
  'dist',
  'build',
  '.next',
  '.cache',
  'coverage',
  '.venv',
  'venv',
  '__pycache__',
  '.idea',
  '.vscode',
  '.rsym',
]);

const SKIP_FILES = new Set([
  '.ds_store',
  'thumbs.db',
  'package-lock.json',
  'pnpm-lock.yaml',
  'yarn.lock',
  'bun.lockb',
  'cargo.lock',
]);

const BINARY_EXTS = new Set([
  '.png',
  '.jpg',
  '.jpeg',
  '.gif',
  '.webp',
  '.ico',
  '.bmp',
  '.pdf',
  '.zip',
  '.tar',
  '.gz',
  '.7z',
  '.rar',
  '.woff',
  '.woff2',
  '.ttf',
  '.otf',
  '.eot',
  '.mp3',
  '.mp4',
  '.mov',
  '.avi',
  '.wav',
  '.webm',
  '.exe',
  '.dll',
  '.so',
  '.dylib',
  '.wasm',
  '.db',
  '.sqlite',
  '.sqlite3',
  '.bin',
  '.pyc',
]);

const MAX_READABLE_FILES = 400;
const MAX_FILE_BYTES = 2 * 1024 * 1024;

export interface PackOptions {
  maxClusters?: number;
}

export interface PackClusterSummary {
  symbolId: string;
  sourceId: string;
  title: string;
  rawTokens: number;
  sha256: string;
}

export interface PackResult {
  sourceLabel: string;
  markdown: string;
  filesProcessed: number;
  filesSkipped: number;
  clustersCreated: number;
  rawTokens: number;
  packTokens: number;
  reductionPct: number;
  clusters: PackClusterSummary[];
}

interface CollectedFile {
  relPath: string;
  content: string;
}

interface ClusterDraft {
  title: string;
  project: string;
  sourceId: string;
  scope: string;
  canonicalText: string;
}

export function shouldSkipPackPath(relPath: string): boolean {
  const normalized = relPath.replace(/\\/g, '/').replace(/^\/+/, '');
  const parts = normalized.split('/').filter(Boolean);
  for (const part of parts.slice(0, -1)) {
    if (SKIP_DIRS.has(part.toLowerCase())) return true;
  }
  const fileName = (parts[parts.length - 1] ?? '').toLowerCase();
  if (!fileName || SKIP_DIRS.has(fileName) || SKIP_FILES.has(fileName)) return true;
  const ext = extname(fileName).toLowerCase();
  if (ext && BINARY_EXTS.has(ext)) return true;
  return false;
}

function slugifyId(input: string, maxLen = 36): string {
  const clean = input
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, maxLen);
  return clean || 'corpus_part';
}

function deriveProjectCode(title: string): string {
  const words = title
    .replace(/[^a-zA-Z0-9\s]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter((w) => w.length >= 2);
  if (words.length === 0) return 'CORPUS';
  if (words.length === 1) return words[0].toUpperCase().slice(0, 10);
  return `${words[0].slice(0, 4)}_${words[1].slice(0, 4)}`.toUpperCase();
}

function collectFilesFromDirectory(
  rootDir: string,
  currentDir: string,
  acc: CollectedFile[],
  counters: { skipped: number }
): void {
  const entries = readdirSync(currentDir, { withFileTypes: true }).sort((a, b) =>
    a.name.localeCompare(b.name)
  );

  for (const entry of entries) {
    const fullPath = join(currentDir, entry.name);
    const relPath = relative(rootDir, fullPath).replace(/\\/g, '/');

    if (entry.isDirectory()) {
      if (SKIP_DIRS.has(entry.name.toLowerCase())) {
        counters.skipped += 1;
        continue;
      }
      collectFilesFromDirectory(rootDir, fullPath, acc, counters);
      continue;
    }

    if (!entry.isFile()) continue;

    if (shouldSkipPackPath(relPath)) {
      counters.skipped += 1;
      continue;
    }

    if (acc.length >= MAX_READABLE_FILES) {
      counters.skipped += 1;
      continue;
    }

    try {
      const st = statSync(fullPath);
      if (st.size === 0 || st.size > MAX_FILE_BYTES) {
        counters.skipped += 1;
        continue;
      }
      const rawBuf = readFileSync(fullPath);
      // Skip binary buffers containing NUL bytes
      if (rawBuf.includes(0)) {
        counters.skipped += 1;
        continue;
      }
      const content = rawBuf.toString('utf8').trim();
      if (content.length < 16) {
        counters.skipped += 1;
        continue;
      }
      acc.push({ relPath, content });
    } catch {
      counters.skipped += 1;
    }
  }
}

function splitSingleFileIntoClusters(
  fileName: string,
  content: string,
  maxClusters: number
): ClusterDraft[] {
  const lines = content.split(/\r?\n/);
  const sections: Array<{ heading: string; body: string[] }> = [];
  let current: { heading: string; body: string[] } = {
    heading: basename(fileName, extname(fileName)) || fileName,
    body: [],
  };

  for (const line of lines) {
    const headingMatch = line.match(/^#{1,3}\s+(.+?)\s*$/);
    if (headingMatch) {
      if (current.body.join('\n').trim().length >= 32) {
        sections.push(current);
      }
      current = { heading: headingMatch[1].trim(), body: [line] };
    } else {
      current.body.push(line);
    }
  }
  if (current.body.join('\n').trim().length >= 16) {
    sections.push(current);
  }

  // Fallback chunking by character budget when file has no headings
  if (sections.length <= 1 && content.length > 6000 && maxClusters > 1) {
    const targetChunks = Math.min(maxClusters, Math.max(2, Math.ceil(content.length / 6000)));
    const chunkSize = Math.ceil(content.length / targetChunks);
    const drafts: ClusterDraft[] = [];
    for (let i = 0; i < targetChunks; i += 1) {
      const slice = content.slice(i * chunkSize, (i + 1) * chunkSize).trim();
      if (slice.length < 16) continue;
      const idxPad = String(drafts.length + 1).padStart(2, '0');
      drafts.push({
        title: `${fileName} — Part ${drafts.length + 1}`,
        project: deriveProjectCode(fileName),
        sourceId: `${slugifyId(fileName, 28)}_${idxPad}`,
        scope: `Part ${drafts.length + 1} of ${fileName}`,
        canonicalText: slice,
      });
    }
    return drafts;
  }

  // Merge excess sections evenly into <= maxClusters buckets
  const merged: Array<{ heading: string; count: number; text: string }> = [];
  if (sections.length <= maxClusters) {
    for (const s of sections) {
      merged.push({ heading: s.heading, count: 1, text: s.body.join('\n').trim() });
    }
  } else {
    const perBucket = Math.ceil(sections.length / maxClusters);
    for (let i = 0; i < sections.length; i += perBucket) {
      const slice = sections.slice(i, i + perBucket);
      merged.push({
        heading: slice[0].heading,
        count: slice.length,
        text: slice.map((s) => s.body.join('\n').trim()).join('\n\n'),
      });
    }
  }

  return merged.map((bucket, idx) => {
    const idxPad = String(idx + 1).padStart(2, '0');
    return {
      title: bucket.heading,
      project: deriveProjectCode(bucket.heading),
      sourceId: `${slugifyId(bucket.heading, 30)}_${idxPad}`,
      scope:
        bucket.count === 1
          ? `Section ${idx + 1} of ${fileName}`
          : `${bucket.count} sections in ${fileName}`,
      canonicalText: bucket.text,
    };
  });
}

function groupFilesIntoClusters(
  folderName: string,
  files: CollectedFile[],
  maxClusters: number
): ClusterDraft[] {
  const byGroup = new Map<string, CollectedFile[]>();
  for (const file of files) {
    const parts = file.relPath.split('/');
    const groupKey = parts.length > 1 ? parts[0] : 'root';
    const list = byGroup.get(groupKey) ?? [];
    list.push(file);
    byGroup.set(groupKey, list);
  }

  const rawGroups = Array.from(byGroup.entries()).sort((a, b) => a[0].localeCompare(b[0]));

  // Coalesce groups if there are more top-level folders than maxClusters
  const finalGroups: Array<{ label: string; files: CollectedFile[] }> = [];
  if (rawGroups.length <= maxClusters) {
    for (const [label, groupFiles] of rawGroups) {
      finalGroups.push({ label, files: groupFiles });
    }
  } else {
    const perBucket = Math.ceil(rawGroups.length / maxClusters);
    for (let i = 0; i < rawGroups.length; i += perBucket) {
      const slice = rawGroups.slice(i, i + perBucket);
      const label = slice.map(([k]) => k).join(' + ');
      finalGroups.push({
        label,
        files: slice.flatMap(([, list]) => list),
      });
    }
  }

  return finalGroups.map((group, idx) => {
    const idxPad = String(idx + 1).padStart(2, '0');
    const canonicalText = group.files
      .map((f) => `=== FILE: ${f.relPath} ===\n${f.content}`)
      .join('\n\n');
    return {
      title: `${folderName}/${group.label}`,
      project: deriveProjectCode(group.label === 'root' ? folderName : group.label),
      sourceId: `${slugifyId(group.label, 30)}_${idxPad}`,
      scope: `${group.files.length} file${group.files.length === 1 ? '' : 's'} under ${group.label}/`,
      canonicalText,
    };
  });
}

export async function packPathToHandoffMarkdown(
  targetPath: string,
  options: PackOptions = {}
): Promise<PackResult> {
  const resolvedPath = resolve(targetPath);
  const st = statSync(resolvedPath);
  const maxClusters = Math.max(1, Math.min(24, Math.floor(options.maxClusters ?? 8)));

  let sourceLabel = basename(resolvedPath);
  let filesProcessed = 0;
  let filesSkipped = 0;
  let drafts: ClusterDraft[] = [];

  if (st.isFile()) {
    const rawBuf = readFileSync(resolvedPath);
    if (rawBuf.includes(0)) {
      throw new Error(`File "${resolvedPath}" appears to be binary; rsym-pack expects UTF-8 text.`);
    }
    const content = rawBuf.toString('utf8').trim();
    if (content.length < 16) {
      throw new Error(`File "${resolvedPath}" is too short (< 16 chars) to index.`);
    }
    filesProcessed = 1;
    drafts = splitSingleFileIntoClusters(sourceLabel, content, maxClusters);
  } else if (st.isDirectory()) {
    const collected: CollectedFile[] = [];
    const counters = { skipped: 0 };
    collectFilesFromDirectory(resolvedPath, resolvedPath, collected, counters);
    filesProcessed = collected.length;
    filesSkipped = counters.skipped;
    sourceLabel = `${basename(resolvedPath)}/`;
    if (collected.length === 0) {
      throw new Error(`No readable UTF-8 text files found under "${resolvedPath}".`);
    }
    drafts = groupFilesIntoClusters(basename(resolvedPath), collected, maxClusters);
  } else {
    throw new Error(`Unsupported path type: "${resolvedPath}".`);
  }

  const ram = new VolatileRamStorageAdapter();
  const engine = new RsymEngine({ storage: ram });

  const clusters: PackClusterSummary[] = [];
  const cardSections: string[] = [];
  let rawTokensTotal = 0;

  for (const draft of drafts) {
    const rawTok = estimateBpeTokens(draft.canonicalText);
    rawTokensTotal += rawTok.tokens;

    const stored = await engine.store({
      title: draft.title,
      project: draft.project,
      sourceId: draft.sourceId,
      domain: 'corpus',
      tier: 'volatile',
      metadata: {
        SCOPE: draft.scope,
        RAW_SIZE: `${rawTok.tokens} tok (${rawTok.words} words)`,
      },
      canonicalText: draft.canonicalText,
    });

    if (!stored.ok) {
      continue;
    }

    clusters.push({
      symbolId: stored.symbolic.symbolId,
      sourceId: stored.canonical.sourceId,
      title: stored.canonical.title,
      rawTokens: rawTok.tokens,
      sha256: stored.canonical.sha256,
    });

    cardSections.push(
      [
        `## [${stored.symbolic.symbolId}] ${stored.canonical.title}`,
        stored.symbolic.renderedBlock,
        `CANONICAL_SHA256: ${stored.canonical.sha256}`,
      ].join('\n')
    );
  }

  const bodyText = cardSections.join('\n\n');
  const draftHeader = (packTok: number, pct: number): string =>
    [
      '# RSYM_LLM_HANDOFF_PACK (Full Corpus Symbolic Index)',
      `SOURCE: ${sourceLabel}`,
      `FILES: ${filesProcessed} indexed (${filesSkipped} skipped)`,
      `CLUSTERS: ${clusters.length} SHA-256 verified records (Volatile RAM)`,
      `TOKEN_ESTIMATE: ~${packTok.toLocaleString('en-US')} tok vs ${rawTokensTotal.toLocaleString('en-US')} raw tok (-${pct.toFixed(2)}%)`,
      'PROTOCOL: This is a compact, hash-verified symbolic index generated locally by rsym-pack. Preserve every CONSTRAINT verbatim. Whenever you need exact code or full canonical text for a cluster, ask the user to run `rsym_expand <SYMBOL_REF>`.',
      '',
    ].join('\n');

  // Two-pass estimate so the header's own token count is included accurately
  const approxPackTokens = estimateBpeTokens(draftHeader(0, 0) + bodyText).tokens;
  const approxPct =
    rawTokensTotal > 0
      ? Math.max(0, ((rawTokensTotal - approxPackTokens) / rawTokensTotal) * 100)
      : 0;
  const markdown = `${draftHeader(approxPackTokens, approxPct)}\n${bodyText}\n`;
  const finalPackTokens = estimateBpeTokens(markdown).tokens;
  const finalPct =
    rawTokensTotal > 0
      ? Number((Math.max(0, ((rawTokensTotal - finalPackTokens) / rawTokensTotal) * 100)).toFixed(2))
      : 0;

  return {
    sourceLabel,
    markdown,
    filesProcessed,
    filesSkipped,
    clustersCreated: clusters.length,
    rawTokens: rawTokensTotal,
    packTokens: finalPackTokens,
    reductionPct: finalPct,
    clusters,
  };
}

export interface PackCliArgs {
  targetPath: string | null;
  outPath: string | null;
  maxClusters: number;
  help: boolean;
}

export function parsePackCliArgs(argv: string[]): PackCliArgs {
  let targetPath: string | null = null;
  let outPath: string | null = null;
  let maxClusters = 8;
  let help = false;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '-h' || arg === '--help') {
      help = true;
    } else if ((arg === '--out' || arg === '-o') && argv[i + 1]) {
      outPath = argv[i + 1];
      i += 1;
    } else if (arg === '--max-clusters' && argv[i + 1]) {
      const parsed = Number.parseInt(argv[i + 1], 10);
      if (Number.isFinite(parsed) && parsed > 0) {
        maxClusters = parsed;
      }
      i += 1;
    } else if (!arg.startsWith('-') && !targetPath) {
      targetPath = arg;
    }
  }

  return { targetPath, outPath, maxClusters, help };
}

async function runCli(): Promise<void> {
  const args = parsePackCliArgs(process.argv.slice(2));
  if (args.help || !args.targetPath) {
    console.error(
      [
        'Usage: rsym-pack <file-or-folder> [--out <output.md>] [--max-clusters <N>]',
        '',
        'Compresses a local text/Markdown file or repository folder into a SHA-256 verified',
        'RSYM_LLM_HANDOFF_PACK (auto-skipping .git, node_modules, lockfiles, and binaries).',
      ].join('\n')
    );
    process.exit(args.help ? 0 : 1);
    return;
  }

  const result = await packPathToHandoffMarkdown(args.targetPath, {
    maxClusters: args.maxClusters,
  });

  if (args.outPath) {
    writeFileSync(resolve(args.outPath), result.markdown, 'utf8');
    console.error(
      `[rsym-pack] Wrote ${args.outPath} (${result.clustersCreated} clusters, ${result.filesProcessed} files indexed, ${result.filesSkipped} skipped, ~${result.packTokens} tok vs ${result.rawTokens} raw tok, -${result.reductionPct.toFixed(2)}%)`
    );
  } else {
    process.stdout.write(result.markdown);
  }
}

const isEntryPoint = (() => {
  if (!process.argv[1]) return false;
  try {
    return realpathSync(fileURLToPath(import.meta.url)) === realpathSync(resolve(process.argv[1]));
  } catch {
    return fileURLToPath(import.meta.url) === resolve(process.argv[1]);
  }
})();

if (isEntryPoint) {
  runCli().catch((err) => {
    console.error('[rsym-pack] Error:', err instanceof Error ? err.message : String(err));
    process.exit(1);
  });
}
