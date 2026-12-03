import { randomUUID } from 'node:crypto';
import { appendFileSync, chmodSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';

/**
 * Opt-in recording of Antigravity ACP turns.
 *
 * Enabled by `ANTIGRAVITY_ACP_RECORD=1` (or a directory path) or by
 * `ANTIGRAVITY_ACP_RECORD_DIR=<dir>`. Off by default: with no env var the
 * recorder is a no-op and the provider pays no I/O cost.
 *
 * Records are JSON Lines, one file per OpenCode session:
 *   ~/.local/share/opencode/antigravity-acp/records/<session>-<stamp>.jsonl
 *
 * Each event is `{ v, seq, t, at, kind, sessionID?, acpSessionID?, pid?, data }`.
 * The recorder is intentionally dumb: frames, session updates, stderr and
 * circuit-breaker decisions are written verbatim (with a per-value size cap)
 * so a turn can be replayed and inspected after the fact.
 */

export const ACP_RECORD_ENV = 'ANTIGRAVITY_ACP_RECORD';
export const ACP_RECORD_DIR_ENV = 'ANTIGRAVITY_ACP_RECORD_DIR';

const MAX_VALUE_CHARS = 128 * 1024;
const MAX_EVENT_CHARS = 512 * 1024;
const MAX_FILE_BYTES = 32 * 1024 * 1024;
const MAX_FILES = 50;
const RETENTION_MS = 7 * 24 * 60 * 60 * 1000;

export interface AcpRecordContext {
  readonly sessionID?: string;
  readonly acpSessionID?: string;
  readonly pid?: number;
}

export interface AcpRecorder {
  readonly enabled: boolean;
  /** Absolute directory receiving records, when enabled. */
  readonly directory?: string;
  record(kind: string, data?: unknown, context?: AcpRecordContext): void;
}

export interface AcpRecorderOptions {
  readonly enabled?: boolean;
  readonly directory?: string;
  readonly env?: NodeJS.ProcessEnv;
  readonly home?: string;
  readonly now?: () => number;
}

export function resolveAcpRecordDirectory(
  env: NodeJS.ProcessEnv = process.env,
  home: string = os.homedir(),
): string | undefined {
  const explicit = env[ACP_RECORD_DIR_ENV]?.trim();
  const flag = env[ACP_RECORD_ENV]?.trim();
  const expand = (value: string): string => {
    const expanded = value === '~' ? home : value.startsWith('~/') ? path.join(home, value.slice(2)) : value;
    return path.resolve(expanded);
  };
  if (explicit) return expand(explicit);
  if (!flag || /^(?:0|false|off|no)$/i.test(flag)) return undefined;
  if (/^(?:1|true|yes|on)$/i.test(flag)) {
    return path.join(home, '.local', 'share', 'opencode', 'antigravity-acp', 'records');
  }
  return expand(flag);
}

function sanitizeSegment(value: string): string {
  const cleaned = value.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^_+|_+$/g, '');
  return (cleaned || 'session').slice(0, 80);
}

function jsonReplacer(this: unknown, _key: string, value: unknown): unknown {
  if (typeof value === 'bigint') return value.toString();
  if (typeof value === 'string' && value.length > MAX_VALUE_CHARS) {
    return `${value.slice(0, MAX_VALUE_CHARS)}…[truncated ${value.length - MAX_VALUE_CHARS} chars]`;
  }
  return value;
}

function serialize(value: unknown): string | undefined {
  try {
    const json = JSON.stringify(value, jsonReplacer);
    if (json === undefined) return undefined;
    if (json.length <= MAX_EVENT_CHARS) return json;
    return JSON.stringify({ truncated: true, chars: json.length, preview: json.slice(0, MAX_EVENT_CHARS) });
  } catch {
    try {
      return JSON.stringify({ unserializable: String(value) });
    } catch {
      return '"<unserializable>"';
    }
  }
}

export function createAcpRecorder(options: AcpRecorderOptions = {}): AcpRecorder {
  const home = options.home ?? os.homedir();
  const fromEnv = resolveAcpRecordDirectory(options.env ?? process.env, home);
  const directory =
    options.enabled === false
      ? undefined
      : options.directory !== undefined
        ? path.resolve(options.directory)
        : (fromEnv ??
          (options.enabled === true
            ? path.join(home, '.local', 'share', 'opencode', 'antigravity-acp', 'records')
            : undefined));

  if (!directory) return { enabled: false, record: () => {} };

  const nowFn = options.now ?? Date.now;
  const files = new Map<string, { path: string; bytes: number; seq: number; capped: boolean }>();
  let pruned = false;
  let ensured = false;

  const ensureDirectory = (): boolean => {
    if (ensured) return true;
    try {
      mkdirSync(directory, { recursive: true, mode: 0o700 });
      if (!pruned) {
        pruned = true;
        pruneRecords(directory, nowFn());
      }
      ensured = true;
      return true;
    } catch {
      return false;
    }
  };

  const fileFor = (
    context: AcpRecordContext | undefined,
    now: number,
  ): { path: string; bytes: number; seq: number; capped: boolean } => {
    const key = context?.sessionID ?? context?.acpSessionID ?? 'bridge';
    const existing = files.get(key);
    if (existing) return existing;
    const stamp = new Date(now).toISOString().replace(/[-:]/g, '').replace(/\..+$/, '');
    const file = {
      path: path.join(directory, `${sanitizeSegment(key)}-${stamp}-${process.pid}-${randomUUID().slice(0, 8)}.jsonl`),
      bytes: 0,
      seq: 0,
      capped: false,
    };
    files.set(key, file);
    return file;
  };

  return {
    enabled: true,
    directory,
    record(kind: string, data?: unknown, context?: AcpRecordContext): void {
      if (!ensureDirectory()) return;
      const now = nowFn();
      const file = fileFor(context, now);
      if (file.capped) return;
      const serialized = serialize(data);
      const event: Record<string, unknown> = {
        v: 1,
        seq: ++file.seq,
        t: now,
        at: new Date(now).toISOString(),
        kind,
      };
      if (context?.sessionID) event.sessionID = context.sessionID;
      if (context?.acpSessionID) event.acpSessionID = context.acpSessionID;
      if (context?.pid !== undefined) event.pid = context.pid;
      // `data` is pre-serialized so oversized values are truncated without
      // mangling the rest of the event; `undefined` means "no payload".
      const line = serialized === undefined ? event : { ...event, data: JSON.parse(serialized) };
      const text = `${JSON.stringify(line)}\n`;
      if (file.bytes + text.length > MAX_FILE_BYTES) {
        file.capped = true;
        try {
          appendFileSync(
            file.path,
            `${JSON.stringify({
              v: 1,
              seq: ++file.seq,
              t: now,
              at: new Date(now).toISOString(),
              kind: 'record.capped',
              data: { maxBytes: MAX_FILE_BYTES, path: file.path },
            })}\n`,
          );
        } catch {}
        return;
      }
      try {
        const created = !existsSync(file.path);
        appendFileSync(file.path, text, { mode: 0o600 });
        if (created) {
          try {
            chmodSync(file.path, 0o600);
          } catch {}
        }
        file.bytes += text.length;
      } catch {}
    },
  };
}

function pruneRecords(directory: string, now: number): void {
  let entries: string[];
  try {
    entries = readdirSync(directory).filter((name) => name.endsWith('.jsonl'));
  } catch {
    return;
  }
  const files = entries
    .map((name) => {
      const full = path.join(directory, name);
      try {
        const stat = statSync(full);
        return { full, mtimeMs: stat.mtimeMs, size: stat.size };
      } catch {
        return undefined;
      }
    })
    .filter((entry): entry is { full: string; mtimeMs: number; size: number } => !!entry)
    .sort((a, b) => b.mtimeMs - a.mtimeMs);

  for (const [index, entry] of files.entries()) {
    const tooOld = now - entry.mtimeMs > RETENTION_MS;
    const tooMany = index >= MAX_FILES;
    if (!tooOld && !tooMany) continue;
    try {
      rmSync(entry.full, { force: true });
    } catch {}
  }
}

/**
 * Best-effort JSONL snapshot read for diagnostics. Returns parsed events,
 * skipping malformed lines instead of throwing.
 */
export function readAcpRecord(filePath: string): unknown[] {
  const events: unknown[] = [];
  const text = readFileSync(filePath, 'utf8');
  for (const line of text.split('\n')) {
    if (!line.trim()) continue;
    try {
      events.push(JSON.parse(line));
    } catch {}
  }
  return events;
}
