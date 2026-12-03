import { execFile, spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { StringDecoder } from 'node:string_decoder';

export class AgyNotFoundError extends Error {
  constructor(binary: string) {
    super(
      `Antigravity CLI ("${binary}") was not found. Install Antigravity CLI, sign in with "agy", and ensure "agy" is in PATH (or set AGY_BIN=/path/to/agy).`,
    );
    this.name = 'AgyNotFoundError';
  }
}

function isExecutableFile(filePath: string): boolean {
  try {
    const stat = fs.statSync(filePath);
    if (!stat.isFile()) return false;
    fs.accessSync(filePath, process.platform === 'win32' ? fs.constants.F_OK : fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

export function resolveAgyBinary(env: NodeJS.ProcessEnv = process.env): string {
  const override = env.AGY_BIN?.trim();
  if (override) return override;

  const candidates = process.platform === 'win32' ? ['agy.exe', 'agy.cmd', 'agy'] : ['agy'];
  const pathDirs = (env.PATH ?? '').split(path.delimiter).filter(Boolean);
  for (const dir of pathDirs) {
    for (const name of candidates) {
      const candidate = path.join(dir, name);
      if (isExecutableFile(candidate)) return candidate;
    }
  }

  const home = env.HOME || env.USERPROFILE || os.homedir();
  const fallbackPaths =
    process.platform === 'win32'
      ? [
          ...(env.LOCALAPPDATA ? [path.join(env.LOCALAPPDATA, 'Programs', 'Antigravity', 'bin', 'agy.exe')] : []),
          ...(home ? [path.join(home, '.local', 'bin', 'agy.exe')] : []),
        ]
      : [
          ...(home ? [path.join(home, '.local', 'bin', 'agy'), path.join(home, 'bin', 'agy')] : []),
          '/opt/homebrew/bin/agy',
          '/usr/local/bin/agy',
          '/opt/Antigravity/bin/agy',
          '/usr/bin/agy',
        ];

  for (const candidate of fallbackPaths) {
    if (isExecutableFile(candidate)) return candidate;
  }

  return 'agy';
}

export interface AcpDiscoveredModel {
  readonly id: string;
  readonly name: string;
  readonly family?: string;
  readonly variants: readonly {
    readonly id: string;
    readonly acpModelId: string;
    readonly thoughtLevel?: string;
    /**
     * Effort choice with no per-effort ACP model id (e.g. Orchestrator
     * models): applied via the `thought_level` session config option after
     * `session/set_model`, t3code-style, instead of a `<base>-<level>` id.
     */
    readonly configOptionOnly?: boolean;
  }[];
  readonly defaultAcpModelId: string;
  /** Learned context window size in tokens (from `usage_update.size`). */
  readonly contextWindow?: number;
}

export interface AcpMcpServerHttp {
  readonly type: 'http';
  readonly name: string;
  readonly url: string;
  readonly headers?: ReadonlyArray<{ readonly name: string; readonly value: string }>;
}

export interface AcpPermissionOption {
  readonly optionId: string;
  readonly name?: string;
  readonly kind?: string;
}

export interface AcpPermissionRequestParams {
  readonly sessionId?: string;
  readonly toolCall?: {
    readonly toolCallId?: string;
    readonly title?: string;
    readonly name?: string;
    readonly kind?: string;
    readonly rawInput?: unknown;
    readonly locations?: ReadonlyArray<{ readonly path?: string; readonly line?: number }>;
  };
  readonly options?: ReadonlyArray<AcpPermissionOption>;
}

export interface AcpElicitationRequestParams {
  readonly sessionId?: string;
  readonly mode?: string;
  readonly message?: string;
  readonly requestedSchema?: unknown;
  readonly toolCallId?: string;
  readonly [key: string]: unknown;
}

export type AcpElicitationResponse =
  | { readonly action: 'accept'; readonly content: Record<string, unknown> }
  | { readonly action: 'decline' }
  | { readonly action: 'cancel' };

export type AcpPermissionOutcome =
  { readonly outcome: 'selected'; readonly optionId: string } | { readonly outcome: 'cancelled' };

export type AcpContentBlock =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'image'; readonly data: string; readonly mimeType: string };

export interface AcpSessionUpdate {
  readonly sessionUpdate: string;
  readonly content?: { readonly type?: string; readonly text?: string } | ReadonlyArray<unknown>;
  readonly toolCallId?: string;
  readonly name?: string;
  readonly title?: string;
  readonly kind?: string;
  readonly status?: string;
  readonly args?: unknown;
  readonly rawInput?: unknown;
  readonly rawOutput?: unknown;
  readonly locations?: unknown;
  readonly used?: number;
  readonly size?: number;
  readonly [key: string]: unknown;
}

export interface AcpPromptResult {
  readonly stopReason?: string;
  readonly usage?: {
    readonly inputTokens?: number;
    readonly outputTokens?: number;
    readonly cachedReadTokens?: number;
    readonly cachedWriteTokens?: number;
    readonly thoughtTokens?: number;
    readonly totalTokens?: number;
    readonly input_tokens?: number;
    readonly output_tokens?: number;
    readonly cached_read_tokens?: number;
    readonly cached_write_tokens?: number;
    readonly thought_tokens?: number;
    readonly total_tokens?: number;
  };
}

export const FALLBACK_MODELS: readonly AcpDiscoveredModel[] = [
  {
    id: 'gemini-4-neon',
    name: 'Gemini 4 Neon',
    family: 'gemini-4-neon',
    defaultAcpModelId: 'gemini-4-neon-high',
    variants: [
      { id: 'low', acpModelId: 'gemini-4-neon-low', thoughtLevel: 'low' },
      { id: 'medium', acpModelId: 'gemini-4-neon-medium', thoughtLevel: 'medium' },
      { id: 'high', acpModelId: 'gemini-4-neon-high', thoughtLevel: 'high' },
      { id: 'xhigh', acpModelId: 'gemini-4-neon-xhigh', thoughtLevel: 'xhigh' },
    ],
  },
  {
    id: 'gemini-4-argon',
    name: 'Gemini 4 Argon',
    family: 'gemini-4-argon',
    defaultAcpModelId: 'gemini-4-argon-medium',
    variants: [
      { id: 'low', acpModelId: 'gemini-4-argon-low', thoughtLevel: 'low' },
      { id: 'medium', acpModelId: 'gemini-4-argon-medium', thoughtLevel: 'medium' },
      { id: 'high', acpModelId: 'gemini-4-argon-high', thoughtLevel: 'high' },
    ],
  },
  {
    id: 'gemini-4-hydrogen',
    name: 'Gemini 4 Hydrogen',
    family: 'gemini-4-hydrogen',
    defaultAcpModelId: 'gemini-4-hydrogen-high',
    variants: [
      { id: 'low', acpModelId: 'gemini-4-hydrogen-low', thoughtLevel: 'low' },
      { id: 'medium', acpModelId: 'gemini-4-hydrogen-medium', thoughtLevel: 'medium' },
      { id: 'high', acpModelId: 'gemini-4-hydrogen-high', thoughtLevel: 'high' },
      { id: 'xhigh', acpModelId: 'gemini-4-hydrogen-xhigh', thoughtLevel: 'xhigh' },
    ],
  },
  {
    id: 'gemini-pro-orchestrator-neon',
    name: 'Orchestrator (Neon)',
    family: 'gemini-pro-orchestrator-neon',
    defaultAcpModelId: 'gemini-pro-orchestrator-neon',
    variants: [],
  },
  {
    id: 'gemini-pro-orchestrator-g1-pro',
    name: 'Orchestrator (Argon)',
    family: 'gemini-pro-orchestrator-g1-pro',
    defaultAcpModelId: 'gemini-pro-orchestrator-g1-pro',
    variants: [],
  },
  {
    id: 'gemini-3.8-flash',
    name: 'Gemini 3.8 Flash',
    family: 'gemini-3.8-flash',
    defaultAcpModelId: 'gemini-3.8-flash-medium',
    variants: [
      { id: 'low', acpModelId: 'gemini-3.8-flash-low', thoughtLevel: 'low' },
      { id: 'medium', acpModelId: 'gemini-3.8-flash-medium', thoughtLevel: 'medium' },
      { id: 'high', acpModelId: 'gemini-3.8-flash-high', thoughtLevel: 'high' },
    ],
  },
  {
    id: 'claude-opus-5-5',
    name: 'Claude Opus 5.5',
    family: 'claude-opus-5-5',
    defaultAcpModelId: 'claude-opus-5-5-medium',
    variants: [
      { id: 'low', acpModelId: 'claude-opus-5-5-low', thoughtLevel: 'low' },
      { id: 'medium', acpModelId: 'claude-opus-5-5-medium', thoughtLevel: 'medium' },
      { id: 'high', acpModelId: 'claude-opus-5-5-high', thoughtLevel: 'high' },
    ],
  },
  {
    id: 'claude-sonnet-5-5',
    name: 'Claude Sonnet 5.5',
    family: 'claude-sonnet-5-5',
    defaultAcpModelId: 'claude-sonnet-5-5-medium',
    variants: [
      { id: 'low', acpModelId: 'claude-sonnet-5-5-low', thoughtLevel: 'low' },
      { id: 'medium', acpModelId: 'claude-sonnet-5-5-medium', thoughtLevel: 'medium' },
      { id: 'high', acpModelId: 'claude-sonnet-5-5-high', thoughtLevel: 'high' },
    ],
  },
  {
    id: 'gpt-oss-120b-medium',
    name: 'GPT-OSS 120B (Medium)',
    family: 'gpt-oss-120b-medium',
    defaultAcpModelId: 'gpt-oss-120b-medium',
    variants: [],
  },
];

function cleanDisplayName(raw: string | undefined, fallback: string): string {
  return (raw ?? fallback).replace(/\s*\(ACP\)\s*$/i, '').trim() || fallback;
}

function extractThoughtLevelOptions(configOptions: unknown): readonly string[] {
  if (!Array.isArray(configOptions)) return [];
  const thoughtOpt = configOptions.find((c: any) => c?.id === 'thought_level' || c?.category === 'thought_level');
  if (!Array.isArray(thoughtOpt?.options)) return [];
  return thoughtOpt.options.map((o: any) => String(o?.value ?? '').trim()).filter((v: string) => v.length > 0);
}

export function buildModelCatalog(
  sessionResult: any,
  perModelThoughtLevels?: ReadonlyMap<string, readonly string[]>,
): readonly AcpDiscoveredModel[] {
  const availableModels: Array<{ modelId: string; name?: string }> = sessionResult?.models?.availableModels ?? [];
  const configOptions: Array<any> = sessionResult?.configOptions ?? [];
  const modelOpt = configOptions.find((c) => c?.id === 'model');
  const thoughtOpt = configOptions.find((c) => c?.id === 'thought_level');
  const thoughtOrder: string[] = Array.isArray(thoughtOpt?.options)
    ? thoughtOpt.options.map((o: any) => String(o.value))
    : ['low', 'medium', 'high', 'xhigh'];

  const baseList: Array<{ value: string; name: string }> = Array.isArray(modelOpt?.options)
    ? modelOpt.options.map((o: any) => ({ value: String(o.value), name: String(o.name ?? o.value) }))
    : [];

  if (baseList.length === 0 && availableModels.length === 0) {
    return FALLBACK_MODELS;
  }

  if (baseList.length === 0) {
    return availableModels.map((m) => ({
      id: m.modelId,
      name: cleanDisplayName(m.name, m.modelId),
      family: m.modelId,
      defaultAcpModelId: m.modelId,
      variants: [],
    }));
  }

  const availIds = new Set(availableModels.map((m) => m.modelId));
  const baseIds = new Set(baseList.map((b) => b.value));
  const matchedAvailIds = new Set<string>();

  const catalog: AcpDiscoveredModel[] = baseList.map((base) => {
    const variants: Array<{
      id: string;
      acpModelId: string;
      thoughtLevel?: string;
      configOptionOnly?: boolean;
    }> = [];
    if (availIds.has(base.value)) {
      matchedAvailIds.add(base.value);
    }

    for (const level of thoughtOrder) {
      const candidate = `${base.value}-${level}`;
      if (availIds.has(candidate) && !baseIds.has(candidate)) {
        variants.push({ id: level, acpModelId: candidate, thoughtLevel: level });
        matchedAvailIds.add(candidate);
      }
    }

    const prefix = `${base.value}-`;
    for (const m of availableModels) {
      if (!m.modelId.startsWith(prefix) || matchedAvailIds.has(m.modelId) || baseIds.has(m.modelId)) {
        continue;
      }
      const suffix = m.modelId.slice(prefix.length);
      if (!suffix) continue;
      variants.push({ id: suffix, acpModelId: m.modelId, thoughtLevel: suffix });
      matchedAvailIds.add(m.modelId);
    }

    // Only attach config-option variants when a per-model probe explicitly
    // confirmed `thought_level` choices for this specific model. The initial
    // `session/new` `configOptions` only describe the default active model
    // (e.g. Gemini 4 Neon) — models such as Orchestrator drop `thought_level`
    // once selected and reject it with ACP -32602.
    const probedLevels = perModelThoughtLevels?.get(base.value);
    if (variants.length === 0 && probedLevels && probedLevels.length > 0) {
      for (const level of probedLevels) {
        variants.push({
          id: level,
          acpModelId: base.value,
          thoughtLevel: level,
          configOptionOnly: true,
        });
      }
    }

    const defaultAcpModelId = availIds.has(base.value)
      ? base.value
      : (variants.find((v) => v.id === 'medium')?.acpModelId ??
        variants.find((v) => v.id === 'high')?.acpModelId ??
        variants[0]?.acpModelId ??
        base.value);

    return {
      id: base.value,
      name: cleanDisplayName(base.name, base.value),
      family: base.value,
      variants,
      defaultAcpModelId,
    };
  });

  for (const m of availableModels) {
    if (matchedAvailIds.has(m.modelId) || baseIds.has(m.modelId)) continue;
    catalog.push({
      id: m.modelId,
      name: cleanDisplayName(m.name, m.modelId),
      family: m.modelId,
      defaultAcpModelId: m.modelId,
      variants: [],
    });
  }

  return catalog;
}

export function resolveAcpModelTarget(
  models: readonly AcpDiscoveredModel[],
  baseModelId: string,
  variant?: string,
): { acpModelId: string; baseModelId: string; thoughtLevel?: string } {
  const found = models.find((m) => m.id === baseModelId);
  if (!found) {
    return {
      baseModelId,
      acpModelId: variant ? `${baseModelId}-${variant}` : baseModelId,
      thoughtLevel: variant || undefined,
    };
  }
  if (variant) {
    const matched = found.variants.find((v) => v.id === variant);
    if (matched) {
      return {
        baseModelId: found.id,
        acpModelId: matched.acpModelId,
        thoughtLevel: matched.thoughtLevel,
      };
    }
  }
  return {
    baseModelId: found.id,
    acpModelId: found.defaultAcpModelId,
    // Config-option variants share the base acpModelId, so a plain (no
    // variant) selection must not inherit their effort; only per-effort
    // model ids define a default thought level.
    thoughtLevel: found.variants.find((v) => v.acpModelId === found.defaultAcpModelId && !v.configOptionOnly)
      ?.thoughtLevel,
  };
}

export type AcpProcessRecordEvent =
  | {
      readonly type: 'spawn';
      readonly pid?: number;
      readonly binary: string;
      readonly args: readonly string[];
      readonly cwd: string;
    }
  | { readonly type: 'frame'; readonly direction: 'in' | 'out'; readonly message: unknown }
  | { readonly type: 'stderr'; readonly line: string };

export interface AcpProcessOptions {
  readonly cwd: string;
  readonly binaryPath?: string;
  readonly extraDirs?: readonly string[];
  readonly dangerouslySkipPermissions?: boolean;
  readonly onUpdate?: (sessionId: string, update: AcpSessionUpdate) => void;
  readonly onPermissionRequest?: (params: AcpPermissionRequestParams) => Promise<AcpPermissionOutcome>;
  /** Answers form elicitations such as `ask_question`. Without it, forms are declined. */
  readonly onElicitation?: (params: AcpElicitationRequestParams) => Promise<AcpElicitationResponse>;
  readonly onExit?: (code: number | null, signal: NodeJS.Signals | null, stderrTail: string) => void;
  readonly onLog?: (level: 'warn' | 'debug', message: string, meta?: Record<string, unknown>) => void;
  /** Opt-in ACP traffic recorder (spawn, JSON-RPC frames, stderr). */
  readonly onRecord?: (event: AcpProcessRecordEvent) => void;
}

interface PendingRpc {
  readonly resolve: (value: any) => void;
  readonly reject: (reason?: any) => void;
  readonly timer?: ReturnType<typeof setTimeout>;
  readonly signal?: AbortSignal;
  readonly onAbort?: () => void;
}

const MAX_STDOUT_BUFFER_BYTES = 16 * 1024 * 1024;

const MAX_STDERR_LINES = 200;

export type AcpAuthMethodId = 'oauth-personal' | 'oauth-business' | 'gemini-api-key' | 'agent-platform';

const KNOWN_AUTH_METHODS: readonly string[] = ['oauth-personal', 'oauth-business', 'gemini-api-key', 'agent-platform'];

/**
 * Resolves which ACP auth method to use.
 * Explicit `ANTIGRAVITY_ACP_AUTH_METHOD` wins; otherwise `GEMINI_API_KEY`
 * selects `gemini-api-key`; otherwise thin consumer default `oauth-personal`.
 */
export function resolveAcpAuthMethod(env: NodeJS.ProcessEnv = process.env): AcpAuthMethodId {
  const override = env.ANTIGRAVITY_ACP_AUTH_METHOD?.trim();
  if (override && (KNOWN_AUTH_METHODS as readonly string[]).includes(override)) {
    return override as AcpAuthMethodId;
  }
  if (env.GEMINI_API_KEY?.trim()) return 'gemini-api-key';
  return 'oauth-personal';
}

export interface AcpAuthenticateParams {
  readonly methodId?: string;
  readonly apiKey?: string;
}

const OAUTH_COLLIDING_ENV_KEYS = ['GEMINI_API_KEY', 'GOOGLE_API_KEY', 'GOOGLE_APPLICATION_CREDENTIALS'] as const;
const SSH_ENV_KEYS = ['SSH_CONNECTION', 'SSH_CLIENT', 'SSH_TTY'] as const;

function deleteEnvKeys(
  env: Record<string, string | undefined>,
  keys: readonly string[],
  platform: NodeJS.Platform,
): void {
  if (platform === 'win32') {
    const doomed = new Set(keys.map((k) => k.toLowerCase()));
    for (const key of Object.keys(env)) {
      if (doomed.has(key.toLowerCase())) delete env[key];
    }
  } else {
    for (const key of keys) {
      delete env[key];
    }
  }
}

/**
 * Builds the child-process env for spawning `agy acp`.
 * Always strips ambient `SSH_CONNECTION` / `SSH_CLIENT` / `SSH_TTY` so remote
 * sessions don't alter `agy`'s TTY/browser behavior.
 * When the effective auth method is an OAuth browser flow (`oauth-personal`
 * or `oauth-business`), ambient `GEMINI_API_KEY` / `GOOGLE_API_KEY` /
 * `GOOGLE_APPLICATION_CREDENTIALS` are also scrubbed so stray keys never collide
 * with the OAuth login. Kept when `gemini-api-key` or `agent-platform` is selected.
 * On Windows the match is case-insensitive (env vars are case-insensitive
 * there); exact match everywhere else.
 */
export function buildAgySpawnEnv(
  source: NodeJS.ProcessEnv = process.env,
  platform: NodeJS.Platform = process.platform,
): Record<string, string | undefined> {
  const env: Record<string, string | undefined> = { ...source };
  deleteEnvKeys(env, SSH_ENV_KEYS, platform);
  const method = resolveAcpAuthMethod(source);
  if (method === 'oauth-personal' || method === 'oauth-business') {
    deleteEnvKeys(env, OAUTH_COLLIDING_ENV_KEYS, platform);
  }
  return env;
}

export class AcpProcess {
  private proc: ChildProcessWithoutNullStreams;
  private nextId = 1;
  private pending = new Map<number, PendingRpc>();
  private buffer = '';
  private decoder = new StringDecoder('utf8');
  private stderrDecoder = new StringDecoder('utf8');
  private stderrLines: string[] = [];
  private closed = false;
  private exitNotified = false;
  private binary: string;
  private readonly options: AcpProcessOptions;

  constructor(options: AcpProcessOptions) {
    this.options = options;
    const args = ['acp', '--stdio', '--process-per-session'];
    if (options.dangerouslySkipPermissions) {
      args.push('--dangerously-skip-permissions');
    }
    for (const dir of options.extraDirs ?? []) {
      if (dir) args.push('--add-dir', dir);
    }

    const binary = options.binaryPath ?? resolveAgyBinary();
    this.binary = binary;
    this.proc = spawn(binary, args, {
      cwd: options.cwd,
      stdio: ['pipe', 'pipe', 'pipe'],
      env: buildAgySpawnEnv(),
      detached: process.platform !== 'win32',
    });
    this.options.onRecord?.({
      type: 'spawn',
      pid: this.proc.pid,
      binary,
      args: [...args],
      cwd: options.cwd,
    });

    this.proc.stdin.on('error', (err) => {
      this.closed = true;
      this.failAllPending(err);
    });

    this.proc.stdout.on('error', () => {});

    this.proc.stderr.on('error', () => {});

    this.proc.stdout.on('data', (chunk: Buffer) => {
      this.buffer += this.decoder.write(chunk);
      if (this.buffer.length > MAX_STDOUT_BUFFER_BYTES) {
        this.buffer = '';
        this.failAllPending(
          new Error(
            `ACP stdout buffer overflow: exceeded ${MAX_STDOUT_BUFFER_BYTES} bytes; agy output too large, killing process`,
          ),
        );
        this.killImmediate();
        return;
      }
      let nl: number;
      while ((nl = this.buffer.indexOf('\n')) !== -1) {
        const line = this.buffer.slice(0, nl).trim();
        this.buffer = this.buffer.slice(nl + 1);
        if (line.length > 0) this.handleLine(line);
      }
    });

    this.proc.stderr.on('data', (chunk: Buffer) => {
      const text = this.stderrDecoder.write(chunk);
      for (const line of text.split(/\r?\n/)) {
        if (!line.trim()) continue;
        this.stderrLines.push(line);
        if (this.stderrLines.length > MAX_STDERR_LINES) this.stderrLines.shift();
        this.options.onRecord?.({ type: 'stderr', line });
      }
    });

    this.proc.on('error', (err) => {
      this.closed = true;
      if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') {
        this.failAllPending(new AgyNotFoundError(binary));
        return;
      }
      this.failAllPending(err);
    });

    this.proc.on('exit', (code, signal) => {
      this.closed = true;
      const tail = this.stderrLines.join('\n');
      this.failAllPending(
        new Error(`agy acp exited unexpectedly (code=${code}, signal=${signal})${tail ? `\n${tail}` : ''}`),
      );
      this.notifyExit(code, signal, tail);
    });

    this.proc.on('close', (code, signal) => {
      this.closed = true;
      const tail = this.stderrLines.join('\n');
      this.failAllPending(
        new Error(`agy acp exited unexpectedly (code=${code}, signal=${signal})${tail ? `\n${tail}` : ''}`),
      );
      this.notifyExit(code, signal, tail);
    });
  }

  get isClosed(): boolean {
    return this.closed;
  }

  get pid(): number | undefined {
    return this.proc.pid;
  }

  private notifyExit(code: number | null, signal: NodeJS.Signals | null, tail: string): void {
    if (this.exitNotified) return;
    this.exitNotified = true;
    this.options.onExit?.(code, signal, tail);
  }

  private signalProcess(sig: NodeJS.Signals): void {
    const pid = this.proc.pid;
    if (pid === undefined) {
      try {
        this.proc.kill(sig);
      } catch {}
      return;
    }
    if (process.platform === 'win32') {
      if (sig === 'SIGKILL') {
        try {
          execFile('taskkill', ['/PID', String(pid), '/T', '/F'], { windowsHide: true }, () => {});
          return;
        } catch {}
      }
      try {
        this.proc.kill(sig);
      } catch {}
      return;
    }
    try {
      process.kill(-pid, sig);
    } catch {
      try {
        this.proc.kill(sig);
      } catch {}
    }
  }

  private destroyStreams(): void {
    try {
      this.proc.stdin.end?.();
    } catch {}
    for (const stream of [this.proc.stdin, this.proc.stdout, this.proc.stderr] as const) {
      try {
        (stream as unknown as { destroy?: () => void }).destroy?.();
      } catch {}
    }
  }

  private failAllPending(err: Error): void {
    for (const [id, entry] of this.pending) {
      if (entry.timer) clearTimeout(entry.timer);
      if (entry.signal && entry.onAbort) {
        try {
          entry.signal.removeEventListener('abort', entry.onAbort);
        } catch {}
      }
      this.pending.delete(id);
      entry.reject(err);
    }
  }

  private handleLine(line: string): void {
    let msg: any;
    try {
      msg = JSON.parse(line);
    } catch {
      this.options.onLog?.('warn', 'Ignoring malformed ACP JSON line', {
        line: line.slice(0, 500),
      });
      this.options.onRecord?.({ type: 'frame', direction: 'in', message: { malformed: line.slice(0, 500) } });
      return;
    }
    this.options.onRecord?.({ type: 'frame', direction: 'in', message: msg });

    // Response to an outbound request
    if (msg.id !== undefined && msg.method === undefined) {
      const entry = this.pending.get(Number(msg.id));
      if (!entry) {
        this.options.onLog?.('debug', 'Ignoring late ACP response for removed request', {
          id: msg.id,
        });
        return;
      }
      if (entry.timer) clearTimeout(entry.timer);
      if (entry.signal && entry.onAbort) {
        try {
          entry.signal.removeEventListener('abort', entry.onAbort);
        } catch {}
      }
      this.pending.delete(Number(msg.id));
      if (msg.error) {
        const err = new Error(
          typeof msg.error.message === 'string'
            ? `${msg.error.message}${msg.error.code !== undefined ? ` (ACP code ${msg.error.code})` : ''}`
            : JSON.stringify(msg.error),
        );
        (err as any).acpCode = msg.error.code;
        (err as any).acpData = msg.error.data;
        entry.reject(err);
      } else {
        entry.resolve(msg.result);
      }
      return;
    }

    // Server -> Client request (e.g. session/request_permission)
    if (msg.id !== undefined && typeof msg.method === 'string') {
      void this.handleServerRequest(msg.id, msg.method, msg.params);
      return;
    }

    // Notification
    if (msg.method === 'session/update' && msg.params?.update) {
      const sid = String(msg.params.sessionId ?? '');
      this.options.onUpdate?.(sid, msg.params.update as AcpSessionUpdate);
    }
  }

  private async handleServerRequest(id: number | string, method: string, params: any): Promise<void> {
    if (method === 'session/request_permission') {
      try {
        const outcome: AcpPermissionOutcome = this.options.onPermissionRequest
          ? await this.options.onPermissionRequest(params as AcpPermissionRequestParams)
          : await this.fallbackAutoSelect(params);
        this.write({ jsonrpc: '2.0', id, result: { outcome } });
      } catch (err) {
        this.options.onLog?.('warn', 'onPermissionRequest failed; auto-cancelling', {
          error: err instanceof Error ? err.message : String(err),
        });
        this.write({
          jsonrpc: '2.0',
          id,
          result: { outcome: { outcome: 'cancelled' } },
        });
      }
      return;
    }

    if (method === 'elicitation/create') {
      let result: AcpElicitationResponse;
      try {
        result = this.options.onElicitation
          ? await this.options.onElicitation((params ?? {}) as AcpElicitationRequestParams)
          : { action: 'decline' };
      } catch (err) {
        this.options.onLog?.('warn', 'onElicitation failed; cancelling', {
          error: err instanceof Error ? err.message : String(err),
        });
        result = { action: 'cancel' };
      }
      this.write({ jsonrpc: '2.0', id, result });
      return;
    }

    this.write({
      jsonrpc: '2.0',
      id,
      error: { code: -32601, message: `Unsupported client method: ${method}` },
    });
  }

  private async fallbackAutoSelect(params: AcpPermissionRequestParams): Promise<AcpPermissionOutcome> {
    const opts = params?.options ?? [];
    const allow = opts.find((o) => {
      const kind = (o.kind ?? '').toLowerCase();
      const optionId = (o.optionId ?? '').toLowerCase();
      return kind.includes('allow') || optionId.includes('allow') || optionId.includes('approve');
    });
    if (allow) return { outcome: 'selected', optionId: allow.optionId };
    if (opts[0]) return { outcome: 'selected', optionId: opts[0].optionId };
    return { outcome: 'cancelled' };
  }

  private write(payload: unknown): boolean {
    if (
      this.closed ||
      this.proc.exitCode !== null ||
      this.proc.signalCode !== null ||
      !this.proc.stdin.writable ||
      (this.proc.stdin as unknown as { destroyed?: boolean }).destroyed
    ) {
      return false;
    }
    this.options.onRecord?.({ type: 'frame', direction: 'out', message: payload });
    try {
      let ok = true;
      this.proc.stdin.write(`${JSON.stringify(payload)}\n`, (err) => {
        if (err) ok = false;
      });
      return ok;
    } catch {
      return false;
    }
  }

  request<T = any>(method: string, params: unknown, timeoutMs?: number, signal?: AbortSignal): Promise<T> {
    if (this.closed) {
      return Promise.reject(new Error(`Cannot call ${method}: agy acp process is closed`));
    }
    if (signal?.aborted) {
      return Promise.reject((signal.reason as Error | undefined) ?? new Error(`ACP request ${method} aborted`));
    }
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      let timer: ReturnType<typeof setTimeout> | undefined;
      const onAbort = () => {
        if (this.pending.has(id)) {
          if (timer) clearTimeout(timer);
          this.pending.delete(id);
          try {
            signal?.removeEventListener('abort', onAbort);
          } catch {}
          reject((signal?.reason as Error | undefined) ?? new Error(`ACP request ${method} aborted`));
        }
      };
      const cleanup = () => {
        if (timer) clearTimeout(timer);
        if (signal && onAbort) {
          try {
            signal.removeEventListener('abort', onAbort);
          } catch {}
        }
      };
      timer =
        timeoutMs && timeoutMs > 0
          ? setTimeout(() => {
              this.pending.delete(id);
              try {
                signal?.removeEventListener('abort', onAbort);
              } catch {}
              const err = new Error(`ACP request ${method} timed out after ${timeoutMs}ms`);
              (err as any).acpTimeout = true;
              reject(err);
            }, timeoutMs)
          : undefined;
      this.pending.set(id, { resolve, reject, timer, signal, onAbort });
      if (signal) {
        try {
          signal.addEventListener('abort', onAbort, { once: true });
        } catch {}
      }
      const ok = this.write({ jsonrpc: '2.0', id, method, params });
      if (!ok) {
        cleanup();
        this.pending.delete(id);
        if (this.proc.pid === undefined) {
          reject(new AgyNotFoundError(this.binary));
        } else {
          reject(new Error(`Cannot write ${method}: agy acp pipe is closed`));
        }
      }
    });
  }

  notify(method: string, params: unknown): void {
    this.write({ jsonrpc: '2.0', method, params });
  }

  initialize(): Promise<any> {
    return this.request(
      'initialize',
      {
        protocolVersion: 1,
        // Form elicitation makes agy send `ask_question` as `elicitation/create`,
        // which supports multiple questions, multi-select and typed answers.
        clientCapabilities: { elicitation: { form: {} } },
        clientInfo: { name: 'acp-bridge', version: '0.2.2' },
      },
      15_000,
    );
  }

  newSession(params: { readonly cwd: string; readonly mcpServers?: readonly AcpMcpServerHttp[] }): Promise<any> {
    const payload: any = {
      cwd: params.cwd,
      mcpServers: params.mcpServers ? [...params.mcpServers] : [],
    };
    return this.request('session/new', payload, 30_000);
  }

  resumeSession(params: {
    readonly sessionId: string;
    readonly cwd: string;
    readonly mcpServers?: readonly AcpMcpServerHttp[];
  }): Promise<any> {
    const payload: any = {
      sessionId: params.sessionId,
      cwd: params.cwd,
      mcpServers: params.mcpServers ? [...params.mcpServers] : [],
    };
    return this.request('session/resume', payload, 20_000);
  }

  setModel(sessionId: string, modelId: string): Promise<any> {
    return this.request('session/set_model', { sessionId, modelId }, 10_000);
  }

  setMode(sessionId: string, modeId: string): Promise<any> {
    return this.request('session/set_mode', { sessionId, modeId }, 10_000);
  }

  setConfigOption(sessionId: string, configId: string, value: string): Promise<any> {
    return this.request('session/set_config_option', { sessionId, configId, value }, 10_000);
  }

  /**
   * Explicit ACP authentication against the local `agy acp` server.
   * Uses the official `authenticate` method with `{ methodId }`:
   * explicit `ANTIGRAVITY_ACP_AUTH_METHOD` wins, else `GEMINI_API_KEY`
   * selects `gemini-api-key`, else thin consumer default `oauth-personal`.
   * Benign already-authenticated errors resolve `undefined` so cached/env
   * auth keeps working seamlessly. Unknown servers resolve `undefined`.
   */
  async authenticate(params?: AcpAuthenticateParams): Promise<any | undefined> {
    const rawMethod = params?.methodId;
    const methodId =
      rawMethod && (KNOWN_AUTH_METHODS as readonly string[]).includes(rawMethod) ? rawMethod : resolveAcpAuthMethod();
    if (methodId === 'gemini-api-key' && !process.env.GEMINI_API_KEY?.trim() && !params?.apiKey?.trim()) {
      throw new Error(
        'ACP auth method "gemini-api-key" requires GEMINI_API_KEY to be set (or pass apiKey). Set GEMINI_API_KEY or choose another method via ANTIGRAVITY_ACP_AUTH_METHOD (oauth-personal | oauth-business | gemini-api-key | agent-platform).',
      );
    }
    const payload: any = { methodId };
    if (params?.apiKey) {
      payload._meta = { apiKey: params.apiKey };
    }
    try {
      return await this.request('authenticate', payload, 10_000);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (/Method not found|Unsupported client method|-32601/.test(msg)) return undefined;
      if (/already (authenticated|logged in|signed in)/i.test(msg)) return undefined;
      throw err;
    }
  }

  prompt(
    sessionId: string,
    prompt: readonly AcpContentBlock[],
    options?: { readonly signal?: AbortSignal; readonly timeoutMs?: number },
  ): Promise<AcpPromptResult> {
    return this.request('session/prompt', { sessionId, prompt }, options?.timeoutMs ?? 0, options?.signal);
  }

  notifyCancel(sessionId: string): void {
    this.notify('session/cancel', { sessionId });
  }

  cancel(sessionId: string): Promise<boolean> {
    const ok = this.write({ jsonrpc: '2.0', method: 'session/cancel', params: { sessionId } });
    return Promise.resolve(ok);
  }

  killImmediate(): void {
    if (this.proc.exitCode !== null || this.proc.signalCode !== null) {
      this.closed = true;
      this.failAllPending(new Error('AcpProcess halted immediately'));
      this.destroyStreams();
      return;
    }
    if (this.closed) return;
    this.closed = true;
    this.failAllPending(new Error('AcpProcess halted immediately'));
    this.signalProcess('SIGTERM');
    const timer = setTimeout(() => {
      this.signalProcess('SIGKILL');
    }, 500);
    timer.unref?.();
    this.proc.once('exit', () => {
      clearTimeout(timer);
      this.destroyStreams();
    });
  }

  closeSession(sessionId: string): Promise<any> {
    return this.request('session/close', { sessionId }, 5_000).catch(() => undefined);
  }

  async dispose(): Promise<void> {
    if (this.proc.exitCode !== null || this.proc.signalCode !== null) {
      this.closed = true;
      this.failAllPending(new Error('AcpProcess disposed'));
      this.destroyStreams();
      return;
    }
    if (this.closed) return;
    this.closed = true;
    this.failAllPending(new Error('AcpProcess disposed'));
    try {
      this.proc.stdin.end();
    } catch {}
    this.signalProcess('SIGTERM');
    await new Promise<void>((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        this.destroyStreams();
        resolve();
      };
      const timer = setTimeout(() => {
        this.signalProcess('SIGKILL');
        done();
      }, 1_500);
      timer.unref?.();
      this.proc.once('exit', done);
      this.proc.once('close', done as (...args: any[]) => void);
    });
  }
}

export async function discoverAcpModels(
  cwd: string,
  options?: { readonly binaryPath?: string },
): Promise<readonly AcpDiscoveredModel[]> {
  const proc = new AcpProcess({ cwd, binaryPath: options?.binaryPath });
  try {
    await proc.initialize();
    const sess = await proc.newSession({ cwd, mcpServers: [] });
    let catalog = buildModelCatalog(sess);
    const sid = sess?.sessionId ? String(sess.sessionId) : undefined;
    if (sid) {
      const modelsWithoutSuffixVariants = catalog.filter((m) => m.variants.length === 0);
      if (modelsWithoutSuffixVariants.length > 0) {
        const perModelThoughtLevels = new Map<string, readonly string[]>();
        for (const model of modelsWithoutSuffixVariants) {
          try {
            const res = await proc.setConfigOption(sid, 'model', model.id);
            const levels = extractThoughtLevelOptions(res?.configOptions);
            if (levels.length > 0) {
              perModelThoughtLevels.set(model.id, levels);
            }
          } catch {
            // Ignore per-model probe failures; keep model with no synthetic variants.
          }
        }
        if (perModelThoughtLevels.size > 0) {
          catalog = buildModelCatalog(sess, perModelThoughtLevels);
        }
      }
      await proc.closeSession(sid);
    }
    return catalog;
  } finally {
    await proc.dispose();
  }
}

export interface AgyLoginProcessLike {
  readonly stdin: NodeJS.WritableStream | null;
  readonly stdout: NodeJS.ReadableStream | null;
  readonly stderr: NodeJS.ReadableStream | null;
  readonly exitCode: number | null;
  readonly signalCode: NodeJS.Signals | null;
  readonly killed: boolean;
  kill(signal?: NodeJS.Signals | number): boolean;
  once(event: 'error', listener: (err: Error) => void): this;
  once(event: 'exit', listener: (code: number | null, signal: NodeJS.Signals | null) => void): this;
  off(event: 'error', listener: (err: Error) => void): this;
  off(event: 'exit', listener: (code: number | null, signal: NodeJS.Signals | null) => void): this;
}

export type AgyLoginSpawnFn = (
  command: string,
  args: readonly string[],
  options: {
    readonly stdio: ['pipe', 'pipe', 'pipe'];
    readonly env: Record<string, string | undefined>;
  },
) => AgyLoginProcessLike;

export interface StartAgyLoginOptions {
  readonly binaryPath?: string;
  readonly env?: NodeJS.ProcessEnv;
  readonly spawnFn?: AgyLoginSpawnFn;
  readonly urlTimeoutMs?: number;
  readonly callbackTimeoutMs?: number;
  readonly abandonTimeoutMs?: number;
}

export interface AgyLoginHandle {
  readonly url: string;
  readonly submit: (code: string) => Promise<void>;
  readonly cancel: () => void;
}

const GOOGLE_OAUTH_URL_RE = /https:\/\/accounts\.google\.com\/\S+(?=\s)/;

/**
 * Starts an official `agy acp --login` flow, waits for the Google OAuth URL,
 * and returns a handle to submit the authorization code/callback URL or cancel.
 */
export async function startAgyLogin(options: StartAgyLoginOptions = {}): Promise<AgyLoginHandle> {
  const binary = options.binaryPath ?? resolveAgyBinary();
  const urlTimeoutMs = options.urlTimeoutMs ?? 15_000;
  const callbackTimeoutMs = options.callbackTimeoutMs ?? 60_000;
  const abandonTimeoutMs = options.abandonTimeoutMs ?? 5 * 60_000;
  const spawnEnv = buildAgySpawnEnv({
    ...(options.env ?? process.env),
    ANTIGRAVITY_ACP_AUTH_METHOD: 'oauth-personal',
  });
  const spawner: AgyLoginSpawnFn =
    options.spawnFn ??
    ((cmd, args, opts) =>
      spawn(cmd, [...args], {
        stdio: opts.stdio,
        env: opts.env,
      }));

  const child = spawner(binary, ['acp', '--login'], {
    stdio: ['pipe', 'pipe', 'pipe'],
    env: spawnEnv,
  });

  const killChild = () => {
    if (!child.killed && child.exitCode === null && child.signalCode === null) {
      try {
        child.kill();
      } catch {}
    }
  };

  let output = '';
  const url = await new Promise<string>((resolve, reject) => {
    let settled = false;
    const cleanup = () => {
      clearTimeout(timer);
      child.stdout?.off('data', onChunk);
      child.stderr?.off('data', onChunk);
      child.off('error', onError);
      child.off('exit', onExit);
    };
    const onChunk = (chunk: Buffer | string) => {
      if (settled) return;
      output += typeof chunk === 'string' ? chunk : chunk.toString('utf8');
      const match = GOOGLE_OAUTH_URL_RE.exec(output);
      if (match) {
        settled = true;
        cleanup();
        resolve(match[0]);
      }
    };
    const onError = (err: Error) => {
      if (settled) return;
      settled = true;
      cleanup();
      if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') {
        reject(new AgyNotFoundError(binary));
        return;
      }
      reject(err);
    };
    const onExit = (code: number | null) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error(`agy acp --login exited (${code}) before URL: ${output.trim()}`));
    };
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      cleanup();
      killChild();
      reject(new Error(`Timed out waiting for agy login URL. Output: ${output.trim()}`));
    }, urlTimeoutMs);
    timer.unref?.();

    child.stdout?.on('data', onChunk);
    child.stderr?.on('data', onChunk);
    child.once('error', onError);
    child.once('exit', onExit);
  });

  const abandonTimer = setTimeout(() => {
    killChild();
  }, abandonTimeoutMs);
  abandonTimer.unref?.();

  const cancel = () => {
    clearTimeout(abandonTimer);
    killChild();
  };

  const submit = async (code: string): Promise<void> => {
    clearTimeout(abandonTimer);
    const trimmed = code.trim();
    if (!trimmed) {
      throw new Error('Authorization code or callback URL cannot be empty.');
    }
    if (child.exitCode !== null || child.signalCode !== null) {
      throw new Error(`agy acp --login process already exited (code=${child.exitCode}, signal=${child.signalCode})`);
    }

    let tail = '';
    const collect = (c: Buffer | string) => {
      tail += typeof c === 'string' ? c : c.toString('utf8');
    };
    child.stdout?.on('data', collect);
    child.stderr?.on('data', collect);

    await new Promise<void>((resolve, reject) => {
      let settled = false;
      const cleanup = () => {
        clearTimeout(timer);
        child.stdout?.off('data', collect);
        child.stderr?.off('data', collect);
        child.off('error', onError);
        child.off('exit', onExit);
        child.stdin?.off('error', onError);
      };
      const onError = (err: Error) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(err);
      };
      const onExit = (exitCode: number | null) => {
        if (settled) return;
        settled = true;
        cleanup();
        if (exitCode === 0) resolve();
        else reject(new Error(tail.trim() || `agy acp --login exited with code ${exitCode}`));
      };
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        cleanup();
        killChild();
        reject(new Error(`Timed out waiting for agy acp --login to complete. Output: ${tail.trim()}`));
      }, callbackTimeoutMs);
      timer.unref?.();

      child.once('error', onError);
      child.once('exit', onExit);
      child.stdin?.once('error', onError);
      child.stdin?.write(`${trimmed}\n`);
      child.stdin?.end();
    });
  };

  return { url, submit, cancel };
}
