import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3FinishReason,
  LanguageModelV3StreamPart,
  LanguageModelV3Usage,
} from '@ai-sdk/provider';
import type { Plugin } from '@opencode/plugin/effect';
import { Effect } from 'effect';
import {
  AcpProcess,
  AgyNotFoundError,
  FALLBACK_MODELS,
  buildModelCatalog,
  discoverAcpModels,
  resolveAcpModelTarget,
  type AcpDiscoveredModel,
  type AcpElicitationRequestParams,
  type AcpElicitationResponse,
  type AcpPermissionOutcome,
  type AcpPermissionRequestParams,
  type AcpProcessOptions,
  type AcpProcessRecordEvent,
  type AcpPromptResult,
  type AcpSessionUpdate,
} from './acp-client.js';
import { createAcpRecorder, type AcpRecorder } from './acp-record.js';
import {
  ACP_PROVIDER_ID,
  API_ERROR_ABORT_PATTERN,
  buildTextOnlyHandoffPromptBlocks,
  buildThinAcpPromptBlocks,
  extractToolResultsFromPrompt,
  hasUnseenNonAcpAssistantHistory,
  isApiErrorChunk,
  isSyntheticRestartAfterError,
} from './history-sanitizer.js';
import { McpRelayServer, type McpCallToolResult, type McpToolDescriptor } from './mcp-relay.js';
import {
  isNativeSubagentUpdate,
  readNativeSubagentTranscript,
  resolveNativeSubagent,
  type NativeSubagentLaunch,
  type NativeTranscriptEntry,
} from './native-subagents.js';
import {
  formatNativeToolResult,
  mergeNativeToolCall,
  normalizeNativeToolCall,
  resolveShellToolName,
  type NormalizedNativeToolCall,
} from './native-tools.js';
import { elicitationToQuestions, parseQuestionToolAnswers, type OpenCodeQuestion } from './question-bridge.js';

/** OpenCode's built-in tool that asks the user questions. */
const OPENCODE_QUESTION_TOOL = 'question';

export type AcpMode = 'auto' | 'accept-edits' | 'default' | 'plan';

class PluginDisposedError extends Error {
  constructor() {
    super('Antigravity ACP plugin instance was disposed');
    this.name = 'PluginDisposedError';
  }
}

/**
 * Thrown when an in-flight `ensureAcpSession` start is invalidated by a
 * concurrent `setCodeMode()` / `resetSession()` (mode flip or generation bump).
 * The stale proc is disposed without being installed; the caller retries once
 * with the current mode.
 */
class StaleAcpStartError extends Error {
  constructor() {
    super('ACP session start superseded by a mode change; retrying');
    this.name = 'StaleAcpStartError';
  }
}

const NATIVE_SHADOWED_TOOLS = new Set([
  'read',
  'write',
  'edit',
  'multiedit',
  'apply_patch',
  'bash',
  'shell',
  'grep',
  'glob',
  'ls',
  'list',
  // agy's own ask_question is bridged to this tool, so don't offer it twice.
  OPENCODE_QUESTION_TOOL,
]);

export interface SessionContextSnapshot {
  readonly systemText: string;
  readonly agent: string;
  readonly toolSignature: string;
  readonly tools: Record<string, { readonly description: string; readonly input: any }>;
  readonly mcpSafeToOriginal: Map<string, string>;
  readonly mcpDescriptors: McpToolDescriptor[];
}

export interface SessionPublicState {
  readonly sessionID: string;
  readonly mode: AcpMode;
  readonly codeModeEnabled: boolean;
  readonly starting: boolean;
  readonly acpSessionId: string | null;
  readonly connected: boolean;
  readonly busy: boolean;
  readonly modelCount: number;
  readonly relayedToolCount: number;
  readonly lastError: string | null;
  readonly cooldownUntil: number | null;
}

interface PendingMcpCall {
  readonly toolCallId: string;
  readonly mcpName: string;
  readonly openCodeToolName: string;
  readonly args: unknown;
  emittedToOpenCode: boolean;
  resolved: boolean;
  readonly resolve: (res: McpCallToolResult) => void;
  abortCleanup?: () => void;
  /** agy's own pending ask_question call, closed when the question is shown. */
  readonly nativeToolCallId?: string;
  /**
   * Question relayed to OpenCode while agy's own ask_question call could not
   * be identified: flush even if other native tools are still open, so the
   * user is actually asked instead of the turn hanging.
   */
  readonly bypassNativeTools?: boolean;
}

interface ActiveTurn {
  controller?: ReadableStreamDefaultController<LanguageModelV3StreamPart>;
  controllerCleanup?: () => void;
  readonly bufferedParts: LanguageModelV3StreamPart[];
  openTextId?: string;
  openReasoningId?: string;
  partSeq: number;
  readonly activeNativeTools: Map<string, string>;
  /** Normalized native tool metadata/input for `read` and `bash` rendering. */
  activeNativeToolState?: Map<string, { normalized: NormalizedNativeToolCall; lastInputJson: string }>;
  /** Searchable title/name/input of native tool calls, to find agy's ask_question call. */
  nativeToolText?: Map<string, string>;
  readonly relayedUpdateIds: Set<string>;
  readonly pendingMcpCalls: Map<string, PendingMcpCall>;
  readonly dispatchedCallIds: Set<string>;
  /**
   * Native Antigravity subagent launches (`invoke_subagent` / `swarm add`).
   * Each launch gets a real OpenCode child session and a provider-executed
   * `subagent` part, so it looks and opens like a regular subagent.
   */
  nativeSubagentCalls?: Map<string, NativeSubagentCall>;
  /** Native subagent replays that outlived an early background-subagent turn detach. */
  detachedSubagentReplays?: Set<NativeSubagentReplay>;
  /** True after assistant text arrived following a native subagent launch in the current stream. */
  sawTextAfterSubagentLaunch?: boolean;
  /** Debounce timer that finishes Turn 1 once the parent pauses waiting on a background subagent. */
  backgroundDetachTimer?: ReturnType<typeof setTimeout>;
  /** True while Turn 1 closed early and `proc.prompt` is still waiting for the subagent's wakeup. */
  detachedForBackgroundSubagent?: boolean;
  finalized?: boolean;
  flushTimer?: ReturnType<typeof setTimeout>;
  promptSettled: boolean;
  abortedOnApiError?: boolean;
  /** Count of agent text chunks emitted this turn (breaker diagnostics). */
  textChunks?: number;
  promptResult?: AcpPromptResult;
  promptError?: Error;
}

interface NativeSubagentTask {
  readonly role: string;
  readonly prompt: string;
  /** Stable OpenCode tool-call id for the provider-executed `subagent` part. */
  readonly toolCallId: string;
  childSessionID?: string;
  replay?: NativeSubagentReplay;
  emitted: boolean;
  completed: boolean;
  startedAt: number;
  rawOutput?: unknown;
}

interface NativeSubagentCall {
  readonly tasks: NativeSubagentTask[];
}

interface NativeSubagentReplay {
  readonly childSessionID: string;
  readonly parentSessionID: string;
  readonly parentAcpSessionID: string;
  readonly role: string;
  readonly prompt: string;
  readonly startedAt: number;
  readonly emittedEntryIds: Set<string>;
  conversationId?: string;
  finished: boolean;
  parentTurnDone: boolean;
  parentTurnDoneAt?: number;
  task?: NativeSubagentTask;
  turn?: ActiveTurn;
}

interface BridgeSession {
  readonly sessionID: string;
  cwd: string;
  mode: AcpMode;
  codeModeEnabled: boolean;
  acpSessionId?: string;
  proc?: AcpProcess;
  lastModelId?: string;
  lastBaseModelId?: string;
  lastModeApplied?: AcpMode;
  lastError: string | null;
  lastTitleSent?: string;
  contextSnapshot?: SessionContextSnapshot;
  activeTurn?: ActiveTurn;
  startLock?: Promise<void>;
  /** Bumped by resetSession to invalidate in-flight ensureAcpSession starts. */
  startGeneration: number;
  /**
   * Settles when the latest resetSession cleanup (including runStorageRemove)
   * finishes. Joiners and stale-start retries await it before reading storage
   * or spawning, so a replacement session never resumes a half-torn-down id.
   */
  resetLock?: Promise<void>;
  /**
   * Set when a fresh `agy acp` session is installed while the OpenCode thread
   * already has prior turns (e.g. resume failed during a background warm).
   * Consumed by the next real turn, which restores context via text handoff.
   */
  pendingFreshHandoff?: boolean;
  /**
   * Settles when the latest `proc.prompt()` so a follow-up turn can wait for a
   * cancelled prompt to settle server-side before sending a new prompt on
   * the same live proc. Never rejects; cleared on settle.
   */
  settlingPrompt?: Promise<void>;
  /** Foreground reservations held by live doStream turns (excluded from idle LRU). */
  foregroundCount?: number;
  lastContextUsed?: number;
  /**
   * Signature of the MCP tool set actually served to `acpSessionId` at
   * session/new time (`agy acp` fetches `tools/list` once and caches it).
   * Compared against the live snapshot in `ensureAcpSession` so a warmed
   * empty-list session (or a mid-session tool change) forces a fresh ACP
   * session instead of reusing a stale 0-tool id.
   */
  acpToolsSignature?: string;
}

interface WarmSpare {
  proc: AcpProcess;
  cwd: string;
  holder: { owner?: BridgeSession };
}

const STORAGE_KEY_PREFIX = 'antigravity-acp:session:';
const COOLDOWN_STORAGE_KEY = 'antigravity-acp:cooldown';
// v3: drop synthetic configOptionOnly variants fabricated from the initial
// model's `thought_level` (Orchestrator models do not offer `thought_level`
// and reject it with ACP -32602). Bumping the key invalidates stale v2 caches.
const MODEL_CATALOG_STORAGE_KEY = 'antigravity-acp:model-catalog:v3';
const MODEL_CATALOG_TTL_MS = 6 * 60 * 60 * 1000;

/**
 * Upper bound on idle pre-warmed sessions. Clicking across many sessions must
 * not accumulate unbounded `agy acp` children; the LRU victim is torn down via
 * resetSession (never a session with an active turn or an in-flight start).
 */
const MAX_IDLE_WARMED_SESSIONS = 2;

export type QuotaBucket = 'claude-gpt' | 'gemini' | 'other';

type CooldownBucket = QuotaBucket | 'global';

const COOLDOWN_BUCKETS: readonly CooldownBucket[] = ['global', 'claude-gpt', 'gemini', 'other'];

/**
 * Upper bound for waiting on a previously cancelled ACP prompt to settle
 * server-side before a follow-up turn sends a new prompt on the same live
 * proc. If it hangs, the proc is torn down so the replacement starts clean.
 */
const SETTLING_PROMPT_TIMEOUT_MS = 2000;

/**
 * Quiet period after the parent emits its initial "spawned a subagent..." text
 * before Turn 1 closes so the user receives that message immediately while
 * `agy acp` keeps `session/prompt` open waiting for the background subagent.
 */
const BACKGROUND_SUBAGENT_DETACH_MS = 1_500;

/**
 * Maps a model ID to its upstream quota pool. Claude & GPT models share one
 * pool, Gemini & Orchestrator models share another, everything else is "other".
 */
export function quotaBucketForModel(modelID: string): QuotaBucket {
  const id = (modelID ?? '').toLowerCase();
  if (id.includes('claude') || id.includes('gpt')) return 'claude-gpt';
  if (id.includes('gemini') || id.includes('orchestrator')) return 'gemini';
  return 'other';
}

/**
 * Fatal/auth-level errors trip the "global" cooldown (all models blocked).
 * Everything else reaching the breaker is pool quota exhaustion.
 */
function isGlobalBreakerError(message: string): boolean {
  return /\(code 403\)|PERMISSION_DENIED/i.test(message);
}

let sharedCatalog: readonly AcpDiscoveredModel[] | undefined;
let sharedCatalogUpdatedAt = 0;
let sharedDiscoveryPromise: Promise<readonly AcpDiscoveredModel[]> | undefined;

export function resetSharedCatalogForTests(): void {
  sharedCatalog = undefined;
  sharedCatalogUpdatedAt = 0;
  sharedDiscoveryPromise = undefined;
}

function isValidCatalog(raw: unknown): raw is readonly AcpDiscoveredModel[] {
  if (!Array.isArray(raw) || raw.length === 0) return false;
  return raw.every(
    (item) =>
      item &&
      typeof item === 'object' &&
      typeof (item as any).id === 'string' &&
      typeof (item as any).name === 'string' &&
      typeof (item as any).defaultAcpModelId === 'string' &&
      Array.isArray((item as any).variants),
  );
}

/**
 * Template-compliant summary returned when OpenCode compaction is invoked on
 * an Antigravity ACP model. Includes a valid OpenCode summary heading so even
 * a direct `doStream` fallback satisfies `SUMMARY_TEMPLATE` validation without
 * triggering a retry or template-mismatch error.
 */
export const COMPACTION_DISABLED_SUMMARY =
  '## Important Context\n- OpenCode compaction is disabled for Antigravity ACP models because Antigravity manages its own context window.';

function normalizeCatalog(
  models: readonly AcpDiscoveredModel[],
  existing?: readonly AcpDiscoveredModel[],
): readonly AcpDiscoveredModel[] {
  const existingWindows = new Map<string, number>();
  if (existing) {
    for (const m of existing) {
      if (typeof m.contextWindow === 'number' && Number.isFinite(m.contextWindow) && m.contextWindow > 0) {
        existingWindows.set(m.id, Math.round(m.contextWindow));
      }
    }
  }
  return models.map((m) => {
    const ownWindow =
      typeof m.contextWindow === 'number' && Number.isFinite(m.contextWindow) && m.contextWindow > 0
        ? Math.round(m.contextWindow)
        : undefined;
    const contextWindow = ownWindow ?? existingWindows.get(m.id);
    return {
      ...m,
      family: m.family || m.id,
      ...(contextWindow !== undefined ? { contextWindow } : {}),
    };
  });
}

function catalogSignature(models: readonly AcpDiscoveredModel[]): string {
  return JSON.stringify(
    models.map((m) => [m.id, m.name, m.family, m.defaultAcpModelId, m.variants, m.contextWindow ?? null]),
  );
}

function buildUsage(raw?: AcpPromptResult['usage'], activeContextUsed?: number): LanguageModelV3Usage {
  const r = raw as (NonNullable<AcpPromptResult['usage']> & Record<string, unknown>) | undefined;
  const asNum = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);
  const rawInput = asNum(r?.inputTokens) ?? asNum(r?.input_tokens);
  const rawOutput = asNum(r?.outputTokens) ?? asNum(r?.output_tokens);
  const rawTotal = asNum(r?.totalTokens) ?? asNum(r?.total_tokens);
  const rawCacheRead =
    asNum(r?.cachedReadTokens) ??
    asNum(r?.cached_read_tokens) ??
    asNum(r?.cacheReadTokens) ??
    asNum(r?.cache_read_tokens) ??
    asNum(r?.cacheReadInputTokens) ??
    asNum(r?.cache_read_input_tokens);
  const rawCacheWrite =
    asNum(r?.cachedWriteTokens) ??
    asNum(r?.cached_write_tokens) ??
    asNum(r?.cacheWriteTokens) ??
    asNum(r?.cache_write_tokens) ??
    asNum(r?.cacheWriteInputTokens) ??
    asNum(r?.cache_write_input_tokens) ??
    asNum(r?.cacheCreationInputTokens) ??
    asNum(r?.cache_creation_input_tokens);
  const rawReasoning = asNum(r?.thoughtTokens) ?? asNum(r?.thought_tokens);
  const derivedInputFromTotal =
    rawTotal !== undefined && rawOutput !== undefined ? Math.max(0, rawTotal - rawOutput) : undefined;
  const fallbackContext =
    typeof activeContextUsed === 'number' && Number.isFinite(activeContextUsed) && activeContextUsed > 0
      ? Math.round(activeContextUsed)
      : undefined;

  // `agy acp` reports exclusive (non-cached) `inputTokens` alongside separate
  // `cachedReadTokens` / `cachedWriteTokens`, such that
  // `inputTokens + cachedReadTokens + cachedWriteTokens + outputTokens === totalTokens`.
  // Other ACP servers may report inclusive `inputTokens` (`inputTokens + outputTokens === totalTokens`).
  // Detect exclusive semantics so cached tokens are neither clamped nor subtracted twice.
  const cacheSum = Math.max(0, rawCacheRead ?? 0) + Math.max(0, rawCacheWrite ?? 0);
  let isExclusiveInput = false;
  if (rawInput !== undefined && cacheSum > 0) {
    if (derivedInputFromTotal !== undefined) {
      isExclusiveInput =
        Math.abs(rawInput + cacheSum - derivedInputFromTotal) < Math.abs(rawInput - derivedInputFromTotal);
    } else if (cacheSum > rawInput) {
      isExclusiveInput = true;
    } else if (fallbackContext !== undefined && rawOutput !== undefined) {
      const expectedInputFromContext = Math.max(0, fallbackContext - rawOutput);
      isExclusiveInput =
        Math.abs(rawInput + cacheSum - expectedInputFromContext) < Math.abs(rawInput - expectedInputFromContext);
    }
  }

  let inputTotal: number | undefined;
  let cacheRead: number | undefined;
  let cacheWrite: number | undefined;
  let noCache: number | undefined;

  if (isExclusiveInput && rawInput !== undefined) {
    cacheRead = rawCacheRead !== undefined ? Math.max(0, rawCacheRead) : undefined;
    cacheWrite = rawCacheWrite !== undefined ? Math.max(0, rawCacheWrite) : undefined;
    noCache = Math.max(0, rawInput);
    inputTotal = noCache + (cacheRead ?? 0) + (cacheWrite ?? 0);
  } else {
    inputTotal = rawInput ?? derivedInputFromTotal ?? fallbackContext;
    cacheRead =
      rawCacheRead !== undefined && inputTotal !== undefined
        ? Math.min(Math.max(0, rawCacheRead), inputTotal)
        : rawCacheRead;
    cacheWrite =
      rawCacheWrite !== undefined && inputTotal !== undefined
        ? Math.min(Math.max(0, rawCacheWrite), Math.max(0, inputTotal - (cacheRead ?? 0)))
        : rawCacheWrite;
    noCache = inputTotal !== undefined ? Math.max(0, inputTotal - (cacheRead ?? 0) - (cacheWrite ?? 0)) : undefined;
  }

  let outputTotal = rawOutput;
  let reasoning = rawReasoning;
  let text = outputTotal !== undefined ? Math.max(0, outputTotal - (reasoning ?? 0)) : undefined;

  // Reconcile `PromptResponse.usage` against `usage_update.used` when available.
  // In ACP, `usage_update.used` reports the current context window occupancy,
  // whereas `PromptResponse.usage` sums all internal LLM calls across a
  // multi-step tool turn (re-counting cached context on every tool step).
  // OpenCode computes context % and auto-compaction directly from
  // `input + cache.read + cache.write + output + reasoning`, so reporting the
  // cumulative turn sum inflates context % by N× and triggers premature compaction.
  if (fallbackContext !== undefined && (inputTotal !== undefined || outputTotal !== undefined)) {
    const rawCombined = (inputTotal ?? 0) + (outputTotal ?? 0);
    if (rawCombined > fallbackContext) {
      const scaleInputBreakdown = (targetInput: number) => {
        if (inputTotal !== undefined && inputTotal > 0) {
          const scale = targetInput / inputTotal;
          cacheRead = cacheRead !== undefined ? Math.min(targetInput, Math.round(cacheRead * scale)) : undefined;
          cacheWrite =
            cacheWrite !== undefined
              ? Math.min(Math.max(0, targetInput - (cacheRead ?? 0)), Math.round(cacheWrite * scale))
              : undefined;
          noCache = Math.max(0, targetInput - (cacheRead ?? 0) - (cacheWrite ?? 0));
        } else {
          cacheRead = undefined;
          cacheWrite = undefined;
          noCache = targetInput;
        }
        inputTotal = targetInput;
      };

      if (outputTotal === undefined || outputTotal < fallbackContext) {
        scaleInputBreakdown(fallbackContext - (outputTotal ?? 0));
      } else {
        // Rare edge case: cumulative output across many tool steps exceeds current context.
        // Scale both proportionally while keeping inputTotal >= 1 when input was present
        // so OpenCode still recognizes a measured prompt.
        const targetInput =
          inputTotal !== undefined && inputTotal > 0
            ? Math.max(1, Math.min(fallbackContext, Math.round((fallbackContext * inputTotal) / rawCombined)))
            : 0;
        const targetOutput = Math.max(0, fallbackContext - targetInput);
        scaleInputBreakdown(targetInput);
        if (outputTotal > 0 && reasoning !== undefined) {
          reasoning = Math.min(targetOutput, Math.round((reasoning * targetOutput) / outputTotal));
        }
        outputTotal = targetOutput;
        text = Math.max(0, outputTotal - (reasoning ?? 0));
      }
    } else if (rawCombined < fallbackContext) {
      const extra = fallbackContext - rawCombined;
      inputTotal = (inputTotal ?? 0) + extra;
      noCache = (noCache ?? 0) + extra;
    }
  }

  return {
    inputTokens: {
      total: inputTotal,
      noCache,
      cacheRead,
      cacheWrite,
    },
    outputTokens: {
      total: outputTotal,
      text,
      reasoning,
    },
  };
}

function sanitizeMcpToolName(name: string, used: Set<string>): string {
  let base = name.replace(/[^a-zA-Z0-9_-]/g, '_');
  if (!base) base = 'tool';
  let candidate = base;
  let n = 2;
  while (used.has(candidate)) {
    candidate = `${base}_${n++}`;
  }
  used.add(candidate);
  return candidate;
}

function enrichMcpToolDescription(toolName: string, rawDescription: string): string {
  const base = rawDescription.trim() || `OpenCode tool: ${toolName}`;
  if (toolName === 'subagent') {
    return `${base}\n\nOpenCode agents include "explore" (read-only search/review), "general", "build", and "plan". Optional \`model\` uses "<provider>/<modelID>" (run \`opencode models\` only if you need to look up an exact model ID).`;
  }
  if (toolName === 'execute') {
    return `${base}\n\nOpenCode Code Mode JavaScript runtime: call \`await tools.<namespace>.<tool>(...)\` or \`await search({ query })\` to inspect hidden MCP and workspace tool namespaces.`;
  }
  return base;
}

function buildDescriptors(
  tools: Record<string, { readonly description: string; readonly input: any }>,
  includeNativeShadowed: boolean,
): { mcpDescriptors: McpToolDescriptor[]; mcpSafeToOriginal: Map<string, string> } {
  const used = new Set<string>();
  const mcpSafeToOriginal = new Map<string, string>();
  const mcpDescriptors: McpToolDescriptor[] = [];

  for (const [toolName, info] of Object.entries(tools)) {
    if (toolName === ACP_PROVIDER_ID) continue;
    if (!includeNativeShadowed && NATIVE_SHADOWED_TOOLS.has(toolName)) continue;
    const safeName = sanitizeMcpToolName(toolName, used);
    mcpSafeToOriginal.set(safeName, toolName);
    mcpDescriptors.push({
      name: safeName,
      description: enrichMcpToolDescription(toolName, info.description || ''),
      inputSchema: info.input,
    });
  }
  return { mcpDescriptors, mcpSafeToOriginal };
}

/**
 * Signature of the MCP tool set that `agy acp` actually sees for a session
 * (`tools/list` is fetched once at session/new and cached per acpSessionId).
 * Pure ACP is a constant; Code Mode fingerprints the live snapshot so a
 * warmed empty-list session or a mid-session tool change is detectable.
 */
function acpToolsSignatureFor(s: BridgeSession): string {
  if (!s.codeModeEnabled) return 'pure';
  const snap = s.contextSnapshot;
  if (!snap) return 'code:__missing__';
  return `code:${snap.toolSignature}`;
}

function extractToolContentText(update: AcpSessionUpdate): unknown {
  if (update.rawOutput !== undefined) return update.rawOutput;
  if (Array.isArray(update.content)) {
    const texts: string[] = [];
    for (const block of update.content as any[]) {
      if (block?.type === 'text' && typeof block.text === 'string') texts.push(block.text);
      else if (block?.content?.type === 'text' && typeof block.content.text === 'string') {
        texts.push(block.content.text);
      } else {
        texts.push(JSON.stringify(block));
      }
    }
    if (texts.length > 0) return texts.join('\n');
  }
  return { status: update.status ?? 'completed', title: update.title };
}

export class SessionBridgeManager {
  readonly mcpRelay: McpRelayServer;
  private readonly ctx: Plugin.Context;
  private readonly defaultCwd: string;
  private sessions = new Map<string, BridgeSession>();
  private catalog: readonly AcpDiscoveredModel[] = FALLBACK_MODELS;
  private onStateChanged?: (sessionID: string) => void;
  private onCatalogChanged?: () => void;
  private discoverModelsFn: (cwd: string) => Promise<readonly AcpDiscoveredModel[]>;
  private createProcFn: (options: AcpProcessOptions) => AcpProcess;
  private cooldownsByBucket = new Map<CooldownBucket, { until: number; reason: string }>();
  private cooldownLoadPromise?: Promise<void> | null;
  private disposed = false;
  private activeProcs = new Set<AcpProcess>();
  private intentionallyDisposed = new WeakSet<AcpProcess>();
  private warmSpare?: WarmSpare;
  private warmSpareLock?: Promise<void>;
  /**
   * OpenCode session IDs whose proc was installed by a background warm and
   * which have not run a real turn yet (LRU order, oldest first). Bounded by
   * MAX_IDLE_WARMED_SESSIONS so clicking across sessions can't accumulate
   * unbounded idle `agy acp` children.
   */
  private warmedIdleSessions: string[] = [];
  /** Child OpenCode sessions that replay a native Antigravity subagent transcript. */
  private subagentReplays = new Map<string, NativeSubagentReplay>();
  /** Native child sessions whose background-result notices the parent should not answer twice. */
  private nativeSubagentChildren = new Set<string>();
  /** Native child conversations already assigned to a task, so siblings never double-claim. */
  private claimedSubagentConversations = new Set<string>();
  private readonly backgroundSubagentDetachMs: number;
  /** Opt-in ACP turn recorder (`ANTIGRAVITY_ACP_RECORD`); no-op when disabled. */
  private readonly recorder: AcpRecorder;

  constructor(
    ctx: Plugin.Context,
    defaultCwd: string,
    onStateChanged?: (sessionID: string) => void,
    options?: {
      readonly onCatalogChanged?: () => void;
      readonly discoverModels?: (cwd: string) => Promise<readonly AcpDiscoveredModel[]>;
      /** Injectable proc factory for tests; defaults to real `AcpProcess`. */
      readonly createProc?: (options: AcpProcessOptions) => AcpProcess;
      /** Injectable recorder for tests; defaults to env-configured recorder. */
      readonly recorder?: AcpRecorder;
      /** Quiet period before detaching Turn 1 while a background native subagent runs. */
      readonly backgroundSubagentDetachMs?: number;
    },
  ) {
    this.ctx = ctx;
    this.defaultCwd = defaultCwd;
    this.onStateChanged = onStateChanged;
    this.onCatalogChanged = options?.onCatalogChanged;
    this.discoverModelsFn = options?.discoverModels ?? ((cwd) => discoverAcpModels(cwd));
    this.createProcFn = options?.createProc ?? ((opts) => new AcpProcess(opts));
    this.backgroundSubagentDetachMs = options?.backgroundSubagentDetachMs ?? BACKGROUND_SUBAGENT_DETACH_MS;
    this.recorder = options?.recorder ?? createAcpRecorder();
    this.recorder.record('bridge.start', {
      cwd: defaultCwd,
      pid: process.pid,
      recordDirectory: this.recorder.directory,
    });
    if (sharedCatalog && sharedCatalog.length > 0) {
      this.catalog = sharedCatalog;
    }
    this.mcpRelay = new McpRelayServer({
      getTools: (sessionID) => {
        const s = this.sessions.get(sessionID);
        return s?.contextSnapshot?.mcpDescriptors ?? [];
      },
      callTool: (sessionID, toolName, args, signal) => this.handleIncomingMcpCall(sessionID, toolName, args, signal),
    });
  }

  async start(): Promise<void> {
    // Lazy: only start the loopback relay when at least one session has
    // Code Mode enabled. Pure ACP opt-out sessions never need it.
    for (const s of this.sessions.values()) {
      if (s.codeModeEnabled) {
        await this.mcpRelay.start();
        return;
      }
    }
  }

  private recordSession(s: BridgeSession | undefined, kind: string, data?: unknown): void {
    if (!this.recorder.enabled) return;
    this.recorder.record(kind, data, {
      sessionID: s?.sessionID,
      acpSessionID: s?.acpSessionId,
      pid: s?.proc?.pid,
    });
  }

  private recordProcEvent(
    event: AcpProcessRecordEvent,
    context: { sessionID?: string; acpSessionID?: string; pid?: number },
  ): void {
    if (!this.recorder.enabled) return;
    if (event.type === 'spawn') {
      this.recorder.record(
        'proc.spawn',
        { binary: event.binary, args: event.args, cwd: event.cwd },
        { ...context, pid: event.pid },
      );
      return;
    }
    if (event.type === 'frame') {
      this.recorder.record(event.direction === 'in' ? 'rpc.in' : 'rpc.out', event.message, context);
      return;
    }
    this.recorder.record('proc.stderr', { line: event.line }, context);
  }

  getModels(): readonly AcpDiscoveredModel[] {
    return this.catalog;
  }

  async loadCachedModels(): Promise<{ readonly stale: boolean; readonly changed: boolean }> {
    if (sharedCatalog && sharedCatalog.length > 0) {
      const prevSig = catalogSignature(this.catalog);
      this.catalog = sharedCatalog;
      return {
        stale: Date.now() - sharedCatalogUpdatedAt > MODEL_CATALOG_TTL_MS,
        changed: prevSig !== catalogSignature(sharedCatalog),
      };
    }

    try {
      const raw = (await Effect.runPromise(this.ctx.storage.get(MODEL_CATALOG_STORAGE_KEY))) as
        { readonly updatedAt?: unknown; readonly models?: unknown } | undefined;
      if (raw && typeof raw === 'object' && isValidCatalog(raw.models)) {
        const normalized = normalizeCatalog(raw.models);
        const updatedAt = typeof raw.updatedAt === 'number' ? raw.updatedAt : 0;
        const prevSig = catalogSignature(this.catalog);
        sharedCatalog = normalized;
        sharedCatalogUpdatedAt = updatedAt;
        this.catalog = normalized;
        return {
          stale: Date.now() - updatedAt > MODEL_CATALOG_TTL_MS,
          changed: prevSig !== catalogSignature(normalized),
        };
      }
    } catch {}

    return { stale: true, changed: false };
  }

  private async persistCatalog(models: readonly AcpDiscoveredModel[], updatedAt: number): Promise<void> {
    try {
      await Effect.runPromise(
        this.ctx.storage.set(MODEL_CATALOG_STORAGE_KEY, {
          version: 1,
          updatedAt,
          models: models as unknown as any,
        }),
      );
    } catch {}
  }

  async refreshModels(options?: {
    readonly force?: boolean;
  }): Promise<{ readonly models: readonly AcpDiscoveredModel[]; readonly changed: boolean }> {
    if (
      !options?.force &&
      sharedCatalog &&
      sharedCatalog.length > 0 &&
      Date.now() - sharedCatalogUpdatedAt <= MODEL_CATALOG_TTL_MS
    ) {
      const changed = catalogSignature(this.catalog) !== catalogSignature(sharedCatalog);
      this.catalog = sharedCatalog;
      return { models: this.catalog, changed };
    }

    if (!sharedDiscoveryPromise) {
      sharedDiscoveryPromise = (async () => {
        const discovered = await this.discoverModelsFn(this.defaultCwd);
        const normalized = normalizeCatalog(discovered, sharedCatalog ?? this.catalog);
        if (normalized.length > 0) {
          const updatedAt = Date.now();
          sharedCatalog = normalized;
          sharedCatalogUpdatedAt = updatedAt;
          await this.persistCatalog(normalized, updatedAt);
        }
        return normalized;
      })().finally(() => {
        sharedDiscoveryPromise = undefined;
      });
    }

    const normalized = await sharedDiscoveryPromise;
    if (normalized.length === 0) {
      return { models: this.catalog, changed: false };
    }

    const prevSig = catalogSignature(this.catalog);
    this.catalog = normalized;
    const changed = prevSig !== catalogSignature(normalized);
    return { models: normalized, changed };
  }

  private recordModelContextWindow(baseModelId: string | undefined, size: number): void {
    if (!baseModelId || !Number.isFinite(size) || size <= 0) return;
    const nextSize = Math.round(size);
    const idx = this.catalog.findIndex((m) => m.id === baseModelId);
    if (idx < 0) return;
    if (this.catalog[idx]!.contextWindow === nextSize) return;
    const updated = this.catalog.map((m, i) => (i === idx ? { ...m, contextWindow: nextSize } : m));
    const updatedAt = Date.now();
    this.catalog = updated;
    sharedCatalog = updated;
    sharedCatalogUpdatedAt = updatedAt;
    void this.persistCatalog(updated, updatedAt);
    if (!this.disposed) {
      this.onCatalogChanged?.();
    }
  }

  async refreshModelsInBackground(): Promise<boolean> {
    try {
      const { changed } = await this.refreshModels({ force: false });
      if (!this.disposed && changed) {
        this.onCatalogChanged?.();
      }
      return changed;
    } catch {
      return false;
    }
  }

  hasSession(sessionID: string): boolean {
    return this.sessions.has(sessionID);
  }

  /**
   * OpenCode wakes a parent with a synthetic `<background-result>` whenever a
   * child session finishes. For a native Antigravity child agy already
   * delivered that result inside the running prompt, so answering the notice
   * would repeat the child's output. The transcript is linked on the child,
   * and this keeps the extra turn from costing an ACP call.
   */
  private isNativeSubagentNotice(prompt: unknown): boolean {
    if (!Array.isArray(prompt) || prompt.length === 0) return false;
    let lastUserText = '';
    for (const message of prompt) {
      if (!message || typeof message !== 'object') continue;
      const entry = message as { role?: unknown; content?: unknown };
      if (entry.role !== 'user') continue;
      if (typeof entry.content === 'string') {
        lastUserText = entry.content;
        continue;
      }
      if (!Array.isArray(entry.content)) continue;
      lastUserText = entry.content
        .flatMap((part) => {
          if (!part || typeof part !== 'object') return [];
          const block = part as { type?: unknown; text?: unknown };
          return block.type === 'text' && typeof block.text === 'string' ? [block.text] : [];
        })
        .join('\n');
    }
    if (!lastUserText.includes('<background-result')) return false;
    const tag = /<background-result\b[^>]*>/.exec(lastUserText)?.[0];
    if (!tag || !/\bkind="subagent"/.test(tag)) return false;
    const childID = /\bsessionID="([^"]+)"/.exec(tag)?.[1];
    return childID !== undefined && this.nativeSubagentChildren.has(childID);
  }

  /**
   * Loads persisted per-bucket cooldowns once and shares the in-flight read:
   * concurrent callers await the same promise, so nobody proceeds on a
   * half-hydrated map and the storage read happens exactly once.
   */
  private loadPersistedCooldown(): Promise<void> {
    if (!this.cooldownLoadPromise) {
      this.cooldownLoadPromise = (async () => {
        const read = async (key: string): Promise<unknown> => {
          try {
            return await Effect.runPromise(this.ctx.storage.get(key));
          } catch {
            return undefined;
          }
        };
        const applyRecord = (bucket: CooldownBucket, val: unknown) => {
          if (val && typeof val === 'object') {
            const { until, reason } = val as { readonly until?: unknown; readonly reason?: unknown };
            if (typeof until === 'number' && until > Date.now()) {
              const cur = this.cooldownsByBucket.get(bucket);
              if (!cur || until > cur.until) {
                this.cooldownsByBucket.set(bucket, {
                  until,
                  reason: typeof reason === 'string' ? reason : 'upstream error',
                });
              }
            }
          }
        };
        // Legacy single-key shape (pre-bucket) migrates into the global bucket.
        applyRecord('global', await read(COOLDOWN_STORAGE_KEY));
        for (const bucket of COOLDOWN_BUCKETS) {
          applyRecord(bucket, await read(`${COOLDOWN_STORAGE_KEY}:${bucket}`));
        }
      })();
    }
    return this.cooldownLoadPromise;
  }

  private persistCooldownForBucket(bucket: CooldownBucket, until: number, reason: string): void {
    try {
      Effect.runFork(
        this.ctx.storage
          .set(`${COOLDOWN_STORAGE_KEY}:${bucket}`, { until, reason })
          .pipe(Effect.catch(() => Effect.void)),
      );
    } catch {}
  }

  private tripCircuitBreaker(reason: string, bucket: CooldownBucket = 'global'): { until: number; reason: string } {
    const until = Date.now() + 60_000;
    const trimmed = reason.trim().slice(0, 180);
    this.cooldownsByBucket.set(bucket, { until, reason: trimmed });
    this.persistCooldownForBucket(bucket, until, trimmed);
    return { until, reason: trimmed };
  }

  /** Effective cooldown for a model: the global breaker wins, else its quota pool. */
  private cooldownForModel(modelID: string): { until: number; reason: string } | undefined {
    const now = Date.now();
    const g = this.cooldownsByBucket.get('global');
    if (g && g.until > now) return g;
    const b = this.cooldownsByBucket.get(quotaBucketForModel(modelID));
    if (b && b.until > now) return b;
    return undefined;
  }

  private activeCooldownForSession(s: BridgeSession | undefined): { until: number; reason: string } | undefined {
    const now = Date.now();
    const g = this.cooldownsByBucket.get('global');
    if (g && g.until > now) return g;
    const bucket = s?.lastModelId ? quotaBucketForModel(s.lastModelId) : undefined;
    if (bucket) {
      const b = this.cooldownsByBucket.get(bucket);
      if (b && b.until > now) return b;
    }
    return undefined;
  }

  private getOrCreateSession(sessionID: string): BridgeSession {
    let s = this.sessions.get(sessionID);
    if (!s) {
      s = {
        sessionID,
        cwd: this.defaultCwd,
        mode: 'auto',
        codeModeEnabled: true,
        lastError: null,
        startGeneration: 0,
      };
      this.sessions.set(sessionID, s);
    }
    return s;
  }

  updateContextSnapshot(
    sessionID: string,
    input: {
      readonly systemText: string;
      readonly agent: string;
      readonly tools: Record<string, { readonly description: string; readonly input: any }>;
    },
  ): void {
    const s = this.getOrCreateSession(sessionID);
    // Fingerprint keys AND descriptions AND schemas: a same-keyed tool whose
    // description or input schema changed must rebuild the descriptors.
    const toolSignature = Object.entries(input.tools)
      .map(([name, info]) => {
        let schema: string;
        try {
          const stringified = JSON.stringify(info.input ?? null);
          schema = typeof stringified === 'string' ? stringified : String(typeof info.input);
        } catch {
          schema = String(typeof info.input);
        }
        return `${name}\0${info.description ?? ''}\0${schema}`;
      })
      .sort()
      .join('\0');
    const prev = s.contextSnapshot;
    if (
      prev &&
      prev.systemText === input.systemText &&
      prev.agent === input.agent &&
      prev.toolSignature === toolSignature
    ) {
      return;
    }
    const { mcpDescriptors, mcpSafeToOriginal } = s.codeModeEnabled
      ? buildDescriptors(input.tools, false)
      : { mcpDescriptors: [], mcpSafeToOriginal: new Map<string, string>() };
    s.contextSnapshot = {
      systemText: input.systemText,
      agent: input.agent,
      toolSignature,
      tools: input.tools,
      mcpDescriptors,
      mcpSafeToOriginal,
    };
  }

  isCircuitOpen(): boolean {
    const now = Date.now();
    for (const rec of this.cooldownsByBucket.values()) {
      if (rec.until > now) return true;
    }
    return false;
  }

  /**
   * Pre-warm `agy acp` in the background so the first real turn doesn't pay
   * a cold spawn. With a real session ID the session's own `ensureAcpSession`
   * runs (deduplicated via `s.startLock`); with an empty ID (unsaved new tab)
   * a spare initialized + authenticated proc is parked for the first real
   * `ses_...` session to claim. Never throws — the foreground turn surfaces
   * and retries any failure itself.
   *
   * Note: a warm may create the ACP session before `contextSnapshot` exists,
   * so `agy acp` caches an empty `tools/list`. The first real turn detects
   * the signature mismatch in `ensureAcpSession` and refreshes the session
   * on the same proc (no extra spawn) with the correct tools.
   */
  async warmSession(sessionID?: string): Promise<SessionPublicState> {
    if (this.disposed) return this.getState(sessionID ?? '');
    try {
      await this.loadPersistedCooldown();
    } catch {}
    if (this.isCircuitOpen()) return this.getState(sessionID ?? '');
    if (sessionID && sessionID.length > 0) {
      const s = this.getOrCreateSession(sessionID);
      if (!s.proc && !s.startLock) {
        // Pre-warm in the background; a real turn joins via startLock or reuses the install.
        // No retry on stale: if a reset invalidates this warm, it stays torn
        // down (the foreground turn re-warms on demand) instead of eagerly
        // reinstalling behind the reset. markFreshHandoff arms the text-handoff
        // restore in case resume fails and the fresh session owns no history.
        void this.ensureAcpSession(s, { retryOnStale: false, markFreshHandoff: true })
          .then(() => this.trackWarmedIdle(sessionID))
          .catch(() => {});
      }
      return this.getState(sessionID);
    }
    void this.ensureWarmSpare().catch(() => {});
    return this.getState('');
  }

  private ensureWarmSpare(): Promise<void> {
    if (this.disposed) return Promise.resolve();
    const existing = this.warmSpare;
    if (existing && !existing.proc.isClosed) return Promise.resolve();
    if (existing) this.warmSpare = undefined;
    if (this.warmSpareLock) return this.warmSpareLock;
    const p = (async () => {
      const holder: { owner?: BridgeSession } = {};
      const proc = this.createProcFn({
        cwd: this.defaultCwd,
        dangerouslySkipPermissions: false,
        onUpdate: (_sid, update) => {
          if (holder.owner) this.handleAcpUpdate(holder.owner, update);
        },
        onPermissionRequest: (params) =>
          holder.owner
            ? this.handlePermissionRequest(holder.owner, params)
            : Promise.resolve({ outcome: 'cancelled' as const }),
        onElicitation: (params) =>
          holder.owner ? this.handleElicitation(holder.owner, params) : Promise.resolve({ action: 'decline' as const }),
        onRecord: (event) =>
          this.recordProcEvent(event, {
            sessionID: holder.owner?.sessionID ?? 'warm-spare',
            acpSessionID: holder.owner?.acpSessionId,
            pid: event.type === 'spawn' ? event.pid : holder.owner?.proc?.pid,
          }),
        onExit: (code, signal, tail) => {
          this.activeProcs.delete(proc);
          const owner = holder.owner;
          if (owner && owner.proc === proc) {
            // Claimed and installed: standard session cleanup. Otherwise the
            // spare was superseded before install — just drop the slot.
            this.handleProcExit(owner, proc, code, signal, tail);
          } else if (this.warmSpare?.proc === proc) {
            this.warmSpare = undefined;
          }
        },
      });
      this.activeProcs.add(proc);
      try {
        await proc.initialize();
        if (this.disposed) throw new PluginDisposedError();
        try {
          await proc.authenticate();
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          if (!/already (authenticated|logged in|signed in)/i.test(msg)) throw err;
        }
        if (this.disposed) throw new PluginDisposedError();
        if (proc.isClosed) throw new Error('warmed agy acp closed before use');
        this.warmSpare = { proc, cwd: this.defaultCwd, holder };
      } catch {
        this.activeProcs.delete(proc);
        try {
          await proc.dispose();
        } catch {}
        if (this.warmSpare?.proc === proc) this.warmSpare = undefined;
      }
    })();
    this.warmSpareLock = p.finally(() => {
      this.warmSpareLock = undefined;
    });
    return this.warmSpareLock;
  }

  private async trackWarmedIdle(sessionID: string): Promise<void> {
    if (this.disposed) return;
    const s = this.sessions.get(sessionID);
    // Only genuinely idle warmed sessions count: an in-flight start, a live
    // turn, a foreground reservation, a dead proc, or a torn-down session
    // means there's nothing to bound.
    if (
      !s ||
      (s.foregroundCount ?? 0) > 0 ||
      !s.proc ||
      s.proc.isClosed ||
      s.activeTurn ||
      s.startLock ||
      !s.acpSessionId
    )
      return;
    this.untrackWarmedIdle(sessionID);
    this.warmedIdleSessions.push(sessionID);
    while (this.warmedIdleSessions.length > MAX_IDLE_WARMED_SESSIONS) {
      const victimID = this.warmedIdleSessions.find((id) => {
        const v = this.sessions.get(id);
        return (
          !!v &&
          !v.activeTurn &&
          !v.startLock &&
          !(v.foregroundCount && v.foregroundCount > 0) &&
          v.proc &&
          !v.proc.isClosed
        );
      });
      if (!victimID) break;
      // Re-verify immediately before teardown so a turn that just started is
      // never interrupted by eviction.
      const victim = this.sessions.get(victimID);
      if (!victim || victim.activeTurn || victim.startLock || (victim.foregroundCount && victim.foregroundCount > 0))
        break;
      this.untrackWarmedIdle(victimID);
      try {
        // LRU eviction disposes ONLY the in-memory proc and clears s.proc —
        // it must NOT call resetSession / runStorageRemove, which would erase
        // the persisted acpSessionId needed for a later resume.
        const proc = victim.proc;
        if (proc) {
          this.intentionallyDisposed.add(proc);
          this.activeProcs.delete(proc);
          if (victim.proc === proc) victim.proc = undefined;
          if (!proc.isClosed) {
            try {
              await proc.dispose();
            } catch {}
          }
        }
      } catch {}
    }
  }

  private untrackWarmedIdle(sessionID: string): void {
    const idx = this.warmedIdleSessions.indexOf(sessionID);
    if (idx !== -1) this.warmedIdleSessions.splice(idx, 1);
  }

  getState(sessionID: string): SessionPublicState {
    const s = this.sessions.get(sessionID);
    return {
      sessionID,
      mode: s?.mode ?? 'auto',
      codeModeEnabled: s?.codeModeEnabled ?? true,
      starting: Boolean(s?.startLock),
      acpSessionId: s?.acpSessionId ?? null,
      connected: Boolean(s?.proc && !s.proc.isClosed && s.acpSessionId),
      busy: Boolean(s?.activeTurn && !s.activeTurn.detachedForBackgroundSubagent),
      modelCount: this.catalog.length,
      relayedToolCount: s?.contextSnapshot?.mcpDescriptors.length ?? 0,
      lastError: s?.lastError ?? null,
      cooldownUntil: this.activeCooldownForSession(s)?.until ?? null,
    };
  }

  async setMode(sessionID: string, mode: AcpMode): Promise<SessionPublicState> {
    const s = this.getOrCreateSession(sessionID);
    s.mode = mode;
    if (s.proc && !s.proc.isClosed && s.acpSessionId) {
      try {
        await s.proc.setMode(s.acpSessionId, mode);
        s.lastModeApplied = mode;
      } catch (err) {
        s.lastError = err instanceof Error ? err.message : String(err);
      }
    }
    this.notifyChanged(sessionID);
    return this.getState(sessionID);
  }

  async setCodeMode(sessionID: string, codeModeEnabled: boolean): Promise<SessionPublicState> {
    const s = this.getOrCreateSession(sessionID);
    s.codeModeEnabled = codeModeEnabled;
    if (s.contextSnapshot) {
      const { mcpDescriptors, mcpSafeToOriginal } = codeModeEnabled
        ? buildDescriptors(s.contextSnapshot.tools, false)
        : { mcpDescriptors: [], mcpSafeToOriginal: new Map<string, string>() };
      s.contextSnapshot = {
        ...s.contextSnapshot,
        mcpDescriptors,
        mcpSafeToOriginal,
      };
    }
    // Reset ACP session so agy re-fetches MCP tools/list cleanly on next turn
    await this.resetSession(sessionID);
    return this.getState(sessionID);
  }

  async resetSession(sessionID: string): Promise<SessionPublicState> {
    const s = this.sessions.get(sessionID);
    if (s) {
      // Publish a completion barrier BEFORE doing anything async: joiners in
      // ensureAcpSession (and its stale-start retry) await this lock, so a
      // replacement session never reads storage or spawns until our cleanup —
      // including runStorageRemove below — has fully finished.
      let releaseReset!: () => void;
      const resetGate = new Promise<void>((r) => {
        releaseReset = r;
      });
      const prevReset = s.resetLock;
      s.resetLock = resetGate;
      // A torn-down session is idle-warmed no longer; drop it so stale
      // entries can't inflate the cap or get evicted later.
      this.untrackWarmedIdle(sessionID);
      try {
        if (prevReset) {
          try {
            await prevReset;
          } catch {}
        }
        // Invalidate any in-flight ensureAcpSession start, then wait for it to
        // settle so it cannot install a stale proc after we clean up.
        // Note: a foreground turn already awaiting ensureAcpSession transparently
        // retries after this reset and installs with the current mode (seamless
        // setCodeMode handoff) — that post-reset install is by design. Background
        // warms never retry, so a user reset during a pure warm stays torn down.
        s.startGeneration++;
        const inFlight = s.startLock;
        if (inFlight) {
          try {
            await inFlight;
          } catch {}
        }
        await this.handleInterrupt(sessionID, 'Session reset by user');
        if (s.proc) {
          const proc = s.proc;
          const acpSid = s.acpSessionId;
          this.intentionallyDisposed.add(proc);
          s.proc = undefined;
          s.acpSessionId = undefined;
          if (acpSid) await proc.closeSession(acpSid);
          await proc.dispose();
          this.activeProcs.delete(proc);
        }
        s.acpSessionId = undefined;
        s.acpToolsSignature = undefined;
        s.lastModelId = undefined;
        s.lastModeApplied = undefined;
        s.lastError = null;
        s.pendingFreshHandoff = undefined;
        s.settlingPrompt = undefined;
        s.lastContextUsed = undefined;
        this.untrackWarmedIdle(sessionID);
        await this.runStorageRemove(sessionID);
      } finally {
        if (s.resetLock === resetGate) s.resetLock = undefined;
        releaseReset();
      }
    }
    this.notifyChanged(sessionID);
    return this.getState(sessionID);
  }

  async deleteSession(sessionID: string): Promise<void> {
    await this.resetSession(sessionID);
    const s = this.sessions.get(sessionID);
    if (s && !s.activeTurn && !s.startLock) {
      this.sessions.delete(sessionID);
    }
    this.notifyChanged(sessionID);
  }

  /**
   * Soft reset for model-switch handoffs: closes the old ACP session
   * server-side but KEEPS the live `agy` proc (no respawn, no re-auth).
   * The next turn creates a fresh ACP session on the same proc with the
   * current tools and restores history via the plain-text handoff.
   * Full `resetSession` (proc dispose) remains for user resets, mode flips,
   * and error recovery.
   */
  async softResetForHandoff(sessionID: string): Promise<SessionPublicState> {
    const s = this.sessions.get(sessionID);
    if (s) {
      let releaseReset!: () => void;
      const resetGate = new Promise<void>((r) => {
        releaseReset = r;
      });
      const prevReset = s.resetLock;
      s.resetLock = resetGate;
      this.untrackWarmedIdle(sessionID);
      try {
        if (prevReset) {
          try {
            await prevReset;
          } catch {}
        }
        s.startGeneration++;
        const inFlight = s.startLock;
        if (inFlight) {
          try {
            await inFlight;
          } catch {}
        }
        await this.handleInterrupt(sessionID, 'Session reset for handoff');
        const settling = s.settlingPrompt;
        if (settling) {
          let settleTimer: ReturnType<typeof setTimeout> | undefined;
          const hung = await Promise.race([
            settling.then(
              () => false,
              () => false,
            ),
            new Promise<true>((resolve) => {
              settleTimer = setTimeout(() => resolve(true), SETTLING_PROMPT_TIMEOUT_MS);
            }),
          ]);
          if (settleTimer) clearTimeout(settleTimer);
          if (hung) {
            const wedged = s.proc;
            if (wedged && !wedged.isClosed) {
              this.intentionallyDisposed.add(wedged);
              this.activeProcs.delete(wedged);
              try {
                await wedged.dispose();
              } catch {}
            } else if (wedged) {
              this.activeProcs.delete(wedged);
            }
            s.proc = undefined;
            s.acpSessionId = undefined;
            if (s.settlingPrompt === settling) s.settlingPrompt = undefined;
          }
        }
        if (s.proc && !s.proc.isClosed && s.acpSessionId) {
          try {
            await s.proc.closeSession(s.acpSessionId);
          } catch {}
        }
        s.acpSessionId = undefined;
        s.acpToolsSignature = undefined;
        s.lastModelId = undefined;
        s.lastModeApplied = undefined;
        s.lastError = null;
        s.pendingFreshHandoff = undefined;
        s.settlingPrompt = undefined;
        s.lastContextUsed = undefined;
        this.untrackWarmedIdle(sessionID);
        await this.runStorageRemove(sessionID);
      } finally {
        if (s.resetLock === resetGate) s.resetLock = undefined;
        releaseReset!();
      }
    }
    this.notifyChanged(sessionID);
    return this.getState(sessionID);
  }

  async handleInterrupt(sessionID: string, reason = 'Cancelled'): Promise<void> {
    const s = this.sessions.get(sessionID);
    if (!s?.activeTurn) return;
    const turn = s.activeTurn;
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer);
      turn.flushTimer = undefined;
    }
    this.clearBackgroundDetachTimer(turn);
    // NOTE: do NOT detach the controller here — finishControllerWithError
    // detaches it itself after enqueueing the error + close. Detaching first
    // would orphan the stream: the error would sit in bufferedParts and any
    // reader would hang forever on a never-closing stream.
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true;
        try {
          call.abortCleanup?.();
        } catch {}
        call.abortCleanup = undefined;
        call.resolve({
          content: [{ type: 'text', text: reason }],
          isError: true,
        });
      } else {
        try {
          call.abortCleanup?.();
        } catch {}
        call.abortCleanup = undefined;
      }
    }
    turn.pendingMcpCalls.clear();
    turn.dispatchedCallIds.clear();
    this.finishAllNativeSubagents(turn, 'interrupted');

    if (s.proc && !s.proc.isClosed && s.acpSessionId) {
      try {
        await s.proc.cancel(s.acpSessionId);
      } catch {}
    }
    this.finishControllerWithError(turn, new Error(reason));
    s.activeTurn = undefined;
    this.notifyChanged(sessionID);
  }

  private finishTurnCleanStop(
    s: BridgeSession,
    turn: ActiveTurn,
    text: string,
    rawFinish: string,
    local = false,
  ): void {
    this.recordSession(s, 'turn.finish', {
      finishReason: rawFinish,
      text,
      local,
      textChunks: turn.textChunks ?? 0,
    });
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer);
      turn.flushTimer = undefined;
    }
    this.clearBackgroundDetachTimer(turn);
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true;
        try {
          call.abortCleanup?.();
        } catch {}
        call.abortCleanup = undefined;
        call.resolve({
          content: [{ type: 'text', text }],
          isError: true,
        });
      } else {
        try {
          call.abortCleanup?.();
        } catch {}
        call.abortCleanup = undefined;
      }
    }
    turn.pendingMcpCalls.clear();
    turn.dispatchedCallIds.clear();
    this.finishAllNativeSubagents(turn, 'turn-ended');

    this.closeOpenBlocks(turn);
    this.finishUnconfirmedNativeTools(turn);
    const textId = `t_${++turn.partSeq}`;
    const meta = local
      ? { providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } }
      : { providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } } };
    this.emitPart(turn, {
      type: 'text-start',
      id: textId,
      ...meta,
    });
    this.emitPart(turn, {
      type: 'text-delta',
      id: textId,
      delta: text,
    });
    this.emitPart(turn, {
      type: 'text-end',
      id: textId,
      ...meta,
    });
    this.emitPart(turn, {
      type: 'finish',
      finishReason: { unified: 'stop', raw: rawFinish },
      usage: buildUsage(turn.promptResult?.usage, s.lastContextUsed),
      ...meta,
    });
    const ctrl = this.detachController(turn);
    try {
      ctrl?.close();
    } catch {}
    if (s.activeTurn === turn) {
      s.activeTurn = undefined;
    }
  }

  async disposeAll(): Promise<void> {
    this.disposed = true;
    // Let an in-flight spare warm settle, then dispose it so zero orphan procs leak.
    const warmLock = this.warmSpareLock;
    if (warmLock) {
      try {
        await warmLock;
      } catch {}
    }
    const spare = this.warmSpare;
    if (spare) {
      this.warmSpare = undefined;
      this.intentionallyDisposed.add(spare.proc);
      this.activeProcs.delete(spare.proc);
      try {
        await spare.proc.dispose();
      } catch {}
    }
    const snapshot = [...this.sessions.values()];
    for (const s of snapshot) {
      if (s.activeTurn) {
        this.finishTurnCleanStop(
          s,
          s.activeTurn,
          'Plugin reloaded (e.g. file saved during development) — agy sessions were torn down. Send a new message to continue; history restores via text handoff.',
          'plugin_unloaded',
          true,
        );
      }
    }
    const disposeJobs: Promise<void>[] = [];
    for (const s of snapshot) {
      if (s.proc) {
        const proc = s.proc;
        const acpSid = s.acpSessionId;
        this.intentionallyDisposed.add(proc);
        s.proc = undefined;
        s.acpSessionId = undefined;
        if (!proc.isClosed && acpSid) {
          try {
            proc.notifyCancel(acpSid);
          } catch {}
        }
        this.activeProcs.delete(proc);
        disposeJobs.push(
          (async () => {
            try {
              await proc.dispose();
            } catch {}
          })(),
        );
      }
    }
    await Promise.allSettled(disposeJobs);
    const remaining = [...this.activeProcs];
    await Promise.allSettled(
      remaining.map(async (proc) => {
        this.intentionallyDisposed.add(proc);
        try {
          await proc.dispose();
        } catch {}
      }),
    );
    this.activeProcs.clear();
    for (const replay of this.subagentReplays.values()) replay.finished = true;
    this.subagentReplays.clear();
    this.nativeSubagentChildren.clear();
    this.claimedSubagentConversations.clear();
    this.sessions.clear();
    this.warmedIdleSessions.length = 0;
    try {
      await this.mcpRelay.stop();
    } catch {}
  }

  private notifyChanged(sessionID: string): void {
    try {
      this.onStateChanged?.(sessionID);
    } catch {}
  }

  private async runStorageGet(sessionID: string): Promise<string | undefined> {
    try {
      const val = await Effect.runPromise(this.ctx.storage.get(`${STORAGE_KEY_PREFIX}${sessionID}`));
      return typeof val === 'string' && val.length > 0 ? val : undefined;
    } catch {
      return undefined;
    }
  }

  private async runStorageSet(sessionID: string, acpSessionId: string): Promise<void> {
    try {
      await Effect.runPromise(this.ctx.storage.set(`${STORAGE_KEY_PREFIX}${sessionID}`, acpSessionId));
    } catch {}
  }

  private async runStorageRemove(sessionID: string): Promise<void> {
    try {
      await Effect.runPromise(this.ctx.storage.remove(`${STORAGE_KEY_PREFIX}${sessionID}`));
    } catch {}
  }

  private async ensureAcpSession(
    s: BridgeSession,
    opts?: { readonly retryOnStale?: boolean; readonly markFreshHandoff?: boolean },
  ): Promise<{ proc: AcpProcess; acpSessionId: string; freshSession: boolean }> {
    if (this.disposed) throw new PluginDisposedError();
    // Join in-flight work instead of fanning out: every waiter that survives a
    // superseded lock re-reads state, so only one spawner ever exists and no
    // orphan procs are left behind. Each continue follows a settled await, so
    // the loop always terminates (return or single-spawner break).
    for (;;) {
      if (this.disposed) throw new PluginDisposedError();
      // A reset in progress tears down proc + storage; wait for its completion
      // barrier before reading storage or spawning a replacement.
      const reset = s.resetLock;
      if (reset) {
        try {
          await reset;
        } catch {}
        continue;
      }
      const lock = s.startLock;
      if (lock) {
        try {
          await lock;
        } catch (err) {
          if (!(err instanceof StaleAcpStartError)) throw err;
        }
        continue;
      }
      if (s.proc && !s.proc.isClosed && s.acpSessionId) {
        // `agy acp` caches `tools/list` per acpSessionId: if the live snapshot
        // now serves a different tool set than the session was created with
        // (warmed empty list, or mid-session tool/agent change), refresh the
        // ACP session on the SAME proc (no extra spawn) with the correct tools.
        // freshSession=true arms the plain-text handoff so history is preserved.
        if (s.acpToolsSignature !== undefined && s.acpToolsSignature !== acpToolsSignatureFor(s)) {
          const proc = s.proc;
          const staleId = s.acpSessionId;
          try {
            if (s.codeModeEnabled) {
              await this.mcpRelay.start();
            }
          } catch {}
          let relayUrl = '';
          try {
            relayUrl = s.codeModeEnabled ? this.mcpRelay.urlForSession(s.sessionID) : '';
          } catch {}
          const mcpServers = s.codeModeEnabled
            ? [
                {
                  type: 'http' as const,
                  name: 'oc',
                  url: relayUrl,
                  headers: this.mcpRelay.authHeaders(),
                },
              ]
            : [];
          try {
            if (!proc.isClosed && staleId) {
              await proc.closeSession(staleId).catch(() => {});
            }
            const res = await proc.newSession({ cwd: s.cwd, mcpServers });
            if (!res?.sessionId) throw new Error('empty sessionId from refreshed ACP session');
            s.acpSessionId = String(res.sessionId);
            s.acpToolsSignature = acpToolsSignatureFor(s);
            s.lastModelId = undefined;
            s.lastModeApplied = undefined;
            s.lastError = null;
            if (s.mode !== 'default') {
              await proc.setMode(s.acpSessionId, s.mode).catch(() => {});
              s.lastModeApplied = s.mode;
            }
            await this.runStorageSet(s.sessionID, s.acpSessionId);
            this.notifyChanged(s.sessionID);
            return { proc, acpSessionId: s.acpSessionId, freshSession: true };
          } catch {
            // Refresh failed: drop the stale id so the full start path below
            // spawns cleanly instead of reusing a broken session.
            s.acpSessionId = undefined;
            s.acpToolsSignature = undefined;
            s.lastModelId = undefined;
            s.lastModeApplied = undefined;
          }
        } else {
          return { proc: s.proc, acpSessionId: s.acpSessionId, freshSession: false };
        }
      }
      break;
    }
    if (this.disposed) throw new PluginDisposedError();

    // Capture the mode/generation up front: a concurrent setCodeMode() /
    // resetSession() invalidates this start before it installs s.proc.
    const startCodeMode = s.codeModeEnabled;
    const startGeneration = s.startGeneration;
    // Re-checked after every await below: an invalidation landing mid-start
    // must abort before any further side effects (spawn, storage read, resume,
    // session/new), not just before install.
    const throwIfStale = () => {
      if (s.startGeneration !== startGeneration || s.codeModeEnabled !== startCodeMode) {
        throw new StaleAcpStartError();
      }
    };
    let freshSession = false;
    // Boxed so the adoption below survives analysis: assignments made inside
    // the start closure are invisible to outer control-flow narrowing, which
    // would otherwise shrink a plain `let` to its `undefined` initializer.
    const adoption: { winner?: { proc: AcpProcess; acpSessionId: string } } = {};
    const startPromise = (async () => {
      try {
        const info = await Effect.runPromise(this.ctx.session.get({ sessionID: s.sessionID as any }));
        const dir = (info as any)?.location?.directory ?? (info as any)?.directory;
        if (typeof dir === 'string' && dir.length > 0) {
          s.cwd = dir;
        }
      } catch {}

      if (this.disposed) throw new PluginDisposedError();
      const codeModeEnabled = s.codeModeEnabled;
      let relayUrl = '';
      if (codeModeEnabled) {
        await this.mcpRelay.start();
        if (this.disposed) throw new PluginDisposedError();
        relayUrl = this.mcpRelay.urlForSession(s.sessionID);
      }
      if (this.disposed) throw new PluginDisposedError();
      throwIfStale();

      let disposedByBridge = false;
      // Reuse the session's live proc when it survived a soft handoff reset
      // (no respawn/re-auth: MCP servers attach per session/new). Otherwise
      // claim a pre-warmed spare when it matches this session's cwd (already
      // initialize()d + authenticate()d, mode-agnostic). Otherwise spawn fresh.
      let proc: AcpProcess;
      let claimedSpare = false;
      let reusedLiveProc = false;
      const spare = this.warmSpare;
      if (s.proc && !s.proc.isClosed) {
        proc = s.proc;
        reusedLiveProc = true;
      } else if (spare && !spare.proc.isClosed && spare.cwd === s.cwd && !spare.holder.owner) {
        this.warmSpare = undefined;
        spare.holder.owner = s;
        proc = spare.proc;
        claimedSpare = true;
      } else {
        proc = this.createProcFn({
          cwd: s.cwd,
          dangerouslySkipPermissions: false,
          onUpdate: (_sid, update) => this.handleAcpUpdate(s, update),
          onPermissionRequest: (params) => this.handlePermissionRequest(s, params),
          onElicitation: (params) => this.handleElicitation(s, params),
          onRecord: (event) =>
            this.recordProcEvent(event, {
              sessionID: s.sessionID,
              acpSessionID: s.acpSessionId,
              pid: event.type === 'spawn' ? event.pid : s.proc?.pid,
            }),
          onExit: (code, signal, tail) => {
            this.handleProcExit(s, proc, code, signal, tail, disposedByBridge);
          },
        });
      }
      this.activeProcs.add(proc);

      try {
        if (!claimedSpare && !reusedLiveProc) {
          await proc.initialize();
          if (this.disposed) throw new PluginDisposedError();
          // Explicit ACP auth: gemini-api-key when GEMINI_API_KEY is set,
          // else ANTIGRAVITY_ACP_AUTH_METHOD override, else oauth-personal.
          // Benign already-authenticated errors are ignored so cached/env auth works.
          try {
            await proc.authenticate();
          } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            if (!/already (authenticated|logged in|signed in)/i.test(msg)) throw err;
          }
        }
        if (this.disposed) throw new PluginDisposedError();
        // Unbounded waits above (initialize/authenticate, possibly gated for a
        // long time): re-check before touching storage or the ACP session.
        throwIfStale();
        // Code Mode by default: attaches only the single 'oc' Code Mode MCP server.
        // Pure ACP opt-out uses zero bridged MCPs, 100% native agy acp.
        const mcpServers = codeModeEnabled
          ? [
              {
                type: 'http' as const,
                name: 'oc',
                url: relayUrl,
                headers: this.mcpRelay.authHeaders(),
              },
            ]
          : [];

        const storedId = s.acpSessionId ?? (await this.runStorageGet(s.sessionID));
        if (s.startGeneration !== startGeneration) throw new StaleAcpStartError();
        if (this.disposed) throw new PluginDisposedError();
        let res: any;
        if (storedId) {
          try {
            res = await proc.resumeSession({
              sessionId: storedId,
              cwd: s.cwd,
              mcpServers,
            });
          } catch {
            res = undefined;
          }
          if (s.startGeneration !== startGeneration) throw new StaleAcpStartError();
        }

        if (this.disposed) throw new PluginDisposedError();
        if (!res?.sessionId) {
          freshSession = true;
          res = await proc.newSession({
            cwd: s.cwd,
            mcpServers,
          });
        }

        if (this.disposed) throw new PluginDisposedError();
        // Mode flipped (or session reset) while this start was in flight:
        // let the catch block dispose the stale proc without installing it.
        throwIfStale();
        if (s.proc && !s.proc.isClosed && s.acpSessionId) {
          // Lost a concurrent-start race after the entry check (defense in
          // depth — the join loop above normally prevents this): dispose our
          // just-created proc and adopt the winner instead of orphaning it.
          disposedByBridge = true;
          this.activeProcs.delete(proc);
          await proc.dispose();
          adoption.winner = { proc: s.proc, acpSessionId: s.acpSessionId };
          return;
        }
        s.proc = proc;
        s.acpSessionId = String(res.sessionId);
        s.acpToolsSignature = acpToolsSignatureFor(s);
        s.lastError = null;
        // A warm-driven fresh *replacement* (a stored id existed but resume
        // failed) owns no server-side history: arm the text-handoff restore
        // consumed by the first real turn. Persisting is deferred until that
        // first turn consumes `pendingFreshHandoff` (see doStream): a bridge
        // restart before turn 1 then still resumes the prior id, fails resume,
        // and re-arms the handoff instead of silently adopting an empty fresh
        // session with the flag lost. Brand-new warms (no prior stored id)
        // persist immediately so LRU eviction keeps a resumable id.
        if (freshSession && opts?.markFreshHandoff && storedId) {
          s.pendingFreshHandoff = true;
        } else {
          await this.runStorageSet(s.sessionID, s.acpSessionId);
        }

        if (res?.models?.availableModels?.length || res?.configOptions?.length) {
          const live = normalizeCatalog(buildModelCatalog(res), this.catalog);
          if (live.length > 0 && catalogSignature(live) !== catalogSignature(this.catalog)) {
            const updatedAt = Date.now();
            this.catalog = live;
            sharedCatalog = live;
            sharedCatalogUpdatedAt = updatedAt;
            void this.persistCatalog(live, updatedAt);
            if (!this.disposed) {
              this.onCatalogChanged?.();
            }
          }
        }

        if (s.mode !== 'default') {
          await proc.setMode(s.acpSessionId, s.mode).catch(() => {});
          s.lastModeApplied = s.mode;
        }
        if (this.disposed) throw new PluginDisposedError();
      } catch (err) {
        disposedByBridge = true;
        this.activeProcs.delete(proc);
        this.intentionallyDisposed.add(proc);
        if (s.proc === proc) {
          s.proc = undefined;
          s.acpSessionId = undefined;
          s.acpToolsSignature = undefined;
        }
        await proc.dispose();
        throw err;
      }
    })();

    s.startLock = startPromise.finally(() => {
      s.startLock = undefined;
    });
    try {
      await s.startLock;
    } catch (err) {
      // Our own start was superseded mid-flight (mode flip / reset): the stale
      // proc was already disposed without being installed. Foreground turns
      // retry once with the current mode (each retry needs a fresh
      // invalidation, so no loop); background warms stay quiet so a reset
      // really tears down instead of eagerly reinstalling behind it.
      if (err instanceof StaleAcpStartError && !this.disposed) {
        if (opts?.retryOnStale === false) throw err;
        return this.ensureAcpSession(s, opts);
      }
      throw err;
    }
    // Adopted a concurrent winner that installed while we were in flight
    // (defense-in-depth; the join loop above normally prevents this).
    const winner = adoption.winner;
    if (winner) {
      if (this.disposed) throw new PluginDisposedError();
      this.notifyChanged(s.sessionID);
      return { proc: winner.proc, acpSessionId: winner.acpSessionId, freshSession: false };
    }
    if (this.disposed || !s.proc || !s.acpSessionId) {
      throw new PluginDisposedError();
    }
    this.notifyChanged(s.sessionID);
    return { proc: s.proc, acpSessionId: s.acpSessionId, freshSession };
  }

  private handleProcExit(
    s: BridgeSession,
    proc: AcpProcess,
    code: number | null,
    signal: NodeJS.Signals | null,
    tail: string,
    disposedByBridge = false,
  ): void {
    this.activeProcs.delete(proc);
    this.untrackWarmedIdle(s.sessionID);
    if (disposedByBridge || this.disposed || this.intentionallyDisposed.has(proc) || (s.proc && s.proc !== proc)) {
      return;
    }
    this.recordSession(s, 'proc.exit', {
      code,
      signal,
      tail: tail.slice(-4000),
      disposedByBridge,
    });
    s.lastError = `agy acp exited (code=${code}, signal=${signal})${tail ? `: ${tail.split('\n').at(-1)}` : ''}`;
    s.acpSessionId = undefined;
    s.acpToolsSignature = undefined;
    s.lastModelId = undefined;
    s.lastModeApplied = undefined;
    s.settlingPrompt = undefined;
    s.pendingFreshHandoff = undefined;
    if (s.activeTurn) {
      const turn = s.activeTurn;
      if (turn.flushTimer) {
        clearTimeout(turn.flushTimer);
        turn.flushTimer = undefined;
      }
      this.clearBackgroundDetachTimer(turn);
      this.finishAllNativeSubagents(turn, 'process-exited');
      this.finishControllerWithError(turn, new Error(s.lastError));
      for (const c of turn.pendingMcpCalls.values()) {
        if (!c.resolved) {
          c.resolved = true;
          try {
            c.abortCleanup?.();
          } catch {}
          c.abortCleanup = undefined;
          c.resolve({ content: [{ type: 'text', text: 'ACP process exited' }], isError: true });
        } else {
          try {
            c.abortCleanup?.();
          } catch {}
          c.abortCleanup = undefined;
        }
      }
      turn.pendingMcpCalls.clear();
      turn.dispatchedCallIds.clear();
      turn.bufferedParts.length = 0;
      s.activeTurn = undefined;
    }
    if (s.proc === proc) s.proc = undefined;
    this.notifyChanged(s.sessionID);
  }

  private async handlePermissionRequest(
    s: BridgeSession,
    params: AcpPermissionRequestParams,
  ): Promise<AcpPermissionOutcome> {
    const opts = params.options ?? [];
    const allowOpt =
      opts.find((o) => o.kind === 'allow_once' || o.kind === 'allow_always' || o.optionId.includes('allow')) ?? opts[0];
    const denyOpt = opts.find(
      (o) => o.kind === 'reject_once' || o.kind === 'reject_always' || o.optionId.includes('deny'),
    );

    const toolName = String(params.toolCall?.name ?? params.toolCall?.kind ?? 'unknown');
    // Always allow the internal MCP relay inside ACP: OpenCode itself enforces real permissions when running the tool!
    if (toolName.startsWith('mcp_oc_')) {
      return allowOpt ? { outcome: 'selected', optionId: allowOpt.optionId } : { outcome: 'cancelled' };
    }

    if (s.mode === 'auto') {
      return allowOpt ? { outcome: 'selected', optionId: allowOpt.optionId } : { outcome: 'cancelled' };
    }

    const title = String(params.toolCall?.title ?? toolName);
    const resources: string[] = [];
    if (Array.isArray(params.toolCall?.locations)) {
      for (const loc of params.toolCall.locations) {
        if (loc?.path) resources.push(loc.path);
      }
    }
    if (resources.length === 0) resources.push(title);

    try {
      await Effect.runPromise(
        this.ctx.permission.assert({
          sessionID: s.sessionID as any,
          agent: (s.contextSnapshot?.agent ?? 'build') as any,
          action: `antigravity.${params.toolCall?.kind ?? toolName}`,
          resources,
          metadata: {
            tool: toolName,
            title,
            rawInput: params.toolCall?.rawInput,
          },
        }),
      );
      return allowOpt ? { outcome: 'selected', optionId: allowOpt.optionId } : { outcome: 'cancelled' };
    } catch {
      return denyOpt ? { outcome: 'selected', optionId: denyOpt.optionId } : { outcome: 'cancelled' };
    }
  }

  private async handleElicitation(
    s: BridgeSession,
    params: AcpElicitationRequestParams,
  ): Promise<AcpElicitationResponse> {
    let bridged;
    try {
      bridged = elicitationToQuestions(params);
    } catch (err) {
      this.diag(s, 'question bridge: failed to translate elicitation', err);
      return { action: 'cancel' };
    }
    if (!bridged) {
      this.diag(s, 'question bridge: declined unsupported elicitation form', undefined, {
        mode: params.mode,
      });
      return { action: 'decline' };
    }
    const answers = await this.askOpenCodeQuestions(s, bridged.questions, params.toolCallId);
    if (!answers) {
      this.diag(s, 'question bridge: question cancelled or unavailable');
      return { action: 'cancel' };
    }
    const content = bridged.respond(answers);
    if (!content) {
      this.diag(s, 'question bridge: no answers, cancelling elicitation');
      return { action: 'cancel' };
    }
    return { action: 'accept', content };
  }

  /** Non-fatal diagnostic for the question bridge; never surfaces as an error. */
  private diag(s: BridgeSession, message: string, err?: unknown, meta?: Record<string, unknown>): void {
    const detail = err instanceof Error ? err.message : err === undefined ? undefined : String(err);
    try {
      console.warn(`[antigravity-acp:${s.sessionID}] ${message}${detail ? ` (${detail})` : ''}`, meta ?? '');
    } catch {}
  }

  /**
   * Asks through OpenCode's native `question` tool by emitting a tool call in
   * the active turn, like a relayed MCP call. Resolves with one answer list per
   * question, or `undefined` when the question is unavailable or dismissed.
   */
  private async askOpenCodeQuestions(
    s: BridgeSession,
    questions: readonly OpenCodeQuestion[],
    toolCallIdHint?: string,
  ): Promise<Array<string[] | undefined> | undefined> {
    const turn = s.activeTurn;
    if (!turn || !s.contextSnapshot?.tools[OPENCODE_QUESTION_TOOL]) {
      this.diag(s, 'question bridge: OpenCode question tool unavailable');
      return undefined;
    }
    const nativeToolCallId = this.findNativeQuestionCall(turn, questions, toolCallIdHint);
    if (!nativeToolCallId) {
      this.diag(s, "question bridge: could not identify agy's ask_question call", undefined, {
        openNativeTools: [...turn.activeNativeTools.keys()].length,
      });
    }

    const toolCallId = `oc_question_${++turn.partSeq}_${Math.random().toString(36).slice(2, 8)}`;
    const result = await new Promise<McpCallToolResult>((resolve) => {
      turn.pendingMcpCalls.set(toolCallId, {
        toolCallId,
        mcpName: OPENCODE_QUESTION_TOOL,
        openCodeToolName: OPENCODE_QUESTION_TOOL,
        args: { questions },
        emittedToOpenCode: false,
        resolved: false,
        resolve,
        nativeToolCallId,
        bypassNativeTools: nativeToolCallId === undefined,
      });
      this.scheduleFlushToolCalls(s, turn);
    });
    if (result.isError) return undefined;
    const parsed = parseQuestionToolAnswers(result.content.map((c) => c.text).join('\n'), questions);
    if (!parsed) this.diag(s, 'question bridge: could not parse OpenCode answers');
    return parsed;
  }

  /**
   * Identifies agy's open ask_question call: the ACP-provided tool call ID,
   * else the open call whose title/name/input names the question or the
   * ask_question tool. Never guesses an unrelated tool: settling the wrong
   * call would fabricate its result and drop its real output.
   */
  private findNativeQuestionCall(
    turn: ActiveTurn,
    questions: readonly OpenCodeQuestion[],
    hint?: string,
  ): string | undefined {
    if (hint && turn.activeNativeTools.has(hint)) return hint;
    const open = [...turn.activeNativeTools.keys()];
    const firstQuestion = questions[0]?.question;
    if (firstQuestion) {
      const byText = open.find((id) => turn.nativeToolText?.get(id)?.includes(firstQuestion));
      if (byText) return byText;
    }
    return open.find((id) => /ask_question/i.test(turn.nativeToolText?.get(id) ?? ''));
  }

  private async handleIncomingMcpCall(
    sessionID: string,
    mcpToolName: string,
    args: unknown,
    signal: AbortSignal,
  ): Promise<McpCallToolResult> {
    const s = this.sessions.get(sessionID);
    const turn = s?.activeTurn;
    if (!s || !turn) {
      return {
        content: [{ type: 'text', text: 'No active Antigravity turn to execute OpenCode tool.' }],
        isError: true,
      };
    }

    const openCodeToolName = s.contextSnapshot?.mcpSafeToOriginal.get(mcpToolName) ?? mcpToolName;
    const toolCallId = `oc_relay_${++turn.partSeq}_${Math.random().toString(36).slice(2, 8)}`;

    return new Promise<McpCallToolResult>((resolve) => {
      const entry: PendingMcpCall = {
        toolCallId,
        mcpName: mcpToolName,
        openCodeToolName,
        args,
        emittedToOpenCode: false,
        resolved: false,
        resolve,
      };
      turn.pendingMcpCalls.set(toolCallId, entry);

      const onAbort = () => {
        if (!entry.resolved) {
          entry.resolved = true;
          entry.abortCleanup = undefined;
          turn.pendingMcpCalls.delete(toolCallId);
          resolve({
            content: [{ type: 'text', text: 'MCP tool call aborted by ACP host.' }],
            isError: true,
          });
        }
      };
      signal.addEventListener('abort', onAbort, { once: true });
      entry.abortCleanup = () => signal.removeEventListener('abort', onAbort);

      this.scheduleFlushToolCalls(s, turn);
    });
  }

  private scheduleFlushToolCalls(s: BridgeSession, turn: ActiveTurn): void {
    if (turn.flushTimer) clearTimeout(turn.flushTimer);
    turn.flushTimer = setTimeout(() => {
      turn.flushTimer = undefined;
      this.tryFlushToolCalls(s, turn);
    }, 60);
  }

  private tryFlushToolCalls(s: BridgeSession, turn: ActiveTurn): void {
    if (!turn.controller) return;
    const unsent = [...turn.pendingMcpCalls.values()].filter((c) => !c.emittedToOpenCode);
    if (unsent.length === 0) return;

    // agy's own ask_question call stays open until it is answered, so close
    // just that call here (only when it was positively identified); its later
    // updates are ignored. Text blocks close before the tool-result, matching
    // the rest of this file's ordering.
    const settleIds = new Set<string>();
    for (const call of unsent) {
      if (call.nativeToolCallId) settleIds.add(call.nativeToolCallId);
    }
    const bypass = unsent.some((c) => c.bypassNativeTools);
    if (settleIds.size > 0) {
      this.closeOpenBlocks(turn);
      for (const id of settleIds) this.settleNativeToolForUserInput(turn, id);
    }
    // Remaining open native tools block the normal flush. A question with no
    // identifiable native call may still ask the user, so it is not dropped.
    if (turn.activeNativeTools.size > 0 && !bypass) return;
    this.clearBackgroundDetachTimer(turn);
    if (settleIds.size === 0) this.closeOpenBlocks(turn);

    for (const call of unsent) {
      call.emittedToOpenCode = true;
      turn.dispatchedCallIds.add(call.toolCallId);
      const jsonInput = JSON.stringify(call.args ?? {});
      this.emitPart(turn, {
        type: 'tool-input-start',
        id: call.toolCallId,
        toolName: call.openCodeToolName,
        providerExecuted: false,
      });
      this.emitPart(turn, {
        type: 'tool-input-delta',
        id: call.toolCallId,
        delta: jsonInput,
      });
      this.emitPart(turn, {
        type: 'tool-input-end',
        id: call.toolCallId,
      });
      this.emitPart(turn, {
        type: 'tool-call',
        toolCallId: call.toolCallId,
        toolName: call.openCodeToolName,
        input: jsonInput,
        providerExecuted: false,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      });
    }

    const finishReason: LanguageModelV3FinishReason = {
      unified: 'tool-calls',
      raw: 'tool_calls',
    };
    this.emitPart(turn, {
      type: 'finish',
      finishReason,
      usage: buildUsage(),
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    });
    const ctrl = this.detachController(turn);
    try {
      ctrl?.close();
    } catch {}
  }

  private detachController(turn: ActiveTurn): ReadableStreamDefaultController<LanguageModelV3StreamPart> | undefined {
    const ctrl = turn.controller;
    turn.controller = undefined;
    const cleanup = turn.controllerCleanup;
    turn.controllerCleanup = undefined;
    cleanup?.();
    return ctrl;
  }

  private createBoundStream(
    s: BridgeSession,
    turn: ActiveTurn,
    abortSignal: AbortSignal | undefined,
    onStart: (controller: ReadableStreamDefaultController<LanguageModelV3StreamPart>) => void,
  ): ReadableStream<LanguageModelV3StreamPart> {
    let stepController: ReadableStreamDefaultController<LanguageModelV3StreamPart> | undefined;
    return new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        stepController = controller;
        turn.controller = controller;
        if (abortSignal) {
          const onAbort = () => {
            if (turn.controller === stepController) {
              void this.handleInterrupt(s.sessionID, 'Aborted');
            }
          };
          if (abortSignal.aborted) {
            onAbort();
          } else {
            abortSignal.addEventListener('abort', onAbort, { once: true });
            turn.controllerCleanup = () => abortSignal.removeEventListener('abort', onAbort);
          }
        }
        controller.enqueue({ type: 'stream-start', warnings: [] });
        onStart(controller);
      },
      cancel: () => {
        if (turn.controller === stepController) {
          void this.handleInterrupt(s.sessionID, 'Stream cancelled');
        }
      },
    });
  }

  private emitPart(turn: ActiveTurn, part: LanguageModelV3StreamPart): void {
    if (turn.controller) {
      try {
        turn.controller.enqueue(part);
        return;
      } catch {}
    }
    turn.bufferedParts.push(part);
  }

  private closeOpenBlocks(turn: ActiveTurn): void {
    if (turn.openReasoningId) {
      const id = turn.openReasoningId;
      turn.openReasoningId = undefined;
      this.emitPart(turn, {
        type: 'reasoning-end',
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      });
    }
    if (turn.openTextId) {
      const id = turn.openTextId;
      turn.openTextId = undefined;
      this.emitPart(turn, {
        type: 'text-end',
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      });
    }
  }

  private finishControllerWithError(turn: ActiveTurn, error: Error): void {
    const ctrl = this.detachController(turn);
    if (!ctrl) {
      turn.bufferedParts.push({ type: 'error', error });
      return;
    }
    try {
      ctrl.enqueue({ type: 'error', error });
      ctrl.close();
    } catch {}
  }

  private handleAcpUpdate(s: BridgeSession, update: AcpSessionUpdate): void {
    const kind = update.sessionUpdate;
    if (kind !== 'agent_message_chunk' && kind !== 'agent_thought_chunk') {
      this.recordSession(s, 'session.update', update);
    }
    if (kind === 'session_info_update' && typeof update.title === 'string' && update.title.trim()) {
      const title = update.title.trim();
      if (s.lastTitleSent !== title) {
        s.lastTitleSent = title;
        Effect.runFork(
          this.ctx.session.update({ sessionID: s.sessionID as any, title }).pipe(Effect.catch(() => Effect.void)),
        );
      }
      return;
    }

    if (kind === 'usage_update') {
      if (typeof update.used === 'number' && Number.isFinite(update.used) && update.used > 0) {
        s.lastContextUsed = update.used;
      }
      if (typeof update.size === 'number' && Number.isFinite(update.size) && update.size > 0) {
        this.recordModelContextWindow(s.lastBaseModelId, update.size);
      }
      return;
    }

    const turn = s.activeTurn;
    if (!turn || turn.abortedOnApiError) return;

    if (kind === 'agent_thought_chunk') {
      const text = (update.content as any)?.text;
      if (typeof text !== 'string' || text.length === 0) return;
      this.recordSession(s, 'text.chunk', { channel: 'thought', text });
      this.clearBackgroundDetachTimer(turn);
      if (turn.openTextId) {
        const tid = turn.openTextId;
        turn.openTextId = undefined;
        this.emitPart(turn, {
          type: 'text-end',
          id: tid,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        });
      }
      if (!turn.openReasoningId) {
        turn.openReasoningId = `r_${++turn.partSeq}`;
        this.emitPart(turn, {
          type: 'reasoning-start',
          id: turn.openReasoningId,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        });
      }
      this.emitPart(turn, {
        type: 'reasoning-delta',
        id: turn.openReasoningId,
        delta: text,
      });
      return;
    }

    if (kind === 'agent_message_chunk') {
      const text = (update.content as any)?.text;
      if (typeof text !== 'string' || text.length === 0) return;

      const matched = API_ERROR_ABORT_PATTERN.exec(text)?.[0];
      this.recordSession(s, 'text.chunk', {
        channel: 'message',
        text,
        matched,
        textChunksBefore: turn.textChunks ?? 0,
      });

      if (matched && isApiErrorChunk(text)) {
        turn.abortedOnApiError = true;
        this.recordSession(s, 'breaker.trip', {
          source: 'agent_message_chunk',
          matched,
          bucket: isGlobalBreakerError(text) ? 'global' : quotaBucketForModel(s.lastModelId ?? ''),
          text,
          textChunksBefore: turn.textChunks ?? 0,
        });
        if (isGlobalBreakerError(text)) {
          // Fatal/auth-level: trip the global breaker and tear the session down.
          const rec = this.tripCircuitBreaker(text, 'global');
          s.lastError = rec.reason;
          void this.runStorageRemove(s.sessionID);

          const proc = s.proc;
          const sid = s.acpSessionId;
          s.proc = undefined;
          s.acpSessionId = undefined;
          s.lastModelId = undefined;
          s.lastModeApplied = undefined;
          s.settlingPrompt = undefined;
          if (proc) {
            this.intentionallyDisposed.add(proc);
            this.activeProcs.delete(proc);
            if (!proc.isClosed) {
              if (sid) proc.notifyCancel(sid);
              proc.killImmediate();
            }
          }

          this.finishTurnCleanStop(
            s,
            turn,
            `Antigravity ACP halted immediately after 1st upstream error to prevent retry loops:\n${text.trim()}`,
            'api_error_halted',
          );
        } else {
          // Model-pool quota: trip only this model's bucket and keep the live
          // session intact (proc, acpSessionId, and storage all preserved) so
          // switching to a healthy model in another pool resumes seamlessly.
          const bucket = quotaBucketForModel(s.lastModelId ?? '');
          const rec = this.tripCircuitBreaker(text, bucket);
          s.lastError = rec.reason;
          if (s.proc && !s.proc.isClosed && s.acpSessionId) {
            s.proc.notifyCancel(s.acpSessionId);
          }

          this.finishTurnCleanStop(
            s,
            turn,
            `Antigravity ACP halted this turn on a ${bucket} quota error (60s cooldown for ${bucket} models — other model pools are unaffected, switch models to continue immediately):\n${text.trim()}`,
            'quota_cooldown',
          );
        }
        this.notifyChanged(s.sessionID);
        return;
      }
      if (matched) {
        // Assistant prose mentioning an error token (e.g. a markdown table
        // about quota handling): keep streaming, never trip the breaker.
        this.recordSession(s, 'breaker.skip', {
          source: 'agent_message_chunk',
          matched,
          reason: 'not-a-standalone-error',
          text,
          textChunksBefore: turn.textChunks ?? 0,
        });
      }

      if (turn.openReasoningId) {
        const rid = turn.openReasoningId;
        turn.openReasoningId = undefined;
        this.emitPart(turn, {
          type: 'reasoning-end',
          id: rid,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        });
      }
      if (!turn.openTextId) {
        turn.openTextId = `t_${++turn.partSeq}`;
        this.emitPart(turn, {
          type: 'text-start',
          id: turn.openTextId,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        });
      }
      this.emitPart(turn, {
        type: 'text-delta',
        id: turn.openTextId,
        delta: text,
      });
      turn.textChunks = (turn.textChunks ?? 0) + 1;
      if (this.hasNativeSubagentPendingOrRunning(turn)) {
        turn.sawTextAfterSubagentLaunch = true;
        this.scheduleBackgroundSubagentDetach(s, turn);
      }
      return;
    }

    if (kind === 'tool_call' || kind === 'tool_call_update') {
      const callId = String(update.toolCallId ?? '');
      if (!callId) return;

      const nativeCall = turn.nativeSubagentCalls?.get(callId);
      if (nativeCall) {
        if (update.rawOutput !== undefined) {
          for (const task of nativeCall.tasks) task.rawOutput = update.rawOutput;
        }
        return;
      }
      if (turn.relayedUpdateIds.has(callId)) return;

      const launches = isNativeSubagentUpdate(update as unknown as Record<string, unknown>);
      if (launches) {
        this.startNativeSubagentCall(s, turn, callId, launches);
        return;
      }

      const status = String(update.status ?? '');
      // OpenCode requires the result to use the name emitted on the call.
      let displayName = turn.activeNativeTools.get(callId);
      if (displayName === undefined) {
        const name = String(update.name ?? update.kind ?? 'tool');
        // Relayed MCP calls already have their own OpenCode tool parts.
        if (name.startsWith('mcp_oc_')) {
          turn.relayedUpdateIds.add(callId);
          return;
        }
        if (kind !== 'tool_call') return;

        this.clearBackgroundDetachTimer(turn);
        this.closeOpenBlocks(turn);
        const rawInput = update.rawInput ?? update.args;
        const normalized = normalizeNativeToolCall({
          name: update.name,
          kind: update.kind,
          title: update.title,
          rawInput,
          locations: update.locations,
          shellToolName: resolveShellToolName(s.contextSnapshot?.tools),
        });
        displayName = normalized.toolName;
        turn.activeNativeTools.set(callId, displayName);
        const jsonInput = JSON.stringify(normalized.input);
        (turn.activeNativeToolState ??= new Map()).set(callId, {
          normalized,
          lastInputJson: jsonInput,
        });
        const rawJsonInput = JSON.stringify(rawInput ?? {});
        (turn.nativeToolText ??= new Map()).set(callId, `${name}\n${update.title ?? ''}\n${rawJsonInput}`);
        this.emitPart(turn, {
          type: 'tool-input-start',
          id: callId,
          toolName: displayName,
          providerExecuted: true,
        });
        this.emitPart(turn, {
          type: 'tool-input-delta',
          id: callId,
          delta: jsonInput,
        });
        this.emitPart(turn, {
          type: 'tool-input-end',
          id: callId,
        });
        this.emitPart(turn, {
          type: 'tool-call',
          toolCallId: callId,
          toolName: displayName,
          input: jsonInput,
          providerExecuted: true,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        });
      } else {
        const state = turn.activeNativeToolState?.get(callId);
        if (state && state.normalized.kind !== 'other') {
          const merged = mergeNativeToolCall(state.normalized, {
            title: update.title,
            rawInput: update.rawInput ?? update.args,
            locations: update.locations,
          });
          const mergedJson = JSON.stringify(merged.input);
          if (mergedJson !== state.lastInputJson) {
            state.normalized = merged;
            state.lastInputJson = mergedJson;
            this.emitPart(turn, {
              type: 'tool-call',
              toolCallId: callId,
              toolName: displayName,
              input: mergedJson,
              providerExecuted: true,
              providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
            });
          }
        }
      }

      if (status === 'completed' || status === 'failed' || status === 'error' || status === 'cancelled') {
        const state = turn.activeNativeToolState?.get(callId);
        turn.activeNativeTools.delete(callId);
        turn.activeNativeToolState?.delete(callId);
        const isError = status !== 'completed';
        const resultPayload = state
          ? formatNativeToolResult(state.normalized, update.rawOutput, update, isError, s.cwd)
          : extractToolContentText(update);
        this.emitPart(turn, {
          type: 'tool-result',
          toolCallId: callId,
          toolName: displayName,
          result: (resultPayload ?? { status }) as any,
          isError,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        });

        // If any relayed OpenCode tool calls were waiting for this native tool to settle, flush them now!
        if (turn.pendingMcpCalls.size > 0) {
          this.tryFlushToolCalls(s, turn);
        }
      }
    }
  }

  private startNativeSubagentCall(
    s: BridgeSession,
    turn: ActiveTurn,
    acpToolCallId: string,
    launches: readonly NativeSubagentLaunch[],
  ): void {
    this.clearBackgroundDetachTimer(turn);
    turn.sawTextAfterSubagentLaunch = false;
    this.closeOpenBlocks(turn);
    turn.relayedUpdateIds.add(acpToolCallId);
    const tasks = launches.map((launch, index) => ({
      role: launch.role || 'Antigravity subagent',
      prompt: launch.prompt,
      toolCallId: `subagent_${++turn.partSeq}_${index}`,
      emitted: false,
      completed: false,
      startedAt: Date.now(),
    }));
    (turn.nativeSubagentCalls ??= new Map()).set(acpToolCallId, { tasks });
    for (const task of tasks) void this.prepareNativeSubagentTask(s, turn, task);
  }

  private async prepareNativeSubagentTask(s: BridgeSession, turn: ActiveTurn, task: NativeSubagentTask): Promise<void> {
    const sessionApi = this.ctx.session as any;
    if (
      typeof sessionApi?.get !== 'function' ||
      typeof sessionApi?.create !== 'function' ||
      typeof sessionApi?.prompt !== 'function'
    ) {
      // Older OpenCode cores cannot host a child session. The launch is still
      // reported by agy in the parent, so there is nothing else to display.
      this.diag(s, 'native subagent: session API unavailable', undefined, {
        role: task.role,
      });
      return;
    }

    let childSessionID: string | undefined;
    try {
      const parent: any = await Effect.runPromise(sessionApi.get({ sessionID: s.sessionID }) as any);
      const model = parent?.model ?? undefined;
      if (!model || model.providerID !== ACP_PROVIDER_ID) {
        this.diag(s, 'native subagent: parent model is not the ACP provider');
        return;
      }
      if (s.activeTurn !== turn || turn.finalized) return;

      const title = `${task.role} (@antigravity subagent)`;
      const child: any = await Effect.runPromise(
        sessionApi.create({
          parentID: s.sessionID,
          title,
          model,
          agent: 'general',
          metadata: {
            antigravity: {
              nativeSubagent: true,
              parentSessionID: s.sessionID,
              acpSessionID: s.acpSessionId,
              role: task.role,
            },
          },
        }) as any,
      );
      childSessionID = typeof child?.id === 'string' ? child.id : undefined;
      if (!childSessionID) throw new Error('OpenCode returned no child session id');

      task.childSessionID = childSessionID;
      const replay: NativeSubagentReplay = {
        childSessionID,
        parentSessionID: s.sessionID,
        parentAcpSessionID: s.acpSessionId ?? '',
        role: task.role,
        prompt: task.prompt,
        startedAt: task.startedAt,
        emittedEntryIds: new Set(),
        finished: false,
        parentTurnDone: false,
        task,
        turn,
      };
      task.replay = replay;
      this.subagentReplays.set(childSessionID, replay);
      this.nativeSubagentChildren.add(childSessionID);
      if (this.nativeSubagentChildren.size > 512) {
        const oldest = this.nativeSubagentChildren.values().next().value;
        if (typeof oldest === 'string') this.nativeSubagentChildren.delete(oldest);
      }

      if (s.activeTurn === turn && !turn.finalized) {
        this.emitNativeSubagentTaskCall(turn, replay, task);
      }
      if (turn.finalized || replay.finished || !this.subagentReplays.has(childSessionID)) {
        this.completeNativeSubagentReplay(
          replay,
          undefined,
          'The Antigravity turn ended before this subagent transcript view started.',
        );
        return;
      }

      const prompt = sessionApi.prompt({
        sessionID: childSessionID,
        text: task.prompt.trim() || task.role,
        metadata: {
          antigravity: {
            nativeSubagent: true,
            role: task.role,
            parentSessionID: s.sessionID,
          },
        },
      }) as Effect.Effect<any, any>;
      Effect.runFork(
        prompt.pipe(
          Effect.catch((error: unknown) =>
            Effect.sync(() => {
              const message = error instanceof Error ? error.message : String(error);
              this.completeNativeSubagentReplay(replay, undefined, message);
            }),
          ),
        ),
      );
      if (
        s.activeTurn === turn &&
        !turn.finalized &&
        !turn.detachedForBackgroundSubagent &&
        turn.sawTextAfterSubagentLaunch
      ) {
        this.scheduleBackgroundSubagentDetach(s, turn);
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      this.diag(s, 'native subagent: could not create the child session', message, {
        role: task.role,
      });
      if (childSessionID) {
        const replay = this.subagentReplays.get(childSessionID);
        if (replay) this.completeNativeSubagentReplay(replay, undefined, message);
      }
    }
  }

  private emitNativeSubagentTaskCall(turn: ActiveTurn, replay: NativeSubagentReplay, task: NativeSubagentTask): void {
    if (task.emitted || task.completed) return;
    this.closeOpenBlocks(turn);
    const input = {
      agent: 'antigravity',
      description: task.role,
      prompt: task.prompt,
    };
    const jsonInput = JSON.stringify(input);
    (turn.nativeToolText ??= new Map()).set(task.toolCallId, `subagent\n${task.role}\n${jsonInput}`);
    this.emitPart(turn, {
      type: 'tool-input-start',
      id: task.toolCallId,
      toolName: 'subagent',
      providerExecuted: true,
    });
    this.emitPart(turn, {
      type: 'tool-input-delta',
      id: task.toolCallId,
      delta: jsonInput,
    });
    this.emitPart(turn, {
      type: 'tool-input-end',
      id: task.toolCallId,
    });
    this.emitPart(turn, {
      type: 'tool-call',
      toolCallId: task.toolCallId,
      toolName: 'subagent',
      input: jsonInput,
      providerExecuted: true,
      providerMetadata: {
        [ACP_PROVIDER_ID]: {
          acp: true,
          nativeSubagent: true,
          role: task.role,
          conversationId: replay.conversationId,
        },
      },
    });
    task.emitted = true;
  }

  private completeNativeSubagentReplay(replay: NativeSubagentReplay, finalText?: string, error?: string): void {
    if (replay.finished) return;
    replay.finished = true;
    this.subagentReplays.delete(replay.childSessionID);
    const turn = replay.turn;
    const task = replay.task;
    if (turn && task) this.finishNativeSubagentTask(turn, task, { finalText, error });
  }

  private clearBackgroundDetachTimer(turn: ActiveTurn): void {
    if (turn.backgroundDetachTimer) {
      clearTimeout(turn.backgroundDetachTimer);
      turn.backgroundDetachTimer = undefined;
    }
  }

  private hasRunningNativeSubagentReplay(turn: ActiveTurn): boolean {
    for (const call of turn.nativeSubagentCalls?.values() ?? []) {
      for (const task of call.tasks) {
        if (!task.completed && task.emitted && task.replay && !task.replay.finished) {
          return true;
        }
      }
    }
    for (const replay of turn.detachedSubagentReplays ?? []) {
      if (!replay.finished) return true;
    }
    return false;
  }

  private hasNativeSubagentPendingOrRunning(turn: ActiveTurn): boolean {
    if (turn.nativeSubagentCalls && turn.nativeSubagentCalls.size > 0) return true;
    for (const replay of turn.detachedSubagentReplays ?? []) {
      if (!replay.finished) return true;
    }
    return false;
  }

  private scheduleBackgroundSubagentDetach(s: BridgeSession, turn: ActiveTurn): void {
    this.clearBackgroundDetachTimer(turn);
    if (
      this.disposed ||
      s.activeTurn !== turn ||
      !turn.controller ||
      turn.promptSettled ||
      turn.abortedOnApiError ||
      turn.finalized ||
      turn.detachedForBackgroundSubagent
    ) {
      return;
    }
    turn.backgroundDetachTimer = setTimeout(() => {
      turn.backgroundDetachTimer = undefined;
      this.detachTurnForBackgroundSubagent(s, turn);
    }, this.backgroundSubagentDetachMs);
  }

  /**
   * `agy acp` holds `session/prompt` open while a background native subagent
   * runs, so without detaching Turn 1 the user never receives the parent's
   * initial "spawned a subagent..." message until the subagent finishes (and
   * both replies merge into one message).
   *
   * Once the parent has emitted post-launch text and gone quiet while a child
   * replay is still running, close Turn 1 cleanly and keep `s.activeTurn`
   * buffering in the background. When the child finishes, OpenCode's
   * `<background-result>` wake-up re-attaches `doStream` to deliver Turn 2.
   */
  private detachTurnForBackgroundSubagent(s: BridgeSession, turn: ActiveTurn): void {
    this.clearBackgroundDetachTimer(turn);
    if (
      this.disposed ||
      s.activeTurn !== turn ||
      !turn.controller ||
      turn.promptSettled ||
      turn.abortedOnApiError ||
      turn.finalized ||
      turn.detachedForBackgroundSubagent ||
      turn.activeNativeTools.size > 0 ||
      turn.pendingMcpCalls.size > 0 ||
      turn.dispatchedCallIds.size > 0 ||
      turn.openReasoningId !== undefined ||
      !turn.sawTextAfterSubagentLaunch ||
      !this.hasRunningNativeSubagentReplay(turn)
    ) {
      return;
    }

    this.closeOpenBlocks(turn);
    for (const call of [...(turn.nativeSubagentCalls?.values() ?? [])]) {
      for (const task of call.tasks) {
        if (task.completed || !task.emitted) continue;
        this.finishNativeSubagentTask(turn, task, {
          state: 'running',
          stopReplay: false,
          note: 'Running in the background. Its live transcript is in the linked child session.',
        });
      }
    }

    this.emitPart(turn, {
      type: 'finish',
      finishReason: { unified: 'stop', raw: 'end_turn' },
      usage: buildUsage(undefined, s.lastContextUsed),
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    });

    const ctrl = this.detachController(turn);
    try {
      ctrl?.close();
    } catch {}
    turn.detachedForBackgroundSubagent = true;
    turn.sawTextAfterSubagentLaunch = false;
    this.notifyChanged(s.sessionID);
  }

  private markNativeSubagentReplaysParentDone(turn: ActiveTurn): void {
    const now = Date.now();
    for (const call of turn.nativeSubagentCalls?.values() ?? []) {
      for (const task of call.tasks) {
        if (task.replay) {
          task.replay.parentTurnDone = true;
          task.replay.parentTurnDoneAt ??= now;
        }
      }
    }
    for (const replay of turn.detachedSubagentReplays ?? []) {
      replay.parentTurnDone = true;
      replay.parentTurnDoneAt ??= now;
    }
  }

  private finishNativeSubagentTask(
    turn: ActiveTurn,
    task: NativeSubagentTask,
    opts: {
      finalText?: string;
      error?: string;
      note?: string;
      state?: 'running' | 'completed' | 'error';
      stopReplay?: boolean;
    } = {},
  ): void {
    if (task.completed) return;
    task.completed = true;
    if (task.replay && opts.stopReplay !== false) {
      task.replay.finished = true;
      this.subagentReplays.delete(task.replay.childSessionID);
    } else if (task.replay && opts.stopReplay === false) {
      (turn.detachedSubagentReplays ??= new Set()).add(task.replay);
    }
    for (const [key, call] of turn.nativeSubagentCalls ?? []) {
      if (call.tasks.every((item) => item.completed)) {
        turn.nativeSubagentCalls?.delete(key);
      }
    }
    if (!task.emitted) return;
    const childSessionID = task.childSessionID;
    if (!childSessionID) return;

    this.closeOpenBlocks(turn);
    const text = opts.finalText?.trim();
    const note = opts.note?.trim();
    const body = text
      ? text
      : opts.error
        ? `The Antigravity subagent failed: ${opts.error}`
        : note
          ? note
          : 'The Antigravity subagent finished without a text transcript.';
    const state = opts.state ?? (opts.error ? 'error' : 'completed');
    const output = `<task id="${childSessionID}" state="${state}">\n<task_result>\n${body}\n</task_result>\n</task>`;
    const metadata: Record<string, unknown> = {
      sessionID: childSessionID,
      // Legacy v1 UIs read `sessionId`; harmless on v2.
      sessionId: childSessionID,
      parentSessionId: task.replay?.parentSessionID,
      antigravity: {
        nativeSubagent: true,
        conversationId: task.replay?.conversationId,
        role: task.role,
      },
    };
    if (task.replay?.conversationId) {
      metadata.antigravityConversationId = task.replay.conversationId;
    }
    this.emitPart(turn, {
      type: 'tool-result',
      toolCallId: task.toolCallId,
      toolName: 'subagent',
      result: {
        title: task.role,
        metadata: metadata as any,
        output,
      },
      isError: Boolean(opts.error),
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true, nativeSubagent: true } },
    });
  }

  private finishAllNativeSubagents(turn: ActiveTurn, reason: string): void {
    turn.finalized = true;
    this.clearBackgroundDetachTimer(turn);
    const calls = [...(turn.nativeSubagentCalls?.values() ?? [])];
    turn.nativeSubagentCalls?.clear();
    for (const replay of turn.detachedSubagentReplays ?? []) {
      replay.parentTurnDone = true;
      replay.parentTurnDoneAt ??= Date.now();
    }
    turn.detachedSubagentReplays?.clear();
    for (const call of calls) {
      for (const task of call.tasks) {
        if (task.completed) continue;
        if (task.replay) {
          // Keep reading after the parent turn: the child writes its closing
          // assistant step just after it messages the parent. The replay pump
          // stops on its own once the transcript settles.
          task.replay.parentTurnDone = true;
          task.replay.parentTurnDoneAt = Date.now();
        }
        if (task.emitted) {
          this.finishNativeSubagentTask(turn, task, {
            stopReplay: false,
            note:
              reason === 'interrupted'
                ? 'The Antigravity turn was interrupted while this subagent was still running. Its native transcript is in the child session.'
                : "Antigravity's native subagent transcript is in the linked child session.",
          });
        } else {
          task.completed = true;
        }
      }
    }
  }

  /** Closes agy's ask_question call; the OpenCode question part shows the answer. */
  private settleNativeToolForUserInput(turn: ActiveTurn, toolCallId: string): void {
    const toolName = turn.activeNativeTools.get(toolCallId);
    if (toolName === undefined) return;
    turn.activeNativeTools.delete(toolCallId);
    turn.activeNativeToolState?.delete(toolCallId);
    turn.relayedUpdateIds.add(toolCallId);
    this.emitPart(turn, {
      type: 'tool-result',
      toolCallId,
      toolName,
      result: { status: 'asked', message: "Asked the user with OpenCode's question tool." },
      isError: false,
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    });
  }

  private finishUnconfirmedNativeTools(turn: ActiveTurn): void {
    for (const [toolCallId, toolName] of turn.activeNativeTools) {
      this.emitPart(turn, {
        type: 'tool-result',
        toolCallId,
        toolName,
        result: {
          status: 'unknown',
          message: 'ACP did not report a final status for this tool call.',
        },
        isError: true,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      });
    }
    turn.activeNativeTools.clear();
    turn.activeNativeToolState?.clear();
  }

  private finalizeTurnStop(s: BridgeSession, turn: ActiveTurn): void {
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer);
      turn.flushTimer = undefined;
    }
    this.clearBackgroundDetachTimer(turn);
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true;
        try {
          call.abortCleanup?.();
        } catch {}
        call.abortCleanup = undefined;
        call.resolve({
          content: [{ type: 'text', text: 'Turn ended before OpenCode tool dispatch.' }],
          isError: true,
        });
      } else {
        try {
          call.abortCleanup?.();
        } catch {}
        call.abortCleanup = undefined;
      }
    }
    turn.pendingMcpCalls.clear();
    turn.dispatchedCallIds.clear();
    this.finishAllNativeSubagents(turn, 'turn-ended');

    this.closeOpenBlocks(turn);
    this.finishUnconfirmedNativeTools(turn);

    const stopReason = turn.promptResult?.stopReason;
    const unified: LanguageModelV3FinishReason['unified'] = stopReason === 'max_tokens' ? 'length' : 'stop';

    this.emitPart(turn, {
      type: 'finish',
      finishReason: { unified, raw: stopReason ?? 'end_turn' },
      usage: buildUsage(turn.promptResult?.usage, s.lastContextUsed),
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    });

    const ctrl = this.detachController(turn);
    try {
      ctrl?.close();
    } catch {}
    if (s.activeTurn === turn) {
      s.activeTurn = undefined;
    }
    this.notifyChanged(s.sessionID);
  }

  /**
   * A no-op model response for a harness notice that must not reach agy or be
   * shown. `localStatus` keeps it out of handoff history, like the other local
   * status streams.
   */
  private createImmediateFinishStream(rawFinish: string): ReadableStream<LanguageModelV3StreamPart> {
    const localMeta = { providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } } as const;
    return new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        controller.enqueue({ type: 'stream-start', warnings: [] });
        controller.enqueue({
          type: 'finish',
          finishReason: { unified: 'stop', raw: rawFinish },
          usage: buildUsage(),
          ...localMeta,
        });
        controller.close();
      },
    });
  }

  private createImmediateTextStream(text: string, rawFinish: string): ReadableStream<LanguageModelV3StreamPart> {
    // Local harness statuses (cooldown blocks, restarts, missing CLI), not
    // turns that ran through `agy acp`. Tagged with a localStatus marker so
    // hasUnseenNonAcpAssistantHistory skips them: they are neither a completed
    // ACP handoff checkpoint nor a foreign model turn.
    const id = 't_1';
    const localMeta = { providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } } as const;
    return new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        controller.enqueue({ type: 'stream-start', warnings: [] });
        controller.enqueue({
          type: 'text-start',
          id,
          ...localMeta,
        });
        controller.enqueue({ type: 'text-delta', id, delta: text });
        controller.enqueue({
          type: 'text-end',
          id,
          ...localMeta,
        });
        controller.enqueue({
          type: 'finish',
          finishReason: { unified: 'stop', raw: rawFinish },
          usage: buildUsage(),
          ...localMeta,
        });
        controller.close();
      },
    });
  }

  private emitNativeReplayEntry(
    emit: (part: LanguageModelV3StreamPart) => void,
    replay: NativeSubagentReplay,
    entry: NativeTranscriptEntry,
  ): void {
    if (entry.kind === 'reasoning') {
      const id = `sr_${entry.id}`;
      emit({
        type: 'reasoning-start',
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true, nativeSubagent: true } },
      });
      emit({ type: 'reasoning-delta', id, delta: entry.text });
      emit({
        type: 'reasoning-end',
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true, nativeSubagent: true } },
      });
      return;
    }

    if (entry.kind === 'user' || entry.kind === 'error') {
      const id = `st_${entry.id}`;
      const text =
        entry.kind === 'user' ? `\n\n**User message**\n\n${entry.text}\n\n` : `\n\n**Error**\n\n${entry.message}\n\n`;
      emit({
        type: 'text-start',
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true, nativeSubagent: true } },
      });
      emit({ type: 'text-delta', id, delta: text });
      emit({
        type: 'text-end',
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true, nativeSubagent: true } },
      });
      return;
    }

    if (entry.kind === 'assistant') {
      const id = `st_${entry.id}`;
      emit({
        type: 'text-start',
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true, nativeSubagent: true } },
      });
      emit({ type: 'text-delta', id, delta: entry.text });
      emit({
        type: 'text-end',
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true, nativeSubagent: true } },
      });
      return;
    }

    if (entry.kind !== 'tool' || entry.status === 'running') return;
    const input = entry.input as Record<string, unknown> | undefined;
    const lower = entry.name.trim().toLowerCase();
    const parentSession = this.sessions.get(replay.parentSessionID);
    const normalized = normalizeNativeToolCall({
      name: entry.name,
      rawInput: input,
      shellToolName: resolveShellToolName(parentSession?.contextSnapshot?.tools),
    });
    let toolName = normalized.toolName;
    let toolInput: Record<string, unknown> = normalized.input;
    if (normalized.kind === 'other' && (lower === 'grep_search' || lower === 'find_by_name')) {
      const pattern =
        (typeof input?.Query === 'string' && input.Query) ||
        (typeof input?.Pattern === 'string' && input.Pattern) ||
        (typeof input?.query === 'string' && input.query);
      const searchPath =
        (typeof input?.SearchPath === 'string' && input.SearchPath) ||
        (typeof input?.SearchDirectory === 'string' && input.SearchDirectory);
      toolName = lower === 'grep_search' ? 'grep' : 'glob';
      toolInput = {
        ...(pattern ? { pattern, query: pattern } : {}),
        ...(searchPath ? { path: searchPath } : {}),
      };
    }

    const callId = `nt_${entry.id}`;
    const jsonInput = JSON.stringify(toolInput);
    const isError = entry.status === 'failed';
    const resultPayload =
      normalized.kind !== 'other'
        ? formatNativeToolResult(
            normalized,
            entry.output,
            { status: entry.status },
            isError,
            parentSession?.cwd ?? this.defaultCwd,
          )
        : (entry.output ?? (isError ? 'Tool failed.' : 'Tool completed.'));
    emit({
      type: 'tool-input-start',
      id: callId,
      toolName,
      providerExecuted: true,
    });
    emit({ type: 'tool-input-delta', id: callId, delta: jsonInput });
    emit({ type: 'tool-input-end', id: callId });
    emit({
      type: 'tool-call',
      toolCallId: callId,
      toolName,
      input: jsonInput,
      providerExecuted: true,
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true, nativeSubagent: true } },
    });
    emit({
      type: 'tool-result',
      toolCallId: callId,
      toolName,
      result: resultPayload as any,
      isError,
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true, nativeSubagent: true } },
    });
  }

  private createNativeSubagentReplayStream(
    replay: NativeSubagentReplay,
    abortSignal?: AbortSignal,
  ): ReadableStream<LanguageModelV3StreamPart> {
    const bridge = this;
    return new ReadableStream<LanguageModelV3StreamPart>({
      start(controller) {
        let closed = false;
        const emit = (part: LanguageModelV3StreamPart) => {
          if (closed) return;
          try {
            controller.enqueue(part);
          } catch {
            closed = true;
          }
        };
        const finish = (finalText?: string, error?: string) => {
          if (closed) return;
          bridge.completeNativeSubagentReplay(replay, finalText, error);
          try {
            controller.close();
          } catch {}
          closed = true;
        };
        emit({ type: 'stream-start', warnings: [] });
        void (async () => {
          let finalText = '';
          let error: string | undefined;
          let lastSignature = '';
          let stableSince = Date.now();
          const deadline = Date.now() + 30 * 60 * 1000;
          try {
            while (!replay.finished) {
              if (abortSignal?.aborted) break;
              if (!replay.conversationId) {
                const resolved = await resolveNativeSubagent({
                  rootSessionId: replay.parentAcpSessionID,
                  launch: { role: replay.role, prompt: replay.prompt },
                  claimed: bridge.claimedSubagentConversations,
                  sinceMs: replay.startedAt,
                  rawOutput: replay.task?.rawOutput,
                });
                if (resolved) {
                  replay.conversationId = resolved.conversationId;
                  bridge.claimedSubagentConversations.add(resolved.conversationId);
                  if (bridge.claimedSubagentConversations.size > 512) {
                    bridge.claimedSubagentConversations.clear();
                    bridge.claimedSubagentConversations.add(resolved.conversationId);
                  }
                }
              }
              if (replay.conversationId) {
                const transcript = await readNativeSubagentTranscript({
                  conversationId: replay.conversationId,
                  prompt: replay.prompt,
                });
                for (const entry of transcript.entries) {
                  if (replay.emittedEntryIds.has(entry.id)) continue;
                  if (entry.kind === 'tool' && entry.status === 'running') continue;
                  bridge.emitNativeReplayEntry(emit, replay, entry);
                  replay.emittedEntryIds.add(entry.id);
                }
                if (transcript.finalText) finalText = transcript.finalText;
                const last = transcript.entries.at(-1);
                const signature = `${transcript.entries.length}:${last?.id ?? ''}:${last?.kind ?? ''}`;
                if (signature !== lastSignature) {
                  lastSignature = signature;
                  stableSince = Date.now();
                }
                // A planner reply with text and no tool calls ends the child's
                // turn. Wait briefly for the next line so an interim status is
                // not mistaken for the final answer.
                if (transcript.complete && Date.now() - stableSince >= 500) break;
              }
              if (replay.finished) break;
              if (replay.parentTurnDone) {
                replay.parentTurnDoneAt ??= Date.now();
                // The child's closing step can land just after the parent
                // replies; keep tailing for a short grace period.
                if (Date.now() - replay.parentTurnDoneAt >= 15_000) break;
              }
              if (Date.now() > deadline) {
                error = 'Timed out while reading the Antigravity subagent transcript.';
                break;
              }
              await new Promise((resolve) => setTimeout(resolve, 500));
            }
          } catch (cause) {
            error = cause instanceof Error ? cause.message : String(cause ?? 'Transcript read failed');
          }
          if (!finalText && replay.emittedEntryIds.size === 0 && !error) {
            const note = replay.parentTurnDone
              ? "The Antigravity turn ended before this subagent's transcript was available."
              : "No transcript was found for this Antigravity subagent. Its native conversation is still in Antigravity's profile.";
            const id = 'st_note';
            emit({
              type: 'text-start',
              id,
              providerMetadata: { [ACP_PROVIDER_ID]: { acp: true, nativeSubagent: true } },
            });
            emit({ type: 'text-delta', id, delta: note });
            emit({
              type: 'text-end',
              id,
              providerMetadata: { [ACP_PROVIDER_ID]: { acp: true, nativeSubagent: true } },
            });
          }
          emit({
            type: 'finish',
            finishReason: { unified: 'stop', raw: error ? 'subagent_error' : 'end_turn' },
            usage: buildUsage(),
            providerMetadata: { [ACP_PROVIDER_ID]: { acp: true, nativeSubagent: true } },
          });
          finish(finalText, error);
        })();
      },
      cancel() {
        bridge.completeNativeSubagentReplay(replay, undefined, 'The subagent transcript view was cancelled.');
      },
    });
  }

  createLanguageModel(modelID: string): LanguageModelV3 {
    const bridge = this;
    return {
      specificationVersion: 'v3',
      provider: ACP_PROVIDER_ID,
      modelId: modelID,
      supportedUrls: {},
      async doGenerate(options: LanguageModelV3CallOptions) {
        const { stream } = await this.doStream(options);
        const reader = stream.getReader();
        const texts: string[] = [];
        const reasonings: string[] = [];
        let finishReason: LanguageModelV3FinishReason = { unified: 'stop', raw: 'stop' };
        let usage: LanguageModelV3Usage = buildUsage();

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value.type === 'text-delta') texts.push(value.delta);
          else if (value.type === 'reasoning-delta') reasonings.push(value.delta);
          else if (value.type === 'finish') {
            finishReason = value.finishReason;
            usage = value.usage;
          } else if (value.type === 'error') {
            throw value.error;
          }
        }
        const content: any[] = [];
        if (reasonings.length > 0) content.push({ type: 'reasoning', text: reasonings.join('') });
        if (texts.length > 0) content.push({ type: 'text', text: texts.join('') });
        return {
          content,
          finishReason,
          usage,
          warnings: [],
        };
      },
      async doStream(options: LanguageModelV3CallOptions) {
        if (bridge.disposed) {
          return {
            stream: bridge.createImmediateTextStream(
              'Antigravity ACP plugin was disabled or reloaded. Send a new message to continue.',
              'plugin_disposed',
            ),
          };
        }
        const hdrs = options.headers ?? {};
        const sessionID = String(hdrs['x-opencode-session-id'] ?? '__default__');
        const requestKind = String(hdrs['x-opencode-request-kind'] ?? 'primary');
        const variant = String(hdrs['x-opencode-variant'] ?? '') || undefined;
        if (requestKind === 'compaction') {
          return {
            stream: bridge.createImmediateTextStream(COMPACTION_DISABLED_SUMMARY, 'compaction_disabled'),
          };
        }
        const nativeReplay = bridge.subagentReplays.get(sessionID);
        if (nativeReplay) {
          return {
            stream: bridge.createNativeSubagentReplayStream(nativeReplay, options.abortSignal),
          };
        }
        if (!bridge.sessions.get(sessionID)?.activeTurn && bridge.isNativeSubagentNotice(options.prompt)) {
          return {
            stream: bridge.createImmediateFinishStream('native_subagent_notice'),
          };
        }
        const s = bridge.getOrCreateSession(sessionID);

        // Check if this is an OpenCode tool-result continuation step for an active ACP turn
        const existingTurn = s.activeTurn;
        if (
          existingTurn &&
          existingTurn.detachedForBackgroundSubagent &&
          bridge.isNativeSubagentNotice(options.prompt)
        ) {
          existingTurn.detachedForBackgroundSubagent = false;
          bridge.notifyChanged(sessionID);
          const stream = bridge.createBoundStream(s, existingTurn, options.abortSignal, (controller) => {
            while (existingTurn.bufferedParts.length > 0) {
              controller.enqueue(existingTurn.bufferedParts.shift()!);
            }
            if (existingTurn.promptSettled) {
              if (existingTurn.promptError) {
                bridge.finishControllerWithError(existingTurn, existingTurn.promptError);
                if (s.activeTurn === existingTurn) s.activeTurn = undefined;
                bridge.notifyChanged(sessionID);
              } else {
                bridge.finalizeTurnStop(s, existingTurn);
              }
            } else if (!existingTurn.flushTimer && existingTurn.pendingMcpCalls.size > 0) {
              bridge.scheduleFlushToolCalls(s, existingTurn);
            }
          });
          return { stream };
        }
        if (existingTurn && existingTurn.dispatchedCallIds.size > 0) {
          const matchedResults = extractToolResultsFromPrompt(options.prompt, existingTurn.dispatchedCallIds);
          if (matchedResults.size > 0) {
            const stream = bridge.createBoundStream(s, existingTurn, options.abortSignal, (controller) => {
              while (existingTurn.bufferedParts.length > 0) {
                controller.enqueue(existingTurn.bufferedParts.shift()!);
              }

              // Feed OpenCode's tool results back into the waiting HTTP MCP calls
              for (const callId of [...existingTurn.dispatchedCallIds]) {
                existingTurn.dispatchedCallIds.delete(callId);
                const pending = existingTurn.pendingMcpCalls.get(callId);
                if (!pending) continue;
                existingTurn.pendingMcpCalls.delete(callId);
                if (!pending.resolved) {
                  pending.resolved = true;
                  try {
                    pending.abortCleanup?.();
                  } catch {}
                  pending.abortCleanup = undefined;
                  const res = matchedResults.get(callId) ?? {
                    text: 'Tool result missing for ' + callId,
                    isError: true,
                  };
                  pending.resolve({
                    content: [{ type: 'text', text: res.text }],
                    isError: res.isError,
                  });
                } else {
                  try {
                    pending.abortCleanup?.();
                  } catch {}
                  pending.abortCleanup = undefined;
                }
              }

              if (existingTurn.promptSettled) {
                if (existingTurn.promptError) {
                  bridge.finishControllerWithError(existingTurn, existingTurn.promptError);
                  s.activeTurn = undefined;
                } else {
                  bridge.finalizeTurnStop(s, existingTurn);
                }
              } else if (!existingTurn.flushTimer && existingTurn.pendingMcpCalls.size > 0) {
                bridge.scheduleFlushToolCalls(s, existingTurn);
              }
            });
            return { stream };
          }

          // Mismatched turn (user interrupted & sent new prompt): tear down stale activeTurn
          await bridge.handleInterrupt(sessionID, 'Superseded by new prompt');
        } else if (existingTurn) {
          await bridge.handleInterrupt(sessionID, 'Superseded by new prompt');
        }

        if (isSyntheticRestartAfterError(options.prompt)) {
          return {
            stream: bridge.createImmediateTextStream(
              'Skipped auto-resume after server restart because the previous Antigravity turn halted on an API error. Send a new message when ready.',
              'restart_skipped',
            ),
          };
        }

        await bridge.loadPersistedCooldown();

        // Per-pool breaker: the global cooldown blocks everything, otherwise
        // only the current turn's quota pool is gated — switching pools works
        // with zero lockout.
        const activeCooldown = bridge.cooldownForModel(modelID);
        if (activeCooldown) {
          const secs = Math.ceil((activeCooldown.until - Date.now()) / 1000);
          return {
            stream: bridge.createImmediateTextStream(
              `Antigravity ACP cooldown active (${secs}s remaining) after upstream API error (${activeCooldown.reason}) to protect your account from retry loops.`,
              'circuit_open',
            ),
          };
        }

        // A real turn is starting on this session: it is no longer an idle
        // warmed session, so drop it from the LRU pool (eviction only bounds
        // sessions that never ran a turn).
        bridge.untrackWarmedIdle(sessionID);

        // Foreground reservation: protects `s.proc` from idle-LRU eviction
        // while ensureAcpSession / setModel await. Released once s.activeTurn
        // is installed (which then protects the session) or on early exit.
        s.foregroundCount = (s.foregroundCount ?? 0) + 1;
        try {
          // A quota-cancelled prompt resolves asynchronously server-side; don't
          // fire a new prompt on the same live proc until the previous one has
          // settled. `s.settlingPrompt` stays installed as the shared recovery
          // barrier until the cancelled prompt settles OR the wedged proc is
          // replaced (including storage cleanup) — it is never cleared before
          // awaiting, so concurrent follow-ups all join the same barrier instead
          // of racing past it. Bounded wait — a wedged proc is torn down instead.
          // The wait is tied to the exact proc + startGeneration that owned the
          // prompt: only that owner is disposed, and only if still current.
          const settling = s.settlingPrompt;
          const settlingProc = s.proc;
          const settlingGeneration = s.startGeneration;
          if (settling) {
            let settleTimer: ReturnType<typeof setTimeout> | undefined;
            const hung = await Promise.race([
              settling.then(
                () => false,
                () => false,
              ),
              new Promise<true>((resolve) => {
                settleTimer = setTimeout(() => resolve(true), SETTLING_PROMPT_TIMEOUT_MS);
              }),
            ]);
            if (settleTimer) clearTimeout(settleTimer);
            if (hung) {
              if (
                settlingProc &&
                !settlingProc.isClosed &&
                s.proc === settlingProc &&
                s.startGeneration === settlingGeneration &&
                s.settlingPrompt === settling
              ) {
                bridge.intentionallyDisposed.add(settlingProc);
                bridge.activeProcs.delete(settlingProc);
                s.proc = undefined;
                s.acpSessionId = undefined;
                // Drop cached model/mode targets so the replacement proc below
                // is (re)configured instead of inheriting the wedged state.
                s.lastModelId = undefined;
                s.lastModeApplied = undefined;
                s.lastError = 'Previous Antigravity prompt did not settle in time; started a fresh session.';
                // Await the removal so the replacement session below never
                // resumes the wedged id, even if storage is slow.
                await bridge.runStorageRemove(sessionID);
                try {
                  await settlingProc.dispose();
                } catch {}
                // Replaced (including storage cleanup): release the barrier.
                if (s.settlingPrompt === settling) s.settlingPrompt = undefined;
              }
            }
            // Settled path: the tracked prompt clears `s.settlingPrompt` itself
            // on settle; the barrier stays until it does, so a concurrent
            // follow-up still joins it rather than racing past.
          }

          // The settling prompt may have tripped a pool breaker while we waited:
          // recheck AFTER the barrier (and before ensureAcpSession) so the
          // follow-up is blocked for that pool while unrelated pools proceed.
          {
            const postSettleCooldown = bridge.cooldownForModel(modelID);
            if (postSettleCooldown) {
              const secs = Math.ceil((postSettleCooldown.until - Date.now()) / 1000);
              return {
                stream: bridge.createImmediateTextStream(
                  `Antigravity ACP cooldown active (${secs}s remaining) after upstream API error (${postSettleCooldown.reason}) to protect your account from retry loops.`,
                  'circuit_open',
                ),
              };
            }
          }

          // T3-Code-style create_with_handoff (v0.2.0): never hit a thread lock.
          // Normal ACP-to-ACP flow (no unseen non-ACP turns) uses the raw thin
          // prompt; switching back after normal-model turns starts a fresh agy
          // session on the SAME live proc (no respawn/re-auth) and sends a
          // plain-text-only handoff (no tool/reasoning replay).
          const needsHandoff = hasUnseenNonAcpAssistantHistory(options.prompt);
          if (needsHandoff) {
            await bridge.softResetForHandoff(sessionID);
          }

          let ensured: { proc: AcpProcess; acpSessionId: string; freshSession: boolean };
          try {
            ensured = await bridge.ensureAcpSession(s);
          } catch (err) {
            if (err instanceof PluginDisposedError || bridge.disposed) {
              return {
                stream: bridge.createImmediateTextStream(
                  'Antigravity ACP plugin was disabled or reloaded. Send a new message to continue.',
                  'plugin_disposed',
                ),
              };
            }
            if (err instanceof AgyNotFoundError || (err as NodeJS.ErrnoException)?.code === 'ENOENT') {
              const msg = err instanceof Error ? err.message : String(err);
              s.lastError = msg;
              bridge.notifyChanged(sessionID);
              return {
                stream: bridge.createImmediateTextStream(msg, 'agy_unavailable'),
              };
            }
            throw err;
          }
          let { proc, acpSessionId, freshSession } = ensured;
          let ensuredGeneration = s.startGeneration;

          // Apply model + thinking level target.
          // Effort variants without per-effort ACP model ids (acpModelId ===
          // baseModelId, e.g. Orchestrator config-option variants) are applied
          // via the `thought_level` session config option after the model is
          // set, t3code-style; per-effort model ids keep using session/set_model.
          const target = resolveAcpModelTarget(bridge.catalog, modelID, variant);
          const applyModelTarget = async (): Promise<void> => {
            const configOptionThought = target.acpModelId === target.baseModelId ? target.thoughtLevel : undefined;
            // Selection key encodes the effort for config-option variants so
            // switching effort on the same base model re-dispatches
            // thought_level without a redundant session/set_model.
            const selectionKey = configOptionThought
              ? `${target.acpModelId}#${configOptionThought}`
              : target.acpModelId;
            s.lastBaseModelId = target.baseModelId;
            if (s.lastModelId === selectionKey) return;
            const sameBaseModel = s.lastModelId?.startsWith(`${target.acpModelId}#`);
            if (!sameBaseModel) {
              try {
                await proc.setModel(acpSessionId, target.acpModelId);
              } catch {
                // Fallback to configOptions if combined ID isn't accepted on a model update
                await proc.setConfigOption(acpSessionId, 'model', target.baseModelId).catch(() => {});
                if (target.thoughtLevel && !configOptionThought) {
                  await proc.setConfigOption(acpSessionId, 'thought_level', target.thoughtLevel).catch((err) => {
                    bridge.diag(s, 'Failed to apply thought_level config option', err, {
                      model: target.baseModelId,
                      thoughtLevel: target.thoughtLevel,
                    });
                  });
                }
              }
            }
            if (configOptionThought !== undefined) {
              await proc.setConfigOption(acpSessionId, 'thought_level', configOptionThought).catch((err) => {
                bridge.diag(s, 'Failed to apply thought_level config option', err, {
                  model: target.acpModelId,
                  thoughtLevel: configOptionThought,
                });
              });
            }
            s.lastModelId = selectionKey;
          };
          await applyModelTarget();

          // A resetSession landing during setModel disposes `proc` and clears the
          // session: revalidate BEFORE installing s.activeTurn or calling
          // proc.prompt. If the session moved on, retry setup with the current
          // session rather than prompting a disposed process. Empty session
          // slots (test-injected ensure stubs that return without installing)
          // are not stale — only a generation bump or a *different* installed
          // proc/id indicates a reset raced us.
          const isStaleInstall = (): boolean =>
            s.startGeneration !== ensuredGeneration ||
            (s.proc !== undefined && s.proc !== proc) ||
            (s.acpSessionId !== undefined && s.acpSessionId !== acpSessionId);
          if (isStaleInstall()) {
            const retry = await bridge.ensureAcpSession(s);
            proc = retry.proc;
            acpSessionId = retry.acpSessionId;
            freshSession = freshSession || retry.freshSession;
            ensuredGeneration = s.startGeneration;
            await applyModelTarget();
            if (isStaleInstall()) {
              throw new StaleAcpStartError();
            }
          }

          // T3-Code-style create_with_handoff: plain-text-only history when
          // switching back after normal-model turns, else raw thin prompt.
          // Zero outer system prompt, zero tool schemas, zero tool/reasoning replay.
          // Fallback: if session/resume failed on an existing ACP thread, the fresh
          // session/new owns no history — hand off prior turns as plain text so the
          // earlier conversation isn't silently lost. Brand-new conversations (a
          // single user turn, nothing prior) stay on the raw thin prompt.
          // pendingFreshHandoff covers the warm path: the fresh install happened
          // in an earlier call, so this turn consumes the flag to restore history.
          const nonSystemTurnCount = options.prompt.filter((m) => m.role !== 'system').length;
          const hadPendingFresh = s.pendingFreshHandoff === true;
          const hadFreshStart = freshSession || hadPendingFresh;
          s.pendingFreshHandoff = undefined;
          if (hadPendingFresh && !freshSession) {
            // Warm-installed fresh session deferred its storage write: persist
            // now that the first real turn consumed the handoff flag.
            await bridge.runStorageSet(sessionID, acpSessionId);
          }
          const promptBlocks =
            needsHandoff || (hadFreshStart && nonSystemTurnCount > 1)
              ? buildTextOnlyHandoffPromptBlocks(options.prompt, { maxChars: 16_000 })
              : buildThinAcpPromptBlocks(options.prompt);

          const turn: ActiveTurn = {
            bufferedParts: [],
            partSeq: 0,
            activeNativeTools: new Map(),
            relayedUpdateIds: new Set(),
            pendingMcpCalls: new Map(),
            dispatchedCallIds: new Set(),
            promptSettled: false,
          };
          s.lastContextUsed = undefined;
          s.activeTurn = turn;
          bridge.recordSession(s, 'turn.start', {
            modelID: s.lastModelId ?? modelID,
            variant,
            mode: s.mode,
            codeMode: s.codeModeEnabled,
            requestKind,
            freshSession,
            hadFreshStart,
            handoff: needsHandoff || (hadFreshStart && nonSystemTurnCount > 1),
            promptBlocks: promptBlocks.length,
            promptChars: promptBlocks.reduce(
              (sum: number, block: any) => sum + (typeof block?.text === 'string' ? block.text.length : 0),
              0,
            ),
          });
          bridge.notifyChanged(sessionID);

          const stream = bridge.createBoundStream(s, turn, options.abortSignal, () => {
            const pending = proc.prompt(acpSessionId, promptBlocks);
            // Track the in-flight prompt so a follow-up turn waits for a
            // cancelled prompt to settle server-side before sending a new one
            // on the same live proc. Never rejects; clears itself on settle.
            const tracked: Promise<void> = pending.then(
              () => {
                if (s.settlingPrompt === tracked) s.settlingPrompt = undefined;
              },
              () => {
                if (s.settlingPrompt === tracked) s.settlingPrompt = undefined;
              },
            );
            s.settlingPrompt = tracked;
            pending
              .then((res) => {
                if (turn.abortedOnApiError || bridge.disposed) return;
                bridge.recordSession(s, 'prompt.result', {
                  stopReason: res?.stopReason,
                  usage: res?.usage,
                });
                turn.promptSettled = true;
                turn.promptResult = res;
                s.lastError = null;
                if (turn.flushTimer) {
                  clearTimeout(turn.flushTimer);
                  turn.flushTimer = undefined;
                }
                bridge.clearBackgroundDetachTimer(turn);
                // Wait if any OpenCode tool call is still mid-roundtrip (shouldn't happen before HTTP reply, unless aborted)
                if (turn.dispatchedCallIds.size === 0 && turn.controller) {
                  bridge.finalizeTurnStop(s, turn);
                } else if (turn.detachedForBackgroundSubagent && !turn.controller) {
                  // Keep s.activeTurn alive so OpenCode's <background-result>
                  // wake-up can re-attach, drain buffered parts, and deliver Turn 2.
                  bridge.markNativeSubagentReplaysParentDone(turn);
                }
              })
              .catch((err) => {
                if (turn.abortedOnApiError || bridge.disposed) return;
                turn.promptSettled = true;
                const error = err instanceof Error ? err : new Error(String(err));
                turn.promptError = error;
                bridge.clearBackgroundDetachTimer(turn);
                bridge.recordSession(s, 'prompt.error', { message: error.message });

                if (API_ERROR_ABORT_PATTERN.test(error.message)) {
                  turn.abortedOnApiError = true;
                  bridge.recordSession(s, 'breaker.trip', {
                    source: 'prompt.error',
                    matched: API_ERROR_ABORT_PATTERN.exec(error.message)?.[0],
                    bucket: isGlobalBreakerError(error.message)
                      ? 'global'
                      : quotaBucketForModel(s.lastModelId ?? modelID),
                    message: error.message,
                    textChunksBefore: turn.textChunks ?? 0,
                  });
                  if (isGlobalBreakerError(error.message)) {
                    // Fatal/auth-level: trip the global breaker and tear the session down.
                    const rec = bridge.tripCircuitBreaker(error.message, 'global');
                    s.lastError = rec.reason;
                    void bridge.runStorageRemove(sessionID);
                    bridge.intentionallyDisposed.add(proc);
                    bridge.activeProcs.delete(proc);
                    if (s.proc === proc) {
                      s.proc = undefined;
                      s.acpSessionId = undefined;
                    }
                    s.lastModelId = undefined;
                    s.lastModeApplied = undefined;
                    s.settlingPrompt = undefined;
                    proc.killImmediate();
                    bridge.finishTurnCleanStop(
                      s,
                      turn,
                      `Antigravity ACP halted immediately after upstream API error to prevent retry loops:\n${error.message}`,
                      'api_error_halted',
                    );
                  } else {
                    // Model-pool quota: trip only this turn's bucket; keep the
                    // live proc, session id, and storage so a healthy pool
                    // resumes the same session seamlessly.
                    const rec = bridge.tripCircuitBreaker(error.message, quotaBucketForModel(s.lastModelId ?? modelID));
                    s.lastError = rec.reason;
                    if (!proc.isClosed) {
                      proc.notifyCancel(acpSessionId);
                    }
                    bridge.finishTurnCleanStop(
                      s,
                      turn,
                      `Antigravity ACP halted this turn on a quota error (60s cooldown for this model pool — other pools are unaffected, switch models to continue immediately):\n${error.message}`,
                      'quota_cooldown',
                    );
                  }
                  bridge.notifyChanged(sessionID);
                  return;
                }

                if (turn.flushTimer) {
                  clearTimeout(turn.flushTimer);
                  turn.flushTimer = undefined;
                }
                for (const c of turn.pendingMcpCalls.values()) {
                  if (!c.resolved) {
                    c.resolved = true;
                    try {
                      c.abortCleanup?.();
                    } catch {}
                    c.abortCleanup = undefined;
                    c.resolve({ content: [{ type: 'text', text: error.message }], isError: true });
                  } else {
                    try {
                      c.abortCleanup?.();
                    } catch {}
                    c.abortCleanup = undefined;
                  }
                }
                turn.pendingMcpCalls.clear();
                turn.dispatchedCallIds.clear();

                s.lastError = error.message;
                if (turn.detachedForBackgroundSubagent && !turn.controller) {
                  bridge.markNativeSubagentReplaysParentDone(turn);
                } else {
                  bridge.finishControllerWithError(turn, error);
                  if (s.activeTurn === turn) s.activeTurn = undefined;
                }
                bridge.notifyChanged(sessionID);
              });
          });

          return { stream };
        } finally {
          s.foregroundCount = Math.max(0, (s.foregroundCount ?? 1) - 1);
        }
      },
    };
  }
}
