/**
 * Antigravity's native subagent support.
 *
 * `agy acp` does not stream a child agent's work over ACP: the launch is a
 * single `invoke_subagent` (or `swarm` add) tool call that settles as soon as
 * the child starts. The child's transcript lives in Antigravity's own profile
 * (`<GEMINI_HOME>/<app-data>/brain/<conversationId>/.system_generated`).
 *
 * This module classifies those native launches, finds the child conversation,
 * and projects its JSONL transcript into the small, stable entry shape the
 * session bridge turns into OpenCode text/tool stream parts.
 */
import { promises as fs } from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const NATIVE_ID = /^[A-Za-z0-9_-]{1,128}$/;
const MAX_TRANSCRIPT_BYTES = 512 * 1024;
const MAX_SUBAGENT_RECORDS = 64;
const MAX_TRANSCRIPT_LINES = 4_000;
const ASSISTANT_TEXT_CAP = 32_000;
const REASONING_TEXT_CAP = 16_000;
const TOOL_TEXT_CAP = 8_000;
const STEP_TEXT_CAP = 4_000;

export interface NativeSubagentLaunch {
  readonly role: string;
  readonly prompt: string;
}

export type NativeTranscriptEntry =
  | { readonly kind: 'reasoning'; readonly id: string; readonly text: string }
  | { readonly kind: 'assistant'; readonly id: string; readonly text: string }
  | { readonly kind: 'user'; readonly id: string; readonly text: string }
  | { readonly kind: 'error'; readonly id: string; readonly message: string }
  | {
      readonly kind: 'tool';
      readonly id: string;
      readonly name: string;
      readonly input: unknown;
      readonly output?: string;
      readonly status: 'running' | 'completed' | 'failed';
    };

export interface NativeSubagentRecord {
  readonly conversationId: string;
  readonly role: string;
  readonly state?: string;
  readonly mtimeMs: number;
}

export interface NativeSubagentTranscript {
  readonly exists: boolean;
  readonly entries: readonly NativeTranscriptEntry[];
  readonly complete: boolean;
  readonly finalText: string;
}

export interface NativeSubagentProfile {
  /** Directories that may contain `brain/` and `conversations/`. */
  readonly roots: readonly string[];
}

const asObject = (value: unknown): Record<string, unknown> | undefined =>
  value !== null && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : undefined;

const asString = (value: unknown): string | undefined => (typeof value === 'string' ? value : undefined);

function expandHome(value: string): string {
  if (value === '~') return os.homedir();
  if (value.startsWith('~/') || value.startsWith('~\\')) {
    return path.join(os.homedir(), value.slice(2));
  }
  return value;
}

/** `GEMINI_HOME`/`GEMINI_DIR` when set, otherwise `~/.gemini`. */
export function geminiHome(env: NodeJS.ProcessEnv = process.env): string {
  const raw = env.GEMINI_HOME?.trim() || env.GEMINI_DIR?.trim();
  return raw ? path.resolve(expandHome(raw)) : path.join(os.homedir(), '.gemini');
}

/**
 * Antigravity stores the ACP runtime under `--app-data-dir` (default
 * `antigravity-cli`). Older T3-Code-style profiles use `antigravity-acp`.
 * Callers may point at a profile root explicitly with `ANTIGRAVITY_APP_DATA_DIR`.
 */
export function nativeSubagentProfile(env: NodeJS.ProcessEnv = process.env): NativeSubagentProfile {
  const roots: string[] = [];
  const home = geminiHome(env);
  const override = env.ANTIGRAVITY_APP_DATA_DIR?.trim() || env.AGY_APP_DATA_DIR?.trim();
  if (override) {
    roots.push(path.isAbsolute(override) ? override : path.join(home, override));
    if (!path.isAbsolute(override)) roots.push(path.join(os.homedir(), override));
  }
  for (const name of ['antigravity-cli', 'antigravity-acp', 'antigravity']) {
    roots.push(path.join(home, name));
  }
  // `GEMINI_HOME` may already point at the app-data directory itself.
  roots.push(home);
  return { roots: [...new Set(roots.map((root) => path.resolve(root)))] };
}

async function isDirectory(target: string): Promise<boolean> {
  try {
    return (await fs.stat(target)).isDirectory();
  } catch {
    return false;
  }
}

async function isFile(target: string): Promise<boolean> {
  try {
    return (await fs.stat(target)).isFile();
  } catch {
    return false;
  }
}

function safeId(value: unknown): string | undefined {
  const text = asString(value)?.trim();
  return text && NATIVE_ID.test(text) ? text : undefined;
}

function roleLabel(value: unknown): string {
  const text = asString(value)?.trim();
  return text ? text.slice(0, 200) : '';
}

function decodeJson(value: unknown): unknown {
  if (typeof value !== 'string') return value;
  const trimmed = value.trim();
  if (!trimmed || (trimmed[0] !== '{' && trimmed[0] !== '[' && trimmed[0] !== '"')) return value;
  try {
    return JSON.parse(trimmed);
  } catch {
    return value;
  }
}

/** A tool's args arrive with each value JSON-encoded as text. */
function decodeToolArguments(value: unknown): unknown {
  const record = asObject(value);
  if (!record) return value;
  return Object.fromEntries(Object.entries(record).map(([key, item]) => [key, decodeJson(item)]));
}

const MAX_SWARM_ADD_LAUNCHES = 64;

function swarmAddLaunches(input: unknown): NativeSubagentLaunch[] | undefined {
  const record = asObject(input);
  if (
    !record ||
    String(record.action ?? '')
      .trim()
      .toLowerCase() !== 'add'
  )
    return undefined;
  const baseName = asString(record.name)?.trim().replace(/^@/, '') ?? '';
  const brief = asString(record.brief)?.trim() ?? '';
  const tasks = Array.isArray(record.tasks)
    ? record.tasks.flatMap((task) => (typeof task === 'string' && task.trim() ? [task.trim()] : []))
    : [];
  const count = Number(record.n);
  const requested = Number.isFinite(count) ? Math.trunc(count) : 0;
  const total = Math.min(Math.max(tasks.length, requested, 1), MAX_SWARM_ADD_LAUNCHES);
  const role = asString(record.role)?.trim() ?? '';
  const suffix = role && role !== 'worker' ? ` (${role})` : '';

  if (total === 1) {
    const task = tasks[0] ?? '';
    return [
      {
        role: baseName ? `@${baseName}${suffix}` : `Swarm worker${suffix}`,
        prompt: brief && task ? `${brief}\n\n${task}` : brief || task,
      },
    ];
  }
  return Array.from({ length: total }, (_, index) => {
    const task = tasks[index] ?? '';
    return {
      role: baseName ? `@${baseName}-${index + 1}${suffix}` : `Swarm worker ${index + 1}${suffix}`,
      prompt: brief && task ? `${brief}\n\n${task}` : task || brief,
    };
  });
}

/** Launch descriptors carried by a native `invoke_subagent`/`start_subagent`/`swarm` call. */
export function nativeSubagentLaunches(rawInput: unknown): NativeSubagentLaunch[] | undefined {
  const record = asObject(rawInput);
  if (!record) return undefined;
  const batch = Array.isArray(record.Subagents) ? record.Subagents : undefined;
  if (batch && batch.length > 0) {
    const launches = batch.flatMap((item) => {
      const entry = asObject(item);
      if (!entry) return [];
      return [
        {
          role: roleLabel(entry.Role ?? entry.role),
          prompt: asString(entry.Prompt ?? entry.prompt)?.trim() ?? '',
        },
      ];
    });
    if (launches.length > 0) return launches;
  }
  const role = asString(record.Role ?? record.role);
  const prompt = asString(record.Prompt ?? record.prompt);
  if (role !== undefined || prompt !== undefined) {
    return [{ role: roleLabel(role), prompt: prompt?.trim() ?? '' }];
  }
  return swarmAddLaunches(record);
}

function isMcpNativeCall(update: Record<string, unknown>): boolean {
  const meta = asObject(update._meta) ?? asObject(update.meta);
  if (meta?.is_mcp_tool_call === true) return true;
  const name = asString(update.name) ?? '';
  return name.startsWith('mcp_') || name.startsWith('mcp__');
}

const SUBAGENT_TOOL_NAMES = new Set(['invoke_subagent', 'start_subagent']);
const SUBAGENT_TITLES = new Set([
  'run invoke_subagent',
  'running invoke_subagent',
  'run invoke_subagent?',
  'run start_subagent',
  'running start_subagent',
  'run start_subagent?',
]);

/**
 * True for a native Antigravity subagent launch. MCP subagent calls are
 * excluded: those are OpenCode tool calls and already get a real task card.
 */
export function isNativeSubagentUpdate(update: Record<string, unknown>): NativeSubagentLaunch[] | undefined {
  if (update.sessionUpdate !== 'tool_call' && update.sessionUpdate !== 'tool_call_update') {
    return undefined;
  }
  if (isMcpNativeCall(update)) return undefined;
  const kind = asString(update.kind);
  if (kind !== undefined && kind !== 'other') return undefined;
  const name = (asString(update.name) ?? '').trim();
  const title = (asString(update.title) ?? '').trim().toLowerCase();
  const swarm = name === 'swarm' || title === 'run swarm' || title === 'running swarm';
  if (!SUBAGENT_TOOL_NAMES.has(name) && !SUBAGENT_TITLES.has(title) && !swarm) {
    return undefined;
  }
  const launches = nativeSubagentLaunches(update.rawInput ?? update.args);
  if (launches && launches.length > 0) return launches;
  // A permission prompt can carry a title but no input; a terminal update may
  // only repeat the tool id. Let the caller keep showing a plain native tool
  // until an update with the launch input arrives.
  return undefined;
}

/** `conversation_id` from a `swarm` add result, or `conversationId`/`logUri` from an invoke result. */
export function conversationIdFromNativeOutput(rawOutput: unknown): string | undefined {
  const text = asString(rawOutput);
  if (text) {
    const direct = safeId(text);
    if (direct) return direct;
    // Results are often a JSON document wrapped in text.
    const start = text.indexOf('{');
    const end = text.lastIndexOf('}');
    if (start !== -1 && end > start) {
      try {
        return conversationIdFromNativeOutput(JSON.parse(text.slice(start, end + 1)));
      } catch {}
    }
    const match = /"conversation(?:_id|Id)"\s*:\s*"([A-Za-z0-9_-]{1,128})"/.exec(text);
    return match?.[1];
  }
  const record = asObject(rawOutput);
  if (!record) return undefined;
  return (
    safeId(record.conversationId) ??
    safeId(record.conversation_id) ??
    safeId(record.childConversationId) ??
    safeId(record.child_conversation_id) ??
    conversationIdFromNativeOutput(record.result) ??
    conversationIdFromNativeOutput(record.output)
  );
}

function normalizeRole(value: string): string {
  const trimmed = value.trim().toLowerCase();
  const swarm = /^swarm worker \((.+)\)$/.exec(trimmed);
  if (swarm?.[1]) return `@${swarm[1].trim()}`;
  return trimmed;
}

function uniqueRoots(roots: readonly string[]): string[] {
  return [...new Set(roots.map((root) => path.resolve(root)))];
}

async function readSubagentRecords(roots: readonly string[], rootSessionId: string): Promise<NativeSubagentRecord[]> {
  if (!NATIVE_ID.test(rootSessionId)) return [];
  const records: NativeSubagentRecord[] = [];
  for (const root of uniqueRoots(roots)) {
    const directory = path.join(root, 'brain', rootSessionId, '.system_generated', 'subagents');
    if (!(await isDirectory(directory))) continue;
    let names: string[] = [];
    try {
      names = await fs.readdir(directory);
    } catch {
      continue;
    }
    names = names.filter((name) => name.endsWith('.json')).slice(0, MAX_SUBAGENT_RECORDS);
    for (const name of names) {
      const file = path.join(directory, name);
      try {
        const stat = await fs.stat(file);
        const raw = JSON.parse(await fs.readFile(file, 'utf8')) as unknown;
        const record = asObject(raw);
        if (!record) continue;
        const conversationId = safeId(record.conversationId) ?? safeId(name.slice(0, -5));
        if (!conversationId) continue;
        const descriptor = asObject(record.subagentDescriptor);
        records.push({
          conversationId,
          role: roleLabel(descriptor?.role ?? record.role),
          state: asString(record.state),
          mtimeMs: stat.mtimeMs,
        });
      } catch {}
    }
  }
  return records;
}

export async function listNativeSubagents(input: {
  readonly rootSessionId: string;
  readonly env?: NodeJS.ProcessEnv;
}): Promise<NativeSubagentRecord[]> {
  const profile = nativeSubagentProfile(input.env);
  return readSubagentRecords(profile.roots, input.rootSessionId);
}

async function transcriptPath(roots: readonly string[], conversationId: string): Promise<string | undefined> {
  if (!NATIVE_ID.test(conversationId)) return undefined;
  for (const root of uniqueRoots(roots)) {
    const file = path.join(root, 'brain', conversationId, '.system_generated', 'logs', 'transcript.jsonl');
    if (await isFile(file)) return file;
  }
  return undefined;
}

async function readTranscriptHead(
  roots: readonly string[],
  conversationId: string,
  prompt: string,
): Promise<boolean | undefined> {
  const file = await transcriptPath(roots, conversationId);
  if (!file) return undefined;
  try {
    const handle = await fs.open(file, 'r');
    try {
      const buffer = Buffer.alloc(16 * 1024);
      const { bytesRead } = await handle.read(buffer, 0, buffer.length, 0);
      const text = buffer.subarray(0, bytesRead).toString('utf8');
      const first = text.split('\n').find((line) => line.trim().length > 0);
      if (!first) return undefined;
      const decoded = asObject(JSON.parse(first) as unknown);
      const content = asString(decoded?.content) ?? '';
      const wanted = prompt.trim();
      return wanted.length === 0 ? true : content.includes(wanted);
    } finally {
      await handle.close();
    }
  } catch {
    return undefined;
  }
}

export interface ResolvedNativeSubagent {
  readonly conversationId: string;
  readonly role: string;
}

/**
 * Finds the child conversation for a launch. Strongest match first: the
 * explicit `conversation_id` on a swarm result, then role + launch prompt in
 * the child transcript, then a unique unclaimed role, then a unique unclaimed
 * recent child.
 */
export async function resolveNativeSubagent(input: {
  readonly rootSessionId: string;
  readonly launch: NativeSubagentLaunch;
  readonly claimed: ReadonlySet<string>;
  readonly sinceMs: number;
  readonly rawOutput?: unknown;
  readonly env?: NodeJS.ProcessEnv;
}): Promise<ResolvedNativeSubagent | undefined> {
  const profile = nativeSubagentProfile(input.env);
  const direct = conversationIdFromNativeOutput(input.rawOutput);
  if (direct && !input.claimed.has(direct)) {
    return { conversationId: direct, role: input.launch.role };
  }
  const records = await readSubagentRecords(profile.roots, input.rootSessionId);
  const unclaimed = records.filter((record) => !input.claimed.has(record.conversationId));
  const recent = unclaimed.filter((record) => record.mtimeMs >= input.sinceMs - 10_000);
  // A resumed child can have an older record; only fall back to it when the
  // launch did not produce a fresh one.
  const pool = recent.length > 0 ? recent : unclaimed;
  if (pool.length === 0) return undefined;

  const roleMatches = pool.filter(
    (record) => input.launch.role.length > 0 && normalizeRole(record.role) === normalizeRole(input.launch.role),
  );
  if (roleMatches.length === 1) {
    return { conversationId: roleMatches[0]!.conversationId, role: roleMatches[0]!.role };
  }

  const promptMatches: NativeSubagentRecord[] = [];
  for (const record of roleMatches.length > 1 ? roleMatches : pool) {
    const matches = await readTranscriptHead(profile.roots, record.conversationId, input.launch.prompt);
    if (matches === true) promptMatches.push(record);
  }
  if (promptMatches.length === 1) {
    return {
      conversationId: promptMatches[0]!.conversationId,
      role: promptMatches[0]!.role || input.launch.role,
    };
  }

  if (roleMatches.length > 1) return undefined;
  if (roleMatches.length === 1) {
    return { conversationId: roleMatches[0]!.conversationId, role: roleMatches[0]!.role };
  }
  // Same-role siblings are ambiguous; a lone recent child is not.
  if (pool.length === 1) {
    return { conversationId: pool[0]!.conversationId, role: pool[0]!.role || input.launch.role };
  }
  return undefined;
}

interface TranscriptStep {
  readonly stepIndex: number;
  readonly type: string;
  readonly status?: string;
  readonly content?: string;
  readonly thinking?: string;
  readonly error?: string;
  readonly toolCalls?: readonly { readonly name: string; readonly args?: unknown }[];
}

const NON_TOOL_RESULT_STEP_TYPES = new Set([
  'PLANNER_RESPONSE',
  'SYSTEM_MESSAGE',
  'USER_INPUT',
  'CHECKPOINT',
  'ERROR_MESSAGE',
]);

function parseTranscriptStep(value: unknown): TranscriptStep | undefined {
  const record = asObject(value);
  if (!record) return undefined;
  const type = asString(record.type)?.trim();
  if (!type) return undefined;
  const stepIndex = Number(record.step_index);
  if (!Number.isFinite(stepIndex) || stepIndex < 0) return undefined;
  const calls = Array.isArray(record.tool_calls)
    ? record.tool_calls.flatMap((call) => {
        const entry = asObject(call);
        const name = asString(entry?.name)?.trim();
        return name ? [{ name, args: entry?.args }] : [];
      })
    : undefined;
  return {
    stepIndex: Math.trunc(stepIndex),
    type,
    status: asString(record.status),
    content: asString(record.content),
    thinking: asString(record.thinking),
    error: asString(record.error),
    toolCalls: calls,
  };
}

function capText(value: string, limit: number): string {
  return value.length <= limit ? value : `${value.slice(0, limit)}…`;
}

function cleanToolResult(value: string | undefined): string | undefined {
  if (value === undefined) return undefined;
  const lines = value.split(/\r?\n/);
  let index = 0;
  while (index < lines.length && /^(?:Created At|Completed At):\s+/u.test(lines[index] ?? '')) {
    index += 1;
  }
  const cleaned = lines.slice(index).join('\n').trim();
  return cleaned.length > 0 ? cleaned : undefined;
}

function deliveredSystemMessageBody(content: string): string | undefined {
  const openTag = '<SYSTEM_MESSAGE>';
  for (let open = content.indexOf(openTag); open !== -1; open = content.indexOf(openTag, open + 1)) {
    let start = open + openTag.length;
    let sawNewline = false;
    while (start < content.length && /\s/u.test(content[start]!)) {
      if (content[start] === '\n') sawNewline = true;
      start += 1;
    }
    if (!sawNewline || !content.startsWith('[Message]', start)) continue;
    const close = content.indexOf('</SYSTEM_MESSAGE>', start);
    return content.slice(start, close === -1 ? undefined : close).trim();
  }
  return undefined;
}

function deliveredBody(content: string | undefined): string | undefined {
  if (!content) return undefined;
  const inner =
    deliveredSystemMessageBody(content) ?? (content.trimStart().startsWith('[Message]') ? content.trim() : undefined);
  if (inner === undefined) return undefined;
  const marker = ' content=';
  const index = inner.indexOf(marker);
  if (index === -1) return undefined;
  const text = inner.slice(index + marker.length).trim();
  return text.length > 0 ? text : undefined;
}

function transcriptEntries(
  steps: readonly TranscriptStep[],
  prompt: string,
): { entries: NativeTranscriptEntry[]; complete: boolean; finalText: string } {
  const entries: NativeTranscriptEntry[] = [];
  let complete = false;
  let finalText = '';
  const launchPrompt = prompt.trim();

  for (let index = 0; index < steps.length; index += 1) {
    const step = steps[index]!;
    if (step.type === 'CHECKPOINT') continue;

    if (step.type === 'SYSTEM_MESSAGE') {
      if (step.stepIndex === 0 && (launchPrompt === '' || step.content?.includes(launchPrompt) === true)) {
        continue;
      }
      const text = deliveredBody(step.content);
      if (text) {
        entries.push({
          kind: 'user',
          id: `step:${step.stepIndex}:user`,
          text: capText(text, ASSISTANT_TEXT_CAP),
        });
      }
      continue;
    }

    if (step.type === 'USER_INPUT') {
      const text = step.content?.trim();
      if (text) {
        entries.push({
          kind: 'user',
          id: `step:${step.stepIndex}:user`,
          text: capText(text, ASSISTANT_TEXT_CAP),
        });
      }
      continue;
    }

    if (step.type === 'ERROR_MESSAGE') {
      const message = (step.error ?? step.content ?? '').trim();
      if (message) {
        entries.push({
          kind: 'error',
          id: `step:${step.stepIndex}:error`,
          message: capText(message, STEP_TEXT_CAP),
        });
      }
      complete = true;
      continue;
    }

    if (step.type !== 'PLANNER_RESPONSE') continue;

    if (step.thinking?.trim()) {
      entries.push({
        kind: 'reasoning',
        id: `step:${step.stepIndex}:thinking`,
        text: capText(step.thinking.trim(), REASONING_TEXT_CAP),
      });
    }

    const content = step.content?.trim();
    if (content) {
      finalText = capText(content, ASSISTANT_TEXT_CAP);
      entries.push({
        kind: 'assistant',
        id: `step:${step.stepIndex}:assistant`,
        text: finalText,
      });
    }

    const calls = step.toolCalls ?? [];
    const resultSteps: TranscriptStep[] = [];
    let cursor = index + 1;
    while (cursor < steps.length && resultSteps.length < calls.length) {
      const candidate = steps[cursor]!;
      if (candidate.type === 'CHECKPOINT') {
        cursor += 1;
        continue;
      }
      if (NON_TOOL_RESULT_STEP_TYPES.has(candidate.type)) break;
      resultSteps.push(candidate);
      cursor += 1;
    }
    index = cursor - 1;

    for (let callIndex = 0; callIndex < calls.length; callIndex += 1) {
      const call = calls[callIndex]!;
      const result = resultSteps[callIndex];
      const statusText = result?.status?.trim().toUpperCase();
      const failed =
        statusText === 'ERROR' || statusText === 'FAILED' || statusText === 'CANCELED' || statusText === 'CANCELLED';
      const running =
        result === undefined || statusText === 'RUNNING' || statusText === 'PENDING' || statusText === 'IN_PROGRESS';
      const output = cleanToolResult(result?.content) ?? cleanToolResult(result?.error);
      entries.push({
        kind: 'tool',
        id: `step:${step.stepIndex}:tool:${callIndex}`,
        name: call.name,
        input: decodeToolArguments(call.args),
        ...(output === undefined ? {} : { output: capText(output, TOOL_TEXT_CAP) }),
        status: failed ? 'failed' : running ? 'running' : 'completed',
      });
    }

    complete = calls.length === 0 && content !== undefined && content.length > 0;
  }

  if (steps.some((step) => step.type === 'ERROR_MESSAGE')) complete = true;
  return { entries, complete, finalText };
}

/** Must match the `transcript.jsonl` format from `agy` (see Antigravity's runtime proto). */
export function parseNativeSubagentTranscript(
  contents: string,
  launchPrompt: string,
): { entries: NativeTranscriptEntry[]; complete: boolean; finalText: string } {
  const steps: TranscriptStep[] = [];
  for (const line of contents.split(/\r?\n/).slice(-MAX_TRANSCRIPT_LINES)) {
    if (!line.trim()) continue;
    try {
      const step = parseTranscriptStep(JSON.parse(line) as unknown);
      if (step) steps.push(step);
    } catch {}
  }
  return transcriptEntries(steps, launchPrompt);
}

/**
 * Reads (the tail of) a child's transcript. A missing file is normal while the
 * child is still starting; callers retry.
 */
export async function readNativeSubagentTranscript(input: {
  readonly conversationId: string;
  readonly prompt: string;
  readonly env?: NodeJS.ProcessEnv;
}): Promise<NativeSubagentTranscript> {
  const profile = nativeSubagentProfile(input.env);
  const file = await transcriptPath(profile.roots, input.conversationId);
  if (!file) return { exists: false, entries: [], complete: false, finalText: '' };
  try {
    const stat = await fs.stat(file);
    const start = Math.max(0, stat.size - MAX_TRANSCRIPT_BYTES);
    const handle = await fs.open(file, 'r');
    try {
      const buffer = Buffer.alloc(stat.size - start);
      const { bytesRead } = await handle.read(buffer, 0, buffer.length, start);
      let contents = buffer.subarray(0, bytesRead).toString('utf8');
      if (start > 0) {
        const newline = contents.indexOf('\n');
        contents = newline === -1 ? '' : contents.slice(newline + 1);
      }
      const parsed = parseNativeSubagentTranscript(contents, input.prompt);
      return { exists: true, ...parsed };
    } finally {
      await handle.close();
    }
  } catch {
    return { exists: false, entries: [], complete: false, finalText: '' };
  }
}
