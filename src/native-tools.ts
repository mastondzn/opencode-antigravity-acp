import type { AcpSessionUpdate } from "./acp-client.js"

export type NativeToolKind = "read" | "bash" | "other"

export interface NormalizedNativeToolCall {
  readonly kind: NativeToolKind
  readonly toolName: string
  readonly input: Record<string, unknown>
  readonly filePath?: string
  readonly command?: string
  readonly description?: string
}

const READ_TOOL_NAMES = new Set(["read_file", "view_file", "read"])
const SHELL_TOOL_NAMES = new Set(["run_command", "bash", "shell"])
const GENERIC_SHELL_TITLES = new Set(["run_command", "bash", "shell", "execute", "tool"])

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined
}

function firstNonEmptyString(...values: unknown[]): string | undefined {
  for (const value of values) {
    if (typeof value === "string") {
      const trimmed = value.trim()
      if (trimmed.length > 0) return trimmed
    }
  }
  return undefined
}

function firstPositiveInt(...values: unknown[]): number | undefined {
  for (const value of values) {
    if (typeof value === "number" && Number.isFinite(value) && value >= 1) {
      return Math.floor(value)
    }
  }
  return undefined
}

function firstLocation(locations: unknown): { path?: string; line?: number } | undefined {
  if (!Array.isArray(locations)) return undefined
  for (const entry of locations) {
    const rec = asRecord(entry)
    if (!rec) continue
    const locPath = firstNonEmptyString(rec.path)
    const locLine = firstPositiveInt(rec.line)
    if (locPath || locLine !== undefined) {
      return { path: locPath, line: locLine }
    }
  }
  return undefined
}

function sanitizeFallbackName(name: string): string {
  const cleaned = name.trim().replace(/[^a-zA-Z0-9_-]/g, "_")
  return `acp_${cleaned || "tool"}`
}

function cleanBashOutput(text: string, exitCode?: number): string {
  const normalized = text.replace(/\r\n/g, "\n")
  const match = normalized.match(
    /^(?:Created At:[^\n]*\n)?(?:Completed At:[^\n]*\n)?Command exited with code (-?\d+)\.(?:\n+Command output:\n?([\s\S]*)|\s*)$/,
  )
  if (!match) return text
  const parsedExit = Number.parseInt(match[1]!, 10)
  const body = (match[2] ?? "").replace(/^\n+|\n+$/g, "")
  if (body.length > 0) return body
  const code = Number.isFinite(parsedExit) ? parsedExit : exitCode
  if (code !== undefined && code !== 0) return `Command exited with code ${code}`
  return ""
}

function extractOutputText(rawOutput: unknown, update?: Pick<AcpSessionUpdate, "content">): string | undefined {
  if (typeof rawOutput === "string") return rawOutput
  const rec = asRecord(rawOutput)
  if (rec) {
    if (typeof rec.output === "string") return rec.output
    if (typeof rec.content === "string") return rec.content
    const stdout = typeof rec.stdout === "string" ? rec.stdout : undefined
    const stderr = typeof rec.stderr === "string" ? rec.stderr : undefined
    if (stdout !== undefined || stderr !== undefined) {
      return [stdout, stderr].filter((part): part is string => Boolean(part)).join("\n")
    }
  }
  if (rawOutput !== undefined) {
    try {
      return JSON.stringify(rawOutput)
    } catch {
      return String(rawOutput)
    }
  }
  if (Array.isArray(update?.content)) {
    const texts: string[] = []
    for (const block of update.content as any[]) {
      if (block?.type === "text" && typeof block.text === "string") texts.push(block.text)
      else if (block?.content?.type === "text" && typeof block.content.text === "string") {
        texts.push(block.content.text)
      } else {
        texts.push(JSON.stringify(block))
      }
    }
    if (texts.length > 0) return texts.join("\n")
  }
  return undefined
}

function extractExitCode(rawOutput: unknown, outputText: string | undefined): number | undefined {
  const rec = asRecord(rawOutput)
  if (rec) {
    for (const candidate of [rec.exit, rec.exitCode, rec.exit_code]) {
      if (typeof candidate === "number" && Number.isFinite(candidate)) return candidate
    }
  }
  if (outputText) {
    const match = outputText.match(/Command exited with code (-?\d+)\./)
    if (match) {
      const parsed = Number.parseInt(match[1], 10)
      if (Number.isFinite(parsed)) return parsed
    }
  }
  return undefined
}

/**
 * Picks the native OpenCode shell tool ID for the current host.
 * OpenCode 1.x and 2.x keep `"bash"` as `ShellID.ToolID` (and `session-ui`
 * aliases `"bash"` -> `"shell"`), while a future OpenCode release may expose
 * `"shell"` without `"bash"`.
 */
export function resolveShellToolName(tools?: Record<string, unknown>): "bash" | "shell" {
  if (tools && "shell" in tools && !("bash" in tools)) return "shell"
  return "bash"
}

function classifyNativeTool(name?: string, kind?: string): NativeToolKind {
  const lowerName = (name ?? "").trim().toLowerCase()
  const lowerKind = (kind ?? "").trim().toLowerCase()
  if (READ_TOOL_NAMES.has(lowerName) || (!lowerName && lowerKind === "read")) {
    return "read"
  }
  if (
    SHELL_TOOL_NAMES.has(lowerName) ||
    (!lowerName && lowerKind === "execute") ||
    (lowerName === "execute" && lowerKind === "execute")
  ) {
    return "bash"
  }
  return "other"
}

function normalizeReadInput(rawInput: unknown, locations: unknown): {
  input: Record<string, unknown>
  filePath?: string
} {
  const rec = asRecord(rawInput)
  const loc = firstLocation(locations)
  const filePath = firstNonEmptyString(
    rec?.Path,
    rec?.AbsolutePath,
    rec?.filePath,
    rec?.file_path,
    rec?.filepath,
    rec?.path,
    loc?.path,
  )
  const startLine = firstPositiveInt(rec?.StartLine, rec?.startLine, rec?.start_line)
  const endLine = firstPositiveInt(rec?.EndLine, rec?.endLine, rec?.end_line)
  const offset = firstPositiveInt(rec?.offset, startLine, loc?.line)
  let limit = firstPositiveInt(rec?.limit)
  if (limit === undefined && endLine !== undefined) {
    if (offset !== undefined && endLine >= offset) {
      limit = endLine - offset + 1
    } else if (offset === undefined) {
      limit = endLine
    }
  }

  const input: Record<string, unknown> = {}
  if (filePath) input.filePath = filePath
  if (offset !== undefined) input.offset = offset
  if (limit !== undefined) input.limit = limit
  return { input, filePath }
}

function normalizeBashInput(rawInput: unknown, title: string | undefined): {
  input: Record<string, unknown>
  command?: string
  description?: string
} {
  const rec = asRecord(rawInput)
  const trimmedTitle = firstNonEmptyString(title)
  const usableTitle =
    trimmedTitle && !GENERIC_SHELL_TITLES.has(trimmedTitle.toLowerCase()) ? trimmedTitle : undefined
  const command = firstNonEmptyString(rec?.CommandLine, rec?.command, rec?.cmd, usableTitle)
  const explicitDesc = firstNonEmptyString(rec?.toolSummary, rec?.description)
  const description = explicitDesc ?? (usableTitle && usableTitle !== command ? usableTitle : undefined)
  const workdir = firstNonEmptyString(rec?.workdir, rec?.cwd, rec?.Cwd)

  const input: Record<string, unknown> = {}
  if (command) input.command = command
  if (description) input.description = description
  if (workdir) input.workdir = workdir
  return { input, command, description }
}

/**
 * Maps an Antigravity ACP native tool call into OpenCode's native tool name
 * and input shape so `read_file` and `run_command` render identically to
 * OpenCode's built-in `read` and `bash` tools.
 */
export function normalizeNativeToolCall(params: {
  readonly name?: string
  readonly kind?: string
  readonly title?: string
  readonly rawInput?: unknown
  readonly locations?: unknown
  readonly shellToolName?: "bash" | "shell"
}): NormalizedNativeToolCall {
  const classified = classifyNativeTool(params.name, params.kind)
  if (classified === "read") {
    const { input, filePath } = normalizeReadInput(params.rawInput, params.locations)
    return {
      kind: "read",
      toolName: "read",
      input,
      filePath,
    }
  }
  if (classified === "bash") {
    const { input, command, description } = normalizeBashInput(params.rawInput, params.title)
    return {
      kind: "bash",
      toolName: params.shellToolName ?? "bash",
      input,
      command,
      description,
    }
  }

  const fallbackName = sanitizeFallbackName(String(params.name ?? params.kind ?? "tool"))
  const rec = asRecord(params.rawInput)
  return {
    kind: "other",
    toolName: fallbackName,
    input: rec ? { ...rec } : params.rawInput !== undefined ? { input: params.rawInput } : {},
  }
}

/**
 * Merges newly arrived fields from a `tool_call_update` into a previously
 * normalized `read` or `bash` call, without changing its announced `toolName`.
 */
export function mergeNativeToolCall(
  prev: NormalizedNativeToolCall,
  update: {
    readonly title?: string
    readonly rawInput?: unknown
    readonly locations?: unknown
  },
): NormalizedNativeToolCall {
  if (prev.kind === "read") {
    const next = normalizeReadInput(update.rawInput, update.locations)
    const mergedInput: Record<string, unknown> = {
      ...prev.input,
      ...next.input,
    }
    return {
      ...prev,
      input: mergedInput,
      filePath: next.filePath ?? prev.filePath,
    }
  }
  if (prev.kind === "bash") {
    const next = normalizeBashInput(update.rawInput, update.title)
    const mergedInput: Record<string, unknown> = {
      ...prev.input,
      ...next.input,
    }
    return {
      ...prev,
      input: mergedInput,
      command: next.command ?? prev.command,
      description: next.description ?? prev.description,
    }
  }
  return prev
}

/**
 * Formats a completed `read` or `bash` tool result as a plain string.
 *
 * In OpenCode 2.x, provider-executed `tool-result` payloads are stored
 * verbatim via `ToolOutput.fromResultValue` rather than unpacked from a
 * `{ title, output, metadata }` envelope — returning an object causes
 * OpenChamber to render a JSON inspector instead of plain terminal output.
 *
 * For `bash`, Antigravity's `Created At / Completed At / Command exited /
 * Command output:` wrapper is also stripped so only the command output shows.
 */
export function formatNativeToolResult(
  call: NormalizedNativeToolCall,
  rawOutput: unknown,
  update: Pick<AcpSessionUpdate, "status" | "title" | "content">,
  isError: boolean,
  _cwd?: string,
): unknown {
  const outputText = extractOutputText(rawOutput, update)
  if (isError) {
    if (call.kind === "bash" && outputText !== undefined) {
      return cleanBashOutput(outputText, extractExitCode(rawOutput, outputText))
    }
    return outputText ?? { status: update.status ?? "failed" }
  }

  if (call.kind === "read") {
    return outputText ?? ""
  }

  if (call.kind === "bash") {
    if (outputText === undefined) return ""
    return cleanBashOutput(outputText, extractExitCode(rawOutput, outputText))
  }

  if (rawOutput !== undefined) return rawOutput
  if (outputText !== undefined) return outputText
  return { status: update.status ?? "completed", title: update.title }
}
