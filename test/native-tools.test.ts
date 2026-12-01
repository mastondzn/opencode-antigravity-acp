import { describe, expect, test } from "bun:test"
import {
  formatNativeToolResult,
  mergeNativeToolCall,
  normalizeNativeToolCall,
  resolveShellToolName,
} from "../src/native-tools.js"

describe("native tool normalization", () => {
  test("resolveShellToolName defaults to bash and switches to shell only when host exposes shell without bash", () => {
    expect(resolveShellToolName(undefined)).toBe("bash")
    expect(resolveShellToolName({ bash: {}, read: {} })).toBe("bash")
    expect(resolveShellToolName({ bash: {}, shell: {} })).toBe("bash")
    expect(resolveShellToolName({ shell: {}, read: {} })).toBe("shell")
  })

  test("normalizes read_file inputs without extra keys that pollute OpenCode TUI", () => {
    const call = normalizeNativeToolCall({
      name: "read_file",
      rawInput: {
        Path: "/repo/src/session-bridge.ts",
        StartLine: 100,
        EndLine: 150,
        ByteOffset: 0,
      },
    })
    expect(call).toEqual({
      kind: "read",
      toolName: "read",
      filePath: "/repo/src/session-bridge.ts",
      input: {
        filePath: "/repo/src/session-bridge.ts",
        offset: 100,
        limit: 51,
      },
    })
  })

  test("normalizes read_file with outside-cwd path keeping absolute title", () => {
    const call = normalizeNativeToolCall({
      name: "view_file",
      rawInput: { AbsolutePath: "/etc/hosts" },
    })
    const result = formatNativeToolResult(call, "127.0.0.1 localhost", { status: "completed" }, false, "/repo")
    expect(result).toEqual({
      title: "/etc/hosts",
      output: "127.0.0.1 localhost",
      metadata: {
        preview: "127.0.0.1 localhost",
        truncated: false,
        loaded: [],
      },
    })
  })

  test("normalizes run_command with structured stdout/stderr/exitCode output and truncates metadata preview", () => {
    const call = normalizeNativeToolCall({
      name: "run_command",
      rawInput: { CommandLine: "echo hi", toolSummary: "Print greeting" },
      shellToolName: "shell",
    })
    expect(call.toolName).toBe("shell")
    expect(call.input).toEqual({ command: "echo hi", description: "Print greeting" })

    const bigStdout = "a".repeat(35_000)
    const result = formatNativeToolResult(
      call,
      { stdout: bigStdout, stderr: "warn", exitCode: 0 },
      { status: "completed" },
      false,
    ) as any
    expect(result.title).toBe("echo hi")
    expect(result.output).toBe(`${bigStdout}\nwarn`)
    expect(result.metadata.exit).toBe(0)
    expect(result.metadata.output.startsWith("...\n\n")).toBe(true)
    expect(result.metadata.output.length).toBeLessThanOrEqual(30_010)
  })

  test("merges delayed command input on tool_call_update without dropping existing fields", () => {
    const initial = normalizeNativeToolCall({
      name: "run_command",
      rawInput: {},
    })
    expect(initial.input).toEqual({})

    const merged = mergeNativeToolCall(initial, {
      rawInput: { CommandLine: "bun run typecheck", toolSummary: "Typecheck project" },
    })
    expect(merged.toolName).toBe("bash")
    expect(merged.input).toEqual({
      command: "bun run typecheck",
      description: "Typecheck project",
    })
  })
})
