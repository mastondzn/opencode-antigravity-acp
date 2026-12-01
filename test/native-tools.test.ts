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

  test("formats read_file result as plain text so OpenCode 2.x does not JSON-wrap it", () => {
    const call = normalizeNativeToolCall({
      name: "view_file",
      rawInput: { AbsolutePath: "/etc/hosts" },
    })
    const result = formatNativeToolResult(call, "127.0.0.1 localhost", { status: "completed" }, false, "/repo")
    expect(result).toBe("127.0.0.1 localhost")
  })

  test("formats run_command as plain text and strips Antigravity's command output wrapper", () => {
    const call = normalizeNativeToolCall({
      name: "run_command",
      rawInput: { CommandLine: "echo hi", toolSummary: "Print greeting" },
      shellToolName: "shell",
    })
    expect(call.toolName).toBe("shell")
    expect(call.input).toEqual({ command: "echo hi", description: "Print greeting" })

    // Structured stdout/stderr object flattens to plain text
    expect(
      formatNativeToolResult(
        call,
        { stdout: "hi", stderr: "warn", exitCode: 0 },
        { status: "completed" },
        false,
      ),
    ).toBe("hi\nwarn")

    // Antigravity's timestamp + exit code + Command output wrapper is stripped
    expect(
      formatNativeToolResult(
        call,
        "Created At: 2026-12-01T22:19:47+02:00\nCompleted At: 2026-12-01T22:19:49+02:00\nCommand exited with code 128.\n\nCommand output:\nfatal: cannot change to '/repo': No such file or directory\n",
        { status: "completed" },
        false,
      ),
    ).toBe("fatal: cannot change to '/repo': No such file or directory")

    // Non-zero exit with empty output falls back to concise exit code line
    expect(
      formatNativeToolResult(
        call,
        "Created At: 2026-12-01T22:19:47+02:00\nCompleted At: 2026-12-01T22:19:49+02:00\nCommand exited with code 1.\n",
        { status: "completed" },
        false,
      ),
    ).toBe("Command exited with code 1")

    // Zero exit with empty output returns empty string
    expect(
      formatNativeToolResult(
        call,
        "Created At: 2026-12-01T22:19:47+02:00\nCompleted At: 2026-12-01T22:19:49+02:00\nCommand exited with code 0.\n",
        { status: "completed" },
        false,
      ),
    ).toBe("")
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

  test("normalizes write_file and write_to_file to native write with clean plain-text output", () => {
    const call = normalizeNativeToolCall({
      name: "write_file",
      rawInput: {
        Path: "/repo/docs/notes.md",
        Content: "# Notes\n",
        Overwrite: true,
      },
    })
    expect(call).toEqual({
      kind: "write",
      toolName: "write",
      filePath: "/repo/docs/notes.md",
      input: {
        filePath: "/repo/docs/notes.md",
        content: "# Notes\n",
      },
    })

    // Empty file content is preserved
    const emptyWrite = normalizeNativeToolCall({
      name: "write_to_file",
      rawInput: { TargetFile: "/repo/empty.txt", CodeContent: "" },
    })
    expect(emptyWrite.toolName).toBe("write")
    expect(emptyWrite.input).toEqual({ filePath: "/repo/empty.txt", content: "" })

    // Leading Antigravity timestamp headers are stripped
    expect(
      formatNativeToolResult(
        call,
        "Created At: 2026-12-01T22:30:00+02:00\nCompleted At: 2026-12-01T22:30:01+02:00\nWrote /repo/docs/notes.md",
        { status: "completed" },
        false,
      ),
    ).toBe("Wrote /repo/docs/notes.md")
  })

  test("normalizes edit_file and unnamed kind=edit to native edit or write", () => {
    const editCall = normalizeNativeToolCall({
      name: "edit_file",
      rawInput: {
        Path: "/repo/src/index.ts",
        Target: "const a = 1",
        Replacement: "",
      },
    })
    expect(editCall).toEqual({
      kind: "edit",
      toolName: "edit",
      filePath: "/repo/src/index.ts",
      input: {
        filePath: "/repo/src/index.ts",
        oldString: "const a = 1",
        newString: "",
      },
    })
    expect(
      formatNativeToolResult(
        editCall,
        "Created At: 2026-12-01T22:30:00+02:00\nCompleted At: 2026-12-01T22:30:01+02:00\nMade 1 replacement in /repo/src/index.ts starting at line 1 (+0/-1 lines).",
        { status: "completed" },
        false,
      ),
    ).toBe("Made 1 replacement in /repo/src/index.ts starting at line 1 (+0/-1 lines).")

    // Unnamed kind="edit" with Content only classifies as write
    const unnamedWrite = normalizeNativeToolCall({
      kind: "edit",
      rawInput: { Path: "/repo/new.ts", Content: "export {}\n" },
    })
    expect(unnamedWrite.toolName).toBe("write")
    expect(unnamedWrite.input).toEqual({ filePath: "/repo/new.ts", content: "export {}\n" })

    // Delayed locations/rawInput merge cleanly for write and edit
    const mergedEdit = mergeNativeToolCall(
      normalizeNativeToolCall({ name: "edit_file", rawInput: {} }),
      {
        rawInput: { Target: "old", Replacement: "new", AllowMultiple: true },
        locations: [{ path: "/repo/a.ts" }],
      },
    )
    expect(mergedEdit.toolName).toBe("edit")
    expect(mergedEdit.input).toEqual({
      filePath: "/repo/a.ts",
      oldString: "old",
      newString: "new",
      replaceAll: true,
    })
  })
})
