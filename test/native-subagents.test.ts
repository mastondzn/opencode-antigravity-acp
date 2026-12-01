import { afterEach, describe, expect, test } from "bun:test"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import {
  conversationIdFromNativeOutput,
  isNativeSubagentUpdate,
  listNativeSubagents,
  nativeSubagentLaunches,
  parseNativeSubagentTranscript,
  readNativeSubagentTranscript,
  resolveNativeSubagent,
} from "../src/native-subagents.js"

const roots: string[] = []

function tempRoot(): string {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "acp-native-subagent-"))
  roots.push(root)
  return root
}

afterEach(() => {
  for (const root of roots.splice(0)) {
    try {
      fs.rmSync(root, { recursive: true, force: true })
    } catch {}
  }
})

function write(file: string, contents: string) {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, contents)
}

function transcriptLine(value: Record<string, unknown>): string {
  return JSON.stringify(value)
}

describe("native subagent launches", () => {
  test("reads agy 1.5's flat invoke_subagent input", () => {
    expect(
      nativeSubagentLaunches({
        Prompt: "run seq 1 3",
        Role: "Shell Command Runner",
        TypeName: "self",
      }),
    ).toEqual([{ role: "Shell Command Runner", prompt: "run seq 1 3" }])
  })

  test("reads older batch Subagents input", () => {
    expect(
      nativeSubagentLaunches({
        Subagents: [
          { Role: "Researcher", Prompt: "find it" },
          { Role: "Reviewer", Prompt: "check it" },
        ],
      }),
    ).toEqual([
      { role: "Researcher", prompt: "find it" },
      { role: "Reviewer", prompt: "check it" },
    ])
  })

  test("reads swarm add input", () => {
    expect(
      nativeSubagentLaunches({
        action: "add",
        name: "worker",
        brief: "do the thing",
        n: 2,
      }),
    ).toEqual([
      { role: "@worker-1", prompt: "do the thing" },
      { role: "@worker-2", prompt: "do the thing" },
    ])
  })

  test("classifies native launches and leaves MCP subagent calls alone", () => {
    expect(
      isNativeSubagentUpdate({
        sessionUpdate: "tool_call",
        name: "invoke_subagent",
        kind: "other",
        rawInput: { Role: "Shell", Prompt: "run" },
      }),
    ).toEqual([{ role: "Shell", prompt: "run" }])

    expect(
      isNativeSubagentUpdate({
        sessionUpdate: "tool_call",
        name: "mcp_oc_subagent",
        kind: "other",
        rawInput: { description: "x", prompt: "y" },
      }),
    ).toBeUndefined()

    expect(
      isNativeSubagentUpdate({
        sessionUpdate: "tool_call",
        name: "invoke_subagent",
        kind: "read",
        rawInput: { Role: "Shell", Prompt: "run" },
      }),
    ).toBeUndefined()
  })

  test("recognizes conversation ids in native outputs", () => {
    expect(
      conversationIdFromNativeOutput(
        'Created the following subagent:\n{\n  "conversationId": "abc-123",\n  "logAbsoluteUri": "file:///x"\n}\n',
      ),
    ).toBe("abc-123")
    expect(conversationIdFromNativeOutput({ conversation_id: "abc-456" })).toBe("abc-456")
    expect(conversationIdFromNativeOutput("not an id")).toBeUndefined()
  })
})

describe("native subagent transcripts", () => {
  test("projects thinking, text, tool calls and results", () => {
    const contents = [
      transcriptLine({
        step_index: 0,
        type: "SYSTEM_MESSAGE",
        status: "DONE",
        content: "launch envelope includes the prompt",
      }),
      transcriptLine({
        step_index: 1,
        type: "PLANNER_RESPONSE",
        status: "DONE",
        thinking: "I should list the files.",
        content: "Listing files now.",
        tool_calls: [{ name: "run_command", args: { CommandLine: '"ls"' } }],
      }),
      transcriptLine({
        step_index: 2,
        type: "GENERIC",
        status: "DONE",
        content: "Created At: now\nCompleted At: now\na.txt\nb.txt",
      }),
      transcriptLine({
        step_index: 3,
        type: "PLANNER_RESPONSE",
        status: "DONE",
        content: "There are two files.",
      }),
    ].join("\n")

    const parsed = parseNativeSubagentTranscript(contents, "launch envelope")
    expect(parsed.entries.map((entry) => entry.kind)).toEqual([
      "reasoning",
      "assistant",
      "tool",
      "assistant",
    ])
    expect(parsed.entries[2]).toMatchObject({
      kind: "tool",
      name: "run_command",
      input: { CommandLine: "ls" },
      output: "a.txt\nb.txt",
      status: "completed",
    })
    expect(parsed.complete).toBe(true)
    expect(parsed.finalText).toBe("There are two files.")
  })

  test("does not call an interim text-only planner response complete", () => {
    const contents = [
      transcriptLine({ step_index: 1, type: "PLANNER_RESPONSE", status: "DONE", content: "Working." }),
      transcriptLine({
        step_index: 2,
        type: "PLANNER_RESPONSE",
        status: "DONE",
        tool_calls: [{ name: "run_command", args: { CommandLine: '"sleep 1"' } }],
      }),
    ].join("\n")

    const parsed = parseNativeSubagentTranscript(contents, "")
    expect(parsed.complete).toBe(false)
  })

  test("finds the matching child by role and reads its transcript", async () => {
    const root = tempRoot()
    const profile = path.join(root, "antigravity-cli")
    const parent = "parent-session"
    const child = "child-session"
    write(
      path.join(
        profile,
        "brain",
        parent,
        ".system_generated",
        "subagents",
        `${child}.json`,
      ),
      JSON.stringify({
        conversationId: child,
        subagentDescriptor: { typeName: "self", role: "Shell Runner" },
        state: "SUBAGENT_STATE_ALIVE",
      }),
    )
    write(
      path.join(profile, "brain", child, ".system_generated", "logs", "transcript.jsonl"),
      [
        transcriptLine({
          step_index: 0,
          type: "SYSTEM_MESSAGE",
          status: "DONE",
          content: "Please run seq 1 3",
        }),
        transcriptLine({
          step_index: 1,
          type: "PLANNER_RESPONSE",
          status: "DONE",
          content: "1\n2\n3",
        }),
      ].join("\n"),
    )

    const env = { GEMINI_HOME: root } as NodeJS.ProcessEnv
    expect(await listNativeSubagents({ rootSessionId: parent, env })).toMatchObject([
      { conversationId: child, role: "Shell Runner" },
    ])

    const resolved = await resolveNativeSubagent({
      rootSessionId: parent,
      launch: { role: "Shell Runner", prompt: "Please run seq 1 3" },
      claimed: new Set(),
      sinceMs: 0,
      env,
    })
    expect(resolved).toEqual({ conversationId: child, role: "Shell Runner" })

    const transcript = await readNativeSubagentTranscript({
      conversationId: child,
      prompt: "Please run seq 1 3",
      env,
    })
    expect(transcript.exists).toBe(true)
    expect(transcript.complete).toBe(true)
    expect(transcript.finalText).toBe("1\n2\n3")
  })
})
