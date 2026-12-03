import { describe, expect, test } from 'bun:test';
import { Effect } from 'effect';
import type { AcpSessionUpdate } from '../src/acp-client.js';
import { SessionBridgeManager } from '../src/session-bridge.js';

function makeCtx() {
  const created: any[] = [];
  const prompted: any[] = [];
  const store = new Map<string, unknown>();
  return {
    created,
    prompted,
    ctx: {
      location: { directory: '/tmp/acp-test-dir' },
      storage: {
        get: (key: string) => Effect.succeed(store.get(key)),
        set: (key: string, value: unknown) => Effect.sync(() => void store.set(key, value)),
        remove: (key: string) => Effect.sync(() => void store.delete(key)),
      },
      session: {
        get: () =>
          Effect.succeed({
            id: 'ses_parent',
            model: { id: 'gemini-4-hydrogen', providerID: 'antigravity-acp', variant: 'low' },
          }),
        create: (input: any) => {
          created.push(input);
          return Effect.succeed({
            id: 'ses_native_child',
            parentID: input.parentID,
            title: input.title,
            metadata: input.metadata,
          });
        },
        update: () => Effect.void,
        prompt: (input: any) => {
          prompted.push(input);
          return Effect.void;
        },
      },
      permission: { assert: () => Effect.void },
    } as any,
  };
}

async function readParts(stream: ReadableStream<any>) {
  const reader = stream.getReader();
  const parts: any[] = [];
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
  }
  return parts;
}

describe('native Antigravity subagents as OpenCode subagents', () => {
  test('replaces invoke_subagent with a provider-executed subagent part and a child session', async () => {
    const harness = makeCtx();
    const bridge = new SessionBridgeManager(harness.ctx, '/tmp/acp-test-dir', undefined, {
      createProc: ({ onUpdate }) =>
        ({
          isClosed: false,
          initialize: async () => ({}),
          authenticate: async () => ({}),
          newSession: async () => ({ sessionId: 'acp-native-subagent' }),
          setModel: async () => {},
          setMode: async () => {},
          notifyCancel: () => {},
          dispose: async () => {},
          prompt: async (sessionId: string) => {
            const updates: AcpSessionUpdate[] = [
              {
                sessionUpdate: 'tool_call',
                toolCallId: 'call_native_1',
                name: 'invoke_subagent',
                kind: 'other',
                title: 'Run invoke_subagent',
                status: 'in_progress',
                rawInput: {
                  Role: 'Command Runner',
                  Prompt: 'Run seq 1 3 and report its exact output.',
                },
              },
              {
                sessionUpdate: 'tool_call_update',
                toolCallId: 'call_native_1',
                name: 'invoke_subagent',
                kind: 'other',
                status: 'completed',
              },
            ];
            for (const update of updates) onUpdate?.(sessionId, update);
            // Let the async child-session creation and task emission land before
            // the ACP prompt settles.
            await new Promise((resolve) => setTimeout(resolve, 25));
            return { stopReason: 'end_turn' };
          },
        }) as any,
    });
    try {
      const model = bridge.createLanguageModel('gemini-4-hydrogen');
      const { stream } = await model.doStream({
        prompt: [{ role: 'user', content: [{ type: 'text', text: 'delegate' }] }],
        headers: { 'x-opencode-session-id': 'ses_parent' },
      } as any);
      const parts = await readParts(stream);

      const calls = parts.filter((part) => part.type === 'tool-call');
      expect(calls).toHaveLength(1);
      expect(calls[0]).toMatchObject({
        toolCallId: 'subagent_1_0',
        toolName: 'subagent',
        providerExecuted: true,
      });
      expect(JSON.parse(calls[0].input)).toEqual({
        agent: 'antigravity',
        description: 'Command Runner',
        prompt: 'Run seq 1 3 and report its exact output.',
      });

      const results = parts.filter((part) => part.type === 'tool-result');
      expect(results).toHaveLength(1);
      expect(results[0]).toMatchObject({
        toolCallId: 'subagent_1_0',
        toolName: 'subagent',
        result: {
          title: 'Command Runner',
          metadata: {
            sessionID: 'ses_native_child',
            parentSessionId: 'ses_parent',
          },
        },
      });
      expect(results[0].result.output).toContain('<task_result>');

      expect(harness.created).toHaveLength(1);
      expect(harness.created[0]).toMatchObject({
        parentID: 'ses_parent',
        agent: 'general',
        model: { providerID: 'antigravity-acp' },
        title: 'Command Runner (@antigravity subagent)',
      });
      expect(harness.prompted).toHaveLength(1);
      expect(harness.prompted[0]).toMatchObject({
        sessionID: 'ses_native_child',
        text: 'Run seq 1 3 and report its exact output.',
      });
    } finally {
      await bridge.disposeAll();
    }
  });

  test("does not answer a native child's background-result notice with another ACP turn", async () => {
    const harness = makeCtx();
    let prompted = 0;
    const bridge = new SessionBridgeManager(harness.ctx, '/tmp/acp-test-dir', undefined, {
      createProc: () =>
        ({
          isClosed: false,
          initialize: async () => ({}),
          authenticate: async () => ({}),
          newSession: async () => ({ sessionId: 'acp-notice' }),
          setModel: async () => {},
          setMode: async () => {},
          notifyCancel: () => {},
          dispose: async () => {},
          prompt: async () => {
            prompted += 1;
            return { stopReason: 'end_turn' };
          },
        }) as any,
    });
    try {
      (bridge as any).nativeSubagentChildren.add('ses_native_child');
      const model = bridge.createLanguageModel('gemini-4-hydrogen');
      const { stream } = await model.doStream({
        prompt: [
          {
            role: 'user',
            content: [
              {
                type: 'text',
                text: '<background-result kind="subagent" sessionID="ses_native_child" state="completed">\n1\n2\n3\n</background-result>',
              },
            ],
          },
        ],
        headers: { 'x-opencode-session-id': 'ses_parent' },
      } as any);
      const parts = await readParts(stream);
      expect(parts.filter((part) => part.type === 'text-delta')).toHaveLength(0);
      expect(parts.find((part) => part.type === 'finish')?.finishReason?.raw).toBe('native_subagent_notice');
      expect(prompted).toBe(0);
    } finally {
      await bridge.disposeAll();
    }
  });

  test('leaves MCP subagent calls on the normal relay path', async () => {
    const harness = makeCtx();
    const bridge = new SessionBridgeManager(harness.ctx, '/tmp/acp-test-dir', undefined, {
      createProc: ({ onUpdate }) =>
        ({
          isClosed: false,
          initialize: async () => ({}),
          authenticate: async () => ({}),
          newSession: async () => ({ sessionId: 'acp-mcp-subagent' }),
          setModel: async () => {},
          setMode: async () => {},
          notifyCancel: () => {},
          dispose: async () => {},
          prompt: async (sessionId: string) => {
            onUpdate?.(sessionId, {
              sessionUpdate: 'tool_call',
              toolCallId: 'call_mcp_1',
              name: 'mcp_oc_subagent',
              kind: 'other',
              status: 'in_progress',
              rawInput: { agent: 'explore', description: 'search', prompt: 'find it' },
            });
            onUpdate?.(sessionId, {
              sessionUpdate: 'tool_call_update',
              toolCallId: 'call_mcp_1',
              status: 'completed',
            });
            return { stopReason: 'end_turn' };
          },
        }) as any,
    });
    try {
      const model = bridge.createLanguageModel('gemini-4-hydrogen');
      const { stream } = await model.doStream({
        prompt: [{ role: 'user', content: [{ type: 'text', text: 'delegate' }] }],
        headers: { 'x-opencode-session-id': 'ses_parent' },
      } as any);
      const parts = await readParts(stream);
      expect(parts.filter((part) => part.type === 'tool-call')).toHaveLength(0);
      expect(harness.created).toHaveLength(0);
      expect(harness.prompted).toHaveLength(0);
    } finally {
      await bridge.disposeAll();
    }
  });

  test('delivers the initial message immediately and streams the follow-up in a second turn on background-result', async () => {
    const harness = makeCtx();
    let emitUpdate: ((sessionId: string, update: AcpSessionUpdate) => void) | undefined;
    let resolvePrompt!: (result: { stopReason: string }) => void;
    let promptCalls = 0;
    const bridge = new SessionBridgeManager(harness.ctx, '/tmp/acp-test-dir', undefined, {
      backgroundSubagentDetachMs: 25,
      createProc: ({ onUpdate }) => {
        emitUpdate = onUpdate;
        return {
          isClosed: false,
          initialize: async () => ({}),
          authenticate: async () => ({}),
          newSession: async () => ({ sessionId: 'acp-bg-live' }),
          setModel: async () => {},
          setMode: async () => {},
          notifyCancel: () => {},
          dispose: async () => {},
          prompt: async (sessionId: string) => {
            promptCalls += 1;
            onUpdate?.(sessionId, {
              sessionUpdate: 'tool_call',
              toolCallId: 'call_bg_1',
              name: 'invoke_subagent',
              kind: 'other',
              title: 'Run invoke_subagent',
              status: 'in_progress',
              rawInput: {
                Role: '30s Shell Waiter',
                Prompt: 'Run sleep 30 and confirm.',
              },
            });
            onUpdate?.(sessionId, {
              sessionUpdate: 'tool_call_update',
              toolCallId: 'call_bg_1',
              name: 'invoke_subagent',
              kind: 'other',
              status: 'completed',
            });
            await new Promise((resolve) => setTimeout(resolve, 10));
            onUpdate?.(sessionId, {
              sessionUpdate: 'agent_message_chunk',
              content: {
                type: 'text',
                text: "Spawned a background subagent. I'll let you know once it finishes.",
              },
            });
            return new Promise<{ stopReason: string }>((resolve) => {
              resolvePrompt = resolve;
            });
          },
        } as any;
      },
    });
    try {
      const model = bridge.createLanguageModel('gemini-4-hydrogen');
      const { stream: turn1Stream } = await model.doStream({
        prompt: [{ role: 'user', content: [{ type: 'text', text: 'spawn in background' }] }],
        headers: { 'x-opencode-session-id': 'ses_parent' },
      } as any);

      // Turn 1 finishes promptly before proc.prompt settles.
      const turn1Parts = await readParts(turn1Stream);
      const turn1Text = turn1Parts
        .filter((part) => part.type === 'text-delta')
        .map((part) => part.delta)
        .join('');
      expect(turn1Text).toBe("Spawned a background subagent. I'll let you know once it finishes.");
      const turn1Result = turn1Parts.find((part) => part.type === 'tool-result');
      expect(turn1Result?.result?.output).toContain('state="running"');
      expect(bridge.getState('ses_parent').busy).toBe(false);

      // OpenCode wakes the parent when the child session finishes; Turn 2 re-attaches live.
      const { stream: turn2Stream } = await model.doStream({
        prompt: [
          {
            role: 'user',
            content: [
              {
                type: 'text',
                text: '<background-result kind="subagent" sessionID="ses_native_child" state="completed">\ndone\n</background-result>',
              },
            ],
          },
        ],
        headers: { 'x-opencode-session-id': 'ses_parent' },
      } as any);

      emitUpdate?.('acp-bg-live', {
        sessionUpdate: 'agent_message_chunk',
        content: {
          type: 'text',
          text: 'The background subagent has completed its sleep 30 command.',
        },
      });
      resolvePrompt({ stopReason: 'end_turn' });

      const turn2Parts = await readParts(turn2Stream);
      const turn2Text = turn2Parts
        .filter((part) => part.type === 'text-delta')
        .map((part) => part.delta)
        .join('');
      expect(turn2Text).toBe('The background subagent has completed its sleep 30 command.');
      expect(promptCalls).toBe(1);
    } finally {
      await bridge.disposeAll();
    }
  });

  test('buffers follow-up text when agy settles before OpenCode delivers background-result', async () => {
    const harness = makeCtx();
    let emitUpdate: ((sessionId: string, update: AcpSessionUpdate) => void) | undefined;
    let resolvePrompt!: (result: { stopReason: string }) => void;
    let promptCalls = 0;
    const bridge = new SessionBridgeManager(harness.ctx, '/tmp/acp-test-dir', undefined, {
      backgroundSubagentDetachMs: 25,
      createProc: ({ onUpdate }) => {
        emitUpdate = onUpdate;
        return {
          isClosed: false,
          initialize: async () => ({}),
          authenticate: async () => ({}),
          newSession: async () => ({ sessionId: 'acp-bg-buffered' }),
          setModel: async () => {},
          setMode: async () => {},
          notifyCancel: () => {},
          dispose: async () => {},
          prompt: async (sessionId: string) => {
            promptCalls += 1;
            onUpdate?.(sessionId, {
              sessionUpdate: 'tool_call',
              toolCallId: 'call_bg_2',
              name: 'invoke_subagent',
              kind: 'other',
              title: 'Run invoke_subagent',
              status: 'in_progress',
              rawInput: { Role: 'Waiter', Prompt: 'wait' },
            });
            await new Promise((resolve) => setTimeout(resolve, 10));
            onUpdate?.(sessionId, {
              sessionUpdate: 'agent_message_chunk',
              content: { type: 'text', text: 'Started Waiter in the background.' },
            });
            return new Promise<{ stopReason: string }>((resolve) => {
              resolvePrompt = resolve;
            });
          },
        } as any;
      },
    });
    try {
      const model = bridge.createLanguageModel('gemini-4-hydrogen');
      const { stream: turn1Stream } = await model.doStream({
        prompt: [{ role: 'user', content: [{ type: 'text', text: 'spawn in background' }] }],
        headers: { 'x-opencode-session-id': 'ses_parent' },
      } as any);
      const turn1Parts = await readParts(turn1Stream);
      expect(
        turn1Parts
          .filter((part) => part.type === 'text-delta')
          .map((part) => part.delta)
          .join(''),
      ).toBe('Started Waiter in the background.');

      // agy emits the follow-up and settles BEFORE OpenCode sends <background-result>.
      emitUpdate?.('acp-bg-buffered', {
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: 'Waiter finished.' },
      });
      resolvePrompt({ stopReason: 'end_turn' });
      await new Promise((resolve) => setTimeout(resolve, 10));

      const { stream: turn2Stream } = await model.doStream({
        prompt: [
          {
            role: 'user',
            content: [
              {
                type: 'text',
                text: '<background-result kind="subagent" sessionID="ses_native_child" state="completed">\ndone\n</background-result>',
              },
            ],
          },
        ],
        headers: { 'x-opencode-session-id': 'ses_parent' },
      } as any);
      const turn2Parts = await readParts(turn2Stream);
      expect(
        turn2Parts
          .filter((part) => part.type === 'text-delta')
          .map((part) => part.delta)
          .join(''),
      ).toBe('Waiter finished.');
      expect(promptCalls).toBe(1);
    } finally {
      await bridge.disposeAll();
    }
  });

  test('supersedes a detached background-subagent turn when the user sends a new message', async () => {
    const harness = makeCtx();
    let cancelCalls = 0;
    let promptCalls = 0;
    let resolveFirst!: (result: { stopReason: string }) => void;
    const bridge = new SessionBridgeManager(harness.ctx, '/tmp/acp-test-dir', undefined, {
      backgroundSubagentDetachMs: 25,
      createProc: ({ onUpdate }) =>
        ({
          isClosed: false,
          initialize: async () => ({}),
          authenticate: async () => ({}),
          newSession: async () => ({ sessionId: 'acp-bg-supersede' }),
          setModel: async () => {},
          setMode: async () => {},
          cancel: async () => {
            cancelCalls += 1;
            resolveFirst?.({ stopReason: 'cancelled' });
          },
          notifyCancel: () => {},
          dispose: async () => {},
          prompt: async (sessionId: string) => {
            promptCalls += 1;
            if (promptCalls === 1) {
              onUpdate?.(sessionId, {
                sessionUpdate: 'tool_call',
                toolCallId: 'call_bg_3',
                name: 'invoke_subagent',
                kind: 'other',
                title: 'Run invoke_subagent',
                status: 'in_progress',
                rawInput: { Role: 'Waiter', Prompt: 'wait' },
              });
              await new Promise((resolve) => setTimeout(resolve, 10));
              onUpdate?.(sessionId, {
                sessionUpdate: 'agent_message_chunk',
                content: { type: 'text', text: 'Spawned Waiter.' },
              });
              return new Promise<{ stopReason: string }>((resolve) => {
                resolveFirst = resolve;
              });
            }
            onUpdate?.(sessionId, {
              sessionUpdate: 'agent_message_chunk',
              content: { type: 'text', text: '4' },
            });
            return { stopReason: 'end_turn' };
          },
        }) as any,
    });
    try {
      const model = bridge.createLanguageModel('gemini-4-hydrogen');
      const { stream: turn1Stream } = await model.doStream({
        prompt: [{ role: 'user', content: [{ type: 'text', text: 'spawn' }] }],
        headers: { 'x-opencode-session-id': 'ses_parent' },
      } as any);
      await readParts(turn1Stream);

      const { stream: userStream } = await model.doStream({
        prompt: [{ role: 'user', content: [{ type: 'text', text: 'What is 2+2?' }] }],
        headers: { 'x-opencode-session-id': 'ses_parent' },
      } as any);
      const userParts = await readParts(userStream);
      expect(cancelCalls).toBe(1);
      expect(promptCalls).toBe(2);
      expect(
        userParts
          .filter((part) => part.type === 'text-delta')
          .map((part) => part.delta)
          .join(''),
      ).toBe('4');
    } finally {
      await bridge.disposeAll();
    }
  });
});
