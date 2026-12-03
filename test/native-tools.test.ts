import { describe, expect, test } from 'bun:test';
import {
  formatNativeToolResult,
  mergeNativeToolCall,
  normalizeNativeToolCall,
  resolveShellToolName,
} from '../src/native-tools.js';

describe('native tool normalization', () => {
  test('resolveShellToolName defaults to bash and switches to shell only when host exposes shell without bash', () => {
    expect(resolveShellToolName(undefined)).toBe('bash');
    expect(resolveShellToolName({ bash: {}, read: {} })).toBe('bash');
    expect(resolveShellToolName({ bash: {}, shell: {} })).toBe('bash');
    expect(resolveShellToolName({ shell: {}, read: {} })).toBe('shell');
  });

  test('normalizes read_file inputs without extra keys that pollute OpenCode TUI', () => {
    const call = normalizeNativeToolCall({
      name: 'read_file',
      rawInput: {
        Path: '/repo/src/session-bridge.ts',
        StartLine: 100,
        EndLine: 150,
        ByteOffset: 0,
      },
    });
    expect(call).toEqual({
      kind: 'read',
      toolName: 'read',
      filePath: '/repo/src/session-bridge.ts',
      input: {
        filePath: '/repo/src/session-bridge.ts',
        offset: 100,
        limit: 51,
      },
    });
  });

  test('formats read_file result as plain text so OpenCode 2.x does not JSON-wrap it', () => {
    const call = normalizeNativeToolCall({
      name: 'view_file',
      rawInput: { AbsolutePath: '/etc/hosts' },
    });
    const result = formatNativeToolResult(call, '127.0.0.1 localhost', { status: 'completed' }, false, '/repo');
    expect(result).toBe('127.0.0.1 localhost');
  });

  test("formats run_command as plain text and strips Antigravity's command output wrapper", () => {
    const call = normalizeNativeToolCall({
      name: 'run_command',
      rawInput: { CommandLine: 'echo hi', toolSummary: 'Print greeting' },
      shellToolName: 'shell',
    });
    expect(call.toolName).toBe('shell');
    expect(call.input).toEqual({ command: 'echo hi', description: 'Print greeting' });

    // Structured stdout/stderr object flattens to plain text
    expect(
      formatNativeToolResult(call, { stdout: 'hi', stderr: 'warn', exitCode: 0 }, { status: 'completed' }, false),
    ).toBe('hi\nwarn');

    // Antigravity's timestamp + exit code + Command output wrapper is stripped
    expect(
      formatNativeToolResult(
        call,
        "Created At: 2026-12-01T22:19:47+02:00\nCompleted At: 2026-12-01T22:19:49+02:00\nCommand exited with code 128.\n\nCommand output:\nfatal: cannot change to '/repo': No such file or directory\n",
        { status: 'completed' },
        false,
      ),
    ).toBe("fatal: cannot change to '/repo': No such file or directory");

    // Non-zero exit with empty output falls back to concise exit code line
    expect(
      formatNativeToolResult(
        call,
        'Created At: 2026-12-01T22:19:47+02:00\nCompleted At: 2026-12-01T22:19:49+02:00\nCommand exited with code 1.\n',
        { status: 'completed' },
        false,
      ),
    ).toBe('Command exited with code 1');

    // Zero exit with empty output returns empty string
    expect(
      formatNativeToolResult(
        call,
        'Created At: 2026-12-01T22:19:47+02:00\nCompleted At: 2026-12-01T22:19:49+02:00\nCommand exited with code 0.\n',
        { status: 'completed' },
        false,
      ),
    ).toBe('');
  });

  test('merges delayed command input on tool_call_update without dropping existing fields', () => {
    const initial = normalizeNativeToolCall({
      name: 'run_command',
      rawInput: {},
    });
    expect(initial.input).toEqual({});

    const merged = mergeNativeToolCall(initial, {
      rawInput: { CommandLine: 'bun run typecheck', toolSummary: 'Typecheck project' },
    });
    expect(merged.toolName).toBe('bash');
    expect(merged.input).toEqual({
      command: 'bun run typecheck',
      description: 'Typecheck project',
    });
  });

  test('normalizes write_file and write_to_file to native write with clean plain-text output', () => {
    const call = normalizeNativeToolCall({
      name: 'write_file',
      rawInput: {
        Path: '/repo/docs/notes.md',
        Content: '# Notes\n',
        Overwrite: true,
      },
    });
    expect(call).toEqual({
      kind: 'write',
      toolName: 'write',
      filePath: '/repo/docs/notes.md',
      input: {
        filePath: '/repo/docs/notes.md',
        content: '# Notes\n',
      },
    });

    // Empty file content is preserved
    const emptyWrite = normalizeNativeToolCall({
      name: 'write_to_file',
      rawInput: { TargetFile: '/repo/empty.txt', CodeContent: '' },
    });
    expect(emptyWrite.toolName).toBe('write');
    expect(emptyWrite.input).toEqual({ filePath: '/repo/empty.txt', content: '' });

    // Leading Antigravity timestamp headers are stripped
    expect(
      formatNativeToolResult(
        call,
        'Created At: 2026-12-01T22:30:00+02:00\nCompleted At: 2026-12-01T22:30:01+02:00\nWrote /repo/docs/notes.md',
        { status: 'completed' },
        false,
      ),
    ).toBe('Wrote /repo/docs/notes.md');
  });

  test('normalizes edit_file and unnamed kind=edit to native edit or write', () => {
    const editCall = normalizeNativeToolCall({
      name: 'edit_file',
      rawInput: {
        Path: '/repo/src/index.ts',
        Target: 'const a = 1',
        Replacement: '',
      },
    });
    expect(editCall).toEqual({
      kind: 'edit',
      toolName: 'edit',
      filePath: '/repo/src/index.ts',
      editCount: 1,
      input: {
        filePath: '/repo/src/index.ts',
        path: '/repo/src/index.ts',
        oldString: 'const a = 1',
        newString: '',
      },
    });
    expect(
      formatNativeToolResult(
        editCall,
        'Created At: 2026-12-01T22:30:00+02:00\nCompleted At: 2026-12-01T22:30:01+02:00\nMade 1 replacement in /repo/src/index.ts starting at line 1 (+0/-1 lines).',
        { status: 'completed' },
        false,
      ),
    ).toBe('Made 1 replacement in /repo/src/index.ts starting at line 1 (+0/-1 lines).');

    // Unnamed kind="edit" with Content only classifies as write
    const unnamedWrite = normalizeNativeToolCall({
      kind: 'edit',
      rawInput: { Path: '/repo/new.ts', Content: 'export {}\n' },
    });
    expect(unnamedWrite.toolName).toBe('write');
    expect(unnamedWrite.input).toEqual({ filePath: '/repo/new.ts', content: 'export {}\n' });

    // Delayed locations/rawInput merge cleanly for write and edit
    const mergedEdit = mergeNativeToolCall(normalizeNativeToolCall({ name: 'edit_file', rawInput: {} }), {
      rawInput: { Target: 'old', Replacement: 'new', AllowMultiple: true },
      locations: [{ path: '/repo/a.ts' }],
    });
    expect(mergedEdit.toolName).toBe('edit');
    expect(mergedEdit.input).toEqual({
      filePath: '/repo/a.ts',
      path: '/repo/a.ts',
      oldString: 'old',
      newString: 'new',
      replaceAll: true,
    });
  });

  test('normalizes update_steps to native todowrite with mapped statuses and OpenCode summary', () => {
    const call = normalizeNativeToolCall({
      name: 'update_steps',
      kind: 'other',
      title: 'Run update_steps',
      rawInput: {
        steps: [
          { title: 'Inspect plugin API', status: 'done' },
          { title: 'Implement todo bridge', status: 'in_progress' },
          { title: 'Sync live plugin', status: 'pending' },
          { title: 'Old approach', status: 'skipped' },
          { title: 'Broken attempt', status: 'failed' },
          { title: '   ', status: 'pending' },
        ],
      },
    });
    expect(call).toEqual({
      kind: 'todo',
      toolName: 'todowrite',
      input: {
        todos: [
          { content: 'Inspect plugin API', status: 'completed' },
          { content: 'Implement todo bridge', status: 'in_progress' },
          { content: 'Sync live plugin', status: 'pending' },
          { content: 'Old approach', status: 'cancelled' },
          { content: 'Broken attempt', status: 'cancelled' },
        ],
      },
    });

    expect(formatNativeToolResult(call, undefined, { status: 'completed', title: 'Run update_steps' }, false)).toBe(
      'Todos updated: 1/5 completed, 1 in progress, 1 pending, 2 cancelled. In progress: "Implement todo bridge"',
    );

    const cleared = normalizeNativeToolCall({
      name: 'update_steps',
      rawInput: { steps: [] },
    });
    expect(cleared.input).toEqual({ todos: [] });
    expect(formatNativeToolResult(cleared, undefined, { status: 'completed' }, false)).toBe('Todos cleared');
  });

  test('merges delayed update_steps input without clobbering existing todos on empty updates', () => {
    const initial = normalizeNativeToolCall({
      name: 'update_steps',
      rawInput: {},
    });
    expect(initial).toEqual({
      kind: 'todo',
      toolName: 'todowrite',
      input: {},
    });

    const populated = mergeNativeToolCall(initial, {
      rawInput: {
        steps: [
          { title: 'Step 1', status: 'in_progress' },
          { title: 'Step 2', status: 'pending' },
        ],
      },
    });
    expect(populated.input).toEqual({
      todos: [
        { content: 'Step 1', status: 'in_progress' },
        { content: 'Step 2', status: 'pending' },
      ],
    });

    // Terminal update without rawInput preserves previously normalized todos
    const preserved = mergeNativeToolCall(populated, { rawInput: undefined });
    expect(preserved.input).toEqual(populated.input);
  });

  test('normalizes edit_file Edits arrays and multi_replace_file_content into diffable oldString/newString', () => {
    const singleEditArray = normalizeNativeToolCall({
      name: 'edit_file',
      rawInput: {
        Path: '/repo/src/app.ts',
        Edits: [{ Target: 'const x = 1;', Replacement: 'const x = 2;' }],
      },
    });
    expect(singleEditArray).toEqual({
      kind: 'edit',
      toolName: 'edit',
      filePath: '/repo/src/app.ts',
      editCount: 1,
      input: {
        filePath: '/repo/src/app.ts',
        path: '/repo/src/app.ts',
        oldString: 'const x = 1;',
        newString: 'const x = 2;',
      },
    });

    const multiEdit = normalizeNativeToolCall({
      name: 'edit_file',
      rawInput: {
        Path: '/repo/src/app.ts',
        Edits: [
          { Target: 'const a = 1;', Replacement: 'const a = 2;' },
          { Target: 'const b = 3;', Replacement: 'const b = 4;' },
        ],
      },
    });
    expect(multiEdit).toEqual({
      kind: 'edit',
      toolName: 'edit',
      filePath: '/repo/src/app.ts',
      editCount: 2,
      input: {
        filePath: '/repo/src/app.ts',
        path: '/repo/src/app.ts',
        oldString: 'const a = 1;\n...\nconst b = 3;',
        newString: 'const a = 2;\n...\nconst b = 4;',
      },
    });

    const legacyMulti = normalizeNativeToolCall({
      name: 'multi_replace_file_content',
      rawInput: {
        TargetFile: '/repo/src/legacy.ts',
        ReplacementChunks: [
          { TargetContent: 'foo()', ReplacementContent: 'bar()', AllowMultiple: true },
          { TargetContent: 'baz()', ReplacementContent: 'qux()' },
        ],
      },
    });
    expect(legacyMulti.toolName).toBe('edit');
    expect(legacyMulti.input).toEqual({
      filePath: '/repo/src/legacy.ts',
      path: '/repo/src/legacy.ts',
      oldString: 'foo()\n...\nbaz()',
      newString: 'bar()\n...\nqux()',
    });

    // Empty rawOutput ({}) + ACP diff content block produces a real unified diff instead of "{}"
    expect(
      formatNativeToolResult(
        multiEdit,
        {},
        {
          status: 'completed',
          title: 'File src/app.ts',
          content: [
            {
              type: 'diff',
              path: '/repo/src/app.ts',
              oldText: 'const a = 1;\n\nconst keep = true;\n\nconst b = 3;\n',
              newText: 'const a = 2;\n\nconst keep = true;\n\nconst b = 4;\n',
            },
          ] as any,
        },
        false,
      ),
    ).toBe(
      [
        '--- /repo/src/app.ts',
        '+++ /repo/src/app.ts',
        '@@ -1,5 +1,5 @@',
        '-const a = 1;',
        '+const a = 2;',
        ' ',
        ' const keep = true;',
        ' ',
        '-const b = 3;',
        '+const b = 4;',
      ].join('\n'),
    );
  });
});
