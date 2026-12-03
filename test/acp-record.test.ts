import { mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, test } from 'bun:test';
import { createAcpRecorder, readAcpRecord, resolveAcpRecordDirectory } from '../src/acp-record.js';

describe('acp-record', () => {
  const dirs: string[] = [];
  const makeDir = (): string => {
    const dir = mkdtempSync(path.join(tmpdir(), 'acp-record-'));
    dirs.push(dir);
    return dir;
  };

  afterEach(() => {
    for (const dir of dirs.splice(0)) {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('is disabled by default', () => {
    const recorder = createAcpRecorder({ env: {} });
    expect(recorder.enabled).toBe(false);
    expect(recorder.directory).toBeUndefined();
  });

  test('resolves the env directory, explicit path and tilde', () => {
    expect(resolveAcpRecordDirectory({}, '/home/x')).toBeUndefined();
    expect(resolveAcpRecordDirectory({ ANTIGRAVITY_ACP_RECORD: '1' }, '/home/x')).toBe(
      '/home/x/.local/share/opencode/antigravity-acp/records',
    );
    expect(resolveAcpRecordDirectory({ ANTIGRAVITY_ACP_RECORD: '/tmp/rec' }, '/home/x')).toBe('/tmp/rec');
    expect(resolveAcpRecordDirectory({ ANTIGRAVITY_ACP_RECORD_DIR: '~/rec' }, '/home/x')).toBe('/home/x/rec');
    expect(resolveAcpRecordDirectory({ ANTIGRAVITY_ACP_RECORD: '0' }, '/home/x')).toBeUndefined();
    expect(resolveAcpRecordDirectory({ ANTIGRAVITY_ACP_RECORD: 'off' }, '/home/x')).toBeUndefined();
  });

  test('writes NDJSON events per session and truncates oversized payloads', () => {
    const dir = makeDir();
    const recorder = createAcpRecorder({ enabled: true, directory: dir });
    expect(recorder.enabled).toBe(true);

    recorder.record(
      'rpc.in',
      { jsonrpc: '2.0', method: 'session/update', text: 'x'.repeat(200_000) },
      { sessionID: 'ses_test', acpSessionID: 'acp-1', pid: 42 },
    );
    recorder.record('text.chunk', { text: 'hello' }, { sessionID: 'ses_test' });

    const files = readdirSync(dir);
    expect(files.length).toBe(1);
    const events = readAcpRecord(path.join(dir, files[0])) as any[];
    expect(events.length).toBe(2);
    expect(events[0].kind).toBe('rpc.in');
    expect(events[0].sessionID).toBe('ses_test');
    expect(events[0].acpSessionID).toBe('acp-1');
    expect(events[0].pid).toBe(42);
    expect(String(events[0].data.text).length).toBeLessThan(200_000);
    expect(events[1].data).toEqual({ text: 'hello' });
    expect(events[1].seq).toBe(2);
  });

  test('separate recorder instances never share a file, even in the same second', () => {
    const dir = makeDir();
    const now = () => 1_796_000_000_000;
    const first = createAcpRecorder({ enabled: true, directory: dir, now });
    const second = createAcpRecorder({ enabled: true, directory: dir, now });
    first.record('bridge.start', { instance: 1 });
    second.record('bridge.start', { instance: 2 });
    const files = readdirSync(dir).sort();
    expect(files.length).toBe(2);
    const events = files.map((file) => (readAcpRecord(path.join(dir, file)) as any[])[0]);
    expect(events.map((event) => event.seq)).toEqual([1, 1]);
    expect(events.map((event) => event.data.instance).sort()).toEqual([1, 2]);
  });
});
