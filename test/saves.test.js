import { test } from 'node:test';
import assert from 'node:assert/strict';
import { saveQueue } from '../web/saves.js';

test('a failed save is kept, and a retry saves the newest change', async () => {
  let online = false; let data = 1; const drive = [];
  const q = saveQueue();
  const save = async () => { if (!online) throw new Error('expired'); drive.push(data); };
  await q.put('M1', save);
  data = 2;
  await q.put('M1', save);
  assert.equal(q.size, 1);
  assert.equal(q.error.message, 'expired');
  online = true;
  await q.retry();
  assert.deepEqual(drive, [2]);
  assert.equal(q.size, 0);
  assert.equal(q.error, null);
});

test('saves of one file never overlap, and edits made meanwhile are saved after', async () => {
  let active = 0; const drive = []; let data = 'a';
  const q = saveQueue();
  const save = async () => { const d = data; active += 1; assert.equal(active, 1); await new Promise((r) => setTimeout(r, 5)); active -= 1; drive.push(d); };
  const first = q.put('M1', save);
  data = 'b'; q.put('M1', save);
  data = 'c'; q.put('M1', save);
  await first;
  assert.deepEqual(drive, ['a', 'c']);
  assert.equal(q.size, 0);
});

test('one file failing does not hold up another, and a dropped save is forgotten', async () => {
  const q = saveQueue(); let ok = 0;
  await Promise.all([q.put('M1', async () => { throw new Error('x'); }), q.put('M2', async () => { ok += 1; })]);
  assert.equal(ok, 1);
  assert.equal(q.size, 1);
  q.drop('M1');
  assert.equal(q.size, 0);
});
