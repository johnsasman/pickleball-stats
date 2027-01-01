import test from 'node:test';
import assert from 'node:assert/strict';
import { shotSpeeds } from '../engine/index.js';

const rally = (shots, replay = false) => ({ rally: { shots }, derived: { replay } });
const s = (hitter, mph, type = null, t = 1) => ({ hitter, type, t, ...(mph ? { mph } : {}) });

test('speeds are averaged over shots that have one, and the rest are only counted as hits', () => {
  const rm = { games: [
    { rallies: [rally([s('a', 30), s('b', 40), s('a', 45, 'drive', 7), s('b', 12, 'dink')]), rally([s('a', null)]), rally([s('a', 90)], true)] },
    { rallies: [rally([s('a', 36, null, 9)])] },
  ] };
  const all = shotSpeeds(rm);
  assert.deepEqual(all.a.serve, { hits: 3, n: 2, avg: 33, top: { mph: 36, t: 9 } });
  assert.deepEqual(all.a.drive.top, { mph: 45, t: 7 });
  assert.equal(all.b.fast, undefined);
  assert.equal(shotSpeeds(rm, (g) => g === 0).a.serve.avg, 30);
});

test('a match without speeds has nothing to show', () => {
  assert.equal(shotSpeeds({ games: [{ rallies: [rally([s('a', null), s('b', null)])] }] }), null);
});
