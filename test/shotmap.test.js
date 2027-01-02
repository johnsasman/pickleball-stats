import { test } from 'node:test';
import assert from 'node:assert/strict';
import { applyMerges, generateMatch, replayMatch, playerPages, shotMap, shotPlace, SHOT_KINDS, hasSpots } from '../engine/index.js';

const teams = { A: ['P1', 'P2'], B: ['P3', 'P4'] };
const rally = (over = {}) => ({ shots: [
  { n: 1, hitter: 'P1', spots: { P1: [15, -1] }, land: { x: 4, y: 40 } },
  { n: 2, hitter: 'P3', spots: { P3: [5, 45] }, land: { x: 4, y: 3 } },
  { n: 3, hitter: 'P1', type: 'drive', spots: { P1: [15, 1], P3: [6, 30] } },
  { n: 4, hitter: 'P3', type: 'drive', spots: { P3: [6, 30], P1: [15, 8] } }], lastGoodShot: 3, ending: { type: 'error', player: 'P3', missLocation: 'net' }, ...over });

test('every shot is turned to travel up the picture', () => {
  const r = rally();
  assert.deepEqual(shotPlace(r, { k: 1 }, teams.B), { mark: 'land', fall: 'land', x: 4, y: 18 });
  assert.deepEqual(shotPlace(r, { k: 2 }, teams.A), { mark: 'land', fall: 'land', x: 16, y: 19 }); // hit from the far end
  assert.deepEqual(shotPlace(r, { k: 3 }, teams.B), { mark: 'hit', fall: null, x: 6, y: 8 }); // no bounce: where the opponent stood
  assert.equal(shotPlace(r, { k: 4, e: true }, teams.A), null);
});

test('a landing on the hitter\'s own side is not used', () => {
  const r = rally(); r.shots[0].land = { x: 4, y: 10 };
  assert.equal(shotPlace(r, { k: 1 }, teams.B), null);
});

test('back, won and miss come from the last good shot', () => {
  const m = generateMatch({ seed: 3, id: 'M1', teams });
  m.games = [{ start: { servingTeam: 'A', right: { A: 'P1', B: 'P3' } }, rallies: [rally()] }];
  const rm = replayMatch(m);
  assert.deepEqual(shotMap([rm], 'P1').dots.map((q) => q.how), ['back', 'won']);
  const p3 = shotMap([rm], 'P3');
  assert.deepEqual([p3.dots.length, p3.net, p3.unplaced, p3.total], [1, 1, 0, 2]);
});

test('counts match the Stats pages, and every shot is either on the map or counted as left off', () => {
  const rms = Array.from({ length: 8 }, (_, i) => replayMatch(generateMatch({ seed: i + 1, id: `M${i}`, teams })));
  const pages = playerPages(rms);
  assert.ok(rms.every(hasSpots));
  for (const pid of [...teams.A, ...teams.B]) for (const kind of ['all', 'serve', 'third', ...SHOT_KINDS]) {
    const s = shotMap(rms, pid, { kind });
    assert.equal(s.dots.length + s.net + s.unplaced, s.total);
    assert.equal(s.total, s.counts[kind]);
    if (kind !== 'all') assert.equal(s.total, kind === 'serve' ? pages[pid].serving.count : kind === 'third' ? pages[pid].third.all.count : pages[pid][kind].count);
    if (kind === 'serve') assert.equal(s.dots.filter((q) => q.how === 'won').length <= pages[pid].serving.w + pages[pid].serving.oe, true);
  }
  assert.equal(shotMap(rms, 'P1', { keep: (rm, g) => rm === rms[0] && g === 0 }).total < shotMap(rms, 'P1').total, true);
});

test('merging a duplicate player keeps their spots', () => {
  const m = applyMerges({ shots: [{ hitter: 'P9', spots: { P9: [1, 2] } }] }, new Map([['P9', 'P1']]));
  assert.deepEqual(m.shots[0], { hitter: 'P1', spots: { P1: [1, 2] } });
});

test('landed or hit in the air comes from how the opponent took it', () => {
  const r = rally();
  r.shots[3].contact = 'volley';
  assert.equal(shotPlace(r, { k: 3 }, teams.B).fall, 'air');
  r.shots[2].land = { x: 6, y: 27 }; // a volleyed ball never landed: the opponent's spot, not the landing
  assert.deepEqual(shotPlace(r, { k: 3 }, teams.B), { mark: 'hit', fall: 'air', x: 6, y: 8 });
  delete r.shots[2].land; r.shots[3].contact = 'bounce'; // it bounced somewhere the app didn't see
  assert.deepEqual(shotPlace(r, { k: 3 }, teams.B), { mark: 'hit', fall: 'land', x: 6, y: 8 });
  delete r.shots[0].land; r.shots[1].spots.P3 = [5, 43]; // a return is always hit after the bounce
  assert.equal(shotPlace(r, { k: 1 }, teams.B).fall, 'land');
});

test('a winner the opponent got a paddle on is placed where they touched it', () => {
  const r = rally({ shots: rally().shots.slice(0, 3) });
  r.ending = { type: 'winner', player: 'P1', forced: true, touch: { hitter: 'P3', contact: 'volley', spots: { P3: [6, 30] } } };
  assert.deepEqual(shotPlace(r, { k: 3 }, teams.B), { mark: 'hit', fall: 'air', x: 6, y: 8 });
});
