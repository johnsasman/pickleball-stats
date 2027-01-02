import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setTouchAside, endingProblem, pickEnding, pickLastGoodShot, lastWasMiss, lastWasWinner, dropAfter, credit, syncEnding, insertHit, dropHit, markTouch, generateMatch, replayMatch, validateRally, creditTeam, rng } from '../engine/index.js';

const S = (hitter, t) => ({ hitter, t, type: null, courtSide: 'right' });
const m0 = { id: 'M1', teams: { A: ['a1', 'a2'], B: ['b1', 'b2'] }, format: { pointsToWin: 11, winBy: 2 } };
// b1 serves rally 1 at 0-0-2. Whoever wins it decides who serves rally 2: b1 again, or a1.
const match = (nextServer) => ({ ...m0, games: [{ start: { servingTeam: 'B', right: { A: 'a1', B: 'b1' } }, rallies: [
  { shots: [S('b1', 1), S('a1', 2), S('b2', 3)], lastGoodShot: 3, ending: { type: 'winner', player: 'b2', missLocation: null } },
  { shots: [S(nextServer, 20), S(nextServer === 'a1' ? 'b1' : 'a2', 21)], lastGoodShot: 2, ending: { type: 'winner', player: nextServer === 'a1' ? 'b1' : 'a2' } },
] }] });
const at = (m, r = 0) => replayMatch(m).games[0].rallies[r];

test('the rally John saw: 3 hits, the third is the last good shot and also the error', () => {
  const m = match('a1'); const { derived: d } = at(m);
  const x = { shots: [S('b1', 1), S('a1', 2), S('b2', 3)], lastGoodShot: 3, ending: { type: 'error', player: 'b2', missLocation: 'net' } };
  assert.equal(endingProblem(x, m, d), 'unheard');
  const y = structuredClone(x); lastWasMiss(y, m, d);
  assert.deepEqual([y.lastGoodShot, y.ending.player, endingProblem(y, m, d)], [2, 'b2', null]); // the other team wins it
  const z = structuredClone(x); credit(z, 'a2', m, d); // shot 3 was good and a2 missed after it
  assert.deepEqual([z.lastGoodShot, z.shots.length, z.shots[3].hitter, z.ending.player, endingProblem(z, m, d)], [3, 4, 'a2', 'a2', null]);
  credit(x, 'b2', m, d); // b2's team would win: can't be charged
  assert.equal(x.shots.length, 3);
});

test('tapping Error on a clean winner lets the next serve say which shot was the miss', () => {
  for (const [next, lgs, prob] of [['a1', 2, null], ['b1', 3, 'unheard']]) {
    const m = match(next); const { rally: x, derived: d } = at(m);
    pickEnding(x, 'error', m, 0, 0, d);
    assert.deepEqual([x.lastGoodShot, endingProblem(x, m, d)], [lgs, prob]);
  }
});

test('hits after the end can be dropped, or the last one is what ended it', () => {
  const m = match('a1'); const { derived: d } = at(m);
  const make = () => ({ shots: ['b1', 'a1', 'b2', 'a2', 'b1'].map(S), lastGoodShot: 2, ending: { type: 'error', player: 'b2', missLocation: 'net' } });
  for (const [fn, L, n, player] of [[dropAfter, 3, 2, 'b2'], [lastWasMiss, 5, 4, 'b1'], [lastWasWinner, 5, 5, 'b1']]) {
    const x = make();
    assert.equal(endingProblem(x, m, d), 'after');
    fn(x, m, d);
    assert.deepEqual([x.shots.length, x.lastGoodShot, x.ending.player, endingProblem(x, m, d)], [L, n, player, null]);
  }
});

test('changing who hit the last shot changes who is credited', () => {
  const m = match('a1'); const { rally: x, derived: d } = at(m);
  x.shots[2].hitter = 'b1'; syncEnding(x, m, d);
  assert.equal(x.ending.player, 'b1');
});

test('no string of taps can leave a contradiction that saves', () => {
  const rand = rng(11); const pick = (a) => a[Math.floor(rand() * a.length)];
  const m = generateMatch({ seed: 5, id: 'M1', teams: m0.teams });
  const all = replayMatch(m).games.flatMap((g) => g.rallies);
  let fine = 0;
  for (let k = 0; k < 4000; k++) {
    const { rally, derived: d } = pick(all);
    const x = structuredClone(rally); const taps = [];
    for (let i = 0; i < 6; i++) {
      const before = endingProblem(x, m, d); const L = x.shots.length;
      const act = pick(['etype', 'etype', 'lgs', 'lgs', 'ins', 'del', 'credit', 'hit', 'touch', ...(before === 'unheard' || before === 'after' ? ['miss', 'win'] : []), ...(before === 'after' ? ['drop'] : [])]);
      taps.push(act);
      if (act === 'etype') pickEnding(x, pick(['winner', 'error', 'serve_fault', 'kitchen_violation', 'replay']), m, d.gameIndex, d.rallyIndex, d);
      else if (act === 'lgs') pickLastGoodShot(x, Math.floor(rand() * (L + 1)), m, d);
      else if (act === 'ins') insertHit(x, Math.floor(rand() * L), m, d);
      else if (act === 'del' && L > 1) dropHit(x, Math.floor(rand() * L), m, d);
      else if (act === 'credit' && x.ending.type !== 'replay' && x.ending.type) credit(x, pick(m.teams[creditTeam(x, d)]), m, d);
      else if (act === 'hit') { const s = pick(x.shots); const t = m0.teams.A.includes(s.hitter) ? 'A' : 'B'; s.hitter = pick(m.teams[t]); syncEnding(x, m, d); }
      else if (act === 'touch' && x.ending.type === 'winner' && !endingProblem(x, m, d)) markTouch(x, pick(m.teams[d.servingTeam === 'A' ? (x.lastGoodShot % 2 ? 'B' : 'A') : (x.lastGoodShot % 2 ? 'A' : 'B')]));
      else if (act === 'miss') lastWasMiss(x, m, d);
      else if (act === 'win') lastWasWinner(x, m, d);
      else if (act === 'drop') dropAfter(x, m, d);
    }
    setTouchAside(x); // as Save does
    if (endingProblem(x, m, d)) continue;
    fine += 1;
    const n = x.lastGoodShot; const e = x.ending; const L = x.shots.length; const at = taps.join(' ');
    const won = (n % 2 === 1) === (d.servingTeam === 'A') ? 'A' : 'B';
    if (e.type === 'replay') continue;
    assert.equal(m.teams[won].includes(e.player), e.type === 'winner', at);
    if (e.type === 'winner') assert.deepEqual([L, e.player], [n, x.shots[n - 1].hitter], at);
    if (e.type === 'error') assert.deepEqual([L, e.player], [n + 1, x.shots[n].hitter], at);
    if (e.type === 'serve_fault') assert.equal(n, 0, at);
    const bad = validateRally(x, { ...d, winnerTeam: won }, m).filter((i) => i.severity === 'error' && !/^(Return|Serve) hit by|no hitter/.test(i.message));
    assert.deepEqual(bad.map((i) => i.message), [], at);
  }
  assert.ok(fine > 1500, `only ${fine} ended settled`);
});

test('hits out of turn come first, because the ending can\'t be read until they are fixed', () => {
  const m = match('a1'); const { derived: d } = at(m);
  const x = { shots: [S('b1', 1), S('b1', 3), S('a1', 4)], lastGoodShot: 1, ending: { type: 'error', player: 'a1', missLocation: 'net' } };
  assert.equal(endingProblem(x, m, d), 'turns');
  insertHit(x, 0, m, d);
  assert.equal(endingProblem(x, m, d), null);
});

test('a winner followed by one missed touch saves, as in IMG_4792 rally 14', () => {
  const m = match('a1'); const { derived: d } = at(m);
  const x = { shots: [S('b1', 1), S('a1', 2), S('b2', 3), S('a2', 4)], lastGoodShot: 4, ending: { type: 'winner', player: 'a2', missLocation: null } };
  insertHit(x, 3, m, d); // the other team's touch, added by hand
  x.shots[4].hitter = 'b1'; syncEnding(x, m, d);
  assert.deepEqual([x.shots.length, x.lastGoodShot, endingProblem(x, m, d)], [5, 4, null]);
  setTouchAside(x);
  assert.deepEqual([x.shots.length, x.ending.player, x.ending.touch.hitter, endingProblem(x, m, d)], [4, 'a2', 'b1', null]);
  x.shots.push(S('b1', 9)); // a second one can't be a touch
  assert.equal(endingProblem(x, m, d), 'after');
});

test('a corrected winner brings the set-up error the video showed, and never another shot\'s', () => {
  const m = match('b1'); const { derived: d } = at(m);
  const x = { shots: [S('b1', 1), S('a1', 2), { ...S('b2', 3), handed: true }, S('a2', 4)], lastGoodShot: 3, ending: { type: 'error', player: 'a2', missLocation: 'net' } };
  pickEnding(x, 'winner', m, 0, 0, d);
  assert.equal(x.ending.setupError, true);
  delete x.ending.setupError; // John says no
  pickEnding(x, 'winner', m, 0, 0, d);
  assert.equal(x.ending.setupError, undefined);
  x.ending.setupError = true;
  pickLastGoodShot(x, 4, m, d);
  assert.equal(x.ending.setupError, undefined);
  pickLastGoodShot(x, 3, m, d);
  assert.equal(x.ending.setupError, true);
  pickEnding(x, 'error', m, 0, 0, d);
  assert.equal(x.ending.setupError, undefined);
});
