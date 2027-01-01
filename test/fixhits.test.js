import { test } from 'node:test';
import assert from 'node:assert/strict';
import { insertHitAt, moveHit, insertHit, dropHit, setWinnerSide, serveProblem, serveView, breaksNextServe, replayMatch, validateRally } from '../engine/index.js';

const S = (hitter, t, more) => ({ hitter, t, type: null, courtSide: 'right', ...more });
const err = (hitters, lastGoodShot, player) => ({ shots: hitters.map((h, i) => ({ ...S(h, i + 1), n: i + 1 })), lastGoodShot, ending: { type: 'error', player, missLocation: 'net' } });
// a1 serves rally 1 at 0-0-2 and a netted third gives the serve to b1. b1 and b2 lose theirs, then a team A player serves.
const match = () => ({
  id: 'M1', teams: { A: ['a1', 'a2'], B: ['b1', 'b2'] }, format: { pointsToWin: 11, winBy: 2 },
  games: [{ start: { servingTeam: 'A', right: { A: 'a1', B: 'b1' } }, rallies: [
    err(['a1', 'b1', 'a1'], 2, 'a1'),
    err(['b1', 'a1', 'b1'], 2, 'b1'),
    err(['b2', 'a2', 'b2'], 2, 'b2'),
    // The return was missed: the server's own third shot is listed second.
    { shots: [S('a1', 10), S('a1', 13), S('b1', 14, { type: 'drive' }), S('a2', 15, { type: 'dink' }), S('b2', 16)], lastGoodShot: 3, ending: { type: 'error', player: 'b2', missLocation: 'long' } },
  ] }],
});
const at = (m, r) => replayMatch(m).games[0].rallies[r];
const who = (x) => x.shots.map((s) => s.hitter).join(' ');

test('adding the missed return keeps every other hit and the winner, and the rally adds up', () => {
  const m = match(); const { rally: x, derived: d } = at(m, 3);
  assert.equal(d.server, 'a1');
  insertHit(x, 0, m, d);
  assert.equal(who(x), 'a1 b1 a1 b1 a2 b2');
  assert.equal(x.shots[1].t, 11.5);
  assert.equal(x.shots[1].tFrom, 'guess');
  assert.deepEqual(x.shots.map((s) => s.type), [null, null, null, 'drive', 'dink', null]); // types survive the move
  assert.equal(x.lastGoodShot, 5);
  assert.deepEqual(validateRally(x, d, m), []);
});

test('the paused video gives the added hit its time only between its neighbours', () => {
  for (const [v, t, from] of [[12.2, 12.2, 'video'], [14, 11.5, 'guess'], [null, 11.5, 'guess']]) {
    const m = match(); const { rally: x, derived: d } = at(m, 3);
    insertHit(x, 0, m, d, v);
    assert.deepEqual([x.shots[1].t, x.shots[1].tFrom], [t, from]);
  }
});

test('removing a hit never changes who won', () => {
  for (let i = 0; i < 4; i++) {
    const m = match(); const x = { shots: [S('b1', 1), S('a1', 2), S('b2', 3), S('a1', 4)], lastGoodShot: 4, ending: { type: 'winner', player: 'a1', missLocation: null } };
    const { derived: d } = at(m, 1);
    dropHit(x, i, m, d);
    assert.equal(x.lastGoodShot, 2); // receivers still win; it used to become 3
    assert.equal(x.ending.player, x.shots[1].hitter);
  }
});

test('a touch that was set aside counts as the last hit when the hits change', () => {
  const m = match(); const { derived: d } = at(m, 1);
  const x = { shots: [S('b1', 1), S('a1', 2)], lastGoodShot: 2, ending: { type: 'winner', player: 'a1', forced: true, touch: S('b1', 3), touchMiss: 'net' } };
  insertHit(x, 0, m, d);
  assert.equal(x.shots.length, 4);
  assert.equal(x.lastGoodShot, 4);
  assert.equal(x.ending.touch, undefined);
});

test('with only the serve left the receivers win on a serve fault', () => {
  const m = match(); const { derived: d } = at(m, 1);
  const x = err(['b1', 'a1', 'b1'], 2, 'b1');
  setWinnerSide({ ...x }, 'receivers', m, d);
  x.shots.length = 1;
  setWinnerSide(x, 'receivers', m, d);
  assert.deepEqual([x.lastGoodShot, x.ending.type, x.ending.player], [0, 'serve_fault', 'b1']);
});

test('a wrong winner earlier is found from the serve, and hits can still be added without mixing up the teams', () => {
  const m = match();
  m.games[0].rallies[2].lastGoodShot = 3; // now b2 wins a point and serves again
  const { rally: x, derived: d } = at(m, 3);
  assert.equal(d.server, 'b2');
  const p = serveProblem(m, 0, 3);
  assert.deepEqual([p.heard, p.rally], ['a1', 2]);
  insertHit(x, 0, m, serveView(m, d, x, p));
  assert.equal(who(x), 'a1 b1 a1 b1 a2 b2');
  const bad = at(m, 2);
  setWinnerSide(bad.rally, 'receivers', m, bad.derived);
  assert.equal(serveProblem(m, 0, 3), null);
  assert.deepEqual(validateRally(x, at(m, 3).derived, m), []);
});

test('a fix that breaks the next serve is caught before saving', () => {
  const m = match(); const x = structuredClone(m.games[0].rallies[2]);
  assert.equal(breaksNextServe(m, 0, 2, x), false);
  x.lastGoodShot = 3;
  assert.equal(breaksNextServe(m, 0, 2, x), true);
  assert.equal(breaksNextServe(m, 0, 3, m.games[0].rallies[3]), false); // no rally after it
});

test('a hit added at a time goes where that time falls, and keeps the time', () => {
  for (const [t, i, hitters] of [[11.2, 1, 'a1 b1 a1 b1 a2 b2'], [13.5, 2, null], [9, 0, null]]) {
    const m = match(); const { rally: x, derived: d } = at(m, 3);
    assert.deepEqual(insertHitAt(x, t, m, d), { i });
    assert.deepEqual([x.shots[i].t, x.shots[i].tFrom], [t, 'video']);
    assert.ok(x.shots.every((s, k) => !k || s.t > x.shots[k - 1].t));
    assert.equal(x.lastGoodShot % 2, 1); // the servers still win
    if (hitters) assert.equal(who(x), hitters);
  }
  const m = match(); const { rally: x, derived: d } = at(m, 3);
  assert.deepEqual(insertHitAt(x, 13.1, m, d), { near: 1 });
  assert.equal(x.shots.length, 5);
});

test('a hit can be moved, but not past its neighbours', () => {
  const { rally: x } = at(match(), 3);
  assert.equal(moveHit(x, 1, 11), true);
  assert.deepEqual([x.shots[1].t, x.shots[1].tFrom], [11, 'video']);
  assert.equal(moveHit(x, 1, 14.2), false);
  assert.equal(moveHit(x, 1, 9), false);
  assert.equal(x.shots[1].t, 11);
});
