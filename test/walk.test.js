import { test } from 'node:test';
import assert from 'node:assert/strict';
import { cutOff, generateMatch, replayMatch, everyRally, checkedCount, nextUnchecked, checkedConflicts } from '../engine/index.js';

// Two games of 3 and 2 rallies; 1 = checked.
const make = (marks, issues = []) => ({
  issues,
  match: { games: marks.map((g) => ({ rallies: g.map((c) => ({ review: { reviewed: !!c } })) })) },
  games: marks.map((g, gi) => ({ rallies: g.map((c, ri) => ({ rally: { ending: { type: 'replay' }, review: c ? { reviewed: true } : undefined }, derived: { gameIndex: gi, rallyIndex: ri } })) })),
});

test('every rally is listed in playing order, flagged or not', () => {
  assert.deepEqual(everyRally(make([[0, 1, 0], [0, 0]])), [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]]);
});

test('a walk resumes at the first unchecked rally and comes back for skipped ones', () => {
  const rm = make([[1, 1, 0], [1, 0]]);
  assert.deepEqual(checkedCount(rm), { checked: 3, total: 5 });
  assert.equal(nextUnchecked(rm), 2);
  assert.equal(nextUnchecked(rm, 2), 4); // skips the checked one in between
  assert.equal(nextUnchecked(rm, 4), 2); // nothing later: back to the skipped one
  assert.equal(nextUnchecked(make([[1, 1]]), 0), -1);
});

test('only checked rallies with an error are called out', () => {
  const err = (game, rally, severity = 'error') => ({ game, rally, severity });
  const rm = make([[1, 1, 0], [1, 0]], [err(0, 0, 'warning'), err(0, 2), err(1, 0)]);
  assert.deepEqual(checkedConflicts(rm), [3]);
});

test('a checked rally whose ending contradicts itself is called out', () => {
  const rm = make([[1, 0]]);
  rm.match.teams = { A: ['a1', 'a2'], B: ['b1', 'b2'] };
  const bad = { shots: [{ hitter: 'b1' }, { hitter: 'a1' }, { hitter: 'b2' }], lastGoodShot: 3, ending: { type: 'error', player: 'b2' } };
  for (const e of rm.games[0].rallies) { Object.assign(e.rally, bad); e.derived.servingTeam = 'B'; }
  assert.deepEqual(checkedConflicts(rm), [0]);
});

test('rallies cut off by a score that ends the game early still count as unchecked', () => {
  const m = generateMatch({ seed: 7, id: 'M1', teams: { A: ['P1', 'P2'], B: ['P3', 'P4'] } });
  assert.deepEqual(cutOff(replayMatch(m)), []);
  const g = m.games[0];
  const total = m.games.reduce((n, x) => n + x.rallies.length, 0);
  for (const r of g.rallies.slice(0, 11)) { r.lastGoodShot = 1; r.review = { reviewed: true }; } // the servers win 11 in a row
  const rm = replayMatch(m);
  assert.deepEqual(cutOff(rm), [{ game: 0, endsAt: 11, hidden: g.rallies.length - 11 }]);
  assert.deepEqual(checkedCount(rm), { checked: 11, total });
});
