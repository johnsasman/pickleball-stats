import { test } from 'node:test';
import assert from 'node:assert/strict';
import { generateMatch, replayMatch, computeStats, drillItems, matchProgression, playerPages, PROG_SERVE, PROG_RETURN, PROG_STATS, progressionHits } from '../engine/index.js';

const teams = { A: ['P1', 'P2'], B: ['P3', 'P4'] };
const rms = Array.from({ length: 6 }, (_, i) => replayMatch(generateMatch({ seed: i + 31, id: `M${i}`, teams })));
const everyone = [...teams.A, ...teams.B];
const cells = (P) => [...PROG_SERVE.map((k) => P.serve[k]), ...PROG_RETURN.map((k) => P.return[k])];
const sum = (P, f) => cells(P).reduce((a, c) => a + c[f], 0);

test('progression ties out to the rally counts', () => {
  for (const rm of rms) {
    const pr = matchProgression(rm);
    const st = computeStats([rm]);
    const live = rm.games.flatMap((g) => g.rallies).filter((e) => !e.derived.replay);
    const lost = live.filter((e) => e.rally.ending?.type !== 'winner').length;
    const teamSum = (f) => sum(pr.teams.A, f) + sum(pr.teams.B, f);
    // Every rally has one E or one W/Opp E pair ending it.
    assert.equal(teamSum('e'), lost);
    assert.equal(teamSum('w'), live.length - lost);
    assert.equal(teamSum('oe'), live.filter((e) => e.rally.ending?.type !== 'winner' && e.rally.lastGoodShot > 0).length);
    for (const pid of everyone) {
      const P = pr.players[pid];
      assert.equal(P.serve['1'].n, st.players[pid].serve.serves, `${pid} serves`);
      assert.equal(P.serve['1'].e, st.players[pid].serve.serveFaults, `${pid} serve faults`);
      assert.ok(P.return['2'].e >= st.players[pid].return.returnErrors, `${pid} return errors`);
    }
    // Team = sum of its two players.
    for (const t of ['A', 'B']) for (const [f] of PROG_STATS) assert.equal(sum(pr.teams[t], f), teams[t].reduce((a, q) => a + sum(pr.players[q], f), 0));
  }
});

test('every progression number opens a list of the same length', () => {
  for (const rm of rms) {
    const pr = matchProgression(rm);
    for (const [side, keys] of [['serve', PROG_SERVE], ['return', PROG_RETURN]]) {
      for (const k of keys) for (const [f] of PROG_STATS) {
        for (const pid of everyone) assert.equal(drillItems(rm, `prog:${k}:${f}`, { pid }).length, pr.players[pid][side][k][f], `${pid} ${k} ${f}`);
        for (const t of ['A', 'B']) assert.equal(drillItems(rm, `prog:${k}:${f}`, { team: t }).length, pr.teams[t][side][k][f], `team ${t} ${k} ${f}`);
      }
    }
  }
});

test('a return error is Opp E for the server and E for the returner', () => {
  const r = { shots: [{ hitter: 'P1' }, { hitter: 'P3' }], lastGoodShot: 1, ending: { type: 'unforced_error', player: 'P3' } };
  const d = { server: 'P1', returner: 'P3', winnerTeam: 'A' };
  const hits = progressionHits(r, d, (q) => (teams.A.includes(q) ? 'A' : 'B'));
  assert.deepEqual(hits.map((h) => [h.k, h.hitter, h.ultW, h.w, h.e, h.oe]), [[1, 'P1', true, false, false, true], [2, 'P3', false, false, true, false]]);
  const fault = progressionHits({ shots: [{ hitter: 'P1' }], lastGoodShot: 0, ending: { type: 'serve_fault', player: 'P1' } }, { server: 'P1', returner: 'P3', winnerTeam: 'B' }, () => 'A');
  assert.deepEqual(fault.map((h) => [h.k, h.e]), [[1, true]]);
});

test('Stats pages carry the same progression, and 11th+ pools later shots', () => {
  const pages = playerPages(rms);
  for (const pid of everyone) {
    const tot = rms.reduce((a, rm) => a + sum(matchProgression(rm).players[pid], 'n'), 0);
    assert.equal(sum(pages[pid].prog, 'n'), tot);
  }
  const long = { shots: Array.from({ length: 14 }, (_, i) => ({ hitter: i % 2 ? 'P3' : 'P1' })), lastGoodShot: 13, ending: { type: 'winner', player: 'P1' } };
  const hits = progressionHits(long, { server: 'P1', returner: 'P3', winnerTeam: 'A' }, (q) => (teams.A.includes(q) ? 'A' : 'B'));
  assert.equal(hits.length, 13);
  assert.ok(hits.at(-1).w);
});
