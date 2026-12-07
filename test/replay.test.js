import { test } from 'node:test';
import assert from 'node:assert/strict';
import { generateMatch, replayMatch, computeStats, playerPages, drillItems, validateMatch } from '../engine/index.js';

const teams = { A: ['P1', 'P2'], B: ['P3', 'P4'] };

test('a replayed rally changes no score, server or stat', () => {
  const m = generateMatch({ seed: 7, id: 'M1', teams });
  const base = replayMatch(m);
  const withReplay = structuredClone(m);
  const g = withReplay.games[0];
  const copy = structuredClone(g.rallies[3]);
  copy.ending = { type: 'replay', player: null };
  g.rallies.splice(3, 0, copy); // the same serve taken twice, the first one a do-over
  const rm = replayMatch(withReplay);
  const d = rm.games[0].rallies[3].derived;
  assert.equal(d.replay, true);
  assert.equal(d.winnerTeam, null);
  const next = rm.games[0].rallies[4].derived;
  assert.equal(next.scoreCall, d.scoreCall);
  assert.equal(next.server, d.server);
  assert.equal(next.serverSide, d.serverSide);
  assert.deepEqual(rm.games.map((x) => x.finalScore), base.games.map((x) => x.finalScore));
  assert.deepEqual(computeStats([rm]).players, computeStats([base]).players);
  assert.deepEqual(playerPages([rm]), playerPages([base]));
  assert.equal(drillItems(rm, 'serves', { team: 'A' }).length, drillItems(base, 'serves', { team: 'A' }).length);
  assert.equal(validateMatch(rm).filter((i) => i.game === 0 && i.rally === 3).length, 0);
});
