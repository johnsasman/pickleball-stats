import { test } from 'node:test';
import assert from 'node:assert/strict';
import { generateMatch, replayMatch, computeStats, drillItems, pairKey } from '../engine/index.js';

const teams = { A: ['P1', 'P2'], B: ['P3', 'P4'] };
const rms = Array.from({ length: 8 }, (_, i) => replayMatch(generateMatch({ seed: i + 11, id: `M${i}`, teams })));

// The same numbers the match page shows (player value, team value).
const STAT = {
  points: [(x) => x.serve.pointsWonOnServe, (x) => x.rallies.serving.won],
  ralliesWon: [(x) => x.ralliesWon], serveRalliesWon: [(x) => x.rallies.serving.won], receivingRalliesWon: [(x) => x.rallies.receiving.won],
  serves: [(x) => x.serve.serves], aces: [(x) => x.serve.unreturnedServes], serveFaults: [(x) => x.serve.serveFaults],
  returns: [(x) => x.return.returnsFaced], returnWins: [(x) => x.return.ralliesWonOnReturn], returnFaults: [(x) => x.return.returnErrors],
  drives: [(x) => x.thirdShot.byType.drive.count], drivesWon: [(x) => x.thirdShot.byType.drive.pointsWon],
  drops: [(x) => x.thirdShot.byType.drop.count], dropsWon: [(x) => x.thirdShot.byType.drop.pointsWon],
  lsWinners: [(x) => x.endings.lsWinners], winners: [(x) => x.endings.winners], forcedErrors: [(x) => x.endings.forcedErrors],
  unforcedErrors: [(x) => x.endings.unforcedErrorTotal],
  dinkRallies: [(x) => x.dink.rallies], dinks: [(x) => x.dink.count], dinkWins: [(x) => x.dink.ralliesWon], dinkLosses: [(x) => x.dink.rallies - x.dink.ralliesWon],
  speedUps: [(x) => x.speedup.count], speedUpsWon: [(x) => x.speedup.ralliesWonAfter],
};

test('every drill-down list has as many items as the number it opens', () => {
  for (const rm of rms) {
    const st = computeStats([rm]);
    for (const [key, [pf, tf]] of Object.entries(STAT)) {
      for (const pid of [...teams.A, ...teams.B]) {
        assert.equal(drillItems(rm, key, { pid }).length, pf(st.players[pid]), `${rm.match.id} ${key} ${pid}`);
      }
      for (const t of ['A', 'B']) {
        const pair = st.pairs[pairKey(...teams[t])].stats;
        assert.equal(drillItems(rm, key, { team: t }).length, (tf ?? pf)(pair), `${rm.match.id} ${key} team ${t}`);
      }
    }
  }
});
