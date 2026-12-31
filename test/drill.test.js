import { test } from 'node:test';
import assert from 'node:assert/strict';
import { generateMatch, replayMatch, computeStats, drillItems, pairKey } from '../engine/index.js';

const teams = { A: ['P1', 'P2'], B: ['P3', 'P4'] };
// Synthetic matches carry no review-only tags, so add some: set-up errors, body bags, ATPs and Ernes.
const tag = (m) => {
  let k = 0;
  for (const g of m.games) for (const r of g.rallies) {
    k += 1;
    const e = r.ending || {};
    if (k % 5 === 0 && e.type === 'winner' && r.lastGoodShot >= 2) e.setupError = true;
    if (k % 3 === 0 && e.type === 'winner') {
      e.bodyBag = true;
      const opp = teams.A.includes(e.player) ? teams.B : teams.A;
      if (k % 2) e.bodyBagHit = opp[k % 4 < 2 ? 0 : 1]; // some body bags say who was hit, some don't
    }
    if (k % 7 === 0 && r.shots.length >= 4) r.shots[3].special = k % 2 ? 'atp' : 'erne';
    if (k % 4 === 0) for (const i of [1, r.lastGoodShot]) if (r.shots[i]) r.shots[i].netCord = true;
  }
  return m;
};
const rms = Array.from({ length: 8 }, (_, i) => replayMatch(tag(generateMatch({ seed: i + 11, id: `M${i}`, teams }))));

// The same numbers the match page shows (player value, team value).
const STAT = {
  points: [(x) => x.serve.pointsWonOnServe, (x) => x.rallies.serving.won],
  ralliesWon: [(x) => x.ralliesWon], serveRalliesWon: [(x) => x.rallies.serving.won], receivingRalliesWon: [(x) => x.rallies.receiving.won],
  serves: [(x) => x.serve.serves], aces: [(x) => x.serve.unreturnedServes], serveFaults: [(x) => x.serve.serveFaults],
  returns: [(x) => x.return.returnsFaced], returnWins: [(x) => x.return.ralliesWonOnReturn], returnWinners: [(x) => x.return.returnWinners], returnFaults: [(x) => x.return.returnErrors],
  drives: [(x) => x.thirdShot.byType.drive.count], drivesWon: [(x) => x.thirdShot.byType.drive.pointsWon],
  drops: [(x) => x.thirdShot.byType.drop.count], dropsWon: [(x) => x.thirdShot.byType.drop.pointsWon],
  lsWinners: [(x) => x.endings.lsWinners], setupErrors: [(x) => x.endings.setupErrors], bodyBags: [(x) => x.endings.bodyBags], bodyBagsAgainst: [(x) => x.endings.bodyBagsAgainst], atps: [(x) => x.endings.atps], ernes: [(x) => x.endings.ernes], netCordsIn: [(x) => x.endings.netCordsIn], netCordsOut: [(x) => x.endings.netCordsOut], winners: [(x) => x.endings.winners],
  errors: [(x) => x.endings.errorTotal],
  dinkRallies: [(x) => x.dink.rallies], dinks: [(x) => x.dink.count], dinkWins: [(x) => x.dink.ralliesWon], dinkLosses: [(x) => x.dink.rallies - x.dink.ralliesWon],
  speedUpRallies: [(x) => x.speedup.rallies], speedUps: [(x) => x.speedup.count], speedUpWins: [(x) => x.speedup.ralliesWon], speedUpLosses: [(x) => x.speedup.rallies - x.speedup.ralliesWon],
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
