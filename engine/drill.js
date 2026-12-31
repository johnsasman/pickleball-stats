// Drill-down: the rallies or shots behind each number on the match page.
// Each key mirrors a counter in stats.js (a test checks the list lengths equal the stat numbers).
import { MISS_ENDINGS, SELF_INFLICTED, netCordOf } from './constants.js';
import { progressionDrill } from './progression.js';

const isMiss = (e) => MISS_ENDINGS.has(e.type) && e.type !== 'serve_fault';

// key -> (entry, pid, teams) => list of 1-based shot numbers to show (empty list = not counted; [0] = whole rally)
const ITEMS = {
  points: (r, d, pid) => (d.server === pid && d.winnerSide === 'servers' && r.lastGoodShot !== 0 ? [0] : []),
  ralliesWon: (r, d, pid, T) => (T[d.winnerTeam]?.includes(pid) ? [0] : []),
  serveRalliesWon: (r, d, pid, T) => (T[d.servingTeam]?.includes(pid) && d.winnerTeam === d.servingTeam ? [0] : []),
  receivingRalliesWon: (r, d, pid, T) => (T[d.receivingTeam]?.includes(pid) && d.winnerTeam === d.receivingTeam ? [0] : []),
  serves: (r, d, pid) => (d.server === pid ? [1] : []),
  aces: (r, d, pid) => (d.server === pid && r.lastGoodShot === 1 ? [1] : []),
  serveFaults: (r, d, pid) => (d.server === pid && r.lastGoodShot === 0 ? [1] : []),
  returns: (r, d, pid) => (d.returner === pid && r.lastGoodShot !== 0 ? [2] : []),
  returnWinners: (r, d, pid) => (d.returner === pid && r.lastGoodShot === 2 && d.winnerSide === 'receivers' ? [2] : []),
  returnWins: (r, d, pid) => (d.returner === pid && r.lastGoodShot !== 0 && d.winnerSide === 'receivers' ? [2] : []),
  returnFaults: (r, d, pid) => {
    const e = r.ending || {};
    return d.returner === pid && r.lastGoodShot === 1 && isMiss(e) && e.player === pid ? [2] : [];
  },
  drives: (r, d, pid) => (r.shots?.[2]?.hitter === pid && r.shots[2].type === 'drive' ? [3] : []),
  drivesWon: (r, d, pid) => (r.shots?.[2]?.hitter === pid && r.shots[2].type === 'drive' && d.winnerSide === 'servers' ? [3] : []),
  drops: (r, d, pid) => (r.shots?.[2]?.hitter === pid && r.shots[2].type === 'drop' ? [3] : []),
  dropsWon: (r, d, pid) => (r.shots?.[2]?.hitter === pid && r.shots[2].type === 'drop' && d.winnerSide === 'servers' ? [3] : []),
  lsWinners: (r, d, pid) => { const N = r.lastGoodShot; return N >= 1 && r.shots?.[N - 1]?.hitter === pid ? [N] : []; },
  winners: (r, d, pid) => (r.ending?.type === 'winner' && r.ending.player === pid ? [r.lastGoodShot] : []),
  errors: (r, d, pid) => (SELF_INFLICTED.has(r.ending?.type) && r.ending.player === pid ? [r.ending.type === 'serve_fault' ? 1 : r.lastGoodShot + 1] : []),
  setupErrors: (r, d, pid) => { const e = r.ending || {}; const N = r.lastGoodShot; return e.setupError && e.type === 'winner' && N >= 2 && r.shots?.[N - 2]?.hitter === pid ? [N - 1] : []; },
  bodyBags: (r, d, pid) => (r.ending?.type === 'winner' && r.ending.bodyBag && r.ending.player === pid ? [r.lastGoodShot] : []),
  bodyBagsAgainst: (r, d, pid) => (r.ending?.type === 'winner' && r.ending.bodyBag && r.ending.bodyBagHit === pid ? [r.lastGoodShot] : []),
  atps: (r, d, pid) => (r.shots || []).flatMap((s, i) => (s.special === 'atp' && s.hitter === pid ? [i + 1] : [])),
  ernes: (r, d, pid) => (r.shots || []).flatMap((s, i) => (s.special === 'erne' && s.hitter === pid ? [i + 1] : [])),
  netCordsIn: (r, d, pid) => (r.shots || []).flatMap((s, i) => (netCordOf(r, i) === 'in' && s.hitter === pid ? [i + 1] : [])),
  netCordsOut: (r, d, pid) => (r.shots || []).flatMap((s, i) => (netCordOf(r, i) === 'out' && s.hitter === pid ? [i + 1] : [])),
  dinkRallies: (r, d, pid) => ((r.shots || []).some((s) => s.type === 'dink' && s.hitter === pid) ? [0] : []),
  dinks: (r, d, pid) => (r.shots || []).flatMap((s, i) => (s.type === 'dink' && s.hitter === pid ? [i + 1] : [])),
  dinkWins: (r, d, pid, T) => ((r.shots || []).some((s) => s.type === 'dink' && s.hitter === pid) && T[d.winnerTeam]?.includes(pid) ? [0] : []),
  dinkLosses: (r, d, pid, T) => ((r.shots || []).some((s) => s.type === 'dink' && s.hitter === pid) && !T[d.winnerTeam]?.includes(pid) ? [0] : []),
  speedUpRallies: (r, d, pid) => ((r.shots || []).some((s) => s.type === 'speedup' && s.hitter === pid) ? [0] : []),
  speedUps: (r, d, pid) => (r.shots || []).flatMap((s, i) => (s.type === 'speedup' && s.hitter === pid ? [i + 1] : [])),
  speedUpWins: (r, d, pid, T) => ((r.shots || []).some((s) => s.type === 'speedup' && s.hitter === pid) && T[d.winnerTeam]?.includes(pid) ? [0] : []),
  speedUpLosses: (r, d, pid, T) => ((r.shots || []).some((s) => s.type === 'speedup' && s.hitter === pid) && !T[d.winnerTeam]?.includes(pid) ? [0] : []),
};
export const DRILL_KEYS = Object.keys(ITEMS);

// Items for one player (pid) or a team (team: 'A' | 'B': the union of both partners, one entry per rally or shot).
// Each item: { gameIndex, rallyIndex, shot (1-based, 0 = whole rally), t (seconds), rally, derived }.
// filter(gameIndex) limits to one game, like the match page's game tabs.
export function drillItems(rm, key, { pid, team, filter } = {}) {
  const f = key.startsWith('prog:') ? progressionDrill(key) : ITEMS[key];
  if (!f) throw new Error(`Unknown drill key ${key}`);
  const T = rm.match.teams;
  const who = team ? T[team] : [pid];
  const out = [];
  const seen = new Set();
  for (const g of rm.games) {
    for (const e of g.rallies) {
      const d = e.derived;
      if (d.replay || (filter && !filter(d.gameIndex))) continue;
      for (const p of who) {
        for (const shot of f(e.rally, d, p, T)) {
          const k = `${d.gameIndex}:${d.rallyIndex}:${shot}`;
          if (seen.has(k)) continue;
          seen.add(k);
          const s = shot > 0 ? e.rally.shots?.[shot - 1] : null;
          out.push({ gameIndex: d.gameIndex, rallyIndex: d.rallyIndex, shot, t: s?.t ?? e.rally.tStart ?? null, rally: e.rally, derived: d });
        }
      }
    }
  }
  return out;
}
