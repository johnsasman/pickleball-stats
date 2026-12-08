// Rally Progression: every hit counted at its shot number, from the hitter's side.
//   #      hits at that shot number
//   Ult W  the hitter's team went on to win the rally
//   W      this hit was the last good shot and ended in a winner
//   E      the shot before was the last good one, so this hit (or violation) lost the rally; serve faults count on Serve
//   Opp E  this hit was the last good shot and the opponent then erred (a miss or a violation)
// So a return error is Opp E on the server's Serve row and E on the returner's Return row.
// Serving side hits are odd shots (Serve, 3rd ... 11th+), receiving side hits are even (Return, 4th ... 12th+).
import { LOSING_ENDINGS } from './constants.js';

export const PROG_SERVE = ['1', '3', '5', '7', '9', '11+'];
export const PROG_RETURN = ['2', '4', '6', '8', '10', '12+'];
export const PROG_LABEL = { 1: 'Serve', 2: 'Return', 3: '3rd Shot', 4: '4th Shot', 5: '5th Shot', 6: '6th Shot', 7: '7th Shot', 8: '8th Shot', 9: '9th Shot', 10: '10th Shot', '11+': '11th+ Shot', '12+': '12th+ Shot' };
// W and Opp E sit together: the two ways the hitter's shot won the rally.
export const PROG_STATS = [['n', '#'], ['ultW', 'Ult W'], ['w', 'W'], ['oe', 'Opp E'], ['e', 'E']];

export const progBucket = (k) => (k >= 11 ? (k % 2 ? '11+' : '12+') : String(k));
const cell = () => ({ n: 0, ultW: 0, w: 0, e: 0, oe: 0 });
export const emptyProgression = () => ({
  serve: Object.fromEntries(PROG_SERVE.map((k) => [k, cell()])),
  return: Object.fromEntries(PROG_RETURN.map((k) => [k, cell()])),
});

// Every hit in one rally: [{ k (1-based shot number), hitter, shot (object or null), ultW, w, e, oe }].
// teamOf(pid) -> 'A' | 'B'.
export function progressionHits(rally, d, teamOf) {
  if (d.replay) return [];
  const shots = rally.shots || [];
  const N = rally.lastGoodShot ?? 0;
  const e = rally.ending || {};
  const losing = LOSING_ENDINGS.has(e.type);
  const out = [];
  const fallback = (k) => (k === 1 ? d.server : k === 2 ? d.returner : null);
  for (let k = 1; k <= N; k++) {
    const s = shots[k - 1];
    const hitter = s?.hitter ?? fallback(k);
    if (hitter == null) continue;
    const last = k === N;
    out.push({ k, hitter, shot: s ?? null, ultW: teamOf(hitter) === d.winnerTeam, w: last && e.type === 'winner', e: false, oe: last && losing });
  }
  if (losing) {
    const k = N + 1;
    const s = shots[N];
    const hitter = e.player ?? s?.hitter ?? fallback(k);
    if (hitter != null) out.push({ k, hitter, shot: s && s.hitter === hitter ? s : null, ultW: false, w: false, e: true, oe: false });
  }
  return out;
}

// Adds one hit to a progression block.
export function addHit(P, h) {
  const c = (h.k % 2 ? P.serve : P.return)[progBucket(h.k)];
  c.n += 1;
  if (h.ultW) c.ultW += 1;
  if (h.w) c.w += 1;
  if (h.e) c.e += 1;
  if (h.oe) c.oe += 1;
}

// For the match page: one block per team and per player. filter(gameIndex) limits to one game.
export function matchProgression(rm, filter) {
  const T = rm.match.teams;
  const teamOf = (pid) => (T.A.includes(pid) ? 'A' : 'B');
  const out = { teams: { A: emptyProgression(), B: emptyProgression() }, players: {} };
  for (const pid of [...T.A, ...T.B]) out.players[pid] = emptyProgression();
  for (const g of rm.games) {
    for (const { rally, derived: d } of g.rallies) {
      if (filter && !filter(d.gameIndex)) continue;
      for (const h of progressionHits(rally, d, teamOf)) {
        if (!out.players[h.hitter]) continue;
        addHit(out.players[h.hitter], h);
        addHit(out.teams[teamOf(h.hitter)], h);
      }
    }
  }
  return out;
}

// Drill-down: shot numbers behind one progression number. key = 'prog:<bucket>:<stat>'.
export function progressionDrill(key) {
  const [, bucket, stat] = key.split(':');
  return (r, d, pid, T) => {
    const teamOf = (q) => (T.A.includes(q) ? 'A' : 'B');
    return progressionHits(r, d, teamOf).filter((h) => h.hitter === pid && progBucket(h.k) === bucket && (stat === 'n' || h[stat])).map((h) => h.k);
  };
}
