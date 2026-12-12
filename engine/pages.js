// Numbers for the Stats pages: one row per player, one block per page.
//
// Every shot page (Serving, Returning, 3rd Shots by type, Dinks, Speed-Ups, Lobs, Smashes, Resets) uses one block shape:
//   count   # of those shots (Returning: serves that landed in, the returns the player faced)
//   w       the shot was the last good one and a clean winner
//   oe      the shot was the last good one and the opponent then erred (Opp E)
//   e       the rally was lost on this shot (a miss, a serve fault, or a violation on it)
//   eLoc    where the errors went
//   rallies rallies with at least one of these shots by the player; ultW = how many of those the team won
//   ends    (serve, return, 3rd shot) every such rally by its last good shot
// Aces = w + oe on the serve.
//
// Shot filters: { wing, side } keep only shots hit that way. Results (W-L, points, rallies) ignore them.
// "Ends After" counts every rally, won or lost, by its last good shot.

import { LOSING_ENDINGS, MISS_ENDINGS, VIOLATIONS, contactOf } from './constants.js';
import { addHit, emptyProgression, progressionHits } from './progression.js';

const LOCS = ['net', 'short', 'wide_left', 'wide_right', 'long'];
const locs = () => Object.fromEntries(LOCS.map((l) => [l, 0]));
const bucket = (n, lo, hi) => (n >= hi ? `${hi}+` : String(Math.max(n, lo)));
const ends = (lo, hi) => Object.fromEntries([...Array(hi - lo).keys()].map((k) => [String(lo + k), 0]).concat([[`${hi}+`, 0]]));

// Shot pages by type, anywhere in the rally from shot 3 on (3rd-shot drives, drops and lobs count here too).
export const SHOT_KINDS = ['drive', 'drop', 'dink', 'speedup', 'lob', 'smash', 'reset'];
const block = (endsRange) => ({ count: 0, w: 0, oe: 0, e: 0, eLoc: locs(), rallies: 0, ultW: 0, ...(endsRange ? { ends: ends(...endsRange) } : {}) });
function blank() {
  return {
    matches: new Set(), games: 0, matchWins: 0, matchLosses: 0, gameWins: 0, gameLosses: 0, pf: 0, pa: 0,
    ralliesWon: 0, ralliesLost: 0, serveRallies: { won: 0, lost: 0 }, returnRallies: { won: 0, lost: 0 },
    lsWins: 0, winners: 0, bodyBags: 0, errors: 0, violations: 0, setupErrors: 0, erne: 0, atp: 0,
    serving: block([2, 7]),
    returning: block([2, 7]),
    third: Object.fromEntries(['all', 'drop', 'drive', 'lob'].map((t) => [t, block([3, 9])])),
    ...Object.fromEntries(SHOT_KINDS.map((k) => [k, block()])),
    prog: emptyProgression(),
  };
}

// Filters: wing, side and contact (volley/bounce). Shots 2 and 3 count as bounce unless tagged otherwise, so keep
// needs each shot's number: kOf is set per rally (shot object -> 1-based number). Copies made for the serve and
// return carry their own contact.
let kOf = new Map();
const keep = (shot, f) => !!shot && (!f.wing || shot.wing === f.wing) && (!f.side || shot.courtSide === f.side)
  && (!f.contact || contactOf(shot, kOf.get(shot)) === f.contact);

// replayed: [{match, games:[{finalScore, winnerTeam, rallies:[{rally, derived}]}], gamesWon}]
export function playerPages(replayed, filters = {}) {
  const P = new Map();
  const get = (pid) => { if (!P.has(pid)) P.set(pid, blank()); return P.get(pid); };
  const filtering = !!(filters.wing || filters.side || filters.contact);
  for (const rm of replayed) {
    const m = rm.match;
    const team = (pid) => (m.teams.A.includes(pid) ? 'A' : 'B');
    const everyone = [...m.teams.A, ...m.teams.B];
    const matchWinner = rm.gamesWon.A > rm.gamesWon.B ? 'A' : rm.gamesWon.B > rm.gamesWon.A ? 'B' : null;
    for (const pid of everyone) {
      const x = get(pid);
      const t = team(pid);
      x.matches.add(m.id);
      x.games += rm.games.length;
      if (matchWinner) { if (matchWinner === t) x.matchWins += 1; else x.matchLosses += 1; }
      for (const g of rm.games) {
        x.pf += g.finalScore[t]; x.pa += g.finalScore[t === 'A' ? 'B' : 'A'];
        if (g.winnerTeam) { if (g.winnerTeam === t) x.gameWins += 1; else x.gameLosses += 1; }
      }
    }
    for (const g of rm.games) {
      for (const { rally: r, derived: d } of g.rallies) {
        if (d.replay) continue;
        const shots = r.shots || [];
        kOf = new Map(shots.map((s, i) => [s, i + 1]));
        const N = r.lastGoodShot;
        const e = r.ending || {};
        const missShot = MISS_ENDINGS.has(e.type) && e.type !== 'serve_fault' ? shots[N] : null; // the shot that missed
        // Results
        for (const pid of everyone) {
          const x = get(pid);
          const won = d.winnerTeam === team(pid);
          if (won) x.ralliesWon += 1; else x.ralliesLost += 1;
          const blk = d.servingTeam === team(pid) ? x.serveRallies : x.returnRallies;
          blk[won ? 'won' : 'lost'] += 1;
        }
        // LS winner: hitter of the last good shot
        if (N >= 1 && shots[N - 1]?.hitter != null && (!filtering || keep(shots[N - 1], filters))) get(shots[N - 1].hitter).lsWins += 1;
        // Endings, filtered by the shot that made them
        if (e.player != null) {
          const x = get(e.player);
          const shot = e.type === 'winner' ? shots[N - 1] : e.type === 'serve_fault' ? shots[0] : missShot ?? shots[N];
          if (!filtering || keep(shot, filters)) {
            if (e.type === 'winner') { x.winners += 1; if (e.bodyBag) x.bodyBags += 1; }
            if (LOSING_ENDINGS.has(e.type)) x.errors += 1;
            if (VIOLATIONS.has(e.type)) x.violations += 1;
          }
        }
        if (e.setupError && e.type === 'winner' && N >= 2) {
          const s = shots[N - 2];
          if (s?.hitter != null && keep(s, filters)) get(s.hitter).setupErrors += 1;
        }
        shots.forEach((s) => {
          if (s.hitter == null || !keep(s, filters)) return;
          if (s.special === 'erne') get(s.hitter).erne += 1;
          if (s.special === 'atp') get(s.hitter).atp += 1;
        });

        // Every hit, with W / Opp E / E from the hitter's side. A hit without a shot object (an error with no recorded
        // contact) has no wing or side, so it is left out when a shot filter is on. The serve's side falls back to
        // the scoring side.
        const inRally = new Map(); // block -> team won? (one rally count per block)
        const tally = (B, h, pid) => {
          B.count += 1;
          if (h.w) B.w += 1;
          if (h.oe) B.oe += 1;
          if (h.e) { B.e += 1; if (MISS_ENDINGS.has(e.type) && e.missLocation) B.eLoc[e.missLocation] += 1; }
          inRally.set(B, d.winnerTeam === team(pid));
        };
        let returnHit = null;
        for (const h of progressionHits(r, d, team)) {
          const shot = h.k === 1 ? { ...(h.shot ?? {}), courtSide: h.shot?.courtSide ?? d.serverSide } : h.shot;
          if (filtering && !keep(shot, filters)) continue;
          const x = get(h.hitter);
          addHit(x.prog, h);
          if (h.k === 1) tally(x.serving, h, h.hitter);
          if (h.k === 2) returnHit = h;
          if (h.k === 3) { tally(x.third.all, h, h.hitter); if (x.third[h.shot?.type]) tally(x.third[h.shot.type], h, h.hitter); }
          if (h.k >= 3 && SHOT_KINDS.includes(h.shot?.type)) tally(x[h.shot.type], h, h.hitter);
        }
        for (const [B, won] of inRally) { B.rallies += 1; if (won) B.ultW += 1; }
        // Returning: # is serves that landed in (returns faced), so an untouched ace still counts against the returner
        if (N >= 1) {
          const ret = shots[1] ?? { hitter: d.returner, courtSide: d.serverSide };
          if (keep({ ...ret, courtSide: ret.courtSide ?? d.serverSide, contact: contactOf(ret, 2) }, filters)) {
            const R = get(d.returner).returning;
            R.count += 1; R.rallies += 1;
            if (d.winnerSide === 'receivers') R.ultW += 1;
            if (returnHit?.hitter === d.returner) {
              if (returnHit.w) R.w += 1;
              if (returnHit.oe) R.oe += 1;
              if (returnHit.e) { R.e += 1; if (MISS_ENDINGS.has(e.type) && e.missLocation) R.eLoc[e.missLocation] += 1; }
            }
            if (N >= 2) R.ends[bucket(N, 2, 7)] += 1;
          }
        }
        // Ends After for serve and 3rd shot
        const serve = shots[0] ?? { hitter: d.server };
        if (N >= 2 && keep({ ...serve, courtSide: serve.courtSide ?? d.serverSide }, filters)) get(d.server).serving.ends[bucket(N, 2, 7)] += 1;
        const s3 = shots[2];
        if (s3?.hitter != null && N >= 3 && keep(s3, filters)) {
          for (const t of ['all', s3.type]) { const T = get(s3.hitter).third[t]; if (T) T.ends[bucket(N, 3, 9)] += 1; }
        }
      }
    }
  }
  return Object.fromEntries([...P].map(([pid, x]) => [pid, { ...x, matches: x.matches.size }]));
}
