// Numbers for the Players pages: one row per player, one block per page
// (overall results, overall detail, serving, returning, third shots, dinks, speed-ups).
//
// Shot filters: { wing: 'forehand'|'backhand', side: 'left'|'right' } keep only shots hit that way. They apply to
// the shot each page is about (the serve on Serving, the return on Returning, and so on) and to the shot that made
// a winner or error. Results (W-L, points, rallies) are not about one shot, so they ignore the filters.
//
// "Ends on shot N" counts every rally, won or lost, by its last good shot.

import { LOSING_ENDINGS, MISS_ENDINGS, SELF_INFLICTED } from './constants.js';
import { addHit, emptyProgression, progressionHits } from './progression.js';

const LOCS = ['net', 'short', 'wide_left', 'wide_right', 'long'];
const locs = () => Object.fromEntries(LOCS.map((l) => [l, 0]));
const bucket = (n, lo, hi) => (n >= hi ? `${hi}+` : String(Math.max(n, lo)));
const ends = (lo, hi) => Object.fromEntries([...Array(hi - lo).keys()].map((k) => [String(lo + k), 0]).concat([[`${hi}+`, 0]]));

const kindBlock = () => ({ count: 0, winners: 0, errors: 0, errLoc: locs(), rallies: 0, ralliesWon: 0 });
function blank() {
  return {
    matches: new Set(), games: 0, matchWins: 0, matchLosses: 0, gameWins: 0, gameLosses: 0, pf: 0, pa: 0,
    ralliesWon: 0, ralliesLost: 0, serveRallies: { won: 0, lost: 0 }, returnRallies: { won: 0, lost: 0 },
    lsWins: 0, winners: 0, bodyBags: 0, errors: 0, unforced: 0, violations: 0, setupErrors: 0, erne: 0, atp: 0,
    serving: { serves: 0, aces: 0, faults: 0, faultLoc: locs(), won: 0, ends: ends(2, 7) },
    returning: { returns: 0, unreturned: 0, errLoc: locs(), won: 0, ends: ends(2, 7) },
    // Third shots by type; 'all' is every third shot. wonOnShot = rallies won with this shot as the last good shot.
    third: Object.fromEntries(['all', 'drop', 'drive', 'lob'].map((t) => [t, { count: 0, wins: 0, wonOnShot: 0, miss: 0, missLoc: locs(), ends: ends(3, 9) }])),
    dink: kindBlock(), speedup: kindBlock(), lob: kindBlock(), smash: kindBlock(), reset: kindBlock(),
    prog: emptyProgression(),
  };
}

const keep = (shot, f) => !!shot && (!f.wing || shot.wing === f.wing) && (!f.side || shot.courtSide === f.side);

// replayed: [{match, games:[{finalScore, winnerTeam, rallies:[{rally, derived}]}], gamesWon}]
export function playerPages(replayed, filters = {}) {
  const P = new Map();
  const get = (pid) => { if (!P.has(pid)) P.set(pid, blank()); return P.get(pid); };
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
        if (N >= 1 && shots[N - 1]?.hitter != null && (!(filters.wing || filters.side) || keep(shots[N - 1], filters))) get(shots[N - 1].hitter).lsWins += 1;
        // Endings, filtered by the shot that made them
        if (e.player != null) {
          const x = get(e.player);
          const shot = e.type === 'winner' ? shots[N - 1] : e.type === 'serve_fault' ? shots[0] : missShot ?? shots[N];
          const ok = !(filters.wing || filters.side) || keep(shot, filters);
          if (ok) {
            if (e.type === 'winner') { x.winners += 1; if (e.bodyBag) x.bodyBags += 1; }
            if (LOSING_ENDINGS.has(e.type)) x.errors += 1;
            if (SELF_INFLICTED.has(e.type)) x.unforced += 1;
            if (['kitchen_violation', 'two_bounce_violation', 'other_violation'].includes(e.type)) x.violations += 1;
          }
        }
        if (e.setupError && (e.type === 'winner' || e.type === 'forced_error') && N >= 2) {
          const s = shots[N - 2];
          if (s?.hitter != null && keep(s, filters)) get(s.hitter).setupErrors += 1;
        }
        shots.forEach((s) => {
          if (s.hitter == null || !keep(s, filters)) return;
          if (s.special === 'erne') get(s.hitter).erne += 1;
          if (s.special === 'atp') get(s.hitter).atp += 1;
        });
        // Serving
        const serve = shots[0] ?? { hitter: d.server };
        if (keep({ ...serve, courtSide: serve.courtSide ?? d.serverSide }, filters)) {
          const S = get(d.server).serving;
          S.serves += 1;
          if (N === 0) { S.faults += 1; if (e.missLocation) S.faultLoc[e.missLocation] += 1; }
          else if (N === 1 && d.winnerSide === 'servers') S.aces += 1;
          if (d.winnerSide === 'servers') S.won += 1;
          if (N >= 2) S.ends[bucket(N, 2, 7)] += 1;
        }
        // Returning: serves that landed in
        if (N >= 1) {
          const ret = shots[1] ?? { hitter: d.returner, courtSide: d.serverSide };
          if (keep({ ...ret, courtSide: ret.courtSide ?? d.serverSide }, filters)) {
            const R = get(d.returner).returning;
            R.returns += 1;
            if (N === 1) { R.unreturned += 1; if (missShot && e.missLocation) R.errLoc[e.missLocation] += 1; }
            if (d.winnerSide === 'receivers') R.won += 1;
            if (N >= 2) R.ends[bucket(N, 2, 7)] += 1;
          }
        }
        // Third shot
        const s3 = shots[2];
        if (s3?.hitter != null && keep(s3, filters)) {
          const won = d.winnerSide === 'servers';
          for (const t of ['all', s3.type]) {
            const T = get(s3.hitter).third[t];
            if (!T) continue;
            T.count += 1;
            if (won) T.wins += 1;
            if (N === 3 && won) T.wonOnShot += 1;
            if (missShot === s3) { T.miss += 1; if (e.missLocation) T.missLoc[e.missLocation] += 1; }
            if (N >= 3) T.ends[bucket(N, 3, 9)] += 1;
          }
        }
        // Rally progression: every hit at its shot number. A hit without a shot object (an error with no recorded
        // contact) has no wing or side, so it is left out when a shot filter is on.
        for (const h of progressionHits(r, d, team)) {
          const sh = h.shot ?? (h.k === 1 ? { courtSide: d.serverSide } : null);
          const fshot = h.k === 1 ? { ...sh, courtSide: sh?.courtSide ?? d.serverSide } : sh;
          if ((filters.wing || filters.side) && !keep(fshot, filters)) continue;
          addHit(get(h.hitter).prog, h);
        }
        // Dinks and speed-ups
        for (const kind of ['dink', 'speedup', 'lob', 'smash', 'reset']) {
          const mine = new Set();
          shots.forEach((s) => {
            if (s.type !== kind || s.hitter == null || !keep(s, filters)) return;
            const K = get(s.hitter)[kind];
            K.count += 1;
            mine.add(s.hitter);
            if (missShot === s) { K.errors += 1; if (e.missLocation) K.errLoc[e.missLocation] += 1; }
            if (e.type === 'winner' && shots[N - 1] === s) K.winners += 1;
          });
          for (const pid of mine) { const K = get(pid)[kind]; K.rallies += 1; if (d.winnerTeam === team(pid)) K.ralliesWon += 1; }
        }
      }
    }
  }
  return Object.fromEntries([...P].map(([pid, x]) => [pid, { ...x, matches: x.matches.size }]));
}
