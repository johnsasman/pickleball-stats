// Generates realistic-looking fake doubles matches in the same format the video pipeline will produce.
// Used for testing the engine and for building the dashboard before real footage exists.
// The probabilities are invented and are NOT a claim about real pickleball rates.

import { initialGameState, snapshot, applyRallyResult, teamOfShot } from './scoring.js';
import { otherTeam } from './constants.js';

export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const pickWeighted = (r, items) => {
  const total = items.reduce((s, [, w]) => s + w, 0);
  let x = r() * total;
  for (const [v, w] of items) { if ((x -= w) <= 0) return v; }
  return items[items.length - 1][0];
};

const OUT_LOCS = [['net', 45], ['long', 25], ['wide_left', 15], ['wide_right', 15]];
const SERVE_LOCS = [['net', 35], ['short', 15], ['long', 30], ['wide_left', 10], ['wide_right', 10]];

// skill: 0.8 (weaker) .. 1.2 (stronger). Scales error rates down and winner rates up.
function simulateRally(r, snap, match, skill, hands) {
  const shots = [];
  const sameSide = (team, player) => (snap.positions[team].right === player ? 'right' : 'left');
  const wingFor = (pid, side, type) => {
    // Right-handers on the left side hit more backhands in the middle, and vice versa. Invented numbers.
    if (type === 'serve') return 'forehand';
    const lefty = hands[pid] === 'left';
    const middleIsBackhand = (side === 'left') !== lefty;
    return r() < (middleIsBackhand ? 0.45 : 0.3) ? 'backhand' : 'forehand';
  };
  const push = (hitter, team, type) => {
    const side = r() < 0.9 ? sameSide(team, hitter) : (sameSide(team, hitter) === 'right' ? 'left' : 'right');
    shots.push({ n: shots.length + 1, hitter, type: type === 'serve' || type === 'return' ? null : type, wing: wingFor(hitter, side, type), courtSide: side });
  };
  const errAdj = (pid) => 1 / skill[pid];
  const winAdj = (pid) => skill[pid];
  const end = (lastGoodShot, ending) => ({ shots, lastGoodShot, ending });

  // 1. Serve
  push(snap.server, snap.servingTeam, 'serve');
  if (r() < 0.05 * errAdj(snap.server)) return end(0, { type: 'serve_fault', player: snap.server, missLocation: pickWeighted(r, SERVE_LOCS) });
  if (r() < 0.02 * winAdj(snap.server)) return end(1, { type: 'winner', player: snap.server });

  // 2. Return
  push(snap.returner, snap.receivingTeam, 'return');
  if (r() < 0.004) return end(1, { type: 'two_bounce_violation', player: snap.returner });
  if (r() < 0.06 * errAdj(snap.returner)) return end(1, { type: 'error', player: snap.returner, missLocation: pickWeighted(r, OUT_LOCS) });

  // 3+. Rally
  let inKitchenPhase = false;
  for (let n = 3; n < 60; n++) {
    const team = teamOfShot(n, snap.servingTeam);
    const hitter = match.teams[team][r() < 0.5 ? 0 : 1];
    let type = null;
    let pErr = 0.09;
    let pWin = 0.05;
    if (n === 3) {
      type = pickWeighted(r, [['drop', 55], ['drive', 38], ['lob', 7]]);
      [pErr, pWin] = { drop: [0.14, 0.01], drive: [0.1, 0.06], lob: [0.2, 0.08] }[type];
    } else if (n >= 5 && (inKitchenPhase || r() < 0.5)) {
      inKitchenPhase = true;
      if (r() < 0.16) { type = 'speedup'; [pErr, pWin] = [0.15, 0.2]; inKitchenPhase = false; } else { type = 'dink'; [pErr, pWin] = [0.06, 0.02]; }
    } else if (n >= 5) {
      // Out of the dinking: a counter after a speed-up or counter, else some hits from the kitchen at opponents who are back.
      const prev = shots[n - 2]?.type;
      type = prev === 'speedup' || prev === 'counter' ? 'counter' : [null, 'kdrop', 'kdrive'][n % 3];
    }
    push(hitter, team, type);
    if (n === 3 && r() < 0.004) return end(2, { type: 'two_bounce_violation', player: hitter });
    if (r() < 0.008) return end(n - 1, { type: 'kitchen_violation', player: hitter });
    const x = r();
    if (x < pErr * errAdj(hitter)) {
      return end(n - 1, { type: 'error', player: hitter, missLocation: pickWeighted(r, OUT_LOCS) });
    }
    if (x < pErr * errAdj(hitter) + pWin * winAdj(hitter)) return end(n, { type: 'winner', player: hitter });
  }
  // Safety: very long rally ends with a winner on the last shot.
  const last = shots[shots.length - 1];
  return end(shots.length, { type: 'winner', player: last.hitter });
}

// Where everyone stood and where the ball came down, in the same fields as the video pipeline (invented spots). Its own
// random numbers, so the rallies themselves don't depend on it. Team A is always at the near end here.
function placeShots(match, seed) {
  const r = rng(seed * 7919 + 1);
  const about = (v, by) => v + (r() + r() - 1) * by;
  const f1 = (v) => +v.toFixed(1);
  for (const rally of match.games.flatMap((g) => g.rallies)) {
    const lost = rally.lastGoodShot; // the shot after it is the one that missed
    rally.shots.forEach((s, i) => {
      s.spots = {};
      for (const team of ['A', 'B']) {
        const mine = match.teams[team].includes(s.hitter);
        for (const pid of match.teams[team]) {
          const right = (pid === s.hitter ? s.courtSide === 'right' : mine ? s.courtSide !== 'right' : pid === match.teams[team][0]);
          const back = i === 0 ? (mine && pid !== s.hitter ? 22 : 23) : i <= 2 && mine ? 21 : ['dink', 'speedup', 'counter', 'kdrop', 'kdrive', 'reset'].includes(s.type) ? 8 : 12;
          const x = about(right ? 15 : 5, 3); const d = about(back, 2.5);
          s.spots[pid] = team === 'A' ? [f1(x), f1(22 - d)] : [f1(20 - x), f1(22 + d)];
        }
      }
      const loc = i === lost && ['error', 'serve_fault'].includes(rally.ending.type) ? rally.ending.missLocation : null;
      if (loc === 'net' || loc === 'short' || r() < (i < 2 ? 0.15 : 0.45)) return; // in the net, volleyed or not seen
      const deep = i < 2 ? about(17, 5) : ['drop', 'dink', 'kdrop', 'reset'].includes(s.type) ? about(5, 4) : about(14, 7);
      const y = loc === 'long' ? about(24, 1.5) : Math.min(21.8, Math.max(1.2, deep));
      const x = loc === 'wide_left' ? about(-1.5, 1.2) : loc === 'wide_right' ? about(21.5, 1.2) : i === 0 ? about(s.courtSide === 'right' ? 5 : 15, 4) : about(10, 9);
      s.land = match.teams.A.includes(s.hitter) ? { t: +(s.t + 0.6).toFixed(2), x: f1(x), y: f1(22 + y), by: 'seen' } : { t: +(s.t + 0.6).toFixed(2), x: f1(20 - x), y: f1(22 - y), by: 'seen' };
    });
  }
  return match;
}

export function generateMatch({ seed = 1, id = `M${seed}`, date = '2026-12-12', startTime = '09:00', venue, temperatureF = null, teams, players, gamesToWin = 2, format } = {}) {
  const r = rng(seed);
  const t = teams || { A: ['P0001', 'P0002'], B: ['P0003', 'P0004'] };
  const skill = {};
  const hands = {};
  for (const pid of [...t.A, ...t.B]) {
    skill[pid] = 0.8 + r() * 0.4;
    hands[pid] = players?.find((p) => p.id === pid)?.hand ?? (r() < 0.12 ? 'left' : 'right');
  }
  const match = {
    id, date, startTime,
    venue: venue || { setting: 'outdoor', court: 'Sample court', city: 'Denver', state: 'CO' },
    temperatureF,
    teams: t,
    format: { pointsToWin: 11, winBy: 2, ...format },
    synthetic: true,
    video: null,
    games: [],
  };
  const fmt = match.format;
  const wins = { A: 0, B: 0 };
  let firstServing = r() < 0.5 ? 'A' : 'B';
  let clock = 5;
  while (wins.A < gamesToWin && wins.B < gamesToWin) {
    const game = {
      start: { servingTeam: firstServing, right: { A: t.A[r() < 0.5 ? 0 : 1], B: t.B[r() < 0.5 ? 0 : 1] } },
      rallies: [],
    };
    match.games.push(game);
    let state = initialGameState(match, game);
    while (!state.over) {
      const snap = snapshot(state);
      const rally = simulateRally(r, snap, match, skill, hands);
      // Timing: a pop every ~1s. The gap AFTER a shot is its flight time: long after dinks and drops, short after
      // speed-ups (the ball reaches the opponent fast).
      rally.tStart = +clock.toFixed(1);
      for (const s of rally.shots) {
        s.t = +(clock + 1).toFixed(2);
        clock += s.type === 'dink' || s.type === 'drop' ? 1.4 + r() * 0.4 : s.type === 'speedup' ? 0.5 + r() * 0.2 : 0.9 + r() * 0.3;
      }
      rally.tEnd = +(clock + 1).toFixed(1);
      clock += 18 + r() * 10;
      const conf = 0.4 + r() * 0.59;
      rally.confidence = { ending: +conf.toFixed(2) };
      rally.review = { flagged: conf < 0.7, edited: false };
      game.rallies.push(rally);
      const winnerSide = rally.lastGoodShot === 0 ? 'receivers' : rally.lastGoodShot % 2 ? 'servers' : 'receivers';
      state = applyRallyResult(state, winnerSide, fmt);
    }
    wins[state.winnerTeam] += 1;
    firstServing = otherTeam(firstServing);
    clock += 120;
  }
  return placeShots(match, seed);
}
