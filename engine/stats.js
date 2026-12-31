// Turns replayed matches into stats per player, per pair (team), per match/game, and cumulative.
// Every count follows the "Pickleball Stat Definitions" doc. Rates carry n and a low-sample flag.

import { LOW_SAMPLE_N, MISS_ENDINGS, MISS_LOCATIONS, SELF_INFLICTED, THIRD_SHOT_TYPES, netCordOf, shotCategory } from './constants.js';

const locCounts = () => Object.fromEntries(MISS_LOCATIONS.map((l) => [l, 0]));
const bucket = (n, exact, overflowLabel) => (exact.includes(n) ? String(n) : overflowLabel);
const isMiss = (e) => MISS_ENDINGS.has(e.type) && e.type !== 'serve_fault';

export function rate(num, den) {
  return { num, n: den, value: den ? num / den : null, lowSample: den < LOW_SAMPLE_N };
}

function emptyTypeBlock() {
  return { count: 0, errors: 0, errorsByLocation: locCounts(), lastGoodShot: 0, pointsWon: 0, pointsWonByLastGoodShot: { 3: 0, 5: 0, '7+': 0 } };
}

export function emptyStats() {
  return {
    ralliesPlayed: 0,
    ralliesWon: 0,
    // Rallies the player's TEAM served or received, won and lost (both partners get the same numbers).
    rallies: { serving: { won: 0, lost: 0 }, receiving: { won: 0, lost: 0 } },
    serve: {
      serves: 0, serveFaults: 0, serveFaultsByLocation: locCounts(), servesIn: 0, unreturnedServes: 0,
      pointsWonOnServe: 0, pointsWonByLastGoodShot: { 1: 0, 3: 0, 5: 0, '7+': 0 },
      byServerNumber: { 1: { serves: 0, pointsWon: 0 }, 2: { serves: 0, pointsWon: 0 } },
    },
    return: {
      returnsFaced: 0, servesNotPutBackInPlay: 0, returnErrors: 0, returnErrorsByLocation: locCounts(), returnsIn: 0,
      ralliesWonOnReturn: 0, ralliesWonByLastGoodShot: { 2: 0, 4: 0, '6+': 0 },
      // Return winners: the return was the last good shot (clean winner or opponent error), the mirror of aces.
      returnWinners: 0,
    },
    thirdShot: {
      thirdShots: 0,
      byType: Object.fromEntries([...THIRD_SHOT_TYPES, 'untyped'].map((t) => [t, emptyTypeBlock()])),
    },
    dink: { count: 0, errors: 0, errorsByLocation: locCounts(), won: 0, rallies: 0, ralliesWon: 0 },
    speedup: { count: 0, errors: 0, errorsByLocation: locCounts(), won: 0, rallies: 0, ralliesWon: 0 },
    endings: {
      // LS winner: the player who hit the rally's last good shot, so their team won the rally (whatever the ending type).
      lsWinners: 0,
      // errors = missed shots; errorTotal = every rally lost on the player's shot or violation (incl. serve faults).
      winners: 0, errors: 0, serveFaults: 0,
      kitchenViolations: 0, twoBounceViolations: 0, otherViolations: 0, errorTotal: 0,
      missesByLocation: locCounts(),
      // Set-up error: the shot just before an opponent's winner or forced error (tagged in review; not in the UE total).
      setupErrors: 0, bodyBags: 0, bodyBagsAgainst: 0, ernes: 0, atps: 0, netCordsIn: 0, netCordsOut: 0,
    },
    // Every shot, broken down by category x (all | forehand | backhand | unknownWing | left | right | unknownSide).
    shots: { total: 0, byCategory: {} },
    ralliesByStartSide: { left: 0, right: 0 },
    review: { flagged: 0, edited: 0 },
  };
}

const emptyCell = () => ({ shots: 0, errors: 0, winners: 0, lastGoodShot: 0 });
const SLICES = ['all', 'forehand', 'backhand', 'unknownWing', 'left', 'right', 'unknownSide'];

const ENDING_KEY = {
  winner: 'winners', error: 'errors', serve_fault: 'serveFaults',
  kitchen_violation: 'kitchenViolations', two_bounce_violation: 'twoBounceViolations', other_violation: 'otherViolations',
};

// Adds one rally to a map of stat objects keyed by player id.
function addRally(get, rally, d, teamsOfMatch) {
  const shots = rally.shots || [];
  const N = rally.lastGoodShot;
  const e = rally.ending || {};
  const serversWon = d.winnerSide === 'servers';
  const S = get(d.server);
  const R = get(d.returner);

  for (const pid of [...teamsOfMatch.A, ...teamsOfMatch.B]) {
    const p = get(pid);
    p.ralliesPlayed += 1;
    const won = (teamsOfMatch[d.winnerTeam] || []).includes(pid);
    if (won) p.ralliesWon += 1;
    const side = (teamsOfMatch[d.servingTeam] || []).includes(pid) ? 'serving' : 'receiving';
    p.rallies[side][won ? 'won' : 'lost'] += 1;
  }

  // Serve and return
  S.serve.serves += 1;
  S.serve.byServerNumber[d.serverNumber].serves += 1;
  if (N === 0) {
    S.serve.serveFaults += 1;
    if (e.missLocation) S.serve.serveFaultsByLocation[e.missLocation] += 1;
  } else {
    S.serve.servesIn += 1;
    R.return.returnsFaced += 1;
    if (serversWon) {
      S.serve.pointsWonOnServe += 1;
      S.serve.byServerNumber[d.serverNumber].pointsWon += 1;
      S.serve.pointsWonByLastGoodShot[bucket(N, [1, 3, 5], '7+')] += 1;
      if (N === 1) {
        S.serve.unreturnedServes += 1;
        R.return.servesNotPutBackInPlay += 1;
        if (isMiss(e) && e.player === d.returner) {
          R.return.returnErrors += 1;
          if (e.missLocation) R.return.returnErrorsByLocation[e.missLocation] += 1;
        }
      }
    } else {
      R.return.ralliesWonOnReturn += 1;
      if (N === 2) R.return.returnWinners += 1;
      R.return.ralliesWonByLastGoodShot[bucket(N, [2, 4], '6+')] += 1;
    }
  }

  // Third shot
  if (shots.length >= 3 && shots[2].hitter != null) {
    const T = get(shots[2].hitter);
    const type = THIRD_SHOT_TYPES.includes(shots[2].type) ? shots[2].type : 'untyped';
    const b = T.thirdShot.byType[type];
    T.thirdShot.thirdShots += 1;
    b.count += 1;
    if (N === 2 && shots.length === 3 && isMiss(e) && e.player === shots[2].hitter) {
      b.errors += 1;
      if (e.missLocation) b.errorsByLocation[e.missLocation] += 1;
    }
    if (N === 3) b.lastGoodShot += 1;
    if (serversWon) {
      b.pointsWon += 1;
      b.pointsWonByLastGoodShot[bucket(N, [3, 5], '7+')] += 1;
    }
  }

  // Rallies in which a player hit at least one dink (or speed-up), and how many of those their team won
  for (const kind of ['dink', 'speedup']) {
    const hitters = new Set(shots.filter((s) => s.type === kind && s.hitter != null).map((s) => s.hitter));
    for (const pid of hitters) {
      const blk = get(pid)[kind];
      blk.rallies += 1;
      if ((teamsOfMatch[d.winnerTeam] || []).includes(pid)) blk.ralliesWon += 1;
    }
  }

  // Dinks and speed-ups, anywhere in the rally
  shots.forEach((s, i) => {
    if (s.hitter == null || (s.type !== 'dink' && s.type !== 'speedup')) return;
    const n = i + 1;
    const blk = get(s.hitter)[s.type];
    blk.count += 1;
    if (N === n - 1 && shots.length === n && isMiss(e) && e.player === s.hitter) {
      blk.errors += 1;
      if (e.missLocation) blk.errorsByLocation[e.missLocation] += 1;
    }
    if (N === n) blk.won += 1;
  });

  // Shot breakdowns by category, wing and court side
  shots.forEach((s, i) => {
    if (s.hitter == null) return;
    const n = i + 1;
    const P = get(s.hitter);
    const cat = shotCategory(s, n);
    const byCat = (P.shots.byCategory[cat] ??= Object.fromEntries(SLICES.map((k) => [k, emptyCell()])));
    const slices = ['all', s.wing ?? 'unknownWing', s.courtSide ?? 'unknownSide'];
    const wasMiss = N === n - 1 && shots.length === n && isMiss(e) && e.player === s.hitter;
    const wasWinner = e.type === 'winner' && N === n && e.player === s.hitter;
    P.shots.total += 1;
    for (const k of slices) {
      const c = byCat[k];
      c.shots += 1;
      if (wasMiss) c.errors += 1;
      if (wasWinner) c.winners += 1;
      if (N === n) c.lastGoodShot += 1;
    }
  });

  // Where each player started the rally (from the scoring positions at the serve)
  for (const team of ['A', 'B']) {
    const pos = d.positions?.[team];
    if (!pos) continue;
    get(pos.right).ralliesByStartSide.right += 1;
    get(pos.left).ralliesByStartSide.left += 1;
  }

  // LS winner: hitter of the last good shot (none on a serve fault)
  if (N >= 1 && shots[N - 1]?.hitter != null) get(shots[N - 1].hitter).endings.lsWinners += 1;

  if (e.setupError && e.type === 'winner' && N >= 2 && shots[N - 2]?.hitter != null) get(shots[N - 2].hitter).endings.setupErrors += 1;
  if (e.type === 'winner' && e.bodyBag && e.player != null) get(e.player).endings.bodyBags += 1;
  if (e.type === 'winner' && e.bodyBag && e.bodyBagHit != null) get(e.bodyBagHit).endings.bodyBagsAgainst += 1; // the player who was hit
  for (const [i, s] of shots.entries()) {
    if (s.hitter == null) continue;
    const cord = netCordOf(rally, i);
    if (cord) get(s.hitter).endings[cord === 'in' ? 'netCordsIn' : 'netCordsOut'] += 1;
    if (s.special === 'erne') get(s.hitter).endings.ernes += 1;
    if (s.special === 'atp') get(s.hitter).endings.atps += 1;
  }

  // Endings
  if (e.player != null && ENDING_KEY[e.type]) {
    const P = get(e.player);
    P.endings[ENDING_KEY[e.type]] += 1;
    if (SELF_INFLICTED.has(e.type)) P.endings.errorTotal += 1;
    if (MISS_ENDINGS.has(e.type) && e.missLocation) P.endings.missesByLocation[e.missLocation] += 1;
  }

  // Review bookkeeping (credited to everyone on court so per-player filters still show it)
  if (rally.review?.flagged || rally.review?.edited) {
    for (const pid of [...teamsOfMatch.A, ...teamsOfMatch.B]) {
      const p = get(pid);
      if (rally.review.flagged) p.review.flagged += 1;
      if (rally.review.edited) p.review.edited += 1;
    }
  }
}

function finalize(st) {
  st.return.returnsIn = st.return.returnsFaced - st.return.servesNotPutBackInPlay;
  st.rates = {
    pointWinRateOnServe: rate(st.serve.pointsWonOnServe, st.serve.servesIn),
    // Every rally the player's team served, whoever served (Serve Rallies on the Stats pages).
    servingRallyWinRate: rate(st.rallies.serving.won, st.rallies.serving.won + st.rallies.serving.lost),
    serveInRate: rate(st.serve.servesIn, st.serve.serves),
    returnInRate: rate(st.return.returnsIn, st.return.returnsFaced),
    returnRallyWinRate: rate(st.return.ralliesWonOnReturn, st.return.returnsFaced),
    // Every rally the player's team received, whoever returned (Return Rallies on the Stats pages).
    receivingRallyWinRate: rate(st.rallies.receiving.won, st.rallies.receiving.won + st.rallies.receiving.lost),
    rallyWinRate: rate(st.ralliesWon, st.ralliesPlayed),
    thirdShotPointWinRateByType: Object.fromEntries(
      Object.entries(st.thirdShot.byType).map(([t, b]) => [t, rate(b.pointsWon, b.count)]),
    ),
    thirdShotErrorRateByType: Object.fromEntries(
      Object.entries(st.thirdShot.byType).map(([t, b]) => [t, rate(b.errors, b.count)]),
    ),
    dinkErrorRate: rate(st.dink.errors, st.dink.count),
    speedupWinRate: rate(st.speedup.won, st.speedup.count),
    speedupRallyWinRate: rate(st.speedup.ralliesWon, st.speedup.rallies),
  };
  return st;
}

function addInto(target, src) {
  for (const [k, v] of Object.entries(src)) {
    if (k === 'rates') continue;
    if (typeof v === 'number') target[k] = (target[k] || 0) + v;
    else if (v && typeof v === 'object') addInto((target[k] ??= {}), v);
  }
}

export const pairKey = (a, b) => [a, b].sort().join('+');

// filter(match, gameIndex, rallyEntry) -> boolean lets the dashboard slice by date, game, opponent, etc.
export function computeStats(replayedMatches, { filter } = {}) {
  const players = new Map();
  const pairs = new Map();
  const perMatch = [];
  const getFrom = (map) => (id) => { if (!map.has(id)) map.set(id, emptyStats()); return map.get(id); };

  for (const rm of replayedMatches) {
    const m = rm.match;
    const mPlayers = new Map();
    const kinds = ['dink', 'speedup'];
    const blankKind = () => Object.fromEntries(kinds.map((k) => [k, { rallies: 0, ralliesWon: 0 }]));
    const teamKind = { A: blankKind(), B: blankKind() };
    for (const g of rm.games) {
      for (const entry of g.rallies) {
        if (entry.derived.replay || (filter && !filter(m, g.index, entry))) continue;
        addRally(getFrom(players), entry.rally, entry.derived, m.teams);
        addRally(getFrom(mPlayers), entry.rally, entry.derived, m.teams);
        for (const team of ['A', 'B']) for (const kind of kinds) {
          if ((entry.rally.shots || []).some((x) => x.type === kind && m.teams[team].includes(x.hitter))) {
            teamKind[team][kind].rallies += 1;
            if (entry.derived.winnerTeam === team) teamKind[team][kind].ralliesWon += 1;
          }
        }
      }
    }
    perMatch.push({
      matchId: m.id,
      players: Object.fromEntries([...mPlayers].map(([k, v]) => [k, finalize(v)])),
      gameScores: rm.games.map((g) => g.finalScore),
      gamesWon: rm.gamesWon,
    });
    // A pair's stats are the sum of its two players' stats in matches where they were partners.
    for (const team of ['A', 'B']) {
      const [a, b] = m.teams[team];
      const key = pairKey(a, b);
      if (!pairs.has(key)) pairs.set(key, { players: [a, b].sort(), matches: 0, stats: emptyStats(), teamKind: blankKind() });
      const pr = pairs.get(key);
      pr.matches += 1;
      for (const pid of [a, b]) if (mPlayers.has(pid)) addInto(pr.stats, mPlayers.get(pid));
      for (const kind of kinds) {
        pr.teamKind[kind].rallies += teamKind[team][kind].rallies;
        pr.teamKind[kind].ralliesWon += teamKind[team][kind].ralliesWon;
      }
    }
  }
  for (const v of pairs.values()) {
    // Rallies played/won are per-player counts; for the pair, report rallies, not player-rallies.
    v.stats.ralliesPlayed /= 2;
    v.stats.ralliesWon /= 2;
    for (const side of ['serving', 'receiving']) for (const k of ['won', 'lost']) v.stats.rallies[side][k] /= 2;
    // Pair dink and speed-up rallies count a rally once even when both partners hit one.
    for (const kind of ['dink', 'speedup']) {
      v.stats[kind].rallies = v.teamKind[kind].rallies;
      v.stats[kind].ralliesWon = v.teamKind[kind].ralliesWon;
    }
    v.stats.review.flagged /= 2;
    v.stats.review.edited /= 2;
    finalize(v.stats);
  }
  return {
    players: Object.fromEntries([...players].map(([k, v]) => [k, finalize(v)])),
    pairs: Object.fromEntries(pairs),
    matches: perMatch,
  };
}
