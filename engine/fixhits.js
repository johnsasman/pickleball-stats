// Adding and removing hits in the review screen, and finding the earlier rally that made the wrong player serve.
//
// Hits alternate between the teams, so one hit more or less renumbers every later hit. Who won the rally is decided
// by whether the last good shot is odd or even, so a hit count fix must never flip it by accident: a wrong winner
// moves the serve, and the hits of every rally after it then look like they belong to the other team.
import { MISS_ENDINGS, isReplay, otherTeam, typesForShot } from './constants.js';
import { replayMatch, teamOfShot, winnerSideFromLastGoodShot } from './scoring.js';
import { restoreTouch } from './ending.js';

const teamOf = (m, p) => (m.teams.A.includes(p) ? 'A' : m.teams.B.includes(p) ? 'B' : null);

/** Give the rally to 'servers' or 'receivers' with the hits it has. Every hit but the last one was good (the last may
 *  be the miss), so the last good shot is the last or the one before it, whichever belongs to that side. */
export function setWinnerSide(x, side, m, d) {
  restoreTouch(x);
  const L = x.shots.length;
  let n = L;
  if (winnerSideFromLastGoodShot(n) !== side) n -= 1;
  x.lastGoodShot = n;
  const e = x.ending;
  if (n === 0) { x.ending = { type: 'serve_fault', player: d.server, missLocation: e?.missLocation ?? null }; return; }
  if (!e) return;
  if (e.type === 'serve_fault') { e.type = 'error'; e.player = null; }
  if (e.type === 'winner') {
    e.player = x.shots[n - 1].hitter;
    if (n === L) delete e.missLocation; // nobody touched it after the winner
  } else if (MISS_ENDINGS.has(e.type)) {
    const loser = teamOfShot(n + 1, d.servingTeam);
    if (x.shots[n]) e.player = x.shots[n].hitter;
    else if (e.player && teamOf(m, e.player) !== loser) e.player = null;
  }
}

// Later hits that changed teams go to the partner on the same side of the court. A hitter already on the right team stays.
function renumber(x, from, m, d) {
  for (let k = from; k < x.shots.length; k++) {
    const s = x.shots[k];
    const team = teamOfShot(k + 1, d.servingTeam);
    if (!m.teams[team].includes(s.hitter)) s.hitter = d.positions[team][s.courtSide === 'left' ? 'left' : 'right'];
    s.n = k + 1;
    if (s.type && !typesForShot(k + 1).includes(s.type)) s.type = null;
  }
}

function keepWinner(x, m, d, edit) {
  const side = winnerSideFromLastGoodShot(x.lastGoodShot);
  const fault = x.lastGoodShot === 0;
  const replay = isReplay(x);
  restoreTouch(x);
  const from = edit();
  renumber(x, from, m, d);
  if (replay) x.lastGoodShot = Math.min(x.lastGoodShot, x.shots.length);
  else if (!fault) setWinnerSide(x, side, m, d);
}

/** Add a missed hit after shot index i. d: who serves and returns (serveView). videoT: where the video is paused. */
export function insertHit(x, i, m, d, videoT = null) {
  keepWinner(x, m, d, () => {
    const a = x.shots[i]; const b = x.shots[i + 1];
    // A time from the video is the real hit time, which lets the processing learn which sounds it missed. Otherwise
    // guess the midpoint.
    const fromVideo = videoT != null && a.t != null && videoT > a.t && (b?.t == null || videoT < b.t) && videoT - a.t < 5;
    const t = fromVideo ? +videoT.toFixed(2) : a.t != null ? +(b?.t != null ? (a.t + b.t) / 2 : a.t + 1).toFixed(2) : null;
    const ret = i === 0; // the return: the score says who hits it and from which side
    x.shots.splice(i + 1, 0, { n: i + 2, t, tFrom: fromVideo ? 'video' : 'guess', added: true, hitter: ret ? d.returner : null, type: null, wing: null, courtSide: ret ? d.serverSide : a.courtSide });
    delete a.mph; // its speed was read from a flight to the wrong next hit
    return i + 1;
  });
}

export function dropHit(x, i, m, d) {
  keepWinner(x, m, d, () => {
    x.shots.splice(i, 1);
    if (i) delete x.shots[i - 1].mph;
    return i;
  });
}

const serveClash = (e) => {
  const h = e.rally.shots?.[0]?.hitter;
  return h != null && h !== e.derived.server;
};
// Replays game g on its own, with some rallies replaced. Rallies cut off by an early end count as clashes.
function replayGame(m, g, swap) {
  const game = { ...m.games[g], rallies: m.games[g].rallies.map((x, i) => swap[i] ?? x) };
  const rallies = replayMatch({ ...m, games: [game] }).games[0].rallies;
  return { rallies, clashes: rallies.filter(serveClash).length + game.rallies.length - rallies.length };
}

/** When the player hitting the serve isn't the one the score says: the one earlier rally in the game whose winner,
 *  turned around, makes the serves fit. x: the rally as it is being edited. Returns null when nothing is wrong, or
 *  { heard, rally, derived }, with rally null when no single earlier rally explains it. */
export function serveProblem(m, g, r, x = m.games[g].rallies[r]) {
  const heard = x.shots?.[0]?.hitter;
  const now = replayGame(m, g, { [r]: x });
  const here = now.rallies[r];
  if (heard == null || !here || heard === here.derived.server) return null;
  let best = null;
  for (let k = 0; k < r; k++) {
    const y = m.games[g].rallies[k];
    if (isReplay(y)) continue;
    // Only odd or even matters to the score, so any shot number of the other side does.
    const alt = replayGame(m, g, { [r]: x, [k]: { ...y, lastGoodShot: y.lastGoodShot % 2 ? 2 : 1 } });
    if (!alt.rallies[r] || serveClash(alt.rallies[r]) || alt.clashes >= now.clashes) continue;
    const rank = [-alt.clashes, y.review?.edited ? 1 : 0, k];
    const i = best ? rank.findIndex((v, j) => v !== best.rank[j]) : 0;
    if (!best || (i >= 0 && rank[i] > best.rank[i])) best = { rank, rally: k, derived: alt.rallies[r].derived };
  }
  return { heard, rally: best?.rally ?? null, derived: best?.derived ?? null };
}

/** Who serves and returns while fixing this rally's hits. Normally the score's answer; when an earlier wrong winner
 *  put the serve with the other team, the answer with that rally put right, so the hits here are left alone. */
export function serveView(m, d, x, problem) {
  if (!problem) return d;
  if (problem.derived) return problem.derived;
  const servingTeam = teamOf(m, problem.heard);
  return servingTeam === d.servingTeam ? d : { ...d, servingTeam, receivingTeam: otherTeam(servingTeam), returner: null };
}

/** Does the next rally's serve fit the score if rally r is x? null when there is no next rally to tell. */
export function nextServeFits(m, g, r, x) {
  const next = replayGame(m, g, { [r]: x }).rallies[r + 1];
  return next?.rally.shots?.[0]?.hitter == null ? null : !serveClash(next);
}

/** Would saving x as rally r leave the next rally with the wrong player serving, when it fits now? */
export const breaksNextServe = (m, g, r, x) => nextServeFits(m, g, r, m.games[g].rallies[r]) === true && nextServeFits(m, g, r, x) === false;
