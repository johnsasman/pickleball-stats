// A rally's hits, last good shot, winner and ending all describe the same thing, so they must agree:
//   winner       the last good shot is the last hit, and its hitter gets the winner. One missed touch by the other team
//                may follow; saving sets it aside (setTouchAside)
//   error        exactly one hit follows the last good shot: the miss, credited to whoever hit it
//   serve fault  there is no good shot, credited to the server
//   violations   credited to someone on the team that lost
// The credited player is always worked out from the hits (syncEnding). What can't be worked out is listed by
// endingProblem, and the review screen doesn't save until it is settled.
import { ENDING_TYPES } from './constants.js';
import { teamOfShot } from './scoring.js';
import { chooseEnding, chooseLastGoodShot, setTouchAside } from './ending.js';
import { nextServeFits } from './fixhits.js';

/** The team that can be credited: the winners for a winner, the losers for everything else. */
export function creditTeam(x, d) {
  const n = x.lastGoodShot;
  return teamOfShot(x.ending?.type === 'winner' ? n : n + 1, d.servingTeam);
}

/** Credit the ending to the player the hits say. Call after every change to the hits or the ending. */
export function syncEnding(x, m, d) {
  const e = x.ending; const n = x.lastGoodShot;
  if (!e?.type || e.type === 'replay') return;
  if (e.type === 'serve_fault') e.player = d.server;
  else if (e.type === 'winner') e.player = x.shots[n - 1]?.hitter ?? null;
  else if (e.type === 'error' && x.shots[n]) e.player = x.shots[n].hitter;
  else if (e.player && !m.teams[creditTeam(x, d)].includes(e.player)) e.player = null;
}

/** Whether the winner came off a set-up error, as the video showed it (shot.handed). For when the winner changes. */
function readSetup(x) {
  if (!x.ending) return;
  if (x.ending.type === 'winner' && x.shots[x.lastGoodShot - 1]?.handed) x.ending.setupError = true;
  else delete x.ending.setupError;
}

/** What still contradicts itself: null, or
 *  'pick'     no ending picked
 *  'turns'    a hit is marked as a player whose team can't hit that shot: one is missing or counted twice
 *  'unheard'  an error, but the last hit listed is also the last good shot, so the miss isn't in the list
 *  'after'    hits are listed after the rally was over
 *  'who'      nobody is credited
 *  'mixed'    the ending and the last good shot, or the player credited, don't go together */
export function endingProblem(x, m, d) {
  const e = x.ending;
  if (!ENDING_TYPES.includes(e?.type)) return 'pick';
  if (e.type === 'replay') return null;
  const n = x.lastGoodShot; const L = x.shots.length;
  if (x.shots.some((s, i) => s.hitter && !m.teams[teamOfShot(i + 1, d.servingTeam)].includes(s.hitter))) return 'turns';
  if ((e.type === 'serve_fault') !== (n === 0) || n < 0 || n > L) return 'mixed';
  if (e.type === 'error' && L === n) return 'unheard';
  if ((e.type === 'error' && L > n + 1) || (e.type === 'winner' && L > n + (e.touch ? 0 : 1))) return 'after';
  if (e.player == null) return 'who';
  const y = { ...x, ending: { ...e } };
  syncEnding(y, m, d);
  return y.ending.player === e.player ? null : 'mixed';
}

/** The ending was tapped. On an error the last hit is either the miss, or it was good and the miss after it isn't
 *  listed. Those give the point to different teams, so the next serve settles it when it can; otherwise the review asks. */
export function pickEnding(x, type, m, g, r, d, fixTeams) {
  const was = x.ending?.type;
  chooseEnding(x, type, d.server, fixTeams);
  if (type !== 'serve_fault' && type !== 'replay' && x.lastGoodShot === 0) { // it was a fault until now
    x.lastGoodShot = type === 'error' ? Math.max(1, x.shots.length - 1) : x.shots.length;
    if (type === 'winner') delete x.ending.missLocation;
  }
  if (type === 'error' && x.lastGoodShot === x.shots.length && nextServeFits(m, g, r, x) === false) {
    const y = structuredClone(x);
    lastWasMiss(y, m, d);
    if (nextServeFits(m, g, r, y)) lastWasMiss(x, m, d);
  }
  if (type !== was) readSetup(x);
  syncEnding(x, m, d);
}

/** Another last good shot was tapped. */
export function pickLastGoodShot(x, n, m, d, fixTeams) {
  const fault = x.ending?.type === 'serve_fault';
  const was = x.lastGoodShot;
  chooseLastGoodShot(x, n, d.server, fixTeams);
  if (fault && n > 0) x.ending = x.shots.length > n ? { type: 'error', player: null, missLocation: null } : { type: 'winner', player: null };
  if (x.ending?.type === 'winner') { syncEnding(x, m, d); setTouchAside(x); }
  if (n !== was) readSetup(x); // it was about another shot
  syncEnding(x, m, d);
}

/** The last hit listed was the miss. */
export function lastWasMiss(x, m, d) {
  const L = x.shots.length;
  x.ending.type = L === 1 ? 'serve_fault' : 'error';
  x.lastGoodShot = L - 1;
  syncEnding(x, m, d);
}

/** The last hit listed won the rally. */
export function lastWasWinner(x, m, d) {
  x.lastGoodShot = x.shots.length;
  const { missLocation, ...rest } = x.ending;
  x.ending = { ...rest, type: 'winner' };
  readSetup(x);
  syncEnding(x, m, d);
}

/** Drop the hits listed after the rally was over: everything past the miss, or past the winner and one missed touch. */
export function dropAfter(x, m, d) {
  x.shots.length = Math.min(x.shots.length, x.lastGoodShot + (x.ending.type === 'error' || !x.ending.touch ? 1 : 0));
  syncEnding(x, m, d);
}

/** Credit a player. The hits say who ended it, so this also sets who hit that shot; on a miss nobody heard it adds it. */
export function credit(x, player, m, d) {
  const e = x.ending; const n = x.lastGoodShot;
  if (!m.teams[creditTeam(x, d)].includes(player)) return;
  if (e.type === 'winner' && x.shots[n - 1]) x.shots[n - 1].hitter = player;
  else if (e.type === 'error' && x.shots[n]) x.shots[n].hitter = player;
  else if (e.type === 'error') {
    const t = x.shots[n - 1]?.t;
    x.shots.push({ n: n + 1, t: t != null ? +(t + 1).toFixed(2) : null, tFrom: 'guess', added: true, hitter: player, type: null, wing: null, courtSide: null });
  }
  e.player = player;
  syncEnding(x, m, d);
}
