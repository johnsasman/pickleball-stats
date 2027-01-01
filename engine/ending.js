// Changing how a rally ended, as the review screen does it. The rally is changed in place.
//
// A "touched winner": the loser got a paddle on a great shot and missed. It counts as the hitter's winner, and the
// touch is not a shot, so it is kept aside on the ending (forced, touch, touchMiss). John picks Winner or Error
// (Jan 1 2027): Winner sets the touch aside, and any other ending puts it back in the shot list. On a winner he can
// also mark who got a paddle on it and where that went; both are optional.
import { MISS_ENDINGS } from './constants.js';

const noFix = () => {};

// Put a touch that was kept aside back as the rally's last shot. fixTeams(i) checks the hitters from shot i on.
export function restoreTouch(x, fixTeams = noFix) {
  const e = x.ending;
  if (!e?.touch) return false;
  x.shots.push({ ...e.touch, n: x.shots.length + 1 });
  fixTeams(x.shots.length - 1);
  const { forced, touch, touchMiss, ...rest } = e;
  x.ending = { ...rest, missLocation: touchMiss ?? null };
  return true;
}

// Keep the one hit after the last good shot aside. Only on a winner credited to that good shot's hitter.
export function setTouchAside(x) {
  const e = x.ending; const N = x.lastGoodShot;
  if (e?.type !== 'winner' || e.touch || N < 1 || x.shots.length !== N + 1) return false;
  if (!x.shots[N - 1].hitter || e.player !== x.shots[N - 1].hitter) return false;
  const { missLocation, ...rest } = e;
  x.ending = { ...rest, forced: true, touch: x.shots.pop(), ...(missLocation ? { touchMiss: missLocation } : {}) };
  return true;
}

export function chooseEnding(x, type, server, fixTeams = noFix) {
  restoreTouch(x, fixTeams);
  const N = x.lastGoodShot;
  let player = x.ending?.player ?? null;
  if (type === 'replay') player = null;
  else if (type === 'winner') player = x.shots[N - 1]?.hitter ?? player;
  else if (type === 'serve_fault') { player = server; x.lastGoodShot = 0; }
  else if (x.shots[N]) player = x.shots[N].hitter;
  const missLocation = x.ending?.missLocation ?? null;
  x.ending = { type, player, ...(MISS_ENDINGS.has(type) || (type === 'winner' && missLocation) ? { missLocation } : {}) };
  if (type === 'winner' && !setTouchAside(x)) delete x.ending.missLocation;
}

// On a winner, mark which opponent got a paddle on it (null: nobody did). The hit the processing heard is kept when only
// the name changes; otherwise it is a new one, timed like a hit added by hand.
export function markTouch(x, hitter, known = null) {
  const e = x.ending;
  if (e?.type !== 'winner') return;
  const { forced, touch, touchMiss, ...rest } = e;
  const t = x.shots[x.lastGoodShot - 1]?.t;
  const base = touch ?? known ?? { n: x.lastGoodShot + 1, t: t != null ? +(t + 1).toFixed(2) : null, tFrom: 'guess', added: true, type: null, wing: null, courtSide: null };
  x.ending = hitter == null ? rest : { ...rest, forced: true, touch: { ...base, hitter }, ...(touchMiss ? { touchMiss } : {}) };
}

// A touch that is kept aside can still be picked as the last good shot (the player did get it back).
export function chooseLastGoodShot(x, n, server, fixTeams = noFix) {
  if (n === x.lastGoodShot) return;
  const touched = restoreTouch(x, fixTeams);
  x.lastGoodShot = n;
  if (n === 0) x.ending = { type: 'serve_fault', player: server, missLocation: x.ending?.missLocation ?? null };
  else if (touched) {
    if (n === x.shots.length) chooseEnding(x, 'winner', server, fixTeams);
    else delete x.ending.missLocation; // still a winner, credited to the old shot: the review flags it until an ending is picked
  }
}
