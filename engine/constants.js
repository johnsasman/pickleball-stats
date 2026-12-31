// Shared vocabulary for the rally data format.
// Definitions follow the "Pickleball Stat Definitions" doc.

export const TEAMS = ['A', 'B'];
export const otherTeam = (t) => (t === 'A' ? 'B' : 'A');

// How a rally ended. Exactly one per rally, credited to exactly one player.
export const ENDING_TYPES = [
  'winner',               // credited to the hitter of the last good shot (winning team). forced:true = the opponent got a
                          // paddle on it but missed (John: a great shot, no error charged); the touch sits in ending.touch, not in shots
  'error',                // a missed shot, credited to the player who missed (losing team). No forced/unforced split.
  'serve_fault',          // credited to the server; last good shot is 0
  'kitchen_violation',    // credited to the violator (losing team)
  'two_bounce_violation', // credited to the violator (losing team)
  'other_violation',      // foot fault, touching the net, hit by the ball (losing team)
  'replay',               // do-over (a ball rolls onto the court, a let): no point, no stats, same serve again
];

// Endings where the credited player's team LOST the rally.
export const LOSING_ENDINGS = new Set(ENDING_TYPES.filter((t) => t !== 'winner' && t !== 'replay'));

// A replayed rally changes nothing: not the score, not the server, not any stat.
export const isReplay = (rally) => rally?.ending?.type === 'replay';

// Endings that are a missed shot and therefore carry a miss location.
export const MISS_ENDINGS = new Set(['error', 'serve_fault']);

// Older data split errors into forced and unforced; both are now just 'error'.
const LEGACY_ENDING = { forced_error: 'error', unforced_error: 'error' };
export function normalizeEnding(rally) {
  const e = rally?.ending;
  if (e && LEGACY_ENDING[e.type]) e.type = LEGACY_ENDING[e.type];
  if (e && e.setupError && e.type !== 'winner') delete e.setupError; // set-up errors only go with a winner
  if (e && e.bodyBagHit && !(e.type === 'winner' && e.bodyBag)) delete e.bodyBagHit;
  if (e && e.forced && e.type !== 'winner') { delete e.forced; delete e.touch; delete e.touchMiss; } // forced only goes with a winner // who was hit only goes with a body bag
  return rally;
}

// Endings counted in a player's Errors total: every rally lost on the player's shot or violation.
export const SELF_INFLICTED = LOSING_ENDINGS;
export const VIOLATIONS = new Set(['kitchen_violation', 'two_bounce_violation', 'other_violation']);

// Miss locations, from the hitter's point of view. 'short': a serve that landed short of the service box, or any
// other shot that hit the ground before reaching the net (John, Dec 21 2026).
export const MISS_LOCATIONS = ['net', 'short', 'wide_left', 'wide_right', 'long'];

// Typed shots in version 1.
export const THIRD_SHOT_TYPES = ['drop', 'drive', 'lob'];
export const KITCHEN_SHOT_TYPES = ['dink', 'speedup'];
// Smash (overhead hit hard downward) and reset (slow hit near the kitchen right after a fast hit; John, Dec 31 2026),
// from shot 4 on, tagged in review until ball tracking.
export const LATER_SHOT_TYPES = ['smash', 'reset'];
// John, Dec 31 2026. Counter: a fast hit near the kitchen, opponents near theirs, right after a speed-up or another counter.
// Kitchen drop (Kd) and kitchen drive (Kr): hit near the kitchen while the opponents are not near theirs, slow and
// landing near the other kitchen, or fast.
export const KITCHEN_LINE_TYPES = ['counter', 'kdrop', 'kdrive'];
export const SHOT_TYPES = [...THIRD_SHOT_TYPES, ...KITCHEN_SHOT_TYPES, ...LATER_SHOT_TYPES, ...KITCHEN_LINE_TYPES];
// Types a shot can take, by its number.
// From shot 4 on a point can reset to the baseline, so drives and drops are allowed there too.
export const typesForShot = (n) => (n === 3 ? ['drive', 'drop', 'lob'] : n >= 4 ? ['drive', 'drop', 'kdrive', 'kdrop', 'dink', 'speedup', 'counter', 'reset', 'smash', 'lob'] : []);

// Rates based on fewer attempts than this are flagged as low-sample.
export const LOW_SAMPLE_N = 20;

// Forehand/backhand at contact, and which half of the court the hitter was on at contact
// (left/right from that team's own view facing the net).
export const WINGS = ['forehand', 'backhand'];
export const COURT_SIDES = ['left', 'right'];
// Volley (hit out of the air) or bounce (hit after it bounced). Shots 2 and 3 must bounce (two-bounce rule),
// so they default to bounce; the serve is neither.
export const CONTACTS = ['volley', 'bounce'];
export const contactOf = (shot, n) => shot?.contact ?? (n === 2 || n === 3 ? 'bounce' : null);

// Category of a shot for breakdowns: serve, return, third-shot type, any later type, or other.
export function shotCategory(shot, n) {
  if (n === 1) return 'serve';
  if (n === 2) return 'return';
  if (n === 3) return THIRD_SHOT_TYPES.includes(shot.type) ? `third_${shot.type}` : 'third_untyped';
  if (shot.type === 'lob') return 'lob';
  return ['drive', 'drop', ...KITCHEN_SHOT_TYPES, ...LATER_SHOT_TYPES, ...KITCHEN_LINE_TYPES].includes(shot.type) ? shot.type : 'other';
}

// A shot that clipped the net's tape: "out" when it was the miss that ended the rally, else "in" (it was played on or
// won the point). i is the shot's place in rally.shots. null for a shot with no net cord.
export const netCordOf = (rally, i) => {
  const s = rally.shots?.[i];
  if (!s?.netCord) return null;
  const e = rally.ending || {};
  return MISS_ENDINGS.has(e.type) && i === rally.lastGoodShot && (e.player == null || e.player === s.hitter) ? 'out' : 'in';
};
