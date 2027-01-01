// "Review every rally": walk a whole match in order and keep track of what has been checked.
// A rally counts as checked once it is saved in review, changed or not (review.reviewed), so progress is stored in
// the match's corrections file and is still there after a break or on another device.
// rm is a replayed match (replayMatch), with rm.issues from validateMatch when conflicts are wanted.
import { endingProblem } from './endings.js';

const entries = (rm) => rm.games.flatMap((gm) => gm.rallies);
export const isChecked = (e) => !!e.rally.review?.reviewed;

/** Every rally in playing order, as [game, rally] indexes. */
export const everyRally = (rm) => entries(rm).map((e) => [e.derived.gameIndex, e.derived.rallyIndex]);

/** Counts every recorded rally, including any cut off because the score now ends the game before them. */
export function checkedCount(rm) {
  const all = rm.match.games.flatMap((gm) => gm.rallies);
  return { checked: all.filter((r) => r.review?.reviewed).length, total: all.length };
}

/** Games whose score now reaches the end before their last recorded rally. The replay drops the rallies after that
 *  point, so a walk can't show them until the earlier wrong winner is fixed. */
export function cutOff(rm) {
  return rm.match.games.flatMap((gm, g) => {
    const shown = rm.games[g]?.rallies.length ?? 0;
    return gm.rallies.length > shown ? [{ game: g, endsAt: shown, hidden: gm.rallies.length - shown }] : [];
  });
}

/** Position of the next rally not checked yet, looking after `from` first and then back at any that were skipped. -1 = all done. */
export function nextUnchecked(rm, from = -1) {
  const all = entries(rm);
  const after = all.findIndex((e, i) => i > from && !isChecked(e));
  return after >= 0 ? after : all.findIndex((e) => !isChecked(e));
}

/** Positions of checked rallies that don't add up, usually because a fix elsewhere moved the serve. */
export function checkedConflicts(rm) {
  return entries(rm).flatMap((e, i) => (isChecked(e) && (endingProblem(e.rally, rm.match, e.derived) || (rm.issues || []).some((x) => x.severity === 'error'
    && x.game === e.derived.gameIndex && x.rally === e.derived.rallyIndex)) ? [i] : []));
}
