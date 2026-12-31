// Estimated shot speeds: shot.mph is the ball's speed off the paddle, set by the video pipeline (pipeline/speed.py) only
// where the ball's flight is clear. Shots without one are left out, never counted as 0.

export const SPEED_KINDS = ['serve', 'return', 'drive', 'fast'];
export const SPEED_LABEL = { serve: 'Serves', return: 'Returns', drive: 'Drives', fast: 'Speed-Ups, Counters, Overhands' };
const kindOf = (s, n) => (n === 1 ? 'serve' : n === 2 ? 'return' : s.type === 'drive' || s.type === 'kdrive' ? 'drive'
  : ['speedup', 'counter', 'smash'].includes(s.type) ? 'fast' : null);

/** {player: {kind: {hits, n, avg, top: {mph, t}}}} for one replayed match, or null when no shot has a speed.
 *  hits: all shots of that kind; n: those with a speed. filter(gameIndex) picks games. */
export function shotSpeeds(rm, filter = null) {
  const out = {};
  let any = false;
  rm.games.forEach((g, gi) => {
    if (filter && !filter(gi)) return;
    for (const { rally, derived } of g.rallies) {
      if (derived.replay) continue;
      (rally.shots ?? []).forEach((s, i) => {
        const kind = s.hitter == null ? null : kindOf(s, i + 1);
        if (!kind) return;
        const b = ((out[s.hitter] ??= {})[kind] ??= { hits: 0, n: 0, avg: null, top: null });
        b.hits += 1;
        if (!(s.mph > 0)) return;
        any = true;
        b.avg = ((b.avg ?? 0) * b.n + s.mph) / (b.n + 1);
        b.n += 1;
        if (!b.top || s.mph > b.top.mph) b.top = { mph: s.mph, t: s.t ?? null };
      });
    }
  });
  return any ? out : null;
}
