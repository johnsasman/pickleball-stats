// Close calls: shots that came down near a line, in or out, for "Review close calls" on the match page.
// shot.land = { t, x, y, u, v, by } comes from pipeline/landing.py: x 0-20 and y 0-44 are court feet as the camera sees
// them (y 0 is the baseline by the camera, the net is at 22). u, v is the spot in the picture.

const NET = 22; const KITCHEN = 7; const WIDTH = 20; const LENGTH = 44;

// How far a landing is from the nearest line that decides it: { off (feet, above 0 = out), line }.
// A serve has to land in the box across from the server; serverSide is the server's own right or left.
export function lineCall(land, { serve = false, serverSide } = {}) {
  const { x, y } = land;
  const far = y > NET;
  const d = { 'left sideline': -x, 'right sideline': x - WIDTH, baseline: far ? y - LENGTH : -y };
  if (serve) {
    d['kitchen line'] = KITCHEN - Math.abs(y - NET);
    // The box across from a server on the right is on the camera's left when it is the far one, else on its right.
    const boxLeft = (serverSide === 'right') === far;
    d['center line'] = boxLeft ? x - WIDTH / 2 : WIDTH / 2 - x;
    delete d[boxLeft ? 'right sideline' : 'left sideline'];
  }
  const line = Object.keys(d).reduce((a, k) => (d[k] > d[a] ? k : a));
  return { off: d[line], line };
}

export const hasLandings = (rm) => rm.games.some((g) => g.rallies.some((e) => (e.rally.shots || []).some((s) => s.land)));

// Every shot that landed within `feet` of a line, in the order played.
// Each: { shot (1-based), land, off, line, last (nobody hit it back), rally, derived }.
export function closeCalls(rm, feet, filter) {
  const out = [];
  for (const g of rm.games) for (const { rally, derived } of g.rallies) {
    if (filter && !filter(derived.gameIndex)) continue;
    (rally.shots || []).forEach((s, i) => {
      if (!s.land) return;
      const c = lineCall(s.land, { serve: i === 0, serverSide: derived.serverSide });
      if (Math.abs(c.off) <= feet) out.push({ shot: i + 1, land: s.land, ...c, last: i === rally.shots.length - 1, rally, derived });
    });
  }
  return out;
}
