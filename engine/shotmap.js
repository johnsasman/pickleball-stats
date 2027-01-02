// Shot map: where one player's shots ended up, all turned to travel the same way (up the picture, net at the bottom).
//
// A shot's place is where the ball first came down (shot.land, from pipeline/landing.py) or, when it never came down or
// the bounce wasn't found, where the opponent who hit it next stood (that shot's spots), even if they missed it. Both are court feet as the
// camera sees them: x 0 to 20 from the left, y 0 to 44 from the near baseline.
// How it came out, from the hitter's side:
//   back   the opponent returned it successfully
//   won    not returned: a winner, or the opponent missed the next hit
//   miss   this shot lost the rally
import { progressionHits } from './progression.js';
import { SHOT_KINDS } from './pages.js';
import { contactOf } from './constants.js';

const NET = 22, WIDTH = 20, LENGTH = 44;
export const MAP_KINDS = ['serve', 'return', 'third', ...SHOT_KINDS];
export const hasSpots = (rm) => rm.games.some((g) => g.rallies.some(({ rally }) => (rally.shots || []).some((s) => s.land || s.spots)));

const isKind = (h, kind) => kind === 'all' || (kind === 'serve' ? h.k === 1 : kind === 'return' ? h.k === 2 : kind === 'third' ? h.k === 3 : h.k >= 3 && h.shot?.type === kind);

/** Whether the shot bounced ('land') or the opponent took it out of the air ('air'); null when the app can't tell. The
 *  opponent's hit says so first (its volley or bounce, which review can correct), then the landing. */
function shotFall(s, next, k) {
  const c = next ? contactOf(next, k + 1) : null;
  return c === 'volley' ? 'air' : c === 'bounce' || s?.land ? 'land' : null;
}

/** The place of hit h ({ k, e }) in a rally: { mark: 'land' | 'hit', fall: 'land' | 'air' | null, x, y } with x feet from the hitter's left sideline and
 *  y feet past the net, or null when the app has neither spot. A volleyed ball never landed, so a landing read for one
 *  is not used. */
export function shotPlace(rally, h, foes) {
  const s = rally.shots?.[h.k - 1];
  const after = h.e ? null : rally.shots?.[h.k] ?? (h.k === rally.lastGoodShot ? rally.ending?.touch : null); // a touch that missed counts
  const next = after && foes.includes(after.hitter) ? after : null;
  const fall = shotFall(s, next, h.k);
  let mark = 'land';
  let p = s?.land && fall !== 'air' ? [s.land.x, s.land.y] : null;
  if (!p && next?.spots?.[next.hitter]) { mark = 'hit'; p = next.spots[next.hitter]; }
  if (!p || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) return null;
  const far = p[1] > NET;
  const from = s?.spots?.[s.hitter];
  if (from && from[1] > NET === far) return null; // hitter and landing on the same side: one of them was misread
  return { mark, fall, x: far ? p[0] : WIDTH - p[0], y: far ? p[1] - NET : LENGTH - p[1] - NET };
}

/** Every shot of one kind by a player. Returns { counts: {kind: n}, total, dots: [{ x, y, mark, fall, how, rm, entry, shot }],
 *  net (misses that went into the net), unplaced }. keep(rm, gameIndex) limits the games. */
export function shotMap(replayed, pid, { kind = 'all', keep = null } = {}) {
  const out = { counts: { all: 0, ...Object.fromEntries(MAP_KINDS.map((k) => [k, 0])) }, total: 0, dots: [], net: 0, unplaced: 0 };
  for (const rm of replayed) {
    const T = rm.match.teams;
    const teamOf = (p) => (T.A.includes(p) ? 'A' : 'B');
    if (![...T.A, ...T.B].includes(pid)) continue;
    const foes = T[teamOf(pid) === 'A' ? 'B' : 'A'];
    for (const g of rm.games) for (const entry of g.rallies) {
      const { rally, derived: d } = entry;
      if (d.replay || (keep && !keep(rm, d.gameIndex))) continue;
      for (const h of progressionHits(rally, d, teamOf)) {
        if (h.hitter !== pid) continue;
        for (const k of ['all', ...MAP_KINDS]) if (isKind(h, k)) out.counts[k] += 1;
        if (!isKind(h, kind)) continue;
        out.total += 1;
        const how = h.e ? 'miss' : h.w || h.oe ? 'won' : 'back';
        const inNet = how === 'miss' && rally.ending?.missLocation === 'net';
        const at = inNet || !h.shot ? null : shotPlace(rally, h, foes);
        if (at) out.dots.push({ ...at, how, rm, entry, shot: h.k });
        else if (inNet) out.net += 1;
        else out.unplaced += 1;
      }
    }
  }
  return out;
}

// Where on the opponents' side, by depth. Outside the lines is a ball that landed out, or an opponent who stood there.
export const MAP_ZONES = [['kitchen', 'Kitchen'], ['middle', 'Middle'], ['deep', 'Deep'], ['out', 'Outside the lines']];
export const mapZone = ({ x, y }) => (x < 0 || x > WIDTH || y > NET ? 'out' : y <= 7 ? 'kitchen' : y <= 14.5 ? 'middle' : 'deep');
