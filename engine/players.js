// Merging duplicate players. The duplicate stays in the player file with `mergedInto` set to the player who was kept,
// and every match is read as if the kept player had been picked all along. The match files themselves don't change, so
// a match that is reset or processed again later still lands on the right player.

/** Map of merged-away id -> the id that replaces it, following chains (A into B, then B into C). */
export function mergeMap(players) {
  const to = new Map(players.filter((p) => p.mergedInto).map((p) => [p.id, p.mergedInto]));
  const map = new Map();
  for (const id of to.keys()) {
    let end = id;
    const seen = new Set();
    while (to.has(end) && !seen.has(end)) { seen.add(end); end = to.get(end); }
    if (!to.has(end)) map.set(id, end); // a loop in a damaged file is ignored
  }
  return map;
}

/** A copy of a match or setup with merged ids replaced everywhere (teams, starts, hitters, endings, shirt colors). */
export function applyMerges(x, map) {
  if (!map.size) return x;
  if (typeof x === 'string') return map.get(x) ?? x;
  if (Array.isArray(x)) return x.map((v) => applyMerges(v, map));
  if (x && typeof x === 'object') return Object.fromEntries(Object.entries(x).map(([k, v]) => [map.get(k) ?? k, applyMerges(v, map)]));
  return x;
}

/** Matches with both players in them: those two can't be the same person. */
export const matchesWithBoth = (matches, a, b) => matches.filter((m) => { const t = [...m.teams.A, ...m.teams.B]; return t.includes(a) && t.includes(b); });

/** The player file after merging `fromId` into `keepId`. Blank details on the kept player fill in from the duplicate. */
export function mergeRecords(players, fromId, keepId) {
  const from = players.find((p) => p.id === fromId);
  const keep = players.find((p) => p.id === keepId);
  if (!from || !keep || fromId === keepId || from.mergedInto || keep.mergedInto) throw new Error('Those two players can\'t be merged.');
  const filled = { ...keep, nicknames: [...new Set([...(keep.nicknames ?? []), ...(from.nicknames ?? [])])] };
  for (const k of ['gender', 'birthYear', 'photo']) filled[k] = keep[k] ?? from[k] ?? null;
  return players.map((p) => (p.id === keepId ? filled : p.id === fromId ? { ...p, mergedInto: keepId } : p));
}
