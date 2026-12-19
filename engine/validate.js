// Consistency checks on a replayed match. These catch both bad detections and bad edits,
// and feed the review screen: every issue points at a game and rally.

import { COURT_SIDES, ENDING_TYPES, LOSING_ENDINGS, MISS_ENDINGS, MISS_LOCATIONS, SHOT_TYPES, WINGS, typesForShot } from './constants.js';
import { teamOfShot } from './scoring.js';

export function validateRally(r, d, match) {
  const out = [];
  const add = (message, severity = 'error') => out.push({ game: d.gameIndex, rally: d.rallyIndex, severity, message });
  const teamOf = (pid) => (match.teams.A.includes(pid) ? 'A' : match.teams.B.includes(pid) ? 'B' : null);
  const shots = r.shots || [];
  const N = r.lastGoodShot;

  if (!shots.length) add('Rally has no shots');
  if (!Number.isInteger(N) || N < 0 || N > shots.length) add(`Last good shot ${N} is outside 0..${shots.length}`);

  shots.forEach((s, i) => {
    const n = i + 1;
    if (s.n !== undefined && s.n !== n) add(`Shot ${n} is numbered ${s.n}`);
    if (s.hitter == null) { add(`Shot ${n} has no hitter`, 'warning'); return; }
    const want = teamOfShot(n, d.servingTeam);
    if (teamOf(s.hitter) !== want) add(`Shot ${n} hitter ${s.hitter} is not on team ${want}`);
    if (s.type != null && !SHOT_TYPES.includes(s.type)) add(`Shot ${n} has unknown type "${s.type}"`);
    if (s.contact != null && !['volley', 'bounce'].includes(s.contact)) add(`Shot ${n} has unknown contact "${s.contact}"`);
    if (s.wing != null && !WINGS.includes(s.wing)) add(`Shot ${n} has unknown wing "${s.wing}"`);
    if (s.courtSide != null && !COURT_SIDES.includes(s.courtSide)) add(`Shot ${n} has unknown court side "${s.courtSide}"`);
    if (s.type && !typesForShot(n).includes(s.type)) add(`Shot ${n} can't be typed as ${s.type}`, 'warning');
  });
  if (shots[0]?.hitter != null && shots[0].hitter !== d.server) add(`Serve hit by ${shots[0].hitter}, but the scoring says ${d.server} serves`);
  if (shots[1]?.hitter != null && shots[1].hitter !== d.returner) add(`Return hit by ${shots[1].hitter}, but ${d.returner} should receive`);

  const e = r.ending;
  if (e?.type === 'replay') return out; // a do-over has no winner, player or miss to check
  if (!e || !ENDING_TYPES.includes(e.type)) { add(`Missing or unknown ending type "${e?.type}"`); return out; }
  if (e.player == null) add('Ending has no player', 'warning');
  else {
    const t = teamOf(e.player);
    const wantTeam = LOSING_ENDINGS.has(e.type) ? (d.winnerTeam === 'A' ? 'B' : 'A') : d.winnerTeam;
    if (t !== wantTeam) add(`Ending "${e.type}" credited to ${e.player}, who is not on the ${LOSING_ENDINGS.has(e.type) ? 'losing' : 'winning'} team`);
  }
  if (e.bodyBag && e.type !== 'winner') add('Only a winner can be a body bag', 'warning');
  if (e.bodyBagHit != null && e.player != null && match?.teams && (match.teams.A.includes(e.player) === match.teams.A.includes(e.bodyBagHit))) add('The player hit by a body bag should be on the other team', 'warning');
  if (e.type === 'serve_fault') {
    if (N !== 0) add('Serve fault but last good shot is not 0');
    if (e.player != null && e.player !== d.server) add('Serve fault credited to someone other than the server');
  } else if (N === 0) {
    add('Last good shot is 0 but the ending is not a serve fault');
  }
  if (e.type === 'winner' && e.player != null && shots[N - 1] && shots[N - 1].hitter !== e.player) {
    add(`Winner credited to ${e.player}, but shot ${N} was hit by ${shots[N - 1].hitter}`);
  }
  if (MISS_ENDINGS.has(e.type) && e.type !== 'serve_fault') {
    if (shots.length !== N + 1) add(`A missed shot should be shot ${N + 1}, the last contact, but the rally has ${shots.length} contacts`, 'warning');
    else if (e.player != null && shots[N].hitter !== e.player) add(`Miss credited to ${e.player}, but shot ${N + 1} was hit by ${shots[N].hitter}`);
  }
  if (MISS_ENDINGS.has(e.type)) {
    if (e.missLocation == null) add('Missed shot has no location', 'warning');
    else if (!MISS_LOCATIONS.includes(e.missLocation)) add(`Unknown miss location "${e.missLocation}"`);
    else if (e.missLocation === 'short' && e.type !== 'serve_fault') add('"Short" is only valid for serves');
  } else if (e.missLocation != null) {
    add(`Ending "${e.type}" should not have a miss location`, 'warning');
  }
  if (e.type === 'two_bounce_violation' && N > 2) add('Two-bounce violations can only happen on the return or third shot', 'warning');
  return out;
}

export function validateMatch(replayed) {
  const issues = [...replayed.issues];
  for (const g of replayed.games) for (const { rally, derived } of g.rallies) issues.push(...validateRally(rally, derived, replayed.match));
  return issues;
}
