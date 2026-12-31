// Search: plain-English questions -> a structured filter -> the plays (shots or rallies) that match.
//
// Everything searchable is in FIELDS: one entry per thing we record. To make a new field searchable
// (zones, speed, ...), add an entry with its words and how to read it from a shot. The parser and the
// engine pick it up from here; nothing else changes. An AI translator, if added later, only has to
// produce the same filter shape that parseQuery returns.
//
// Filter shape:
//   { who: null | {player: id} | {team: 'mine'|'opp'} | {partner: true} | {me: true},
//     eq: { wing: 'backhand', type: 'drop', ... },  // shot fields
//     shotNums: [n...] | null, shotFrom: n | null,  // shot numbers (serve 1, return 2, ...)
//     outcome: null | 'winner' | 'error' | 'ace' | 'lastShot' | 'setupError',
//     rally: null | 'won' | 'lost',                   // did the hitter's team (or `who`) win the rally
//     serving: null | true | false,                   // rallies where `who`'s team served
//     mode: 'shots' | 'rallies',
//     scope: { kind: 'game'|'match'|'all', game: index|null } }
import { contactOf } from './constants.js';

// How much to trust each field right now. 'tagged' = only set where someone tagged it in review
// (the video pipeline doesn't detect it yet). 'auto' = guessed by the pipeline, fixable in review.
export const FIELDS = {
  wing: { label: 'Wing', trust: 'tagged', get: (s) => s.wing ?? null,
    values: { forehand: ['forehand', 'forehands', 'fh'], backhand: ['backhand', 'backhands', 'bh'] } },
  side: { label: 'Court', trust: 'tagged', get: (s) => s.courtSide ?? null,
    values: { left: ['left court', 'left side', 'lc', 'left'], right: ['right court', 'right side', 'rc', 'right'] } },
  contact: { label: 'Contact', trust: 'tagged', get: (s, n) => (n >= 2 ? contactOf(s, n) : null),
    values: { volley: ['volleys', 'volley', 'volleyed', 'out of the air', 'in the air'], bounce: ['off the bounce', 'off a bounce', 'bounces', 'bounce', 'groundstrokes', 'groundstroke', 'ground strokes'] } },
  type: { label: 'Type', trust: 'auto', get: (s) => s.type ?? null,
    values: { drive: ['drives', 'drive', 'driven'], drop: ['drops', 'drop shots', 'drop shot', 'drop'], dink: ['dinks', 'dink', 'dinking'], speedup: ['speed ups', 'speed-ups', 'speedups', 'speed up', 'speed-up', 'speedup'], reset: ['resets', 'reset'], counter: ['counters', 'counter', 'counter attacks', 'counter attack', 'countered'], kdrop: ['kitchen drops', 'kitchen drop', 'kd'], kdrive: ['kitchen drives', 'kitchen drive', 'kr'], smash: ['overhands', 'overhand', 'overheads', 'overhead', 'smashes', 'smash', 'slams', 'slam'], lob: ['lobs', 'lob', 'lobbed'] } },
  special: { label: 'Extra', trust: 'tagged', get: (s) => s.special ?? null,
    values: { erne: ['ernes', 'erne'], atp: ['atps', 'atp', 'around the post'] } },
  netCord: { label: 'Net cord', trust: 'tagged', get: (s) => (s.netCord ? 'yes' : null), unsetIsNo: true,
    values: { yes: ['net cords', 'net cord', 'netcord', 'clipped the net', 'let cord'] } },
  miss: { label: 'Miss location', trust: 'tagged', onError: true, get: null, // read from the rally ending, see playMiss
    values: { net: ['into the net', 'in the net', 'into net', 'the net', 'net'], long: ['out long', 'went long', 'past the baseline', 'long'], wide_left: ['wide left'], wide_right: ['wide right'], wide: ['out wide', 'wide'], short: ['short'] } },
  bodyBag: { label: 'Body bag', trust: 'tagged', get: null, unsetIsNo: true,
    values: { yes: ['body bags', 'body bag', 'bodybags', 'bodybag', 'tagged', 'hit someone', 'hit the other player'] } },
};
const TRUST_NOTE = {
  tagged: 'only shots someone tagged in review have this; the video pipeline does not detect it yet',
  auto: 'guessed by the video pipeline; fix mistakes in review',
};

const norm = (t) => ` ${String(t).toLowerCase().replace(/[’']/g, '').replace(/[^a-z0-9.\- ]+/g, ' ').replace(/\s+/g, ' ').trim()} `;
const ORD = { first: 1, '1st': 1, second: 2, '2nd': 2, third: 3, '3rd': 3, fourth: 4, '4th': 4, fifth: 5, '5th': 5, sixth: 6, '6th': 6, seventh: 7, '7th': 7, eighth: 8, '8th': 8, ninth: 9, '9th': 9, tenth: 10, '10th': 10 };
const NUMW = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10 };

// text: what was typed. ctx: { players: [{id, name, firstName, lastName}], me: player id, hasGame: bool }
export function parseQuery(text, ctx = {}) {
  let q = norm(text);
  const f = { who: null, eq: {}, shotNums: null, shotFrom: null, outcome: null, rally: null, serving: null, mode: 'shots', scope: null };
  const understood = [];
  const take = (re, fn) => { let hit = false; q = q.replace(re, (...m) => { hit = true; fn(...m); return ' '; }); return hit; };
  const words = (list) => new RegExp(` (?:${list.map((w) => w.replace(/[.*+?^${}()|[\]\\-]/g, '\\$&').replace(/ /g, ' +')).join('|')}) `, 'g');
  const sp = (re) => new RegExp(re.source.replace(/^ /, ' ').replace(/ $/, ' '), 'g');

  // Request wording that isn't about who ("show me" is not "me").
  take(words(['can you show me', 'could you show me', 'show me', 'give me', 'let me see', 'let me', 'find me', 'pull up', 'get me', 'tell me']), () => {});
  // Scope: which games.
  take(/ (?:in |from |during )?(?:game|g) (\d+) /g, (_, n) => { f.scope = { kind: 'game', game: Number(n) - 1 }; understood.push(`game ${n}`); });
  take(words(['that game', 'this game', 'the game', 'last game', 'current game']), () => { f.scope = { kind: 'game', game: null }; understood.push('this game'); });
  take(words(['this match', 'that match', 'the match', 'today', 'tonight']), () => { f.scope = { kind: 'match', game: null }; understood.push('this match'); });
  take(words(['all games', 'every game', 'all matches', 'every match', 'all time', 'ever', 'overall', 'career', 'all my games', 'all of my games']), () => { f.scope = { kind: 'all', game: null }; understood.push('all games'); });

  // Outcomes and specific events (longest phrases first).
  take(words(['body bags against', 'body bag against', 'bodybags against', 'got body bagged', 'body bagged', 'hit by a body bag', 'hit by body bags', 'got hit', 'was hit', 'were hit', 'been hit', 'bba']), () => { f.outcome = 'bodyBagAgainst'; understood.push('body bags against'); });
  take(words(['set up errors', 'set-up errors', 'setup errors', 'set up error', 'set-up error', 'setup error', 'set ups', 'set-ups', 'setups']), () => { f.outcome = 'setupError'; understood.push('set-up errors'); });
  take(words(['last shot winners', 'last shot winner', 'last good shots', 'last good shot', 'last shots', 'lsw']), () => { f.outcome = 'lastShot'; understood.push('last good shots'); });
  take(words(['return winners', 'return winner']), () => { f.outcome = 'winner'; f.shotNums = [2]; understood.push('return winners'); });
  take(words(['aces', 'ace', 'unreturned serves', 'unreturned serve']), () => { f.outcome = 'ace'; f.shotNums = [1]; understood.push('aces'); });
  take(words(['serve faults', 'serve fault', 'faults', 'fault', 'missed serves', 'missed serve', 'double faults']), () => { f.outcome = 'error'; f.shotNums = [1]; understood.push('serve faults'); });
  take(words(['winners', 'winner', 'put aways', 'put-aways', 'putaways', 'put away', 'kills', 'kill shots']), () => { f.outcome = 'winner'; understood.push('winners'); });
  take(words(['unforced errors', 'unforced error', 'forced errors', 'errors', 'error', 'mistakes', 'mistake', 'misses', 'missed', 'miss', 'hit it into', 'hit the ball into', 'hit into', 'dumped', 'went out', 'hit out', 'out']), () => { f.outcome = f.outcome ?? 'error'; if (!understood.includes('errors')) understood.push('errors'); });

  // Rally results.
  take(words(['points we won', 'rallies we won', 'points won', 'rallies won', 'won points', 'won rallies', 'points i won', 'rallies i won', 'that we won', 'we won', 'won']), () => { f.rally = 'won'; understood.push('rallies won'); });
  take(words(['points we lost', 'rallies we lost', 'points lost', 'rallies lost', 'lost points', 'lost rallies', 'points i lost', 'rallies i lost', 'that we lost', 'we lost', 'lost']), () => { f.rally = 'lost'; understood.push('rallies lost'); });
  take(words(['serving rallies', 'serve rallies', 'on serve', 'on our serve', 'on my serve', 'while serving', 'when serving', 'when we served', 'when i served']), () => { f.serving = true; understood.push('on serve'); });
  take(words(['return rallies', 'receiving rallies', 'on return', 'when returning', 'while returning', 'when receiving', 'on their serve']), () => { f.serving = false; understood.push('on return'); });

  // Shot numbers.
  take(/ (?:shot|shots) (?:number |no |# ?)?(\d+)(?: \+| plus| or later| and later| on)? /g, (m, n) => { const k = Number(n); if (/\+|plus|later| on /.test(m)) f.shotFrom = k; else f.shotNums = [k]; understood.push(`shot ${k}`); });
  take(new RegExp(` (${Object.keys(ORD).join('|')}) (?:shots?|balls?|hits?)( or later| and later| on| onward| plus)? `, 'g'), (m, w, later) => { const k = ORD[w]; if (later) f.shotFrom = k; else f.shotNums = [k]; understood.push(`shot ${k}${later ? '+' : ''}`); });
  take(words(['serves', 'serve', 'serving']), () => { f.shotNums = f.shotNums ?? [1]; understood.push('serves'); });
  take(words(['returns', 'return of serve', 'return', 'returning']), () => { f.shotNums = f.shotNums ?? [2]; understood.push('returns'); });

  // Shot fields from the catalog: longest phrases first so "wide left" wins over "wide", "speed up" over "up".
  const phrases = [];
  for (const [key, F] of Object.entries(FIELDS)) for (const [val, ws] of Object.entries(F.values)) for (const w of ws) phrases.push([w, key, val]);
  phrases.sort((a, b) => b[0].length - a[0].length);
  for (const [w, key, val] of phrases) {
    if (f.eq[key] != null) continue;
    take(words([w]), () => { f.eq[key] = val; understood.push(`${FIELDS[key].label.toLowerCase()}: ${val.replace('_', ' ')}`); });
  }
  if (f.eq.miss && !f.outcome) f.outcome = 'error';

  // Who. Player names first (full, then first or last), then pronouns.
  const people = (ctx.players ?? []).map((p) => ({ ...p, full: norm(p.name).trim(), first: norm(p.firstName || String(p.name).split(' ')[0]).trim(), last: norm(p.lastName || String(p.name).split(' ').slice(1).join(' ')).trim() }));
  const firstCount = (fn) => people.filter((p) => p.first === fn).length;
  for (const p of [...people].sort((a, b) => b.full.length - a.full.length)) {
    if (f.who) break;
    const forms = [p.full, firstCount(p.first) === 1 ? p.first : null, p.last && people.filter((x) => x.last === p.last).length === 1 ? p.last : null].filter((x) => x && x.length > 1);
    for (const nmForm of forms) if (take(new RegExp(` ${nmForm.replace(/ /g, ' +')}(?:s)? `, 'g'), () => { f.who = { player: p.id }; understood.push(p.name); })) break;
  }
  if (!f.who) {
    if (take(words(['the other team', 'other team', 'opponents', 'opponent', 'the opponents', 'they', 'them', 'their', 'theirs', 'other side']), () => {})) { f.who = { team: 'opp' }; understood.push('opponents'); }
    else if (take(words(['my partner', 'partners', 'partner']), () => {})) { f.who = { partner: true }; understood.push('my partner'); }
    else if (take(words(['we', 'our', 'us', 'our team', 'my team']), () => {})) { f.who = { team: 'mine' }; understood.push('my team'); }
    else if (take(words(['my', 'mine', 'me', 'i']), () => {})) { f.who = { me: true }; understood.push('me'); }
  }

  // Rally mode: "rallies"/"points" asked for with nothing tied to one shot.
  const shotish = Object.keys(f.eq).length || f.shotNums || f.shotFrom || f.outcome;
  if (take(words(['rallies', 'rally', 'points', 'point']), () => {}) && !shotish) f.mode = 'rallies';
  if (!shotish && (f.rally || f.serving != null)) f.mode = 'rallies';

  // Whatever is left that isn't filler is reported back as not understood.
  const FILLER = new Set('show me all every the a an of from in on at for to with by and or that this those these where when what which time times clips clip video videos plays play shots shot hit hits hitting ball balls find list give get see watch did do does was were is are be been has have had it its into off up down any some just only please can you i ll like each per how many count look looking let lets want wanna would could should team side all game games match matches'.split(' '));
  const left = q.trim().split(' ').filter((w) => w && !FILLER.has(w) && !/^\d+$/.test(w) && !NUMW[w]);
  return { filter: f, understood, unknown: left };
}

// The miss location of an error play, read from the rally ending. 'wide' matches either wide side.
const playMiss = (rally) => rally.ending?.missLocation ?? null;

function whoMatches(who, pid, m, ctx) {
  if (!who) return true;
  if (who.player) return pid === who.player;
  const me = ctx.me;
  const myTeam = me && (m.teams.A.includes(me) ? 'A' : m.teams.B.includes(me) ? 'B' : null);
  if (who.me) return pid === me;
  if (!myTeam) return false; // "partner", "we", "they" need "me" to be in this match
  const t = m.teams.A.includes(pid) ? 'A' : 'B';
  if (who.partner) return pid !== me && t === myTeam;
  if (who.team === 'mine') return t === myTeam;
  if (who.team === 'opp') return t !== myTeam;
  return true;
}
const teamOfIn = (m, pid) => (m.teams.A.includes(pid) ? 'A' : m.teams.B.includes(pid) ? 'B' : null);

// rms: replayed matches in scope (newest first is fine). ctx: { me, currentMatchId, currentGame }.
// Returns { items: [{rm, entry: {rally, derived}, shot}], untagged: {field: count}, scopeLabel }.
export function runQuery(rms, filter, ctx = {}) {
  const f = filter;
  const sc = f.scope ?? ctx.defaultScope ?? { kind: 'all' };
  let list = rms;
  let game = null;
  if (sc.kind === 'game' || sc.kind === 'match') {
    list = rms.filter((rm) => rm.match.id === ctx.currentMatchId);
    if (!list.length && rms.length) list = [rms[0]]; // no match open: the latest one
    if (sc.kind === 'game') game = sc.game ?? ctx.currentGame ?? (list[0] ? list[0].games.length - 1 : null);
  }
  const items = [];
  const untagged = {};
  for (const rm of list) {
    const m = rm.match;
    rm.games.forEach((gm, gi) => {
      if (game != null && gi !== game) return;
      for (const entry of gm.rallies) {
        const { rally: r, derived: d } = entry;
        if (d.replay || r.ending?.type === 'replay') continue;
        const N = r.lastGoodShot ?? 0;
        const shots = r.shots ?? [];
        const etype = r.ending?.type;
        // The shot that lost the rally: shot N+1 for a missed shot or a violation by its hitter; shot 1 for a serve fault.
        const errShot = etype === 'serve_fault' ? 1 : etype && etype !== 'winner' ? N + 1 : null;
        if (f.mode === 'rallies') {
          const pidOK = !f.who || [...m.teams.A, ...m.teams.B].some((p) => whoMatches(f.who, p, m, ctx));
          const t = f.who?.player ? teamOfIn(m, f.who.player) : (f.who && ctx.me && teamOfIn(m, ctx.me)) ? (f.who.team === 'opp' ? (teamOfIn(m, ctx.me) === 'A' ? 'B' : 'A') : teamOfIn(m, ctx.me)) : null;
          if (!pidOK) continue;
          const myT = ctx.me && teamOfIn(m, ctx.me);
          const tt = t ?? myT ?? null; // "rallies we lost": no one named means my team
          if (f.rally && tt && (d.winnerTeam === tt) !== (f.rally === 'won')) continue;
          if (f.serving != null && tt && (d.servingTeam === tt) !== f.serving) continue;
          items.push({ rm, entry, shot: 0 });
          continue;
        }
        shots.forEach((s, k) => {
          const n = k + 1;
          const pid = s.hitter ?? (n === errShot ? r.ending?.player : null);
          if (f.outcome === 'bodyBagAgainst') {
            // "Who" is the player who was hit, and the play is the winning shot that hit them.
            if (!(n === N && etype === 'winner' && r.ending?.bodyBag && r.ending.bodyBagHit != null && whoMatches(f.who, r.ending.bodyBagHit, m, ctx))) return;
            items.push({ rm, entry, shot: n });
            return;
          }
          if (!whoMatches(f.who, pid, m, ctx)) return;
          if (f.shotNums && !f.shotNums.includes(n)) return;
          if (f.shotFrom && n < f.shotFrom) return;
          const t = teamOfIn(m, pid);
          if (f.rally && t && (d.winnerTeam === t) !== (f.rally === 'won')) return;
          if (f.serving != null && t && (d.servingTeam === t) !== f.serving) return;
          if (f.outcome === 'winner' && !(n === N && etype === 'winner')) return;
          if (f.outcome === 'error' && n !== errShot) return;
          if (f.outcome === 'ace' && !(n === 1 && N === 1)) return;
          if (f.outcome === 'lastShot' && !(n === N && d.winnerTeam === t)) return;
          if (f.outcome === 'setupError' && !(etype === 'winner' && r.ending?.setupError && n === N - 1)) return;
          // Shot fields. An untagged shot can't match, and is counted so the result can say how many were unknown.
          let ok = true;
          for (const [key, val] of Object.entries(f.eq)) {
            const F = FIELDS[key];
            let v;
            if (key === 'miss') v = n === errShot ? playMiss(r) : null;
            else if (key === 'bodyBag') v = n === N && etype === 'winner' && r.ending?.bodyBag ? 'yes' : null;
            else v = F.get(s, n);
            const hit = key === 'miss' && val === 'wide' ? v === 'wide_left' || v === 'wide_right' : v === val;
            if (!hit) {
              ok = false;
              if (v == null && !F.unsetIsNo && F.trust === 'tagged') untagged[key] = (untagged[key] ?? 0) + 1;
            }
          }
          if (ok) items.push({ rm, entry, shot: n });
        });
        // A violation or serve fault with no recorded shot to hang it on: show the rally itself.
        if (f.outcome === 'error' && errShot && errShot > shots.length && !Object.keys(f.eq).length && !f.shotNums && whoMatches(f.who, r.ending?.player, m, ctx)) items.push({ rm, entry, shot: 0 });
      }
    });
  }
  const scopeLabel = game != null ? `game ${game + 1}` : sc.kind === 'match' ? 'this match' : 'all games';
  return { items, untagged, scopeLabel, trustNote: (key) => TRUST_NOTE[FIELDS[key]?.trust] ?? '' };
}
