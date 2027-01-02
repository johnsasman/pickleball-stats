import { sampleBackend, driveBackend, driveAuth } from './backend.js';
import { saveQueue } from './saves.js';
import { CONDITIONS, videoFacts, findCity, weatherFor, weatherText } from './weather.js';
import { gameReportPdf, longestRally, longestRallyNote } from './report.js';
import { insertHitAt, moveHit, markTouch, restoreTouch, setTouchAside, firstServingTeam, replayMatch, validateMatch, validateRally, computeStats, playerPages, pairKey, MISS_LOCATIONS, MISS_ENDINGS, LOSING_ENDINGS, ENDING_TYPES, winnerSideFromLastGoodShot, teamOfShot, drillItems, matchProgression, PROG_SERVE, PROG_RETURN, PROG_LABEL, PROG_STATS, typesForShot, contactOf, parseQuery, runQuery, FIELDS, mergeMap, applyMerges, matchesWithBoth, mergeRecords, shotSpeeds, SPEED_KINDS, SPEED_LABEL, closeCalls, hasLandings, shotMap, hasSpots, MAP_KINDS, MAP_ZONES, mapZone, everyRally, isChecked, checkedCount, nextUnchecked, checkedConflicts, cutOff, insertHit, dropHit, setWinnerSide, serveProblem, serveView, breaksNextServe, creditTeam, syncEnding, endingProblem, pickEnding, pickLastGoodShot, lastWasMiss, lastWasWinner, dropAfter, credit, nextServeFits } from './engine/index.js';

{
const view = document.getElementById('view');
const DB = { owner: null, players: new Map(), merged: [], matches: [], pending: [], courts: [], rm: new Map(), sample: false, backend: null, error: null };
const ui = { game: null, playerFilter: { partner: '', opponent: '', setting: '' }, matchFilter: {} };

// ---------- helpers ----------
const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const nm = (pid) => esc(DB.players.get(pid)?.name ?? pid);
const plink = (pid) => `<a href="#player-${esc(pid)}">${nm(pid)}</a>`;
const other = (t) => (t === 'A' ? 'B' : 'A');
// Engine messages name players by id (P0004) and teams by letter: show names instead.
const namedMsg = (msg, m) => String(msg)
  .replace(/\b[A-Z]\d{3,}\b/g, (id) => DB.players.get(id)?.name ?? id)
  .replace(/\bteam ([AB])\b/g, (_, t) => `the ${t === (m.cameraSide ?? 'A') ? 'camera-side' : 'far-side'} team`);
const teamOf = (m, pid) => (m.teams.A.includes(pid) ? 'A' : m.teams.B.includes(pid) ? 'B' : null);
const mt1 = (sec) => `${Math.floor(sec / 60)}:${(Math.floor((sec % 60) * 10 + 1e-6) / 10).toFixed(1).padStart(4, '0')}`; // with tenths, to tell quick hits apart
const mt = (sec) => `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, '0')}`;
const pct = (r) => (!r || r.value == null ? '<span class="dim">–</span>' : `${Math.round(r.value * 100)}%`);
const pctOf = (a, b) => (b ? `${Math.round((a / b) * 100)}%` : '<span class="dim">–</span>');
const photo = (pid, cls = '') => { const p = DB.players.get(pid); return p?.photo ? `<img class="av ${cls}" src="${esc(p.photo)}" alt="">` : `<span class="av ${cls} none">${esc((p?.firstName?.[0] ?? p?.name?.[0] ?? '?') + (p?.lastName?.[0] ?? ''))}</span>`; };
const fmtDate = (m) => new Date(`${m.date}T12:00:00`).toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric', year: 'numeric' });
const fmtDay = (iso) => (iso ? new Date(`${iso}T12:00:00`).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }) : '');
const fmtShort = (iso) => (iso ? new Date(`${iso}T12:00:00`).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' }) : '');
const fmtTime = (hhmm) => { if (!hhmm) return ''; const [h, mi] = hhmm.split(':').map(Number); return `${((h + 11) % 12) + 1}:${String(mi).padStart(2, '0')} ${h < 12 ? 'AM' : 'PM'}`; };
const where = (m) => [m.venue?.court, [m.venue?.city, m.venue?.state].filter(Boolean).join(', ')].filter(Boolean).map(esc).join(' · ');
const setting = (m) => (m.venue?.setting === 'indoor' ? 'Indoor' : m.venue?.setting === 'outdoor' ? 'Outdoor' : '');
const per = (x, games) => (games ? (x / games).toFixed(1) : '–');
const ENDING = { winner: 'Winner', error: 'Error', serve_fault: 'Serve fault', kitchen_violation: 'Kitchen violation', two_bounce_violation: 'Two-bounce violation', other_violation: 'Violation', replay: 'Replay (do-over)' };
const LOC = { net: 'net', short: 'short', wide_left: 'wide left', wide_right: 'wide right', long: 'long' };
const CAT = { serve: 'Serve', return: 'Return', third_drop: '3rd Shot Drop', third_drive: '3rd Shot Drive', third_lob: '3rd Shot Lob', third_untyped: '3rd Shot (untyped)', drive: 'Drive', drop: 'Drop', dink: 'Dink', speedup: 'Speed-up', counter: 'Counter', kdrop: 'Kitchen Drop', kdrive: 'Kitchen Drive', lob: 'Lob', smash: 'Overhand', reset: 'Reset', other: 'Other shots' };
const matchWinner = (rm) => (rm.gamesWon.A > rm.gamesWon.B ? 'A' : rm.gamesWon.B > rm.gamesWon.A ? 'B' : null);
// Display order everywhere: the team that served first is listed first (left), and scores follow the same order.
// The data keeps A = camera-side team; only what's shown is reordered.
const teamOrder = (m) => { const t = firstServingTeam(m); return [t, other(t)]; };
const spot = (m, pid) => (teamOf(m, pid) === teamOrder(m)[0] ? 'A' : 'B'); // color by place: first team purple, second gold
const teamNames = (m, t) => m.teams[t].map(plink).join(' &amp; ');
const scoresFor = (rm, t) => rm.games.map((g) => `${g.finalScore[t]}–${g.finalScore[other(t)]}`).join(', ');
const table = (head, rows, cls = '') => `<div class="scroll"><table class="${cls}"><thead><tr>${head.map((h) => `<th${h.n ? ' class="n"' : ''}>${h.t ?? h}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
const N = (t) => ({ t, n: true });
const tr = (cells, attrs = '') => `<tr ${attrs}>${cells.map((c) => (typeof c === 'object' && c !== null && 'n' in c ? `<td class="n">${c.v}</td>` : `<td>${c}</td>`)).join('')}</tr>`;
const n = (v) => ({ v, n: true });

// ---------- data ----------
// Older player records only have "name"; split it so first/last are always there, and keep name in step.
function withNames(p) {
  if (p.firstName == null) { const [f, ...l] = String(p.name ?? '').trim().split(/\s+/); p.firstName = f ?? ''; p.lastName = l.join(' '); }
  p.name = [p.firstName, p.lastName].filter(Boolean).join(' ') || p.name || p.id;
  return p;
}
// Before a court list exists, start one from the venues of saved matches.
function seedCourts() {
  const seen = new Map();
  for (const m of [...DB.matches, ...DB.pending]) {
    const v = m.venue;
    if (v?.court && !seen.has(v.court)) seen.set(v.court, { id: nextId('C', [...seen.values()].map((c) => c.id)), name: v.court, city: v.city ?? '', state: v.state ?? '', setting: v.setting ?? 'outdoor' });
  }
  return [...seen.values()];
}
// Every player record, as saved to the player file.
const playerFile = () => [...DB.players.values(), ...DB.merged];
const playerIds = () => playerFile().map((p) => p.id);
async function load() {
  DB.error = null;
  DB.backend = driveAuth.hasToken() ? driveBackend() : sampleBackend();
  const d = await DB.backend.loadAll();
  DB.sample = d.sample;
  DB.players = new Map(d.players.filter((p) => !p.mergedInto).map((p) => [p.id, withNames(p)]));
  DB.merged = d.players.filter((p) => p.mergedInto); // duplicates merged into someone else: hidden, but their ids still count
  const map = mergeMap(DB.merged);
  DB.owner = map.get(d.owner) ?? d.owner;
  DB.pending = d.pending.map((m) => applyMerges(m, map));
  DB.inbox = d.inbox ?? [];
  DB.matches = d.matches.map((m) => applyMerges(m, map)).sort((a, b) => (`${a.date} ${a.startTime ?? ''}` < `${b.date} ${b.startTime ?? ''}` ? 1 : -1));
  DB.courts = d.courts ?? seedCourts();
  DB.deleted = d.deleted ?? [];
  DB.model = d.model ?? null;
  DB.rm = new Map();
  for (const m of DB.matches) {
    const rm = replayMatch(m);
    rm.issues = validateMatch(rm);
    DB.rm.set(m.id, rm);
  }
}
// Google's sign-in lasts about an hour, so a page that stays open loses it. The loaded data and any unsaved changes
// stay in the page then, and reconnecting carries on from there.
const saves = saveQueue(() => renderHeader());
const conn = { busy: false, error: null, note: null };
const fill = (el, html) => { if (el._html !== html) { el._html = html; el.innerHTML = html; } }; // redraw only on a change, so a tap isn't lost
function renderHeader() {
  const live = DB.backend?.kind === 'drive';
  const on = driveAuth.hasToken();
  const btn = (name) => `<button class="hbtn gold" data-conn="in"${conn.busy ? ' disabled' : ''}>${conn.busy ? 'Connecting…' : `${name} Google Drive`}</button>`;
  fill(document.getElementById('dataNote'), live && on ? 'Your Google Drive <button class="hbtn" data-conn="out">Sign out</button>'
    : live ? `Drive disconnected ${btn('Reconnect')}`
      : `${DB.sample ? 'Sample data · ' : ''}${btn(driveAuth.wasConnected() ? 'Reconnect' : 'Connect')}`);
  const unsaved = saves.size > 0;
  let bar = '';
  if (live && !on) bar = `${conn.error ? `Not connected: ${esc(conn.error.replace(/\.?$/, "."))} ` : 'Your Google sign-in ran out. '}${unsaved ? 'Your latest changes are not saved yet. Keep this page open and reconnect to save them.' : 'Reconnect to keep saving changes and playing videos.'} ${btn('Reconnect')}`;
  else if (live && saves.error) bar = `Your latest changes are not saved to Drive yet: ${esc(saves.error.message)} <button class="hbtn gold" data-conn="retry">Try again</button>`;
  else if (live && conn.note) bar = esc(conn.note);
  const el = document.getElementById('saveBar');
  el.hidden = !bar;
  fill(el, bar);
  if (!on && driveAuth.wasConnected()) driveAuth.prepare(); // ready before the tap, or a phone may block the sign-in window
}
async function connectDrive() {
  if (conn.busy) return;
  if (DB.backend?.kind === 'drive') { await reconnect(); return; }
  view.innerHTML = '<div class="band wrap empty">Opening Google sign-in…</div>';
  try {
    await driveAuth.signIn();
    view.innerHTML = '<div class="band wrap empty">Loading your matches from Google Drive…</div>';
    await load();
  } catch (e) {
    DB.error = e.message;
    if (!DB.backend || DB.backend.kind === 'drive') { DB.backend = sampleBackend(); await load().catch(() => {}); DB.error = e.message; }
  }
  renderHeader();
  route();
}
// Sign in again without reloading anything: the page stays as it is, and the waiting changes are saved.
async function reconnect() {
  Object.assign(conn, { busy: true, error: null, note: null });
  renderHeader();
  try { await driveAuth.signIn(); } catch (e) { conn.error = e.message; }
  conn.busy = false;
  if (driveAuth.hasToken()) {
    conn.error = null;
    const had = saves.size > 0;
    await saves.retry();
    if (!saves.size) {
      conn.note = had ? 'Reconnected. Your changes are saved to Google Drive.' : 'Reconnected to Google Drive.';
      setTimeout(() => { conn.note = null; renderHeader(); }, 5000);
    }
    for (const [id, d] of DB.tracks) if (!d) DB.tracks.delete(id); // may have failed only for want of a sign-in
    const v = document.querySelector('video#vid');
    if (v?.error) { const t = v.currentTime; v.load(); v.currentTime = t; }
  }
  renderHeader();
}
async function signOut() {
  await saves.retry();
  if (saves.size) { renderHeader(); return; } // the bar says what isn't saved
  driveAuth.signOut();
  await load();
  renderHeader();
  location.hash = '#latest';
  route();
}
document.addEventListener('click', (ev) => {
  const act = ev.target.dataset?.conn;
  if (act === 'in') connectDrive();
  else if (act === 'out') signOut();
  else if (act === 'retry') saves.retry();
});
setInterval(renderHeader, 15_000); // notices when the sign-in runs out
document.addEventListener('visibilitychange', renderHeader);
window.addEventListener('beforeunload', (ev) => { if (saves.size) ev.preventDefault(); });
// Save one file. On Drive a save that fails waits in the queue; in sample mode there is nothing to wait for, so undo it.
function persist(key, save, undo) {
  if (DB.backend.kind === 'drive') return saves.put(key, save);
  return save().catch((e) => { DB.error = `Not saved: ${e.message}`; undo?.(); route(); });
}
const saveMatch = (m) => persist(`match ${m.id}`, () => DB.backend.saveCorrection(m));
const savePlayerFile = (undo) => persist('players', () => DB.backend.savePlayers(playerFile()), undo);
const saveSetups = () => persist('setups', () => DB.backend.savePending(DB.pending));
const saveCourtList = () => persist('courts', () => DB.backend.saveCourts(DB.courts));

// ---------- first run ----------
function ownerView() {
  const players = [...DB.players.values()];
  return `<div class="band board"><div class="wrap"><h1>Welcome</h1><p class="meta" style="margin-top:8px">Your Google Drive is connected. One question first: which player are you? Results and the match list are shown from your side.</p></div></div>
  <div class="band"><div class="wrap form">
    ${players.length ? `<div class="row"><label>Pick yourself<select id="ownerPick"><option value="">Choose</option>${players.map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join('')}</select></label></div><p>Not in the list? Add yourself below.</p>` : ''}
    <div class="row"><label>Your name<input id="ownerName" autocomplete="name"></label>
    <label>Hand<select id="ownerHand"><option value="right">Right</option><option value="left">Left</option></select></label></div>
    <p><button class="primary" id="ownerSave">Continue</button></p></div></div>`;
}
async function saveOwner() {
  const pick = document.getElementById('ownerPick')?.value;
  let id = pick;
  if (!id) {
    const name = document.getElementById('ownerName').value.trim();
    if (!name) return;
    const ids = playerIds();
    const max = Math.max(0, ...ids.map((x) => Number(String(x).slice(1)) || 0));
    id = `P${String(max + 1).padStart(4, '0')}`;
    DB.players.set(id, { id, name, nicknames: [], hand: document.getElementById('ownerHand').value, dateAdded: todayIso(), active: true });
    await DB.backend.savePlayers(playerFile());
  }
  DB.owner = id;
  await DB.backend.saveConfig({ ownerId: id });
  route();
}

// ---------- match view ----------
// The match video, played inside the app (streamed from Drive through sw.js), else a link to it in Drive.
// ---------- video player: skip, speed, frame step, big mode, and an overlay that names (and edits) the shot playing ----------
ui.rate = 1; ui.ovOn = true; ui.bigVid = false; ui.ovEdit = null; ui.zoom = { z: 1, tx: 0, ty: 0 };
ui.mag = false; ui.magAt = null;   // magnifying glass: on/off, and the point it looks at (fractions of the video frame)
ui.trace = (() => { try { return localStorage.getItem('pbs-trace') === '1'; } catch { return false; } })();  // ball tracer
ui.skipDead = (() => { try { return localStorage.getItem('pbs-skipdead') === '1'; } catch { return false; } })();
const PAD_BEFORE = 1.5; const PAD_AFTER = 2;   // breathing room kept around each rally when skipping dead time
const RATES = [0.25, 0.5, 0.75, 1];
function vplayer(m, videoHtml) {
  const b = (vc, label, title, on) => `<button class="vbtn${on ? ' on' : ''}" data-vc="${vc}" title="${title}"${on != null ? ` aria-pressed="${!!on}"` : ''}>${label}</button>`;
  return `<div class="vwrap${ui.bigVid ? ' big' : ''}" data-mid="${esc(m.id)}"><div class="vstage${ui.mag ? ' mag' : ''}">${videoHtml}<div class="vov" id="vov"></div><div class="vzl" id="vzl" hidden></div><canvas class="vtrace" id="vtrace" hidden></canvas><i class="vring" id="vring" hidden></i><canvas class="vlens" id="vlens" hidden></canvas></div>
    <div class="vscrubrow" id="vscrubrow"${ownControls() ? '' : ' hidden'}><input type="range" class="vscrub" id="vscrub" min="0" max="1000" value="0" aria-label="Video position"><span class="vtime num" id="vtime"></span></div>
    <div class="vctl">${b('play', '▶︎ / ❚❚', 'Play or pause (space; on a phone you can also tap the video)')}${ui.bigVid ? playAllBtn('vbtn') : ''}${b('back', '↺ 5s', 'Back 5 seconds (← key)')}${b('fwd', '5s ↻', 'Ahead 5 seconds (→ key)')}${b('fb', '◂ frame', 'Back one frame (, key)')}${b('ff', 'frame ▸', 'Ahead one frame (. key)')}
      <span class="vsp"><i class="vgl">Speed</i>${RATES.map((r) => b(`rate:${r}`, `${r}×`, `Play at ${r}× speed`, ui.rate === r)).join('')}</span>
      <span class="vsp"><i class="vgl">Zoom</i>${[1, 2, 3].map((z) => b(`zoom:${z}`, `${z}×`, z === 1 ? 'No zoom' : `Zoom ${z}× (drag to move; pinch or scroll wheel also zooms)`, Math.round(ui.zoom.z * 10) === z * 10)).join('')}</span>
      ${b('mag', 'Magnify', touchScreen() ? 'Magnifying glass: drag a finger over the video to move it' : 'Magnifying glass: follows your mouse over the video (M key)', ui.mag)}
      ${b('trace', 'Tracer', 'Ball tracer: draws the ball\'s path after each hit, one colour per player (T key)', ui.trace)}
      ${ui.review?.draft ? '<button class="vbtn addhit" data-vc="addhit" title="Add a missed hit at the moment the video shows">+ Add hit here</button>' : ''}${ui.review ? '' : b('skip', 'Skip dead time', `Jump over the time between rallies, keeping ${PAD_BEFORE} s before each serve and ${PAD_AFTER} s after the last hit`, ui.skipDead)}
      ${b('info', 'Info', 'Show the shot details on the video; tap them to edit', ui.ovOn)}${b('big', ui.bigVid ? 'Exit big' : 'Big', ui.bigVid ? 'Back to the page (Esc)' : 'Fill the screen and keep the shot details')}</div></div>`;
}
const TYPE_SHORT = { drive: 'Dv', drop: 'Dp', kdrive: 'Kr', kdrop: 'Kd', lob: 'Lb', dink: 'Dk', speedup: 'SU', counter: 'Ct', smash: 'Ov', reset: 'RS' };
const TYPE_FULL = { drive: 'Drive', drop: 'Drop', kdrive: 'Kitchen drive', kdrop: 'Kitchen drop', lob: 'Lob', dink: 'Dink', speedup: 'Speed-up', counter: 'Counter', smash: 'Overhand', reset: 'Reset' };
const firstName = (pid) => esc(DB.players.get(pid)?.firstName || DB.players.get(pid)?.name?.split(' ')[0] || pid);
// Shots of one match in time order. On the review page the rally being reviewed shows (and edits) the unsaved draft.
function ovShots(mid) {
  const rm = DB.rm.get(mid);
  if (!rm) return [];
  const R = ui.review?.matchId === mid && ui.review.draft ? ui.review : null;
  const [rg, rr] = R ? R.queue[R.pos] ?? [] : [];
  const out = [];
  rm.games.forEach((gm, g) => gm.rallies.forEach(({ rally, derived }, r) => {
    const draft = R && g === rg && r === rr;
    const shots = draft ? R.draft.shots : rally.shots ?? [];
    shots.forEach((s, k) => { if (s.t != null) out.push({ g, r, k, t: Number(s.t), s, d: derived, draft, n: shots.length }); });
  }));
  return out.sort((a, b) => a.t - b.t);
}
function ovFind(list, now) {
  let cur = null;
  for (const it of list) { if (it.t <= now + 0.1) cur = it; else break; }
  if (!cur) return null;
  const last = cur.k === cur.n - 1;
  return now - cur.t > (last ? 2.5 : 4) ? null : cur;   // between rallies: show nothing
}
// Estimated speed off the paddle, only on shots whose flight the video showed clearly.
const mph = (s) => (s?.mph > 0 ? `~${s.mph} mph` : '');
function ovHtml(m, it) {
  const s = it.s; const n = it.k + 1; const d = it.d;
  const cv = n >= 2 ? contactOf(s, n) : null;
  const bits = [`Shot ${n}${n === 1 ? ' (serve)' : n === 2 ? ' (return)' : ''}`, s.hitter ? firstName(s.hitter) : '? hitter', s.wing ? (s.wing === 'forehand' ? 'FH' : 'BH') : '', s.courtSide ? (s.courtSide === 'left' ? 'LC' : 'RC') : '', s.type ? TYPE_SHORT[s.type] : '', cv === 'volley' ? 'V' : cv === 'bounce' ? 'B' : '', s.special === 'atp' ? 'A' : '', s.special === 'erne' ? 'E' : '', s.netCord ? 'N' : '', mph(s)].filter(Boolean);
  const head = `<span class="vh">G${d.gameIndex + 1} R${d.rallyIndex + 1} · ${esc(d.scoreCall)}</span>`;
  const E = ui.ovEdit;
  if (!E || E.mid !== m.id) return `<button class="vlab" data-ov="open" title="Tap to pause and edit this shot">${head}<span>${bits.join(' · ')}</span><span class="ved">✎</span></button>`;
  const team = m.teams[teamOfShot(n, d.servingTeam)];
  const c = (attrs, label, on, title = '', cls = '') => `<button class="chip sm ${cls}" ${attrs} aria-pressed="${!!on}"${title ? ` title="${title}"` : ''}>${label}</button>`;
  const tg = (key, cur, a, b, la, lb) => `<button class="chip sm tg ${cur === a ? 'ta' : cur === b ? 'tb' : ''}" data-ov="cyc" data-key="${key}" data-a="${a}" data-b="${b}">${cur === a ? la : cur === b ? lb : '?'}</button>`;
  return `<div class="vedit">${head}<b>Shot ${n}</b>${it.draft ? ' <span class="vdim">(this rally\'s review, save it below)</span>' : ''}
    <span class="vnav"><button class="vbtn" data-ov="prev" title="Previous shot">◂ Shot</button><button class="vbtn" data-ov="next" title="Next shot">Shot ▸</button><button class="vbtn" data-ov="done">Done</button></span>
    <div class="vrow"><i>Hitter</i>${team.map((p) => c(`data-ov="hit" data-v="${esc(p)}"`, firstName(p), s.hitter === p, nm(p), `t${spot(m, p)}`)).join('')}</div>
    ${typesForShot(n).length ? `<div class="vrow"><i>Type</i>${typesForShot(n).map((t) => c(`data-ov="type" data-v="${t}"`, TYPE_SHORT[t], s.type === t, TYPE_FULL[t])).join('')}</div>` : ''}
    <div class="vrow"><i>Wing</i>${tg('wing', s.wing, 'forehand', 'backhand', 'F', 'B')}<i>Court</i>${tg('courtSide', s.courtSide, 'left', 'right', 'L', 'R')}${n >= 2 ? `<i>Bnce</i>${tg('contact', contactOf(s, n), 'bounce', 'volley', 'B', 'V')}` : ''}
      <i>Extra</i>${n >= 3 ? `${c('data-ov="special" data-v="atp"', 'A', s.special === 'atp', 'ATP')}${c('data-ov="special" data-v="erne"', 'E', s.special === 'erne', 'Erne')}` : ''}${c('data-ov="netcord"', 'N', !!s.netCord, 'Net cord')}</div></div>`;
}
function updateOverlay() {
  const w = document.querySelector('.vwrap'); const v = document.querySelector('video#vid'); const box = document.getElementById('vov');
  if (!w || !v || !box) return;
  const m = DB.rm.get(w.dataset.mid)?.match;
  if (!m || !ui.ovOn) { box.innerHTML = ''; box.hidden = true; return; }
  const list = ovShots(m.id);
  const E = ui.ovEdit?.mid === m.id ? ui.ovEdit : null;
  const it = E ? list.find((x) => x.g === E.g && x.r === E.r && x.k === E.k) : ovFind(list, v.currentTime);
  if (E && !it) ui.ovEdit = null;
  const html = it ? ovHtml(m, it) : '';
  if (box.dataset.html !== html) { box.innerHTML = html; box.dataset.html = html; }
  box.hidden = !html;
}
const ovSaveTimers = new Map();
function ovAct(btn) {
  const w = btn.closest('.vwrap'); const v = document.querySelector('video#vid');
  const m = DB.rm.get(w.dataset.mid)?.match;
  if (!m || !v) return;
  const act = btn.dataset.ov;
  const list = ovShots(m.id);
  if (act === 'open') {
    const it = ovFind(list, v.currentTime);
    if (!it) return;
    v.pause(); ui.ovEdit = { mid: m.id, g: it.g, r: it.r, k: it.k }; updateOverlay(); return;
  }
  const E = ui.ovEdit;
  if (!E) return;
  const idx = list.findIndex((x) => x.g === E.g && x.r === E.r && x.k === E.k);
  if (act === 'done') { ui.ovEdit = null; updateOverlay(); return; }
  if (act === 'prev' || act === 'next') {
    const it = list[idx + (act === 'prev' ? -1 : 1)];
    if (it) { ui.ovEdit = { mid: m.id, g: it.g, r: it.r, k: it.k }; v.currentTime = Math.max(0, it.t - 0.3); }
    updateOverlay(); return;
  }
  const it = list[idx];
  if (!it) return;
  const s = it.s; const n = it.k + 1; const val = btn.dataset.v;
  if (act === 'hit') {
    s.hitter = val;
    const e = DB.rm.get(m.id).games[it.g]?.rallies[it.r];
    if (e) syncEnding(it.draft ? ui.review.draft : e.rally, m, e.derived); // the shot that ended the rally names who is credited
  } else if (act === 'type') s.type = s.type === val ? null : val;
  else if (act === 'cyc') {
    const { key, a, b } = btn.dataset;
    const cur = key === 'contact' ? contactOf(s, n) : s[key];
    s[key] = cur === a ? b : cur === b ? null : a;
  } else if (act === 'special') { if (s.special === val) delete s.special; else s.special = val; }
  else if (act === 'netcord') { if (s.netCord) delete s.netCord; else s.netCord = true; }
  if (!it.draft) {
    // Outside the review draft the fix is saved straight away (to Drive a moment later, so quick taps make one save).
    const rally = m.games[it.g].rallies[it.r];
    rally.review = { ...(rally.review || {}), edited: true };
    m.edited = true;
    refresh(m);
    clearTimeout(ovSaveTimers.get(m.id));
    ovSaveTimers.set(m.id, setTimeout(() => saveMatch(m), 1500));
  }
  route();
}
function vctl(btn) {
  const v = document.querySelector('video#vid');
  const c = btn.dataset.vc;
  if (c === 'addhit') { addHitHere(v); return; }
  if (c === 'info') { ui.ovOn = !ui.ovOn; if (!ui.ovOn) ui.ovEdit = null; route(); return; }
  if (c === 'big') { ui.bigVid = !ui.bigVid; route(); return; }
  if (c === 'mag') { toggleMag(); return; }
  if (c === 'trace') { toggleTrace(); return; }
  if (c === 'skip') { ui.skipDead = !ui.skipDead; try { localStorage.setItem('pbs-skipdead', ui.skipDead ? '1' : '0'); } catch {} route(); return; }
  if (c.startsWith('zoom:')) { const z = Number(c.slice(5)); const st = btn.closest('.vwrap')?.querySelector('.vstage'); setZoom(z, st ? st.clientWidth / 2 : 0, st ? st.clientHeight / 2 : 0, true); route(); return; }
  if (c === 'play' && v?.tagName === 'VIDEO') { if (v.paused) v.play().catch(() => {}); else v.pause(); return; }
  if (c.startsWith('rate:')) { ui.rate = Number(c.slice(5)); if (v?.tagName === 'VIDEO') { v.playbackRate = ui.rate; v.defaultPlaybackRate = ui.rate; } route(); return; }
  if (v?.tagName !== 'VIDEO') return;
  vstep(v, c);
}
// Rally windows with breathing room, in time order, for skipping dead time.
function rallyWindows(mid) {
  const rm = DB.rm.get(mid);
  if (!rm) return [];
  const w = [];
  for (const gm of rm.games) for (const { rally: r } of gm.rallies) {
    const ts = (r.shots ?? []).map((x) => Number(x.t)).filter(Number.isFinite);
    const a = Number.isFinite(Number(r.tStart)) && r.tStart != null ? Number(r.tStart) : ts[0];
    const z = Math.max(...ts, Number.isFinite(Number(r.tEnd)) && r.tEnd != null ? Number(r.tEnd) : -Infinity);
    if (Number.isFinite(a) && Number.isFinite(z)) w.push([a - PAD_BEFORE, z + PAD_AFTER]);
  }
  return w.sort((p, q) => p[0] - q[0]);
}
function skipDeadTime(v) {
  if (!ui.skipDead || ui.review || v.paused || v.seeking) return;
  const mid = v.closest('.vwrap')?.dataset.mid;
  const now = v.currentTime;
  const w = rallyWindows(mid);
  if (!w.length || w.some(([a, z]) => now >= a && now < z)) return;
  const next = w.find(([a]) => a > now);
  if (next) v.currentTime = next[0];
}
// Zoom: the video is scaled inside its frame; drag (or one finger) moves it, the wheel or a pinch zooms around that point.
// On touch screens (iPhone) the built-in controls put a big play button and ±10 s icons over a paused video and dim it,
// so there the video has no built-in controls: our buttons, the slider and a tap on the video run it instead.
const touchScreen = () => window.matchMedia?.('(pointer: coarse)').matches;
const ownControls = () => ui.zoom.z > 1 || ui.mag || touchScreen();
const clock = (t) => { t = Math.max(0, Math.floor(t || 0)); const h = Math.floor(t / 3600); const m = Math.floor((t % 3600) / 60); const x = String(t % 60).padStart(2, '0'); return h ? `${h}:${String(m).padStart(2, '0')}:${x}` : `${m}:${x}`; };
function syncScrub(v) {
  const sc = document.getElementById('vscrub'); const tl = document.getElementById('vtime');
  if (sc && v?.duration) sc.value = String(Math.round((v.currentTime / v.duration) * 1000));
  if (tl && v) tl.textContent = `${clock(v.currentTime)} / ${clock(v.duration)}`;
}
function applyZoom() {
  const v = document.querySelector('video#vid'); const st = v?.closest('.vstage');
  if (!v || !st || v.tagName !== 'VIDEO') return;
  const { z, tx, ty } = ui.zoom;
  v.style.transformOrigin = '0 0';
  v.style.transform = z > 1 ? `translate(${tx}px, ${ty}px) scale(${z})` : '';
  // Native controls would be scaled out of view, so while zoomed our own buttons and the slider take over.
  if (ownControls()) v.removeAttribute('controls'); else v.setAttribute('controls', '');
  st.classList.toggle('zoomed', z > 1);
  const row = document.getElementById('vscrubrow'); if (row) row.hidden = !ownControls();
  syncScrub(v);
  const zl = document.getElementById('vzl'); if (zl) { zl.hidden = z <= 1; zl.textContent = `${z.toFixed(1)}×`; }
  if (ui.mag || ui.trace) { watchFrames(v); drawFrame(); }
}
// Magnifying glass: a round lens beside the pointer showing the video under it, enlarged, while it plays or is paused.
// With a mouse it follows the pointer. On a phone it stays where the finger left it, and a small ring marks the spot.
const MAG = 3;
function toggleMag() {
  ui.mag = !ui.mag;
  ui.magAt = ui.mag && touchScreen() ? { u: 0.5, v: 0.5 } : null;
  route();
}
function moveMag(ev, st) {
  const r = st.getBoundingClientRect();
  const c = (x) => Math.min(1, Math.max(0, x));
  ui.magAt = { u: c((ev.clientX - r.left) / r.width), v: c((ev.clientY - r.top) / r.height), touch: ev.pointerType !== 'mouse' };
  drawMag();
}
function drawMag() {
  const lens = document.getElementById('vlens'); const ring = document.getElementById('vring');
  const v = document.querySelector('video#vid'); const st = lens?.closest('.vstage');
  if (!lens || !st) return;
  const P = ui.magAt;
  const show = ui.mag && !!P && v?.videoWidth > 0 && v.readyState >= 2;
  lens.hidden = !show; ring.hidden = !show || P.touch === false;
  if (!show) return;
  const W = st.clientWidth; const H = st.clientHeight;
  const D = Math.round(Math.min(240, Math.max(120, H * 0.42)));
  const x = P.u * W; const y = P.v * H; const gap = 24;
  // Beside the point, never over it; on the left when there's no room on the right.
  const left = x + gap + D <= W ? x + gap : Math.max(0, x - gap - D);
  lens.style.width = lens.style.height = `${D}px`;
  lens.style.left = `${left}px`; lens.style.top = `${Math.min(H - D, Math.max(0, y - D * 0.8))}px`;
  ring.style.left = `${x}px`; ring.style.top = `${y}px`;
  // Where the picture sits on screen, after zoom and any black bars.
  const sr = st.getBoundingClientRect(); const r = v.getBoundingClientRect();
  const k = Math.min(r.width / v.videoWidth, r.height / v.videoHeight);
  const px = r.left - sr.left + (r.width - v.videoWidth * k) / 2; const py = r.top - sr.top + (r.height - v.videoHeight * k) / 2;
  const dpr = window.devicePixelRatio || 1; const N = Math.round(D * dpr);
  if (lens.width !== N) { lens.width = N; lens.height = N; }
  const g = lens.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = '#000'; g.fillRect(0, 0, D, D);
  g.drawImage(v, D / 2 - (x - px) * MAG, D / 2 - (y - py) * MAG, v.videoWidth * k * MAG, v.videoHeight * k * MAG);
  const tr = document.getElementById('vtrace');
  if (tr && !tr.hidden && tr.width) g.drawImage(tr, D / 2 - x * MAG, D / 2 - y * MAG, W * MAG, H * MAG);
}
// Ball tracer: the ball's path since the last hit (saved by processing in Data/tracks/<id>.json), drawn over the video as
// a line with an arrowhead and a ring on the ball, one colour per player (the hitter). It starts again at each hit.
const TRACE_COLORS = ['#FDB927', '#ff7a45', '#3fd0c9', '#c9a8ff'];  // near team (A) gold, orange; far team (B) teal, lilac
const TRACE_TAIL = 0.25;  // seconds the last point stays after the path ends
DB.tracks = new Map();    // match id -> { shots } | null (none saved) | 'loading'
function toggleTrace() {
  ui.trace = !ui.trace;
  try { localStorage.setItem('pbs-trace', ui.trace ? '1' : '0'); } catch { /* storage unavailable */ }
  route();
}
function tracksFor(mid) {
  if (!DB.tracks.has(mid)) {
    DB.tracks.set(mid, 'loading');
    const m = DB.rm.get(mid)?.match;
    Promise.resolve(m && DB.backend.tracks ? DB.backend.tracks(m) : null).catch(() => null)
      .then((d) => { DB.tracks.set(mid, d?.shots?.length ? d : null); route(); });
  }
  const d = DB.tracks.get(mid);
  return d === 'loading' ? undefined : d;
}
function traceColor(m, it) {
  const pid = it?.s?.hitter;
  const tm = pid ? teamOf(m, pid) : null;
  if (!tm) return '#ffffff';
  return TRACE_COLORS[(tm === 'B' ? 2 : 0) + Math.max(0, m.teams[tm].indexOf(pid))];
}
function drawTrace() {
  const cv = document.getElementById('vtrace'); const v = document.querySelector('video#vid');
  const w = cv?.closest('.vwrap'); const st = cv?.closest('.vstage');
  if (!cv || !st) return;
  const mid = w?.dataset.mid; const m = DB.rm.get(mid)?.match;
  const d = ui.trace && m && v?.tagName === 'VIDEO' && v.videoWidth > 0 ? tracksFor(mid) : null;
  const W = st.clientWidth; const H = st.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  const now = v?.currentTime ?? 0;
  // The shot playing: the last saved path that started before now and hasn't ended (plus a short tail).
  let seg = null;
  if (d) for (const sh of d.shots) { if (sh[0] > now) break; if (sh[1].length && now <= sh[0] + sh[1][sh[1].length - 1][0] / 1000 + TRACE_TAIL) seg = sh; }
  cv.hidden = !d;
  if (!d) return;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  if (!seg) return;
  const sr = st.getBoundingClientRect(); const r = v.getBoundingClientRect();
  const k = Math.min(r.width / v.videoWidth, r.height / v.videoHeight);
  const pw = v.videoWidth * k; const ph = v.videoHeight * k;
  const px = r.left - sr.left + (r.width - pw) / 2; const py = r.top - sr.top + (r.height - ph) / 2;
  const ms = (now - seg[0]) * 1000;
  const pts = seg[1].filter((p) => p[0] <= ms + 20).map((p) => [px + (p[1] / 10000) * pw, py + (p[2] / 10000) * ph]);
  if (!pts.length) return;
  const list = ovShots(mid); let it = null;
  for (const x of list) { if (Math.abs(x.t - seg[0]) < 0.25) { it = x; break; } }
  const col = traceColor(m, it);
  const lw = Math.max(2, Math.min(5, pw / 300));
  g.lineCap = 'round'; g.lineJoin = 'round';
  g.beginPath(); pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
  g.strokeStyle = 'rgba(0,0,0,.55)'; g.lineWidth = lw + 2.5; g.stroke();
  g.strokeStyle = col; g.lineWidth = lw; g.stroke();
  const [x1, y1] = pts[pts.length - 1];
  const [x0, y0] = pts[Math.max(0, pts.length - 4)];
  const a = Math.atan2(y1 - y0, x1 - x0); const L = lw * 4;
  if (pts.length > 1 && Math.hypot(x1 - x0, y1 - y0) > 2) {
    g.beginPath(); g.moveTo(x1, y1);
    g.lineTo(x1 - L * Math.cos(a - 0.45), y1 - L * Math.sin(a - 0.45)); g.lineTo(x1 - L * Math.cos(a + 0.45), y1 - L * Math.sin(a + 0.45)); g.closePath();
    g.fillStyle = col; g.fill();
  }
  g.beginPath(); g.arc(x1, y1, Math.max(8, pw / 90), 0, Math.PI * 2);
  g.strokeStyle = col; g.lineWidth = Math.max(1.5, lw * 0.6); g.stroke();
}
function drawFrame() { drawTrace(); drawMag(); }
// Redraw the lens for every new video frame (playing, seeking or stepping) while the magnifier is on.
function watchFrames(v) {
  if (v.magWatch) return;
  v.magWatch = true;
  const next = (f) => (v.requestVideoFrameCallback ? v.requestVideoFrameCallback(f) : requestAnimationFrame(f));
  const tick = () => {
    if (!(ui.mag || ui.trace) || !v.isConnected) { v.magWatch = false; return; }
    drawFrame(); next(tick);
  };
  next(tick);
}
function setZoom(z, cx, cy, absolute) {
  const st = document.querySelector('.vstage');
  const W = st?.clientWidth ?? 0; const H = st?.clientHeight ?? 0;
  const Z = ui.zoom;
  const nz = Math.min(4, Math.max(1, absolute ? z : Z.z * z));
  // Keep the point under (cx, cy) fixed while zooming.
  let tx = cx - ((cx - Z.tx) / Z.z) * nz; let ty = cy - ((cy - Z.ty) / Z.z) * nz;
  tx = Math.min(0, Math.max(W - W * nz, tx)); ty = Math.min(0, Math.max(H - H * nz, ty));
  ui.zoom = nz <= 1.01 ? { z: 1, tx: 0, ty: 0 } : { z: nz, tx, ty };
  applyZoom();
}
function panZoom(dx, dy) {
  const st = document.querySelector('.vstage'); const Z = ui.zoom;
  if (!st || Z.z <= 1) return;
  const W = st.clientWidth; const H = st.clientHeight;
  Z.tx = Math.min(0, Math.max(W - W * Z.z, Z.tx + dx)); Z.ty = Math.min(0, Math.max(H - H * Z.z, Z.ty + dy));
  applyZoom();
}
function vstep(v, c) {
  // One frame: the notebook records the playback copy's frame rate; iPhone 60 fps video is the default.
  const fps = Number(DB.rm.get(v.closest('.vwrap')?.dataset.mid)?.match.video?.fps) || 60;
  const F = 1 / fps;
  if (c === 'back') v.currentTime = Math.max(0, v.currentTime - 5);
  else if (c === 'fwd') v.currentTime = Math.min(v.duration || Infinity, v.currentTime + 5);
  else if (c === 'fb' || c === 'ff') { v.pause(); v.currentTime = Math.max(0, v.currentTime + (c === 'fb' ? -F : F)); }
}
function videoBox(m, start, fallback) {
  const src = m.video?.url || DB.backend?.videoSrc?.(m);
  const t = start != null ? `#t=${Math.max(0, start - 1)}` : '';
  if (src) return vplayer(m, `<video id="vid" class="video" controls playsinline preload="metadata" src="${esc(src)}${t}"></video>`);
  const vlink = DB.backend?.videoLink(m);
  return `<div class="video" id="vid">${vlink ? `<a class="vlink" href="${esc(vlink)}" target="_blank" rel="noopener">Open the video in Google Drive</a>` : esc(fallback)}</div>`;
}
// The list behind one number on the match page, each item with a play button, next to the video.
function drillPanel(rm, g) {
  const D = ui.drill;
  const m = rm.match;
  const team = D.who.startsWith('team:') ? D.who.slice(5) : null;
  const items = drillItems(rm, D.key, team ? { team, filter: g == null ? null : (gi) => gi === g } : { pid: D.who, filter: g == null ? null : (gi) => gi === g });
  const whoName = team ? teamNames(m, team) : nm(D.who);
  const part = (D.label.split(' / ')[D.part] ?? D.label).replace(/^.*: /, '');
  const row = (it) => {
    const r = it.rally; const d = it.derived; const e = r.ending || {};
    const s = it.shot > 0 ? r.shots?.[it.shot - 1] : null;
    const what = it.shot > 0
      ? `Shot ${it.shot}${s?.hitter ? ` · ${nm(s.hitter)}` : ''}${s?.type ? ` · ${esc((TYPE_FULL[s.type] ?? s.type).toLowerCase())}` : ''}${s?.wing ? ` · ${s.wing === 'forehand' ? 'FH' : 'BH'}` : ''}`
      : `${r.shots?.length ?? 0} shots`;
    const end = `${ENDING[e.type] ?? '?'}${e.player ? ` · ${nm(e.player)}` : ''} · ${(() => { const T = m.teams[d.winnerTeam]; const f = T.map((q) => DB.players.get(q)?.firstName || ''); return (f[0] && f[1] && f[0] !== f[1] ? f.map(esc) : T.map(nm)).join(' & '); })()} won`;
    const t = it.t ?? r.tStart ?? 0;
    const lead = it.shot > 0 ? 1.5 : 1; // the label is where the video lands: just before the shot or the serve
    return `<div class="dr"><button class="jump" data-t="${Number(t)}" data-lead="${lead}" data-end="${clipEnd(r, it.shot, Number(t))}">▶ ${mt(Math.max(0, Number(t) - lead))}</button>
      <span class="num">G${d.gameIndex + 1} R${d.rallyIndex + 1} · ${esc(d.scoreCall)}</span><span>${what}</span><span class="dim">${end}</span>
      <a class="mini" href="#review-${esc(m.id)}-g${d.gameIndex + 1}-r${d.rallyIndex + 1}">Fix</a></div>`;
  };
  return `<section class="drill"><div class="drill-h"><h2>${esc(part)} · ${whoName} <span class="dim">(${items.length})</span></h2><span class="drill-b">${playAllBtn()}<button class="mini" data-drillclose="1">Close</button></span></div>
    <div class="drill-g"><div class="drill-list">${items.map(row).join('') || '<p class="dim">Nothing to show.</p>'}</div>
    <div class="drill-v">${videoBox(m, items.length ? Number(items[0].t ?? items[0].rally.tStart ?? 0) - (items[0].shot > 0 ? 0.5 : 0) : null, 'Video plays here once this match comes from your Google Drive. Pick an item to jump to its moment.')}</div></div></section>`;
}
// Close calls: every ball that landed near a line, in or out, next to the video. "Bounce" stops on the frame where it lands,
// with the magnifier on the spot, to step frame by frame from there.
const CLOSE_FT = [[0.5, '6 in'], [1, '1 ft'], [2, '2 ft']];
ui.closeFt = 1;
function closePanel(rm, g) {
  const m = rm.match;
  const items = closeCalls(rm, ui.closeFt, g == null ? null : (gi) => gi === g);
  const dist = (ft) => (Math.abs(ft) < 0.96 ? `${Math.max(1, Math.round(Math.abs(ft) * 12))} in` : `${Math.abs(ft).toFixed(1)} ft`);
  const row = (it) => {
    const { rally: r, derived: d, land } = it; const e = r.ending || {}; const s = r.shots[it.shot - 1];
    const t = Number(land.t); const lead = 1.5;
    const what = `${it.shot === 1 ? 'Serve' : it.shot === 2 ? 'Return' : TYPE_FULL[s.type] ?? `Shot ${it.shot}`}${s.hitter ? ` · ${nm(s.hitter)}` : ''}`;
    const end = it.last ? `Ended the rally: ${(ENDING[e.type] ?? '?').toLowerCase()}${e.player ? ` · ${nm(e.player)}` : ''}${e.missLocation ? ` · ${LOC[e.missLocation]}` : ''}` : 'Played on';
    return `<div class="dr clc"><button class="jump" data-t="${t}" data-lead="${lead}" data-end="${t + 1.5}">▶ ${mt(Math.max(0, t - lead))}</button>
      <button class="mini" data-bounce="${t}" data-u="${Number(land.u)}" data-v="${Number(land.v)}" title="Stop where the ball lands, with the magnifier on the spot">Bounce</button>
      <span><b>${it.off > 0 ? 'Out' : 'In'} by about ${dist(it.off)}</b>, ${it.line}${land.by === 'flight' ? ' <span class="dim">(rough: the bounce wasn\'t seen)</span>' : ''}<br><span class="dim">G${d.gameIndex + 1} R${d.rallyIndex + 1} · ${esc(d.scoreCall)} · ${what} · ${end}</span></span>
      <a class="mini" href="#review-${esc(m.id)}-g${d.gameIndex + 1}-r${d.rallyIndex + 1}">Fix</a></div>`;
  };
  const none = hasLandings(rm) ? 'No balls landed this close to a line.' : 'This match was processed before the app saved where balls land. Use Process again at the top of the page to get its close calls.';
  return `<section class="drill"><div class="drill-h"><h2>Close calls <span class="dim">(${items.length})</span></h2><span class="drill-b">${items.length ? playAllBtn() : ''}<button class="mini" data-drillclose="1">Close</button></span></div>
    <div class="clc-top"><span class="seg" role="group" aria-label="Distance from a line">${CLOSE_FT.map(([ft, l]) => `<button data-closeft="${ft}" aria-pressed="${ui.closeFt === ft}">Within ${l}</button>`).join('')}</span>
    <p class="dim">In and out are the app's estimate, usually good to about a foot, so you make the call. It doesn't find every bounce, mainly the last ball of a rally.</p></div>
    <div class="drill-g"><div class="drill-list">${items.map(row).join('') || `<p class="dim">${none}</p>`}</div>
    <div class="drill-v">${videoBox(m, items.length ? Number(items[0].land.t) - 0.5 : null, 'Video plays here once this match comes from your Google Drive. Pick a ball to jump to its bounce.')}</div></div></section>`;
}
function showBounce(b) {
  const v = document.getElementById('vid');
  if (v?.tagName !== 'VIDEO') { doJump(b.closest('.dr').querySelector('.jump')); return; }
  const at = Number(b.dataset.bounce);
  const list = [...document.querySelectorAll('.drill .jump[data-end]')];
  const j = b.closest('.dr').querySelector('.jump');
  ui.clip = { idx: list.indexOf(j), end: Number(j.dataset.end), n: list.length };
  ui.playAll = false; ui.zoom = { z: 1, tx: 0, ty: 0 };
  ui.mag = true; ui.magAt = { u: Number(b.dataset.u), v: Number(b.dataset.v), pin: true }; // stays there until the mouse is over the video
  v.pause();
  if (v.readyState < 1) v.addEventListener('loadedmetadata', () => { v.currentTime = at; }, { once: true });
  v.currentTime = at;
  route();
  const box = v.getBoundingClientRect();
  if (!ui.bigVid && (box.top < 0 || box.bottom > window.innerHeight)) v.scrollIntoView({ behavior: 'smooth', block: 'center' });
}
// ---------- Shot map: where one player's shots landed or were hit by the opponent, on the player page and the match page ----------
const MAP_LABEL = { all: 'All shots', serve: 'Serves', return: 'Returns', third: '3rd shots', drive: 'Drives', drop: 'Drops', kdrive: 'Kitchen drives', kdrop: 'Kitchen drops', dink: 'Dinks', speedup: 'Speed-ups', counter: 'Counters', lob: 'Lobs', smash: 'Overhands', reset: 'Resets' };
const MAP_HOW = [['back', 'Returned'], ['won', 'Not returned'], ['miss', 'Missed']];
const MAP_HOW_TIP = { back: 'The opponent got it back in play', won: 'A winner, or the opponent missed it', miss: 'This shot was the error that lost the rally' };
const MAP_FALL = [['land', 'Landed'], ['air', 'Hit in the air']];
ui.smap = { kind: 'all', fall: '', how: '', game: '', pid: null, sel: null };
const mapKey = (q) => `${q.rm.match.id}|${q.entry.derived.gameIndex}|${q.entry.derived.rallyIndex}|${q.shot}`;
function mapMark(q, r, attrs, inner = '') {
  const S = 20; const x = (q.x + 4) * S; const y = (30 - Math.min(q.y, 29.6)) * S;
  return q.mark === 'land' ? `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" ${attrs}>${inner}</circle>`
    : `<path d="M${x.toFixed(1)} ${(y - r * 1.35).toFixed(1)}l${r * 1.35} ${r * 1.35}l${-r * 1.35} ${r * 1.35}l${-r * 1.35} ${-r * 1.35}z" ${attrs}>${inner}</path>`;
}
// rms: the matches to count. keep(rm, gameIndex): the games. pick: the filters the page adds in front (players or games).
function shotMapBox(pid, rms, keep, pick) {
  const F = ui.smap;
  let S = shotMap(rms, pid, { kind: F.kind, keep });
  const kind = F.kind !== 'all' && !S.counts[F.kind] ? 'all' : F.kind; // none of that type in these games
  if (kind !== F.kind) S = shotMap(rms, pid, { kind, keep });
  const old = rms.filter((rm) => !hasSpots(rm)).length;
  const fits = (q, fall, how) => (!fall || q.fall === fall) && (!how || q.how === how);
  const shown = S.dots.filter((q) => fits(q, F.fall, F.how));
  const filtered = !!(F.fall || F.how);
  const dots = shown.map((q) => ({ ...q, x: Math.max(-3.6, Math.min(23.6, q.x)) }));
  const K = 20; const X = (ft) => (ft + 4) * K; const Y = (ft) => (30 - ft) * K;
  const line = (x1, y1, x2, y2, c = 'ln') => `<line class="${c}" x1="${X(x1)}" y1="${Y(y1)}" x2="${X(x2)}" y2="${Y(y2)}"/>`;
  const say = (q) => { const d = q.entry.derived; return `${firstName(pid)}, shot ${q.shot}: ${q.mark === 'land' ? 'landed here' : 'opponent hit it here'}, ${MAP_HOW.find(([k]) => k === q.how)[1].toLowerCase()} (${fmtDay(q.rm.match.date)} G${d.gameIndex + 1} ${esc(d.scoreCall)})`; };
  const order = { back: 0, miss: 1, won: 2 };
  const svg = `<svg class="smap" viewBox="0 0 560 630" role="group" aria-label="Shot map, opponents' side of the court with the net at the bottom">
    <rect class="crt" x="${X(0)}" y="${Y(22)}" width="${20 * K}" height="${22 * K}"/><rect class="kit" x="${X(0)}" y="${Y(7)}" width="${20 * K}" height="${7 * K}"/>
    ${line(0, 0, 0, 22)}${line(20, 0, 20, 22)}${line(0, 22, 20, 22)}${line(0, 7, 20, 7)}${line(10, 7, 10, 22)}${line(-1, 0, 21, 0, 'net')}
    <text x="${X(10)}" y="${Y(0) + 22}" text-anchor="middle">Net</text><text x="${X(-0.3)}" y="${Y(3.3)}" text-anchor="end">Kitchen</text><text x="${X(10)}" y="${Y(28.8)}" text-anchor="middle">Behind the baseline</text>
    ${dots.sort((a, b) => order[a.how] - order[b.how]).map((q) => `${mapMark(q, dots.length > 400 ? 5 : dots.length > 150 ? 6 : 7, `class="mk ${q.how}${F.sel === mapKey(q) ? ' sel' : ''}" data-smk="${esc(mapKey(q))}" tabindex="0" role="button" aria-label="${say(q)}"`, `<title>${say(q)}. Click to watch it.</title>`)}`).join('')}</svg>`;
  const count = (f) => dots.filter(f).length;
  const rows = [...MAP_ZONES, [null, 'On the map']].map(([z, label]) => { const inZ = (q) => z == null || mapZone(q) === z; return tr([z ? label : `<b>${label}</b>`, n(count(inZ)), ...MAP_HOW.map(([h]) => n(count((q) => inZ(q) && q.how === h)))]); });
  const left = [S.net ? `${S.net} went into the net` : '', S.unplaced ? `${S.unplaced} the app couldn't place` : ''].filter(Boolean).join(' and ');
  const open = F.sel && !ui.drill && !ui.search ? ( // one video panel at a time
    F.sel === 'all' ? shown : shown.filter((q) => mapKey(q) === F.sel)) : [];
  const key = (cls, mark, label, tip = '') => `<span title="${esc(tip)}"><svg width="18" height="18" viewBox="-10 -10 20 20" aria-hidden="true">${mark === 'hit' ? '<path d="M0 -8l8 8l-8 8l-8 -8z"' : '<circle r="6.5"'} class="mk ${cls}"/></svg>${label}</span>`;
  const unsure = S.dots.filter((q) => !q.fall && fits(q, '', F.how)).length;
  const body = !S.dots.length
    ? `<p class="empty">${!S.total ? 'No shots in these games.' : old === rms.length ? 'These games were processed before the app saved where shots land. Use Process again on the match page to get them on the map.' : `None of these ${S.total} shots could be placed on the court.`}</p>`
    : !shown.length ? '<p class="empty">No shots on the map fit these filters.</p>'
    : `<div class="smap-g"><div>${svg}</div><div>
      <div class="smap-k">${key('ink', 'land', 'Landed here')}${key('ink', 'hit', 'Opponent hit it here')}</div>
      <div class="smap-k">${MAP_HOW.map(([h, l]) => key(h, 'land', l, MAP_HOW_TIP[h])).join('')}</div>
      ${table(['Where', N('#'), ...MAP_HOW.map(([, l]) => N(l))], rows)}
      ${filtered ? `<p>Showing ${shown.length} of the ${S.dots.length} shots on the map.</p>` : ''}
      ${F.fall === 'land' && shown.some((q) => q.mark === 'hit') ? '<p class="dim">Diamonds here are balls that bounced, but the app did not see where, so they sit where the opponent hit them.</p>' : ''}
      ${F.fall && unsure ? `<p class="dim">${unsure} more ${unsure === 1 ? 'shot is' : 'shots are'} hidden because the app couldn't tell if the ball bounced first.</p>` : ''}
      <p class="dim">${S.dots.length} of ${S.total} shots are on the map.${left ? ` Left off: ${left}.` : ''}${old ? ` ${old} of these ${rms.length} matches were processed before the app saved spots and need Process again.` : ''}</p>
      <p class="dim">Every shot travels up the picture, so left and right are the hitter's. Landing spots are usually good to about a foot. Opponent spots are where their feet were, so the ball can be a step or so away. Read it for patterns, not for line calls.</p>
      <p><button class="jump" data-smk="all">▶ Watch ${shown.length === 1 ? 'it' : `all ${shown.length}`}</button></p></div></div>`;
  const pickOne = (key, label, all, opts, n1) => `<label>${label}<select data-sm="${key}"><option value="">${all} (${n1('')})</option>${opts.map(([v, l]) => `<option value="${v}"${F[key] === v ? ' selected' : ''}>${l} (${n1(v)})</option>`).join('')}</select></label>`;
  const num = (fall, how) => S.dots.filter((q) => fits(q, fall, how)).length;
  const kinds = ['all', ...MAP_KINDS].filter((k) => k === 'all' || S.counts[k]);
  return `<div class="filters">${pick}<label>Hit type<select data-sm="kind">${kinds.map((k) => `<option value="${k}"${k === kind ? ' selected' : ''}>${MAP_LABEL[k]} (${S.counts[k]})</option>`).join('')}</select></label>${S.dots.length ? pickOne('fall', 'Landed or in the air', 'Both', MAP_FALL, (v) => num(v, F.how)) + pickOne('how', 'Returned or not', 'All', MAP_HOW, (v) => num(F.fall, v)) : ''}</div>
    ${body}${open.length ? `<section class="drill" data-panel="map"><div class="drill-h"><h2>${F.sel === 'all' ? MAP_LABEL[kind] : 'Shot'} · ${nm(pid)} <span class="dim">(${open.length})</span></h2><span class="drill-b">${open.length > 1 ? playAllBtn() : ''}<button class="mini" data-smk="">Close</button></span></div>${playsBody(open, F.cur).html}</section>` : ''}`;
}
function openMapShot(k) {
  ui.search = null; ui.drill = null; ui.pdrill = null; ui.clip = null;
  ui.smap.sel = k || null; ui.smap.cur = null; ui.playAll = k === 'all';
  route();
  const first = k && document.querySelector('[data-panel="map"] .jump[data-end]');
  if (!first) return;
  document.querySelector('[data-panel="map"]').scrollIntoView({ behavior: 'smooth', block: 'start' });
  doJump(first);
}
function playerMap(pid, ms) {
  const F = ui.smap;
  const rms = ms.map((m) => DB.rm.get(m.id)).filter(Boolean);
  const games = [...rms].sort((a, b) => `${b.match.date}${b.match.startTime ?? ''}`.localeCompare(`${a.match.date}${a.match.startTime ?? ''}`))
    .flatMap((rm) => rm.games.map((_, gi) => ({ v: `${rm.match.id}|${gi}`, l: `${fmtShort(rm.match.date)}${rm.games.length > 1 ? ` G${gi + 1}` : ''} vs ${rm.match.teams[other(teamOf(rm.match, pid))].map(firstName).join(' & ')}` })));
  const g = games.some((x) => x.v === F.game) ? F.game : '';
  const pick = `<label>Game<select data-sm="game"><option value="">All games (${games.length})</option>${games.map((x) => `<option value="${esc(x.v)}"${x.v === g ? ' selected' : ''}>${x.l}</option>`).join('')}</select></label>`;
  return shotMapBox(pid, g ? rms.filter((rm) => g.startsWith(`${rm.match.id}|`)) : rms, g ? (rm, gi) => `${rm.match.id}|${gi}` === g : null, pick);
}
function matchMap(rm, g, players) {
  const pid = players.includes(ui.smap.pid) ? ui.smap.pid : players.includes(DB.owner) ? DB.owner : players[0];
  const pick = `<label>Player<select data-sm="pid">${players.map((q) => `<option value="${esc(q)}"${q === pid ? ' selected' : ''}>${nm(q)}</option>`).join('')}</select></label>`;
  return shotMapBox(pid, [rm], g == null ? null : (_rm, gi) => gi === g, pick);
}
// The same rows for a team and for a player. Each number opens the list of rallies or shots behind it (drill keys in engine/drill.js).
// A third entry is the row's name for players, when their number means something else than the team's.
const ROWS = [
  ['Points Won', [['points', (x, team) => (team ? x.rallies.serving.won : x.serve.pointsWonOnServe)]], 'Points Won on Own Serve'],
  ['Rallies Won', [['ralliesWon', (x) => x.ralliesWon]]],
  ['Serve Rallies Won', [['serveRalliesWon', (x) => x.rallies.serving.won]]],
  ['Return Rallies Won', [['receivingRalliesWon', (x) => x.rallies.receiving.won]]],
  ['Serves / Aces / Errors', [['serves', (x) => x.serve.serves], ['aces', (x) => x.serve.unreturnedServes], ['serveFaults', (x) => x.serve.serveFaults]]],
  ['Returns / Winners / Errors', [['returns', (x) => x.return.returnsFaced], ['returnWinners', (x) => x.return.returnWinners], ['returnFaults', (x) => x.return.returnErrors]]],
  ['3rd Shot Drives / Ult W', [['drives', (x) => x.thirdShot.byType.drive.count], ['drivesWon', (x) => x.thirdShot.byType.drive.pointsWon]]],
  ['3rd Shot Drops / Ult W', [['drops', (x) => x.thirdShot.byType.drop.count], ['dropsWon', (x) => x.thirdShot.byType.drop.pointsWon]]],
  ['Last Shot Winners', [['lsWinners', (x) => x.endings.lsWinners]]],
  ['Winners', [['winners', (x) => x.endings.winners]]],
  ['Errors', [['errors', (x) => x.endings.errorTotal]]],
  ['Set-Up Errors', [['setupErrors', (x) => x.endings.setupErrors]]],
  ['BB For / BB Against / ATP / Erne', [['bodyBags', (x) => x.endings.bodyBags], ['bodyBagsAgainst', (x) => x.endings.bodyBagsAgainst], ['atps', (x) => x.endings.atps], ['ernes', (x) => x.endings.ernes]]],
  ['Dinks: Rallies / Total / Ult W / Ult L', [['dinkRallies', (x) => x.dink.rallies], ['dinks', (x) => x.dink.count], ['dinkWins', (x) => x.dink.ralliesWon], ['dinkLosses', (x) => x.dink.rallies - x.dink.ralliesWon]]],
  ['Speed-Ups: Rallies / Total / Ult W / Ult L', [['speedUpRallies', (x) => x.speedup.rallies], ['speedUps', (x) => x.speedup.count], ['speedUpWins', (x) => x.speedup.ralliesWon], ['speedUpLosses', (x) => x.speedup.rallies - x.speedup.ralliesWon]]],
  ['Net Cord In / Out', [['netCordsIn', (x) => x.endings.netCordsIn], ['netCordsOut', (x) => x.endings.netCordsOut]]],
];
const ROW_TIP = {
  'Points Won': 'Points scored', 'Points Won on Own Serve': 'Points the team scored while this player was serving. Partners add up to the team\'s score',
  'Rallies Won': 'Every rally won, serving or returning',
  'Serve Rallies Won': 'Rallies won while serving (points)', 'Return Rallies Won': 'Rallies won while returning (side-outs)',
  'Serves / Aces / Errors': 'Serves / serves that were the last good shot (incl. return errors) / serve faults',
  'Returns / Winners / Errors': 'Serves that landed in / returns that were the last good shot (winner or opponent error), the mirror of aces / return errors',
  '3rd Shot Drives / Ult W': '3rd-shot drives / rallies the team went on to win', '3rd Shot Drops / Ult W': '3rd-shot drops / rallies the team went on to win',
  'Last Shot Winners': 'Rallies won with this shot as the last good one (winner or opponent error)', 'Winners': 'Clean winners',
  'Errors': 'Rallies lost on this player\'s shot or violation, including serve faults', 'Set-Up Errors': 'The shot just before an opponent\'s winner (tagged in review, not in Errors)',
  'BB For / BB Against / ATP / Erne': 'Winners that hit an opponent / times hit by an opponent\'s winner / around-the-post shots / Ernes',
  'Dinks: Rallies / Total / Ult W / Ult L': 'Rallies with a dink / dinks hit / those rallies won / those rallies lost',
  'Speed-Ups: Rallies / Total / Ult W / Ult L': 'Rallies with a speed-up / speed-ups hit / those rallies won / those rallies lost',
  'Net Cord In / Out': 'Hits that clipped the top of the net and stayed in / went out',
};
// ---------- game report PDF ----------
// "Generate PDF" makes the report for the selected game (every game, one page each, when all games show).
// Then Download saves it, and Share opens the phone's share sheet (Mail, Messages, AirDrop) with the PDF attached.
function reportControls(m, rm, g) {
  const R = ui.report?.matchId === m.id && ui.report.game === g ? ui.report : null;
  const what = g == null ? (rm.games.length > 1 ? 'all games' : 'this game') : `Game ${g + 1}`;
  if (!R) return `<button class="hbtn gold" data-report="make">Generate PDF</button> <span class="rep-note">Game report for ${what}</span>`;
  if (R.busy) return '<span class="rep-note">Making the PDF...</span>';
  if (R.err) return `<span class="rep-note">${esc(R.err)}</span> <button class="hbtn" data-report="make">Try again</button>`;
  const canShare = !!(navigator.canShare && navigator.canShare({ files: [R.file] }));
  return `<a class="hbtn gold" href="${R.url}" download="${esc(R.name)}">Download PDF</a>${canShare ? ' <button class="hbtn" data-report="share">Share</button>' : ''} <a class="hbtn" href="${R.url}" target="_blank" rel="noopener">Open</a> <button class="hbtn" data-report="close">Done</button>`;
}
async function makeReport(m, rm, g) {
  if (ui.report?.url) URL.revokeObjectURL(ui.report.url);
  ui.report = { matchId: m.id, game: g, busy: true };
  route();
  try {
    const games = g == null ? rm.games.map((_, i) => i) : [g];
    const blob = await gameReportPdf({
      rm, games, rows: ROWS.map(([label, parts, playerLabel]) => [label, parts.map(([, f]) => f), playerLabel]),
      player: (pid) => DB.players.get(pid),
      meta: { date: fmtDate(m), time: m.startTime ? fmtTime(m.startTime) : '', place: [m.venue?.court, [m.venue?.city, m.venue?.state].filter(Boolean).join(', ')].filter(Boolean).join(', '), weather: weatherText(m) },
    });
    const name = `Level5_${m.date || m.id}_${g == null ? 'Games' : `Game${g + 1}`}.pdf`;
    const file = new File([blob], name, { type: 'application/pdf' });
    ui.report = { matchId: m.id, game: g, url: URL.createObjectURL(blob), name, file };
  } catch (e) {
    ui.report = { matchId: m.id, game: g, err: `Couldn't make the PDF (${e.message}).` };
  }
  route();
}
async function shareReport() {
  const R = ui.report;
  if (!R?.file) return;
  try { await navigator.share({ files: [R.file], title: R.name }); } catch { /* the person closed the share sheet */ }
}

// Estimated speed off the paddle, per player. Not shown for matches processed before the app read speeds.
function speedSection(rm, g, players) {
  const sp = shotSpeeds(rm, g == null ? null : (gi) => gi === g);
  if (!sp) return '';
  const cols = SPEED_KINDS.flatMap((k) => [
    C('Read', (x) => (x.sp?.[k] ? `${x.sp[k].n} of ${x.sp[k].hits}` : '–'), '', SPEED_LABEL[k]),
    C('Avg', (x) => (x.sp?.[k]?.n ? Math.round(x.sp[k].avg) : '–'), '', SPEED_LABEL[k]),
    C('Top', (x) => { const b = x.sp?.[k]?.top; return !b ? '–' : b.t == null ? b.mph : `<button class="jump" data-t="${Number(b.t)}" data-lead="1.5" title="Play this shot">▶ ${b.mph}</button>`; }, 'sep', SPEED_LABEL[k])]);
  return `<section><h2>Estimated Shot Speed</h2><p class="lead">Miles per hour off the paddle, estimated from the video, not measured. Most are within about 5 mph. Read is how many shots had a clear enough flight; the rest are left out. Top is the least certain number: tap it to see the shot.</p>${gtable(cols, players.map((q) => ({ label: `${photo(q, 'sm')}${plink(q)}`, x: { sp: sp[q] } })), { first: '' })}</section>`;
}
// The PDF's longest-rally sentence, one line per game shown, each with a button that plays that rally.
function longestRallyBox(rm, g) {
  const first = (pid) => DB.players.get(pid)?.firstName || DB.players.get(pid)?.name || pid;
  const lines = rm.games.map((_, gi) => gi).filter((gi) => g == null || gi === g).map((gi) => {
    const note = longestRallyNote(rm, gi, first);
    if (!note) return '';
    const t = longestRally(rm, gi).rally.tStart;
    const play = t == null ? '' : `<button class="jump" data-t="${Number(t)}" aria-label="Play the longest rally of game ${gi + 1}">▶ Watch ${mt(Math.max(0, Number(t) - 1))}</button>`;
    return `<div class="longest"><span>${rm.games.length > 1 ? `<b>Game ${gi + 1}:</b> ` : ''}${esc(note).replace(/\d+-\d+(-\d+)?/, '<span class="nw">$&</span>')}</span>${play}</div>`;
  }).join('');
  return lines && `<section class="longest-box">${lines}</section>`;
}

function matchView(id) {
  const rm = DB.rm.get(id);
  if (!rm) return `<div class="band wrap empty">No match with id ${esc(id)}.</div>`;
  const m = rm.match;
  const g = ui.game;
  const st = computeStats([rm], { filter: g == null ? undefined : (_m, gi) => gi === g });
  const win = matchWinner(rm);
  const [L, R] = teamOrder(m); // left and right team
  const rallies = rm.games.flatMap((gm) => gm.rallies).filter((e) => g == null || e.derived.gameIndex === g);
  const flagged = rm.games.flatMap((gm) => gm.rallies).filter((e) => e.rally.review?.flagged).length;
  const errs = rm.issues.filter((i) => i.severity === 'error').length;
  const pairStats = (t) => st.pairs[pairKey(...m.teams[t])]?.stats;
  const vid = videoBox(m, null, 'Video plays here once this match comes from your Google Drive. Pick a rally below to jump to its moment.');

  const lgsBars = (t) => {
    const won = rallies.filter((e) => e.derived.winnerTeam === t);
    const b = {};
    for (const e of won) { const k = e.rally.lastGoodShot >= 7 ? '7+' : String(e.rally.lastGoodShot); b[k] = (b[k] || 0) + 1; }
    const keys = ['0', '1', '2', '3', '4', '5', '6', '7+'].filter((k) => b[k]);
    const max = Math.max(1, ...Object.values(b));
    const lab = (k) => (k === '0' ? 'Opp. serve fault' : `Shot ${k}`);
    return `<div class="bars">${keys.map((k) => `<div class="bar"><span>${lab(k)}</span><div class="track"><div class="fill${t === R ? ' g' : ''}" style="width:${(b[k] / max) * 100}%"></div></div><span class="n num">${b[k]}</span></div>`).join('') || '<p class="dim">No rallies won.</p>'}</div>`;
  };

  const players = [...m.teams[L], ...m.teams[R]];
  const cell = (c, parts, team, label) => (c.s ? parts.map(([key, f]) => {
    const v = f(c.s, team);
    return v ? `<button class="dn" data-drill="${key}" data-mid="${esc(m.id)}" data-who="${esc(c.who)}" data-label="${esc(label)}">${v}</button>` : `<span class="dn0">${v}</span>`;
  }).join(' / ') : '–');
  const statTable = (cols, team) => table(['', ...cols.map((c) => N(c.head))],
    ROWS.map(([teamLabel, parts, playerLabel]) => [team ? teamLabel : playerLabel ?? teamLabel, parts]).map(([label, parts]) => tr([`<span title="${esc(ROW_TIP[label] ?? '')}">${label}</span>`, ...cols.map((c) => n(cell(c, parts, team, label)))])), 'stats');
  const teamCols = [L, R].map((t) => ({ head: m.teams[t].map((q) => `${photo(q, 'sm')}${plink(q)}`).join('<br>'), s: pairStats(t), who: `team:${t}` }));
  const playerCols = players.map((q) => ({ head: `${photo(q, 'sm')}<br>${plink(q)}`, s: st.players[q], who: q }));

  const rallyRow = (e) => {
    const { rally: r, derived: d } = e;
    const en = r.ending || {};
    const endTxt = d.replay ? 'Replay' : `${ENDING[en.type] ?? '?'} · ${nm(en.player)}${en.missLocation ? ` · ${LOC[en.missLocation]}` : ''}`;
    const shots = (r.shots || []).map((s, i) => tr([n(i + 1), n(s.t != null ? mt(s.t) : ''), nm(s.hitter), esc(TYPE_FULL[s.type]?.toLowerCase() ?? (i === 0 ? 'serve' : i === 1 ? 'return' : '')), esc(s.wing ?? '?'), esc(s.courtSide ?? '?'), n(s.mph > 0 ? `~${s.mph}` : ''), [i + 1 === r.lastGoodShot ? '<b>last good shot</b>' : '', s.netCord ? 'net cord' : ''].filter(Boolean).join(' · ')]));
    const issues = rm.issues.filter((x) => x.game === d.gameIndex && x.rally === d.rallyIndex).map((x) => `<p class="flag">${esc(namedMsg(x.message, m))}</p>`).join('');
    return `<details class="rally"><summary><span class="num">${d.rallyIndex + 1}</span><span>G${d.gameIndex + 1} ${esc(d.scoreCall)}</span><span>${nm(d.server)}</span><span class="n hide-s">${r.shots?.length ?? 0}</span><span class="hide-s">${endTxt}</span><span>${r.review?.flagged ? '<span class="flag" title="Flagged for review">!</span>' : ''}</span></summary>
      <div class="shots"><p>${d.replay ? 'Replay (do-over): no point, and the same serve is taken again. Not counted in any stat.' : `${endTxt}. Rally won by ${teamNames(m, d.winnerTeam)} (last good shot ${r.lastGoodShot}).`}</p>${r.wrongSides ? `<p>${teamNames(m, r.wrongSides)} took each other's sides before this serve, as if a point had been scored. No extra point is counted.</p>` : ''}${issues}
      <button class="jump" data-t="${Number(r.tStart) || 0}">Jump to ${mt(Math.max(0, (Number(r.tStart) || 0) - 1))} in the video</button> <a class="jump" href="#review-${esc(m.id)}-g${d.gameIndex + 1}-r${d.rallyIndex + 1}">Fix this rally</a>
      ${table(['#', 'Time', 'Hitter', 'Shot', 'Wing', 'Side', 'Est. mph', ''].map((h, i) => (i < 2 || i === 6 ? N(h) : h)), shots)}</div></details>`;
  };

  return `<div class="band board"><div class="wrap">
    <div class="rep-bar">${reportControls(m, rm, g)}${m.processing ? ` <button class="hbtn" data-reprocess="${esc(m.id)}" title="Run this video through the processing again, for example after adding the court corners">${DB.pending.some((p) => p.id === m.id) ? 'Processing again (waiting)' : 'Process again'}</button>` : ''} <button class="hbtn" data-close="${esc(m.id)}" title="Watch every ball that landed near a line, in or out">Review close calls</button> <a class="hbtn" href="#review-${esc(m.id)}-all" title="Go through every rally in order and check every hit. Your progress is saved, so you can stop and come back">Review every rally${walkNote(rm)}</a></div>
    <p class="meta">${fmtDate(m)}${m.startTime ? ` · ${fmtTime(m.startTime)}` : ''} · ${where(m)}${setting(m) ? ` · ${setting(m)}` : ''}${weatherText(m) ? ` · ${esc(weatherText(m))}` : ''}${m.edited ? ' · includes your corrections' : ''}</p>
    <div class="teams">
      <div class="team">${m.teams[L].map((q) => photo(q, 'sm')).join('')}<br>${teamNames(m, L)}${win === L ? '<br><span class="res">Won</span>' : ''}</div>
      <div class="games">${rm.games.map((gm, i) => `<div class="game"><div class="num">${gm.winnerTeam === L ? `<b>${gm.finalScore[L]}</b>` : gm.finalScore[L]}–${gm.winnerTeam === R ? `<b>${gm.finalScore[R]}</b>` : gm.finalScore[R]}</div><small>Game ${i + 1}</small></div>`).join('')}</div>
      <div class="team b">${m.teams[R].map((q) => photo(q, 'sm')).join('')}<br>${teamNames(m, R)}${win === R ? '<br><span class="res">Won</span>' : ''}</div>
    </div>
    ${flagged || errs ? `<div class="flagbar">${flagged} rall${flagged === 1 ? 'y' : 'ies'} flagged for review${errs ? `, ${errs} consistency issue${errs === 1 ? '' : 's'}` : ''}. <a class="rv-btn" href="#review-${esc(m.id)}">Review them</a></div>` : ''}
  </div></div>
  <div class="band"><div class="wrap">
    <div class="seg" role="group" aria-label="Games">${[null, ...rm.games.map((_, i) => i)].map((i) => `<button data-game="${i ?? ''}" aria-pressed="${ui.game === i}">${i == null ? 'All games' : `Game ${i + 1}`}</button>`).join('')}</div>
    ${searchBox(`match-${m.id}`, `Searches ${g == null ? 'this match' : `game ${g + 1}`} unless you say "game 2" or "all games".`)}
    ${searchPanel(`match-${m.id}`, { rms: [rm, ...DB.matches.filter((x) => x.id !== m.id).map((x) => DB.rm.get(x.id)).filter(Boolean)], me: DB.owner, meName: DB.players.get(DB.owner)?.firstName ?? (DB.players.get(DB.owner)?.name ?? '').split(' ')[0], currentMatchId: m.id, currentGame: g, defaultScope: g == null ? { kind: 'match' } : { kind: 'game', game: g } })}
    <div class="grid2">
      <section><h2>Teams</h2>${statTable(teamCols, true)}</section>
      <section><h2>Video</h2>${ui.drill?.matchId === m.id || ui.smap.sel || ui.search?.page === `match-${m.id}` ? '<div class="video">The video is playing in the list panel.</div>' : vid}</section>
    </div>
    ${ui.drill?.matchId === m.id ? (ui.drill.key === 'close' ? closePanel(rm, g) : drillPanel(rm, g)) : ''}
    <section><h2>Players</h2><p class="lead">The same rows for each player. Serve and receiving rallies count every rally the player's team served or received, so partners match there. Points Won on Own Serve are the points scored while that player was serving, so partners add up to the team's score. Click any number to see the rallies or shots behind it, with the video.</p>${statTable(playerCols, false)}</section>
    <section data-sec="map"><h2>Shot Map</h2>${matchMap(rm, g, players)}</section>
    ${longestRallyBox(rm, g)}
    <section><h2>Rally Progression</h2><p class="lead">${PROG_NOTE} Click any number to see those shots, with the video.</p>
      ${(() => {
        const pr = matchProgression(rm, g == null ? null : (gi) => gi === g);
        const rows = [...[L, R].map((t) => ({ label: teamNames(m, t), x: { prog: pr.teams[t], who: `team:${t}`, mid: m.id }, attrs: `class="${t === R ? 'grpend' : ''}"` })),
          ...players.map((q) => ({ label: `${photo(q, 'sm')}${plink(q)}`, x: { prog: pr.players[q], who: q, mid: m.id } }))];
        return `<h3>Serving</h3>${gtable(progCols('serve'), rows, { first: '' })}<h3>Returning</h3>${gtable(progCols('return'), rows, { first: '' })}`;
      })()}</section>
    ${speedSection(rm, g, players)}
    <section><h2>How Rallies Were Won</h2><p class="lead">Rallies won by each team, by the last good shot. Shot 1 is an ace and shot 3 is the 3rd shot.</p>
      <div class="grid2"><div><h3>${teamNames(m, L)}</h3>${lgsBars(L)}</div><div><h3>${teamNames(m, R)}</h3>${lgsBars(R)}</div></div></section>
    <section><h2>Rallies</h2><p class="lead">${rallies.length} rallies. Open one for its shots, issues and a jump to the video.</p>
      <div>${rallies.map(rallyRow).join('')}</div></section>
    <section><h2>Delete match</h2><p class="lead">Removes the match from the app. Its files move to Pickleball/Deleted in your Drive the next time a video is processed, so nothing is lost.</p><p>${delControl(m.id, 'match')}</p></section>
  </div></div>`;
}

// ---------- deleting a match ----------
// Two taps, no browser dialog: the first shows the question, the second deletes.
function delControl(id, what) {
  if (ui.confirmDel !== id) return `<button class="mini" data-del="${esc(id)}">Delete</button>`;
  return `<span class="flag">Delete this ${what}? ${what === 'match' ? 'Its stats leave every page.' : ''}</span> <button class="mini" data-delyes="${esc(id)}">Yes, delete</button> <button class="mini" data-delno="1">Keep it</button>`;
}
function deleteMatch(id) {
  ui.confirmDel = null;
  DB.deleted = [...new Set([...DB.deleted, id])];
  const wasPending = DB.pending.some((m) => m.id === id);
  DB.matches = DB.matches.filter((m) => m.id !== id);
  DB.pending = DB.pending.filter((m) => m.id !== id);
  DB.rm.delete(id);
  persist('deleted', () => DB.backend.saveDeleted(DB.deleted));
  if (wasPending) saveSetups();
  location.hash = '#matches';
  route();
}
// Why a player can't be deleted, or null when they can. Matches, played or waiting for processing, hold player ids,
// so removing someone who is in one would break its stats.
function playerInUse(pid) {
  if (DB.matches.some((m) => teamOf(m, pid))) return 'match';
  if (DB.pending.some((m) => teamOf(m, pid))) return 'pending';
  return pid === DB.owner ? 'owner' : null;
}
function deletePlayer(pid) {
  ui.confirmDel = null;
  const p = DB.players.get(pid);
  if (!p || playerInUse(pid)) { route(); return; }
  const merged = DB.merged;
  const map = mergeMap(merged);
  DB.players.delete(pid);
  DB.merged = merged.filter((q) => map.get(q.id) !== pid); // duplicates merged into them go too
  replaceInForms(pid, '');
  savePlayerFile(() => { DB.players.set(pid, p); DB.merged = merged; }); // not saved: put them back
  route();
}
// A player is gone from the list: swap them for `to` ('' for nobody) in a half-filled match form and the filters.
function replaceInForms(pid, to) {
  const S = ui.setup;
  if (S) {
    const use = [...S.slots.A, ...S.slots.B].includes(to) ? '' : to;
    for (const t of ['A', 'B']) S.slots[t] = S.slots[t].map((q) => (q === pid ? use : q));
    if (S.firstServer === pid) S.firstServer = use;
    if (S.receiverRight === pid) S.receiverRight = use;
    if (use && S.shirts[pid]) S.shirts[use] = S.shirts[pid];
    delete S.shirts[pid];
    S.dupes = (S.dupes ?? []).filter((q) => q.id !== pid);
  }
  const A = ui.adminP;
  if (A) {
    if (A.editing === pid) A.editing = null;
    if (A.merge?.from === pid) A.merge = null;
    else if (A.merge?.to === pid) A.merge.to = '';
    A.dupes = A.dupes.filter((q) => q.id !== pid);
  }
  for (const f of [ui.matchFilter, ui.playerFilter]) for (const k of ['player', 'partner', 'opponent']) if (f[k] === pid) f[k] = to;
}
// Move a duplicate's matches to the player who is kept. Only the player file is written (see engine/players.js), and
// nothing changes on screen until that save has worked.
async function mergePlayers(from, to) {
  const A = ui.adminP;
  if (A.merge.busy || matchesWithBoth([...DB.matches, ...DB.pending], from, to).length) return;
  const fromName = DB.players.get(from).name;
  const moved = DB.matches.filter((m) => teamOf(m, from)).length;
  A.merge.busy = true;
  route();
  try {
    const next = mergeRecords(playerFile(), from, to);
    await DB.backend.savePlayers(next);
    DB.players = new Map(next.filter((p) => !p.mergedInto).map((p) => [p.id, p]));
    DB.merged = next.filter((p) => p.mergedInto);
  } catch (e) {
    A.merge.busy = false;
    DB.error = `Not merged: ${e.message}`;
    route();
    return;
  }
  const map = mergeMap(DB.merged);
  DB.owner = map.get(DB.owner) ?? DB.owner;
  DB.pending = DB.pending.map((m) => applyMerges(m, map));
  DB.matches = DB.matches.map((m) => (teamOf(m, from) ? applyMerges(m, map) : m));
  for (const m of DB.matches) if (teamOf(m, to)) { const rm = replayMatch(m); rm.issues = validateMatch(rm); DB.rm.set(m.id, rm); }
  replaceInForms(from, to);
  Object.assign(ui, { review: null, drill: null, pdrill: null, search: null, clip: null }); // these hold the old ids
  A.merge = null;
  A.note = `Merged ${fromName} into ${DB.players.get(to).name}. ${moved} match${moved === 1 ? '' : 'es'} moved.`;
  route();
}

// ---------- matches list ----------
// Everyone the player has partnered or faced, for the Partner and Opponent filters.
function circle(pid) {
  const mates = new Set(); const opps = new Set();
  for (const m of DB.matches) {
    const t = teamOf(m, pid);
    if (!t) continue;
    m.teams[t].forEach((q) => q !== pid && mates.add(q));
    m.teams[other(t)].forEach((q) => opps.add(q));
  }
  const byName = (ids) => [...ids].map((q) => DB.players.get(q) ?? { id: q, name: q }).sort((x, y) => x.name.localeCompare(y.name));
  return { mates: byName(mates), opps: byName(opps) };
}
// Date and Where cells, two short lines each: 12/19/26 over the time, the court over In/Out and temperature.
const fmtSlash = (iso) => { const [y, mo, d] = String(iso ?? '').split('-'); return d ? `${+mo}/${+d}/${y.slice(2)}` : ''; };
const inOut = (m) => ({ indoor: 'In', outdoor: 'Out' }[m.venue?.setting] ?? '');
const whenWhere = (m) => [`<span class="nw">${fmtSlash(m.date)}</span><br><span class="dim nw">${fmtTime(m.startTime)}</span>`,
  `<span class="nw court" title="${where(m)}">${where(m)}</span><br><span class="dim">${[inOut(m), m.temperatureF != null ? `${esc(m.temperatureF)}°F` : ''].filter(Boolean).join(' · ')}</span>`];
const videoName = (m) => (m.video?.fileName ? `<span class="fname" title="${esc(m.video.fileName)}">${esc(m.video.fileName)}</span>` : '<span class="dim">–</span>');
function matchesView() {
  const f = ui.matchFilter;
  const P = f.player || '';
  const rows = DB.matches.filter((m) => {
    const t = P ? teamOf(m, P) : null;
    if (P && !t) return false;
    if (f.partner && !m.teams[t].includes(f.partner)) return false;
    if (f.opponent && !m.teams[other(t)].includes(f.opponent)) return false;
    if (f.setting && m.venue?.setting !== f.setting) return false;
    if (f.from && m.date < f.from) return false;
    if (f.to && m.date > f.to) return false;
    if (P && f.result) { const w = matchWinner(DB.rm.get(m.id)); if ((w === t) !== (f.result === 'W')) return false; }
    return true;
  });
  const { mates, opps } = P ? circle(P) : { mates: [], opps: [] };
  const sel = (key, label, list, dis = false) => `<label>${label}<select data-mf="${key}"${dis ? ' disabled' : ''}><option value="">${dis ? 'Pick a player first' : 'Any'}</option>${list.map((p) => `<option value="${esc(p.id)}"${f[key] === p.id ? ' selected' : ''}>${esc(p.name)}</option>`).join('')}</select></label>`;
  const allPlayers = [...DB.players.values()].filter((p) => DB.matches.some((m) => teamOf(m, p.id))).sort((x, y) => x.name.localeCompare(y.name));
  const body = rows.map((m) => {
    const rm = DB.rm.get(m.id);
    // Winners first; with a player picked, the match from their side. Scores follow the team listed first.
    const win = matchWinner(rm);
    const t = P ? teamOf(m, P) : (win ?? teamOrder(m)[0]);
    const w = win === t;
    const nR = rm.games.reduce((s, g) => s + g.rallies.length, 0);
    const nF = rm.games.reduce((s, g) => s + g.rallies.filter((e) => e.rally.review?.flagged).length, 0);
    const res = P ? `<span class="pill ${w ? 'w' : 'l'}">${w ? 'Won' : 'Lost'}</span>` : '';
    return tr([...whenWhere(m), teamNames(m, t), teamNames(m, other(t)), n(`<span class="nw">${scoresFor(rm, t)}</span>${win ? '' : '<br><span class="dim">No winner</span>'}`), ...(P ? [res] : []), n(nR), n(nF || ''), esc(m.id), videoName(m)], `class="go" data-href="#match-${esc(m.id)}" tabindex="0"`);
  });
  const head = ['Date', 'Where', ...(P ? [`${nm(P)}'s team`, 'Opponents'] : ['Winners', 'Losers']), N('Games'), ...(P ? ['Result'] : []), N('Rallies'), N('Flagged'), 'Match ID', 'Video File'];
  return `<div class="band"><div class="wrap"><h1>Matches</h1>
    <div class="filters" style="margin-top:14px">${sel('player', 'Player', allPlayers)}${sel('partner', 'With partner', mates, !P)}${sel('opponent', 'Against opponent', opps, !P)}
      ${P ? `<label>Result<select data-mf="result"><option value="">Any</option><option value="W"${f.result === 'W' ? ' selected' : ''}>Won</option><option value="L"${f.result === 'L' ? ' selected' : ''}>Lost</option></select></label>` : ''}
      <label>Setting<select data-mf="setting"><option value="">Any</option><option value="outdoor"${f.setting === 'outdoor' ? ' selected' : ''}>Outdoor</option><option value="indoor"${f.setting === 'indoor' ? ' selected' : ''}>Indoor</option></select></label>
      <label>From<input type="date" data-mf="from" value="${esc(f.from ?? '')}"></label><label>To<input type="date" data-mf="to" value="${esc(f.to ?? '')}"></label>
      ${Object.values(f).some(Boolean) ? '<button class="mini" data-clearmf="1">Clear filters</button>' : ''}</div>
    ${DB.pending.length ? `<h2>Waiting for video processing</h2>${table(['Date', 'Where', 'Served First', 'Received First', 'Match ID', 'Video File', ''], DB.pending.map((m) => tr([...whenWhere(m), ...teamOrder(m).map((t) => teamNames(m, t)), esc(m.id), (m.video?.fileName ? videoName(m) : '<span class="dim">not picked yet</span>') + (m.reprocess ? '<br><span class="dim">processing again</span>' : ''), m.reprocess ? `<button class="mini" data-editsetup="${esc(m.id)}">Edit</button> <button class="mini" data-cancelre="${esc(m.id)}">Cancel</button>` : `<button class="mini" data-editsetup="${esc(m.id)}">Edit</button> ${delControl(m.id, 'setup')}`])), 'stack mlist')}<h2 style="margin-top:28px">Processed</h2>` : ''}
    ${rows.length ? `<p class="lead">${rows.length} match${rows.length === 1 ? '' : 'es'}</p>${table(head, body, 'stack mlist')}` : '<p class="empty">No matches fit these filters.</p>'}
  </div></div>`;
}

// ---------- players ----------
function playerMatches(pid, { partner = '', opponent = '', setting: st = '' } = {}) {
  return DB.matches.filter((m) => {
    const t = teamOf(m, pid);
    if (!t) return false;
    if (st && m.venue?.setting !== st) return false;
    if (partner && !m.teams[t].includes(partner)) return false;
    if (opponent && !m.teams[other(t)].includes(opponent)) return false;
    return true;
  });
}
function summary(pid, ms) {
  const rms = ms.map((m) => DB.rm.get(m.id));
  const s = computeStats(rms).players[pid];
  const games = rms.reduce((a, rm) => a + rm.games.length, 0);
  // Records are in games, not matches.
  const wins = rms.reduce((a, rm) => a + rm.games.filter((g) => g.winnerTeam === teamOf(rm.match, pid)).length, 0);
  const losses = rms.reduce((a, rm) => a + rm.games.filter((g) => g.winnerTeam && g.winnerTeam !== teamOf(rm.match, pid)).length, 0);
  return { s, games, wins, losses, matches: ms.length };
}
const PAGES = [['results', 'Overall: Results'], ['detail', 'Overall: Detail'], ['serving', 'Serving'], ['returning', 'Returning'], ['third', '3rd Shots'], ['drives', 'Drives'], ['drops', 'Drops'], ['kdrives', 'Kitchen Drives'], ['kdrops', 'Kitchen Drops'], ['dinks', 'Dinks'], ['speedups', 'Speed-Ups'], ['counters', 'Counters'], ['lobs', 'Lobs'], ['smashes', 'Overhands'], ['resets', 'Resets']];
// Serving and Returning have two views: Overall and Rally Progression. Sorting is remembered per view.
const hasProg = (V) => ['serving', 'returning'].includes(V.page) && V.sub === 'prog';
const sortKey = (V) => `${V?.page}${hasProg(V ?? {}) ? ':prog' : ''}`;
const LOCH = { net: 'Net', short: 'Short', wide_left: 'WL', wide_right: 'WR', long: 'Long' };
const THIRD_TYPES = [['drive', 'Drive'], ['drop', 'Drop'], ['lob', 'Lob'], ['all', 'Total']];
// Hover help for column headers (title attribute). Keys are the header text.
const TIP = {
  Read: 'Shots whose flight was clear enough to estimate a speed, of all shots of this kind', Avg: 'Average estimated speed off the paddle, mph', Top: 'Fastest estimated speed off the paddle, mph. Tap to see the shot',
  '#': 'Count of these shots', 'W': 'Winner: this shot was the last good one and a clean winner', 'Opp E': 'Opponent error: this shot was the last good one and the opponent then erred',
  'E': 'Error: the rally was lost on this shot or a violation', 'E %': 'Errors as a share of #', 'Ult W': 'Ultimately won: the team went on to win the rally',
  'Ult W %': 'Share of rallies the team went on to win', 'Ult L': 'Ultimately lost: the team went on to lose the rally', 'Aces': 'Serves that were the last good shot (W + Opp E), including return errors',
  'Ace %': 'Aces as a share of serves', 'G': 'Games played', 'GW': 'Games won', 'GL': 'Games lost', 'GW %': 'Share of games won', 'PF': 'Points for', 'PA': 'Points against',
  'LSW': 'Last shot winners: rallies won with this player\'s shot as the last good one (W + Opp E)', 'BB': 'Body bags: winners that hit an opponent', 'BBA': 'Body bags against: times this player was hit by an opponent\'s winner (who was hit is tagged in review)', 'Erne': 'Ernes (tagged in review)', 'ATP': 'Around the post (tagged in review)',
  'In': 'Net cords that stayed in', 'Out': 'Net cords that went out', 'Net Cord': 'Hits that clipped the top of the net',
  'LSW/G': 'Last shot winners per game', 'W/G': 'Winners per game', 'E/G': 'Errors per game', 'W/E': 'Winners per error', 'Viol': 'Violations: kitchen, two-bounce and other (also counted in E)',
  'SUE': 'Set-up errors: the shot just before an opponent\'s winner (tagged in review, not in E)', 'Rallies': 'Rallies with at least one of these shots by the player', '% of 3rd': 'Share of this player\'s 3rd shots of this type',
  'Net': 'Errors into the net', 'Short': 'Serves that landed short of the service box, or shots that hit the ground before reaching the net', 'WL': 'Errors wide left', 'WR': 'Errors wide right', 'Long': 'Errors long',
  'Shots': 'What happened on these shots', 'E Location': 'Where the errors went', 'Ends After': 'Every rally by its last good shot; W = won, L = lost',
  'Total Rallies': 'Every rally played', 'Serve Rallies': 'Rallies the player\'s team served', 'Return Rallies': 'Rallies the player\'s team returned', 'Type': 'Shot type', 'Player': '',
};
const tipFor = (h) => {
  const k = String(h).replace(/<[^>]*>/g, '').trim();
  if (TIP[k]) return TIP[k];
  if (/^\d+\+?( \((W|L)\))?$/.test(k)) return k.endsWith('+') ? `Rallies whose last good shot was ${k.slice(0, -1)} or later` : `Rallies whose last good shot was shot ${parseInt(k, 10)}; ${k.includes('(W)') ? 'W = this player\'s side won them' : 'L = this player\'s side lost them'}`;
  if (/^(Serve|Return|\d+(st|nd|rd|th)\+? Shot)$/.test(k)) return `Hits at this shot number: ${k}`;
  return '';
};
const tipAttr = (h) => { const t = tipFor(h); return t ? ` title="${esc(t)}"` : ''; };
// Table with an optional second header row. A column is { h, f, grp, cls }: columns sharing grp get one
// spanning label above them; cls 'sep' draws a heavy line on the right, 'w'/'l' shade wins/losses.
function gtable(cols, rows, { first = 'Player', sort = null, link = null } = {}) {
  const grouped = cols.some((c) => c.grp);
  // With sort ({ col, dir }), headers are buttons: click sorts high to low, click again flips.
  const arrow = (k) => (sort ? `<span class="sarr${sort.col === k ? ' on' : ''}">${sort.col === k ? (sort.dir > 0 ? '▲' : '▼') : '⇅'}</span>` : '');
  // The button sits inside the header, so it carries the header's hover help too (its own title would hide the header's).
  const hd = (k, h) => (sort ? `<button class="sortb" data-sort="${k}" title="${esc(tipFor(k === 'name' ? 'Player' : h))}">${arrow(k)}${h}</button>` : h);
  let top = `<th${grouped ? ' rowspan="2"' : ''} class="lefthead">${hd('name', first)}</th>`; let sub = '';
  for (let i = 0; i < cols.length; i++) {
    const c = cols[i];
    if (!c.grp) { top += `<th class="n ${c.cls ?? ''}"${grouped ? ' rowspan="2"' : ''}${tipAttr(c.h)}>${hd(i, c.h)}</th>`; continue; }
    let j = i; while (j + 1 < cols.length && cols[j + 1].grp === c.grp) j++;
    top += `<th class="grp ${cols[j].cls?.includes('sep') ? 'sep' : ''}" colspan="${j - i + 1}"${tipAttr(c.grp)}>${c.grp}</th>`;
    for (let k = i; k <= j; k++) sub += `<th class="n ${cols[k].cls ?? ''}"${tipAttr(cols[k].h)}>${hd(k, cols[k].h)}</th>`;
    i = j;
  }
  // link(path, value, column, row): with a row base and a column path, a number above 0 can open its plays.
  const cellHtml = (c, r) => {
    const v = c.f(r.x);
    if (!link || r.base == null || c.p == null || !(Number(String(v).replace(/<[^>]*>/g, '')) > 0)) return v;
    return link(c.p ? (r.base ? `${r.base}.${c.p}` : c.p) : r.base, v, c, r);
  };
  const body = rows.map((r) => `<tr ${r.attrs ?? ''}>${`<td class="${r.cls ?? ''}">${r.label}</td>`}${cols.map((c) => `<td class="n ${c.cls ?? ''}">${cellHtml(c, r)}</td>`).join('')}</tr>`).join('');
  return `<div class="scroll"><table class="stats wide-stats"><thead><tr>${top}</tr>${grouped ? `<tr>${sub}</tr>` : ''}</thead><tbody>${body}</tbody></table></div>`;
}
// p: the number's path inside a player's Stats block (engine/pages.js), so the player page can open its plays.
const C = (h, f, cls, grp, p) => ({ h, f, cls, grp, p });
// Rally Progression columns: one group per shot number (#, Ult W, W, E, Opp E), heavy line between groups.
// x.prog is a progression block; with x.who and mid, each number is a drill-down button (match page).
const progCols = (side) => (side === 'serve' ? PROG_SERVE : PROG_RETURN).flatMap((k) => PROG_STATS.map(([f, h], i) => C(h, (x) => {
  const v = x.prog[side][k][f];
  return x.mid && v ? `<button class="dn" data-drill="prog:${k}:${f}" data-mid="${esc(x.mid)}" data-who="${esc(x.who)}" data-label="${esc(`${PROG_LABEL[k]} ${h}`)}">${v}</button>` : v;
}, i === PROG_STATS.length - 1 ? 'sep' : '', PROG_LABEL[k])));
const PROG_NOTE = '# is hits at that shot number. Ult W: the hitter\'s team went on to win the rally. W: this was the last good shot, a winner. E: the shot before was the last good one, so this hit lost the rally (serve faults count on Serve). Opp E: this was the last good shot and the opponent then erred. A return error is Opp E on the Serve and E on the Return. 11th+ and 12th+ pool every later shot.';
const ratio = (a, b) => (b ? (a / b).toFixed(2) : '–');
// "Ends After" columns: last good shot buckets, labelled W or L from the player's side.
const endsCols = (keys, wins, get) => keys.map((k, i) => C(k.endsWith('+') ? k : `${k} (${wins(Number(k)) ? 'W' : 'L'})`, (x) => get(x)[k], k.endsWith('+') ? '' : (wins(Number(k)) ? 'w' : 'l'), 'Ends After', `ends.${k}`));
// Every shot page uses the same columns: # | W, Opp E, E, E % | E Location | (Rallies,) Ult W, Ult W %, Ult L.
// get(x) returns that page's shot block (engine/pages.js). Aces (serves only) = W + Opp E on the serve.
function shotCols(get, locList, { aces = false, rallies = false } = {}) {
  const P = pctOf;
  const lc = locList.map((l, i) => C(LOCH[l], (x) => get(x).eLoc[l], i === locList.length - 1 ? 'sep' : '', 'E Location', `eLoc.${l}`));
  return [
    C('#', (x) => get(x).count, '', 'Shots', 'count'),
    ...(aces ? [C('Aces', (x) => get(x).w + get(x).oe, '', 'Shots', 'aces'), C('Ace %', (x) => P(get(x).w + get(x).oe, get(x).count), '', 'Shots')] : []),
    C('W', (x) => get(x).w, '', 'Shots', 'w'), C('Opp E', (x) => get(x).oe, '', 'Shots', 'oe'), C('E', (x) => get(x).e, '', 'Shots', 'e'), C('E %', (x) => P(get(x).e, get(x).count), 'sep', 'Shots'),
    ...lc,
    ...(rallies ? [C('Rallies', (x) => get(x).rallies, '', 'Rallies', 'rallies')] : []),
    C('Ult W', (x) => get(x).ultW, '', 'Rallies', 'ultW'), C('Ult W %', (x) => P(get(x).ultW, get(x).rallies), '', 'Rallies'), C('Ult L', (x) => get(x).rallies - get(x).ultW, 'sep', 'Rallies', 'ultL'),
  ];
}
const ALL_LOCS = ['net', 'short', 'wide_left', 'wide_right', 'long'];
const RALLY_LOCS = ALL_LOCS; // "short" on a rally shot = hit the ground before reaching the net
function pageColumns(page) {
  const P = pctOf;
  const g = (x, v) => (x.games ? (v / x.games).toFixed(1) : '–');
  switch (page) {
    case 'results': return [C('G', (x) => x.games), C('GW', (x) => x.gameWins), C('GL', (x) => x.gameLosses), C('GW %', (x) => P(x.gameWins, x.gameWins + x.gameLosses)), C('PF', (x) => x.pf), C('PA', (x) => x.pa, 'sep'),
      ...[['Total Rallies', (x) => [x.ralliesWon, x.ralliesLost]], ['Serve Rallies', (x) => [x.serveRallies.won, x.serveRallies.lost]], ['Return Rallies', (x) => [x.returnRallies.won, x.returnRallies.lost]]]
        .flatMap(([grp, wlf]) => [C('Ult W', (x) => wlf(x)[0], '', grp), C('Ult L', (x) => wlf(x)[1], '', grp), C('Ult W %', (x) => P(wlf(x)[0], wlf(x)[0] + wlf(x)[1]), 'sep', grp)])];
    case 'detail': return [C('G', (x) => x.games), C('LSW', (x) => x.lsWins, '', undefined, 'lsWins'), C('W', (x) => x.winners, '', undefined, 'winners'), C('BB', (x) => x.bodyBags, '', undefined, 'bodyBags'), C('Erne', (x) => x.erne, '', undefined, 'erne'), C('ATP', (x) => x.atp, '', undefined, 'atp'), C('LSW/G', (x) => g(x, x.lsWins)), C('W/G', (x) => g(x, x.winners), 'sep'),
      C('E', (x) => x.errors, '', undefined, 'errors'), C('E/G', (x) => g(x, x.errors)), C('W/E', (x) => ratio(x.winners, x.errors), 'sep'),
      C('BBA', (x) => x.bba, '', undefined, 'bba'), C('Viol', (x) => x.violations, '', undefined, 'violations'), C('SUE', (x) => x.setupErrors, 'sep', undefined, 'setupErrors'),
      C('In', (x) => x.netIn, '', 'Net Cord', 'netIn'), C('Out', (x) => x.netOut, '', 'Net Cord', 'netOut')];
    case 'serving': return [C('G', (x) => x.games), ...shotCols((x) => x.serving, ALL_LOCS, { aces: true }), ...endsCols(['2', '3', '4', '5', '6', '7+'], (k) => k % 2 === 1, (x) => x.serving.ends)];
    case 'returning': return [C('G', (x) => x.games), ...shotCols((x) => x.returning, RALLY_LOCS), ...endsCols(['2', '3', '4', '5', '6', '7+'], (k) => k % 2 === 0, (x) => x.returning.ends)];
    case 'third': return [C('Type', (x) => `<span class="typ">${THIRD_TYPES.find(([t]) => t === x.type)[1]}</span>`, 'lt'),
      C('% of 3rd', (x) => P(x.t[x.type].count, x.t.all.count), 'sep'),
      ...shotCols((x) => x.t[x.type], RALLY_LOCS),
      ...endsCols(['3', '4', '5', '6', '7', '8', '9+'], (k) => k % 2 === 1, (x) => x.t[x.type].ends)];
    case 'drives': return shotCols((x) => x.drive, RALLY_LOCS, { rallies: true });
    case 'drops': return shotCols((x) => x.drop, RALLY_LOCS, { rallies: true });
    case 'dinks': return shotCols((x) => x.dink, ['net', 'wide_left', 'wide_right'], { rallies: true });
    case 'speedups': return shotCols((x) => x.speedup, RALLY_LOCS, { rallies: true });
    case 'counters': return shotCols((x) => x.counter, RALLY_LOCS, { rallies: true });
    case 'kdrives': return shotCols((x) => x.kdrive, RALLY_LOCS, { rallies: true });
    case 'kdrops': return shotCols((x) => x.kdrop, RALLY_LOCS, { rallies: true });
    case 'lobs': return shotCols((x) => x.lob, RALLY_LOCS, { rallies: true });
    case 'smashes': return shotCols((x) => x.smash, RALLY_LOCS, { rallies: true });
    case 'resets': return shotCols((x) => x.reset, RALLY_LOCS, { rallies: true });
    default: return [];
  }
}
const SHOT_NOTE = 'W: this shot was the last good one, a winner. Opp E: it was the last good one and the opponent erred. E: the rally was lost on this shot. Ult W and Ult L: the team went on to win or lose the rally.';
const PAGE_NOTES = {
  results: 'G is games. GW and GL are games won and lost. PF and PA are points for and against. Ult W and Ult L are rallies won and lost; serve and return rallies count every rally the player\'s team served or received.',
  detail: 'LSW (last shot winners) counts rallies where this player hit the last good shot, a winner or an opponent\'s error. W is clean winners. BB is body bags. E is every rally lost on this player\'s shot or violation, including serve faults. W/E is winners per error. Viol is violations (also in E). SUE is set-up errors (the shot before an opponent\'s winner, not in E). Set-up errors, body bags, Erne and ATP are tagged in review. Net Cord counts this player\'s hits that clipped the top of the net and stayed in (In) or went out (Out).',
  serving: `${SHOT_NOTE} Aces are serves that were the last good shot (W + Opp E), so they include return errors. E is serve faults. Ends After counts every rally on this player's serve by its last good shot, won (W) or lost (L).`,
  returning: `${SHOT_NOTE} # is serves that landed in, the returns this player faced. E is return errors. Ends After counts every rally by its last good shot, won (W) or lost (L).`,
  third: `${SHOT_NOTE} Ends After counts every rally with this player's 3rd shot by its last good shot, won (W) or lost (L).`,
  drives: `${SHOT_NOTE} Drives anywhere from the 3rd shot on. Rallies, Ult W and Ult L count rallies with at least one drive by the player.`,
  drops: `${SHOT_NOTE} Drops anywhere from the 3rd shot on. Rallies, Ult W and Ult L count rallies with at least one drop by the player.`,
  dinks: `${SHOT_NOTE} Rallies, Ult W and Ult L count rallies with at least one dink by the player.`,
  speedups: `${SHOT_NOTE} Rallies, Ult W and Ult L count rallies with at least one speed-up by the player.`,
  counters: `${SHOT_NOTE} A counter is a fast hit near the kitchen, with the opponents near theirs, right after a speed-up or another counter. Rallies, Ult W and Ult L count rallies with at least one counter by the player.`,
  kdrives: `${SHOT_NOTE} A kitchen drive is a fast hit near the kitchen while the opponents are not near theirs. Rallies, Ult W and Ult L count rallies with at least one kitchen drive by the player.`,
  kdrops: `${SHOT_NOTE} A kitchen drop is a slow hit near the kitchen, while the opponents are not near theirs, that lands near the other kitchen. Rallies, Ult W and Ult L count rallies with at least one kitchen drop by the player.`,
  lobs: `${SHOT_NOTE} Lobs anywhere in the rally, including 3rd-shot lobs. Rallies, Ult W and Ult L count rallies with at least one lob by the player.`,
  smashes: `${SHOT_NOTE} An overhand is a fast overhead hit. Rallies, Ult W and Ult L count rallies with at least one overhand by the player.`,
  resets: `${SHOT_NOTE} A reset is a slow hit near the kitchen, with the opponents near theirs, right after a fast hit (speed-up, counter, drive or overhand). Rallies, Ult W and Ult L count rallies with at least one reset by the player.`,
};
function playersView() {
  const V = (ui.pp ??= { page: 'results', sub: '', wing: '', side: '', types: ['drive', 'drop', 'all'] });
  V.sub ??= ''; V.contact ??= '';
  const filt = V.page === 'results' ? {} : { wing: V.wing || undefined, side: V.side || undefined, contact: V.contact || undefined };
  const data = playerPages([...DB.rm.values()], filt);
  const cols = hasProg(V) ? progCols(V.page === 'serving' ? 'serve' : 'return') : pageColumns(V.page);
  let list = [...DB.players.values()].filter((p) => data[p.id]).sort((a, b) => data[b.id].games - data[a.id].games || a.name.localeCompare(b.name));
  // Column sort: numbers from the cell text ("42%", "1.2", "3 / 4" uses the first number); blanks sort last.
  const S = ui.sort?.page === sortKey(V) ? ui.sort : null;
  if (S) {
    const num = (html) => { const v = parseFloat(String(html).replace(/<[^>]*>/g, '').replace(/,/g, '')); return Number.isFinite(v) ? v : null; };
    const val = (p) => {
      if (S.col === 'name') return null;
      const x = V.page === 'third' ? { t: data[p.id].third, type: V.types.includes('all') ? 'all' : V.types[0] } : data[p.id];
      return num(cols[S.col].f(x));
    };
    list = list.map((p) => [p, val(p)]).sort(([a, va], [b, vb]) => {
      if (S.col === 'name') return S.dir * (b.lastName || b.name).localeCompare(a.lastName || a.name) * -1;
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      return S.dir * (va - vb);
    }).map(([p]) => p);
  }
  const sortOpt = { sort: S ?? { col: null, dir: -1 } };
  const segBtn = (key, val, label) => `<button data-pp="${key}" data-v="${val}" aria-pressed="${V[key] === val}">${label}</button>`;
  const who = (p) => `${photo(p.id, 'sm')}${plink(p.id)}`;
  let tableHtml;
  if (V.page === 'third') {
    const types = THIRD_TYPES.filter(([t]) => V.types.includes(t));
    const rows = list.flatMap((p, pi) => types.map(([t, label], i) => ({
      label: i === 0 ? who(p) : '', x: { t: data[p.id].third, type: t },
      cls: `${i === types.length - 1 ? 'grpend' : ''}`, attrs: `class="${i === types.length - 1 ? 'grpend' : ''}${pi % 2 ? ' alt' : ''}"`,
    })));
    tableHtml = gtable(cols, rows, sortOpt);
  } else {
    tableHtml = gtable(cols, list.map((p) => ({ label: who(p), x: data[p.id], attrs: `class="go" data-href="#player-${esc(p.id)}" tabindex="0"` })), sortOpt);
  }
  return `<div class="band"><div class="wrap"><h1>Stats</h1>
    <div class="seg" style="margin-top:14px" role="group" aria-label="Stat page">${PAGES.map(([k, l]) => segBtn('page', k, l)).join('')}</div>
    ${V.page === 'results' ? '' : `<div class="seg" role="group" aria-label="Shot filters">${segBtn('wing', '', 'Both Wings')}${segBtn('wing', 'forehand', 'Forehand')}${segBtn('wing', 'backhand', 'Backhand')}
      <span class="segsep"></span>${segBtn('side', '', 'Both Sides')}${segBtn('side', 'left', 'Left Court')}${segBtn('side', 'right', 'Right Court')}
      <span class="segsep"></span>${segBtn('contact', '', 'Both Hits')}${segBtn('contact', 'volley', 'Volley')}${segBtn('contact', 'bounce', 'Bounce')}</div>`}
    ${V.page === 'third' ? `<div class="seg" role="group" aria-label="Types"><span class="dim seglab">Show</span>${THIRD_TYPES.map(([t, l]) => `<button data-ptype="${t}" aria-pressed="${V.types.includes(t)}">${l}</button>`).join('')}</div>` : ''}
    ${['serving', 'returning'].includes(V.page) ? `<div class="seg" role="group" aria-label="View">${segBtn('sub', '', 'Overall')}${segBtn('sub', 'prog', 'Rally Progression')}</div>` : ''}
    <p class="lead">${hasProg(V) ? PROG_NOTE : PAGE_NOTES[V.page]}</p>
    ${tableHtml}
  </div></div>`;
}

// ---------- Players: search, then the Overall: Results columns for everyone who matches ----------
function playerSearchView() {
  const F = (ui.ps ??= { q: '', hand: '', gender: '', born: '' });
  const data = playerPages([...DB.rm.values()]);
  const q = F.q.trim().toLowerCase();
  const decade = (y) => (y ? `${Math.floor(y / 10) * 10}s` : '');
  const decades = [...new Set([...DB.players.values()].map((p) => decade(p.birthYear)).filter(Boolean))].sort();
  const list = [...DB.players.values()].filter((p) => {
    const names = [p.name, p.firstName, p.lastName, ...(p.nicknames || [])].filter(Boolean).join(' ').toLowerCase();
    if (q && !names.includes(q)) return false;
    if (F.hand && (p.hand ?? 'right') !== F.hand) return false;
    if (F.gender && (p.gender ?? '') !== F.gender) return false;
    if (F.born && decade(p.birthYear) !== F.born) return false;
    return true;
  }).sort((a, b) => (a.lastName || a.name).localeCompare(b.lastName || b.name));
  const rows = list.map((p) => ({ label: `${photo(p.id, 'sm')}${plink(p.id)}`, x: data[p.id] ?? emptyPage(), attrs: `class="go" data-href="#player-${esc(p.id)}" tabindex="0"` }));
  const opt = (key, val, label) => `<option value="${esc(val)}"${F[key] === val ? ' selected' : ''}>${esc(label)}</option>`;
  return `<div class="band"><div class="wrap"><h1>Players</h1>
    <div class="filters">
      <label>Name<input type="search" data-ps="q" value="${esc(F.q)}" placeholder="First, last or nickname" autocomplete="off"></label>
      <label>Hand<select data-ps="hand">${opt('hand', '', 'Any')}${opt('hand', 'right', 'Right')}${opt('hand', 'left', 'Left')}</select></label>
      <label>Gender<select data-ps="gender">${opt('gender', '', 'Any')}${GENDERS.filter(([v]) => v).map(([v, l]) => opt('gender', v, l)).join('')}</select></label>
      <label>Born<select data-ps="born">${opt('born', '', 'Any')}${decades.map((d) => opt('born', d, d)).join('')}</select></label>
    </div>
    <p class="lead">${list.length} player${list.length === 1 ? '' : 's'}. ${PAGE_NOTES.results} Click a player for their page.</p>
    ${list.length ? gtable(pageColumns('results'), rows) : '<p class="empty">No players match.</p>'}
  </div></div>`;
}
// A player with no games yet still gets a row of zeros.
function emptyPage() {
  const z = { won: 0, lost: 0 };
  return { games: 0, gameWins: 0, gameLosses: 0, pf: 0, pa: 0, ralliesWon: 0, ralliesLost: 0, serveRallies: { ...z }, returnRallies: { ...z } };
}

// ---------- Player page Stats tab: every count opens the plays behind it (pdrillPanel), across all matches ----------
const SEC_TITLE = { detail: 'Overall Detail', serving: 'Serving', returning: 'Returning', other: 'Shots', third: '3rd Shots', ended: 'Ended', wing: '', side: '' };
const flt2obj = (flt) => Object.fromEntries((flt || '').split('&').filter(Boolean).map((kv) => kv.split('=')));
// The Stats page's Overall: Results row for this player, from the matches that fit the page's filters.
function playerResults(pid, ms) {
  const pg = playerPages(ms.map((m) => DB.rm.get(m.id)).filter(Boolean))[pid];
  return pg ? `<section data-sec="results"><h2>Overall Results</h2>${gtable(pageColumns('results'), [{ label: '', x: pg }], { first: '' })}</section>` : '';
}
function playerStatSections(pid, ms) {
  const rms = ms.map((m) => DB.rm.get(m.id)).filter(Boolean);
  const pg = playerPages(rms)[pid];
  if (!pg) return '';
  const sec = (id, title, lead, body) => `<section data-sec="${id}"><h2>${title}</h2>${lead ? `<p class="lead">${lead}</p>` : ''}${body}</section>${ui.pdrill?.pid === pid && ui.pdrill.sec === id ? pdrillPanel(pid, ms) : ''}`;
  const link = (id) => (path, v, c, r) => {
    const row = String(r.label ?? '').replace(/<[^>]*>/g, '').trim();
    const label = [SEC_TITLE[id], row, c.flt ? c.h : (c.grp ? `${c.grp} ${c.h}` : c.h)].filter(Boolean).join(' · ');
    return `<button class="dn" data-pdrill="${esc(path)}" data-pflt="${esc(c.flt ?? '')}" data-sec="${id}" data-label="${esc(label)}">${v}</button>`;
  };
  const one = (page, base, id) => gtable(pageColumns(page).filter((c) => c.h !== 'G'), [{ label: '', x: pg, base }], { first: '', link: link(id) });
  const kinds = [['drive', 'Drives', RALLY_LOCS], ['drop', 'Drops', RALLY_LOCS], ['kdrive', 'Kitchen Drives', RALLY_LOCS], ['kdrop', 'Kitchen Drops', RALLY_LOCS], ['dink', 'Dinks', ['net', 'short', 'wide_left', 'wide_right']], ['speedup', 'Speed-Ups', RALLY_LOCS], ['counter', 'Counters', RALLY_LOCS], ['reset', 'Resets', RALLY_LOCS], ['smash', 'Overhands', RALLY_LOCS], ['lob', 'Lobs', RALLY_LOCS], ['other', 'Untyped', RALLY_LOCS]].filter(([k]) => pg[k].count);
  // Forehand/backhand and left/right: the same engine with a filter per column group.
  const split = (a, b, la, lb, key) => {
    const A = playerPages(rms, { [key]: a })[pid]; const B = playerPages(rms, { [key]: b })[pid];
    const rows = [['serving', 'Serve'], ['returning', 'Return'], ['drive', 'Drive'], ['drop', 'Drop'], ['kdrive', 'Kitchen Drive'], ['kdrop', 'Kitchen Drop'], ['dink', 'Dink'], ['speedup', 'Speed-Up'], ['counter', 'Counter'], ['reset', 'Reset'], ['smash', 'Overhand'], ['lob', 'Lob'], ['other', 'Untyped']]
      .filter(([k]) => pg[k].count).map(([k, label]) => ({ label: `<span class="typ">${label}</span>`, x: { a: A?.[k], b: B?.[k] }, base: k }));
    const col = (side, grp, flt, h, f, p, cls = '') => ({ ...C(h, (x) => (x[side] ? f(x[side]) : 0), cls, grp, p), flt, lbl: `${grp} ${h}` });
    const cols = [[a, la, 'a'], [b, lb, 'b']].flatMap(([v, grp, side]) => [
      col(side, grp, `${key}=${v}`, '#', (y) => y.count, 'count'), col(side, grp, `${key}=${v}`, 'W', (y) => y.w, 'w'),
      col(side, grp, `${key}=${v}`, 'Opp E', (y) => y.oe, 'oe'), col(side, grp, `${key}=${v}`, 'E', (y) => y.e, 'e', 'sep')]);
    return gtable(cols, rows, { first: 'Shot', link: link(key === 'wing' ? 'wing' : 'side') });
  };
  const ended = [['winners', 'Winners'], ['endBy.error', 'Errors (missed shots)'], ['endBy.serve_fault', 'Serve faults'], ['endBy.kitchen_violation', 'Kitchen violations'], ['endBy.two_bounce_violation', 'Two-bounce violations'], ['endBy.other_violation', 'Other violations'], ['errors', '<b>Errors total</b>']]
    .map(([path, label]) => ({ label, x: { v: path.split('.').reduce((o, k) => o?.[k], pg) ?? 0 }, base: path }));
  const locs = MISS_LOCATIONS.map((l) => ({ label: LOC[l], x: { v: pg.eLocAll[l] }, base: `eLocAll.${l}` }));
  const vcol = [C('', (x) => x.v, '', undefined, '')];
  return [
    sec('detail', 'Overall Detail', '', one('detail', '', 'detail')),
    sec('serving', 'Serving', '', one('serving', 'serving', 'serving')),
    sec('returning', 'Returning', '', one('returning', 'returning', 'returning')),
    kinds.length ? sec('other', 'Shots by Type', 'Every shot from the 3rd on, by type. Untyped is shots not tagged yet.', gtable(shotCols((x) => x.b, ALL_LOCS, { rallies: true }), kinds.map(([k, label]) => ({ label: `<span class="typ">${label}</span>`, x: { b: pg[k] }, base: k })), { first: 'Shot', link: link('other') })) : '',
    sec('third', '3rd Shots', '', gtable(pageColumns('third').slice(1), [...THIRD_TYPES.filter(([t]) => t !== 'lob' || pg.third.lob.count), ...(pg.third.untyped.count ? [['untyped', 'Untyped']] : [])].map(([t, label]) => ({ label: `<span class="typ">${label}</span>`, x: { t: pg.third, type: t }, base: `third.${t}`, attrs: t === 'all' ? 'class="grpend"' : '' })), { first: 'Type', link: link('third') })),
    sec('ended', 'How Rallies Ended', 'Rallies that ended on this player: clean winners, and errors by kind. Errors total includes serve faults and violations.',
      `<div class="grid2"><div>${gtable(vcol, ended, { first: '', link: link('ended') })}</div><div><h3>E Location</h3>${gtable(vcol, locs, { first: '', link: link('ended') })}</div></div>`),
    sec('wing', 'Forehand and Backhand', 'Each shot type on each wing.', split('forehand', 'backhand', 'Forehand', 'Backhand', 'wing')),
    sec('side', 'Left and Right Court', 'Where the player stood at contact, relative to their partner.', split('left', 'right', 'Left Court', 'Right Court', 'side')),
  ].join('');
}
// The plays behind one player-page number, oldest first, next to the video of the play picked.
function pdrillPanel(pid, ms) {
  const D = ui.pdrill;
  const rms = ms.map((m) => DB.rm.get(m.id)).filter(Boolean);
  const out = playerPages(rms, flt2obj(D.flt), { collect: pid });
  const parts = D.path.split('.');
  const leaf = parts.at(-1); const base = parts.slice(0, -1).join('.');
  let items;
  if (leaf === 'aces') items = [...(out.plays.get(`${base}.w`) ?? []), ...(out.plays.get(`${base}.oe`) ?? [])];
  else if (leaf === 'ultL') items = (out.plays.get(`${base}.rallies`) ?? []).filter((it) => it.entry.derived.winnerTeam !== teamOf(it.rm.match, pid));
  else items = out.plays.get(D.path) ?? [];
  const pb = playsBody(items, D.cur);
  items = pb.items;
  const FL = { forehand: 'Forehand', backhand: 'Backhand', left: 'Left Court', right: 'Right Court' };
  const filt = D.flt ? `${FL[D.flt.split('=')[1]] ?? D.flt} · ` : '';
  return `<section class="drill"><div class="drill-h"><h2>${esc(filt)}${esc(D.label)} · ${nm(pid)} <span class="dim">(${items.length})</span></h2><span class="drill-b">${playAllBtn()}<button class="mini" data-pdrillclose="1">Close</button></span></div>
    ${pb.html}</section>`;
}
// ---------- Search: plain English (typed or dictated) -> the plays that match, with video ----------
const SEARCH_EXAMPLES = ['my backhands this game', 'winners this game', 'times they hit it into the net', '3rd shot drops', 'my partner speed-ups', 'body bags'];
function searchBox(page, scopeHint) {
  const S = ui.search?.page === page ? ui.search : null;
  return `<form class="qbox" data-qform="${esc(page)}" role="search"><input type="search" name="q" enterkeyhint="search" autocomplete="off" value="${esc(S?.text ?? '')}" placeholder="Search plays, e.g. my backhand winners in game 2" aria-label="Search plays">${SpeechRec ? `<button class="qmic" type="button" data-qmic="1" title="${touchScreen() ? 'Opens the keyboard: tap its mic and speak' : 'Click and say what you want to see'}" aria-label="Search by voice"><svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><path fill="currentColor" d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V21h2v-3.08A7 7 0 0 0 19 11h-2z"/></svg></button>` : ''}<button class="hbtn gold" type="submit">Search</button></form>
    ${S ? '' : `<p class="qex dim">Type or dictate (the mic on your phone keyboard works). ${esc(scopeHint)} Try: ${SEARCH_EXAMPLES.map((x) => `<button type="button" class="qchip" data-qex="${esc(x)}" data-qpage="${esc(page)}">${esc(x)}</button>`).join(' ')}</p>`}`;
}
// Voice search: the browser's own speech recognition (Chrome, Edge, Safari on Mac and iPhone). Tap the mic, speak,
// and the search runs as soon as you stop. Browsers without it (Firefox) just don't show the mic.
const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition || null;
// Voice: ONE recognizer, reused for every search (iPhone Safari tends to hear nothing from a second, new recognizer).
// A small status line under the box shows what the browser reports (listening, heard you, finished, or the error),
// so a problem on a phone can be described. Each listen also finishes itself: on a final result, after 1.5 s with
// no new words, or after 12 s, because Safari doesn't always report that it stopped.
const V = { rec: null, state: 'idle', page: null, heard: '', before: '', quiet: null, total: null, stopAt: 0, log: [] };
const vInput = () => document.querySelector(`[data-qform="${CSS.escape(V.page ?? '')}"] input[name=q]`);
const vMic = () => document.querySelector(`[data-qform="${CSS.escape(V.page ?? '')}"] [data-qmic]`);
function vStatus(txt) { V.log.push(txt); if (V.log.length > 6) V.log.shift(); } // kept for debugging, not shown
function vRecognizer() {
  if (V.rec) return V.rec;
  const rec = new SpeechRec();
  rec.lang = 'en-US'; rec.interimResults = true; rec.maxAlternatives = 1; rec.continuous = false;
  rec.onstart = () => { V.state = 'listening'; vStatus('listening'); };
  rec.onaudiostart = () => {
    vStatus('mic on');
    clearTimeout(V.hint);
    V.hint = setTimeout(() => { if (V.state === 'listening' && !V.heard) { const i = vInput(); if (i) i.placeholder = 'Not hearing you? Tap here and use the keyboard\'s mic instead'; } }, 5000);
  };
  rec.onspeechstart = () => vStatus('hearing you');
  rec.onresult = (e) => {
    let txt = '';
    for (const r of e.results) txt += r[0].transcript;
    V.heard = txt; const i = vInput(); if (i) i.value = txt;
    clearTimeout(V.quiet); clearTimeout(V.hint);
    if (e.results[e.results.length - 1].isFinal) vFinish(true);
    else V.quiet = setTimeout(() => vFinish(true), 1500);
  };
  rec.onerror = (e) => {
    vStatus(`error: ${e.error}`);
    const i = vInput();
    if (i && e.error !== 'aborted') i.placeholder = e.error === 'not-allowed' || e.error === 'service-not-allowed' ? 'Microphone blocked: allow it for this site in your browser settings' : e.error === 'no-speech' ? 'Didn\'t hear anything, tap the mic and try again' : `Voice search failed (${e.error}), tap the mic to try again`;
    vFinish(false);
  };
  rec.onend = () => { vStatus('ended'); vFinish(true); V.state = 'idle'; };
  V.rec = rec;
  return rec;
}
// iPhone: a loaded video holds the phone's audio for playback, and Safari's speech recognition then hears silence
// ("mic on" but nothing heard). So while listening: ask for a play-and-record audio session where Safari supports it,
// and unload the video (remembering where it was), then put it back when listening ends.
function vReleaseAudio() {
  try { if (navigator.audioSession) navigator.audioSession.type = 'play-and-record'; } catch { /* older Safari */ }
  V.videos = [];
  for (const v of document.querySelectorAll('video')) {
    try { v.pause(); } catch { /* ignore */ }
    if (!touchScreen() || !v.getAttribute('src')) continue;
    V.videos.push({ v, src: v.getAttribute('src'), t: v.currentTime || 0 });
    v.removeAttribute('src'); try { v.load(); } catch { /* ignore */ }
  }
}
function vRestoreAudio() {
  try { if (navigator.audioSession) navigator.audioSession.type = 'auto'; } catch { /* ignore */ }
  for (const { v, src, t } of V.videos ?? []) {
    if (v.getAttribute('src')) continue;
    v.setAttribute('src', src);
    if (t) v.addEventListener('loadedmetadata', () => { v.currentTime = t; }, { once: true });
  }
  V.videos = [];
}
function vFinish(search) {
  if (V.state === 'idle' || V.state === 'stopping') return;
  V.state = 'stopping'; V.stopAt = Date.now();
  clearTimeout(V.quiet); clearTimeout(V.total); clearTimeout(V.hint);
  try { V.rec?.stop(); } catch { /* not running */ }
  vRestoreAudio();
  vMic()?.classList.remove('on');
  const i = vInput();
  const text = V.heard.trim();
  vStatus(search && text ? 'searched' : text ? 'stopped' : 'heard nothing');
  if (i) {
    i.placeholder = 'Search plays, e.g. my backhand winners in game 2';
    if (search && text) { i.value = text; i.closest('form').requestSubmit(); } else if (!text) i.value = V.before;
  }
  // If the browser never reports the end, treat it as ended shortly after stopping.
  setTimeout(() => { if (V.state === 'stopping' && Date.now() - V.stopAt >= 1400) V.state = 'idle'; }, 1500);
}
function voiceSearch(btn) {
  const form = btn.closest('[data-qform]');
  if (!form?.querySelector('input[name=q]')) return;
  if (touchScreen()) {
    // Phones: Safari's speech recognition only hears the first search, so the mic opens the keyboard for Apple's own
    // dictation instead. The search runs on its own 2 s after the words stop changing (or tap Search).
    const i = form.querySelector('input[name=q]');
    V.kbd = form.dataset.qform;
    i.value = ''; i.placeholder = 'Tap the mic on your keyboard and speak';
    i.focus();
    return;
  }
  if (V.state === 'listening' || V.state === 'starting') { vFinish(true); return; } // a tap while listening: search now
  if (V.state === 'stopping') {
    // Still winding down from the last search. If that's taking too long, start over with a fresh recognizer.
    if (Date.now() - V.stopAt < 700) return;
    try { V.rec?.abort(); } catch { /* ignore */ }
    V.rec = null; V.state = 'idle';
  }
  V.page = form.dataset.qform; V.heard = ''; V.log = [];
  vReleaseAudio();
  const i = vInput(); V.before = i.value; i.value = ''; i.placeholder = 'Listening… say what you want to see';
  vMic()?.classList.add('on');
  V.state = 'starting'; vStatus('starting');
  V.total = setTimeout(() => vFinish(true), 12000);
  try { vRecognizer().start(); }
  catch (err) {
    // "already started" (Safari kept the old session): restart it with a fresh recognizer.
    vStatus(`restart (${err.name})`);
    try { V.rec?.abort(); } catch { /* ignore */ }
    V.rec = null;
    try { vRecognizer().start(); } catch (e2) { vStatus(`could not start (${e2.name})`); vFinish(false); V.state = 'idle'; }
  }
}
// ctx: { rms (in scope for "all"), me, currentMatchId, currentGame, defaultScope, meName }
function searchPanel(page, ctx) {
  const S = ui.search;
  if (!S || S.page !== page || !S.text.trim()) return '';
  const players = [...DB.players.values()].map((p) => ({ id: p.id, name: p.name ?? p.id, firstName: p.firstName, lastName: p.lastName }));
  const { filter, understood, unknown } = parseQuery(S.text, { players, me: ctx.me });
  const res = runQuery(ctx.rms, filter, ctx);
  const pb = playsBody(res.items, S.cur);
  const what = understood.map((u) => (u === 'me' && ctx.meName ? `me (${ctx.meName})` : u === 'my partner' && ctx.meName ? `${ctx.meName}'s partner` : u));
  const notes = [];
  if (!understood.length) notes.push('I didn\'t recognise anything in that search, so this shows every shot. Try words like backhand, winner, drop, net, volley, or a player\'s name.');
  if (unknown.length) notes.push(`Ignored: ${unknown.map(esc).join(', ')}.`);
  for (const [key, cnt] of Object.entries(res.untagged)) notes.push(`${esc(FIELDS[key].label)}: ${esc(res.trustNote(key))}. ${cnt} shot${cnt === 1 ? '' : 's'} in this search had no ${esc(FIELDS[key].label.toLowerCase())} yet, so they can't show up.`);
  if (filter.who) notes.push('Who hit each shot and how rallies ended come from the video pipeline unless you fixed them in review.');
  const label = filter.mode === 'rallies' ? 'rall' + (res.items.length === 1 ? 'y' : 'ies') : res.items.length === 1 ? 'play' : 'plays';
  return `<section class="drill qres" data-panel="search"><div class="drill-h"><h2>${res.items.length} ${label} <span class="dim">· ${esc(res.scopeLabel)}</span></h2><span class="drill-b">${playAllBtn()}<button class="mini" data-qclose="1">Close</button></span></div>
    <p class="qund">${what.length ? `Searched for: ${what.map((w) => `<span class="qtag">${esc(w)}</span>`).join(' ')}` : ''}</p>
    ${notes.map((x) => `<p class="dim qnote">${x}</p>`).join('')}
    ${pb.html}</section>`;
}
// Continuous play: each list item's clip runs from its ▶ time to clipEnd, then the next item plays.
function clipEnd(r, shot, t) {
  const ts = (r.shots ?? []).map((x) => Number(x.t)).filter(Number.isFinite);
  const rallyEnd = Math.max(Number(r.tEnd) || 0, ...ts, t);
  return shot > 0 ? Math.min(t + 4, rallyEnd + 1.5) : rallyEnd + 2;
}
const playAllBtn = (cls = 'mini') => `<button class="${cls}${ui.playAll ? ' on' : ''}" data-playall="1" aria-pressed="${!!ui.playAll}" title="Play every clip in this list, one after another">${ui.playAll ? '❚❚ Stop playing all' : '▶ Play all'}</button>`;
// The list of plays (oldest first) beside the video of the one picked; shared by player-page numbers and search.
function playsBody(items, curMid) {
  const when = (it) => `${it.rm.match.date ?? ''}${it.rm.match.startTime ?? ''}`;
  // Chronological: oldest match, game, rally and shot first, so Play all runs in the order things happened.
  items = [...items].sort((a, b) => when(a).localeCompare(when(b)) || a.entry.derived.gameIndex - b.entry.derived.gameIndex || a.entry.derived.rallyIndex - b.entry.derived.rallyIndex || a.shot - b.shot);
  const cur = DB.rm.get(curMid)?.match ?? items[0]?.rm.match;
  const hasVid = (m) => !!(m.video?.url || DB.backend?.videoSrc?.(m));
  const SHOW = 300;
  const row = (it) => {
    const m = it.rm.match; const r = it.entry.rally; const d = it.entry.derived; const e = r.ending || {};
    const s = it.shot > 0 ? r.shots?.[it.shot - 1] : null;
    const cv = it.shot >= 2 && s ? contactOf(s, it.shot) : null;
    const what = it.shot > 0 ? [`Shot ${it.shot}`, s?.hitter ? firstName(s.hitter) : '', s?.wing ? (s.wing === 'forehand' ? 'FH' : 'BH') : '', s?.type ? TYPE_FULL[s.type] : '', s?.courtSide ? (s.courtSide === 'left' ? 'LC' : 'RC') : '', cv === 'volley' ? 'Volley' : '', mph(s)].filter(Boolean).join(' · ') : `${r.shots?.length ?? 0} shots`;
    const t = Number((it.shot > 0 ? s?.t : null) ?? r.tStart ?? 0);
    const lead = it.shot > 0 ? 1.5 : 1;
    const novid = DB.backend?.kind === 'drive' && !hasVid(m) ? ' <span class="dim">· no video</span>' : '';
    return `<div class="dr pd${m.id === cur?.id ? '' : ' other'}"><button class="jump" data-t="${t}" data-lead="${lead}" data-end="${clipEnd(r, it.shot, t)}" data-mid="${esc(m.id)}">▶ ${mt(Math.max(0, t - lead))}</button>
      <span class="num">${fmtDay(m.date)} G${d.gameIndex + 1} R${d.rallyIndex + 1} · ${esc(d.scoreCall)}</span><span>${what}${novid}<br><span class="dim">${ENDING[e.type] ?? '?'}${e.player ? ` · ${nm(e.player)}` : ''}${e.missLocation ? ` · ${LOC[e.missLocation]}` : ''}</span></span>
      <a class="mini" href="#review-${esc(m.id)}-g${d.gameIndex + 1}-r${d.rallyIndex + 1}">Fix</a></div>`;
  };
  return { items, html: `<div class="drill-g"><div class="drill-list">${items.slice(0, SHOW).map(row).join('') || '<p class="dim">Nothing to show.</p>'}${items.length > SHOW ? `<p class="dim">Showing the first ${SHOW} of ${items.length}.</p>` : ''}</div>
    <div class="drill-v">${cur ? `<p class="dim">${fmtShort(cur.date)} · ${where(cur)}</p>${videoBox(cur, null, 'Video plays here once this match comes from your Google Drive. Pick a play to jump to its moment.')}` : ''}</div></div>` };
}
// ---------- Player page: Games/Matches tab, one row per game ----------
function playerGamesTable(pid, ms) {
  const rows = [];
  for (const m of [...ms].sort((a, b) => `${b.date}${b.startTime ?? ''}`.localeCompare(`${a.date}${a.startTime ?? ''}`))) {
    const rm = DB.rm.get(m.id);
    if (!rm) continue;
    const t = teamOf(m, pid);
    const partner = m.teams[t].find((q) => q !== pid);
    rm.games.forEach((g, gi) => {
      const x = { rw: 0, rl: 0, sw: 0, sl: 0, tw: 0, tl: 0 };
      for (const { derived: d } of g.rallies) {
        if (d.replay) continue;
        const won = d.winnerTeam === t;
        x[won ? 'rw' : 'rl'] += 1;
        if (d.servingTeam === t) x[won ? 'sw' : 'sl'] += 1; else x[won ? 'tw' : 'tl'] += 1;
      }
      rows.push({
        label: `${fmtShort(m.date)}${rm.games.length > 1 ? ` <span class="dim">G${gi + 1}</span>` : ''}`,
        x: { ...x, where: where(m) || '–', partner: partner ? nm(partner) : '–', opps: m.teams[other(t)].map(nm).join(' & '), wl: g.winnerTeam ? (g.winnerTeam === t ? 'W' : 'L') : '–', pf: g.finalScore[t], pa: g.finalScore[other(t)] },
        attrs: `class="go" data-href="#match-${esc(m.id)}" tabindex="0"`,
      });
    });
  }
  const cols = [
    C('Location', (x) => x.where, 'lt'), C('Partner', (x) => x.partner, 'lt'), C('Opponents', (x) => x.opps, 'lt'),
    C('W/L', (x) => (x.wl === 'W' ? '<b>W</b>' : x.wl)), C('PF', (x) => x.pf), C('PA', (x) => x.pa, 'sep'),
    C('W', (x) => x.rw, '', 'Rallies'), C('L', (x) => x.rl, 'sep', 'Rallies'),
    C('W', (x) => x.sw, '', 'Serve Rallies'), C('L', (x) => x.sl, 'sep', 'Serve Rallies'),
    C('W', (x) => x.tw, '', 'Return Rallies'), C('L', (x) => x.tl, 'sep', 'Return Rallies'),
  ];
  return rows.length ? gtable(cols, rows, { first: 'Date' }) : '<p class="empty">No games fit these filters.</p>';
}

function playerView(pid) {
  const html = playerViewInner(pid);
  if (!['games', 'map'].includes(ui.playerTab) || !html.includes('<!--tabbody-->')) return html;
  // Games/Matches tab: same header and filters, then the list of games instead of the stats.
  const ms = playerMatches(pid, ui.playerFilter);
  if (ui.playerTab === 'map') return `${html.slice(0, html.indexOf('<!--tabbody-->'))}${playerMap(pid, ms)}</div></div>`;
  return `${html.slice(0, html.indexOf('<!--tabbody-->'))}<p class="lead">Every game, newest first. Click a row for the match page.</p>${playerGamesTable(pid, ms)}</div></div>`;
}
function playerViewInner(pid) {
  const p = DB.players.get(pid);
  if (!p) return `<div class="band wrap empty">No player with id ${esc(pid)}.</div>`;
  const f = ui.playerFilter;
  const all = playerMatches(pid);
  const ms = playerMatches(pid, f);
  const x = summary(pid, ms);
  const s = x.s;
  const mates = new Set(); const opps = new Set();
  for (const m of all) { const t = teamOf(m, pid); m.teams[t].forEach((q) => q !== pid && mates.add(q)); m.teams[other(t)].forEach((q) => opps.add(q)); }
  const sel = (key, label, ids) => `<label>${label}<select data-pf="${key}"><option value="">Any</option>${[...ids].map((q) => `<option value="${esc(q)}"${f[key] === q ? ' selected' : ''}>${nm(q)}</option>`).join('')}</select></label>`;
  // Same columns as Overall Results, one row per partner or opponent: most games first, then most wins, then name.
  const splitTable = (ids, key) => gtable(pageColumns('results'), [...ids].map((q) => ({
    q, x: playerPages(playerMatches(pid, { [key]: q }).map((m) => DB.rm.get(m.id)).filter(Boolean))[pid] ?? emptyPage(),
  })).sort((a, b) => b.x.games - a.x.games || b.x.gameWins - a.x.gameWins || nm(a.q).localeCompare(nm(b.q)))
    .map(({ q, x }) => ({ label: plink(q), x })), { first: 'Player' });
  if (!s) return `<div class="band board"><div class="wrap"><h1>${nm(pid)}</h1></div></div><div class="band wrap"><div class="filters">${sel('partner', 'Partner', mates)}${sel('opponent', 'Opponent', opps)}</div><p class="empty">No matches fit these filters.</p></div>`;
  const tb = s.thirdShot.byType;
  const locMax = Math.max(1, ...MISS_LOCATIONS.map((l) => s.endings.missesByLocation[l]));
  const cats = Object.keys(CAT).filter((c) => s.shots.byCategory[c]);
  const cell = (c, k) => s.shots.byCategory[c][k];
  return `<div class="band board"><div class="wrap"><p class="meta">${[p.hand === 'left' ? 'Left-handed' : 'Right-handed', p.birthYear ? `born ${esc(p.birthYear)}` : ''].filter(Boolean).join(' · ')} · ${x.games} games${f.partner || f.opponent || f.setting ? ' (filtered)' : ''}</p><h1>${photo(pid, 'big')}${nm(pid)}</h1>
    <div class="teams" style="grid-template-columns:auto"><div class="team"><span class="res">${x.wins}–${x.losses} in games (GW–GL)</span></div></div></div></div>
  <div class="band"><div class="wrap">
    <div class="filters">${sel('partner', 'Partner', mates)}${sel('opponent', 'Opponent', opps)}<label>Setting<select data-pf="setting"><option value="">Any</option><option value="outdoor"${f.setting === 'outdoor' ? ' selected' : ''}>Outdoor</option><option value="indoor"${f.setting === 'indoor' ? ' selected' : ''}>Indoor</option></select></label></div>
    <div class="seg" role="group" aria-label="Player page"><button data-ptab="stats" aria-pressed="${(ui.playerTab ?? 'stats') === 'stats'}">Stats</button><button data-ptab="games" aria-pressed="${ui.playerTab === 'games'}">Games/Matches</button><button data-ptab="map" aria-pressed="${ui.playerTab === 'map'}">Shot Map</button></div>
    <!--tabbody-->
    ${playerResults(pid, ms)}
    <div class="tiles">
      <div class="tile"><div class="num">${pct(s.rates.rallyWinRate)}</div><div class="lab">Rallies Won %</div></div>
      <div class="tile"><div class="num">${pct(s.rates.servingRallyWinRate)}</div><div class="lab">Pts Won On Serve %</div></div>
      <div class="tile"><div class="num">${pct(s.rates.receivingRallyWinRate)}</div><div class="lab">Return Rallies Won %</div></div>
      <div class="tile"><div class="num">${per(s.endings.errorTotal, x.games)}</div><div class="lab">E/G</div></div>
      <div class="tile"><div class="num">${per(s.endings.winners, x.games)}</div><div class="lab">W/G</div></div>
    </div>
    <section data-sec="partners"><h2>With Each Partner</h2>${splitTable(mates, 'partner')}</section>
    <section data-sec="opponents"><h2>Against Each Opponent</h2>${splitTable(opps, 'opponent')}</section>
    <section><h2>Search ${nm(pid)}'s Plays</h2>${searchBox(`player-${pid}`, `"My" and "me" mean ${DB.players.get(pid)?.firstName ?? nm(pid)} here. Searches all games that fit the filters above unless you say "this game" (the latest).`)}
    ${searchPanel(`player-${pid}`, { rms: [...ms].sort((a, b) => `${b.date}${b.startTime ?? ''}`.localeCompare(`${a.date}${a.startTime ?? ''}`)).map((x) => DB.rm.get(x.id)).filter(Boolean), me: pid, meName: DB.players.get(pid)?.firstName ?? null, currentMatchId: null, currentGame: null, defaultScope: { kind: 'all' } })}</section>
    ${playerStatSections(pid, ms)}
  </div></div>`;
}

// ---------- review ----------
function refresh(m) {
  const rm = replayMatch(m);
  rm.issues = validateMatch(rm);
  DB.rm.set(m.id, rm);
}
const needsReview = (rm, e) => (e.rally.review?.flagged && !e.rally.review?.reviewed)
  || rm.issues.some((i) => i.severity === 'error' && i.game === e.derived.gameIndex && i.rally === e.derived.rallyIndex);
// Fix rally boundaries the sound got wrong: split one rally in two, merge two, or drop a clip that was only noise.
// Edits the match itself (not the draft), then re-scores and reopens review at the same spot. Both halves are flagged.
function restructure(m, g, r, op, at) {
  const rallies = m.games[g].rallies;
  const renum = (shots) => shots.map((s, i) => ({ ...s, n: i + 1 }));
  const flag = (x) => ({ ...x, review: { ...(x.review || {}), flagged: true, reviewed: false, edited: true } });
  const x = rallies[r];
  if (op === 'split' && at >= 1 && at < x.shots.length) {
    const a = x.shots.slice(0, at); const b = x.shots.slice(at);
    const first = flag({ ...x, shots: renum(a), tEnd: a[a.length - 1].t != null ? +(a[a.length - 1].t + 1.5).toFixed(2) : x.tEnd, lastGoodShot: Math.min(x.lastGoodShot, a.length), ending: { type: null, player: null } });
    const second = flag({ ...x, shots: renum(b), tStart: b[0].t != null ? +Math.max(0, b[0].t - 1.5).toFixed(2) : x.tStart, lastGoodShot: Math.max(0, x.lastGoodShot - at), ending: x.ending });
    rallies.splice(r, 1, first, second);
  } else if (op === 'merge' && r < rallies.length - 1) {
    const y = rallies[r + 1];
    rallies.splice(r, 2, flag({ ...x, shots: renum([...x.shots, ...y.shots]), tEnd: y.tEnd, lastGoodShot: y.lastGoodShot ? x.shots.length + y.lastGoodShot : x.shots.length, ending: y.ending }));
  } else if (op === 'dropyes') {
    rallies.splice(r, 1);
    if (!rallies.length && m.games.length > 1) m.games.splice(g, 1);
  } else return;
  m.edited = true;
  (m.structureEdits ??= []).push({ op, game: g, rally: r, at: op === 'split' ? at : undefined, when: new Date().toISOString() });
  refresh(m);
  // Shots now on the wrong team (the serve moved) lose their hitter so review asks again.
  const rm = DB.rm.get(m.id);
  for (const gm of rm.games) for (const e of gm.rallies) {
    (e.rally.shots || []).forEach((s, i) => {
      if (s.hitter && teamOfShot(i + 1, e.derived.servingTeam) !== teamOf(m, s.hitter)) {
        s.hitter = null;
        if (e.rally.review?.reviewed) e.rally.review = { ...e.rally.review, reviewed: false }; // it needs checking again
      }
      // Shot types depend on the shot's number (third-shot types only on shot 3; dinks and speed-ups from shot 4).
      const ok = typesForShot(i + 1);
      if (s.type && !ok.includes(s.type)) s.type = null;
    });
  }
  refresh(m);
  saveMatch(m);
  const keep = Math.min(r, m.games[Math.min(g, m.games.length - 1)].rallies.length - 1);
  startReview(m.id, Math.min(g, m.games.length - 1), Math.max(0, keep), !!ui.review?.all);
  ui.review.hash = location.hash.slice(1); // stay on this rally: the address may name another one
  route();
}
// "(12 of 31 checked)" once a walk through every rally has begun.
function walkNote(rm) {
  const { checked, total } = checkedCount(rm);
  return checked ? ` (${checked} of ${total} checked)` : '';
}
// Two ways in: the rallies that need a look (each leaves the list once saved), or with `all`, every rally in order,
// starting at the first one not checked yet. pos -1 = every rally is checked.
function startReview(matchId, g, r, every = false) {
  ui.review = null;
  const rm = DB.rm.get(matchId);
  if (!rm) return;
  if (every) {
    const queue = everyRally(rm);
    const pos = g != null ? queue.findIndex(([a, b]) => a === g && b === r) : nextUnchecked(rm);
    ui.review = { matchId, queue, pos, all: true, draft: null, note: '' };
    loadDraft();
    return;
  }
  const all = rm.games.flatMap((gm) => gm.rallies);
  let queue = all.filter((e) => needsReview(rm, e)).map((e) => [e.derived.gameIndex, e.derived.rallyIndex]);
  let pos = 0;
  if (g != null) {
    pos = queue.findIndex(([a, b]) => a === g && b === r);
    if (pos < 0) { queue = [[g, r], ...queue]; pos = 0; }
  }
  ui.review = { matchId, queue, pos, draft: null, note: '' };
  loadDraft();
}
function loadDraft() {
  const R = ui.review;
  const m = DB.rm.get(R.matchId).match;
  const [g, r] = R.queue[R.pos] ?? [];
  R.draft = g == null ? null : structuredClone(m.games[g]?.rallies[r] ?? null);
  R.confirmDrop = false;
  R.offTouch = null;
  R.added = null;
  R.timeFor = null;
  R.vmsg = '';
}
const draftChanged = () => {
  const R = ui.review;
  const [g, r] = R?.queue[R.pos] ?? [];
  return !!R?.draft && JSON.stringify(R.draft) !== JSON.stringify(DB.rm.get(R.matchId).match.games[g].rallies[r]);
};
// Each new rally starts at the progress bar, clear of the header that stays at the top of the page.
function showWalk() {
  const el = document.querySelector('.walk');
  if (!el) return;
  const hd = document.querySelector('header');
  el.style.scrollMarginTop = `${(hd && getComputedStyle(hd).position === 'sticky' ? hd.offsetHeight : 0) + 10}px`;
  el.scrollIntoView({ block: 'start' });
}
// Walking every rally: go to another one, unless that would throw away fixes that aren't saved yet.
function walkTo(pos) {
  const R = ui.review;
  if (draftChanged()) { R.note = 'This rally has changes you haven\'t saved. Save them or undo them first.'; route(); return; }
  R.note = '';
  R.pos = pos;
  loadDraft();
  route();
  showWalk();
}
const draftPlace = () => {
  const R = ui.review; const rm = DB.rm.get(R.matchId); const m = rm.match; const x = R.draft;
  const [g, r] = R.queue[R.pos];
  const d = rm.games[g].rallies[r].derived;
  return { m, g, r, x, d, sv: serveView(m, d, x, serveProblem(m, g, r, x)) };
};
// What to say under a hit that was just added.
function addedNote(x, i, was) {
  const s = x.shots[i];
  const who = s.hitter ? DB.players.get(s.hitter)?.name || s.hitter : null;
  return { i, at: i, text: `Added shot ${i + 1}${s.t != null ? ` at ${mt1(s.t)}` : ''}. ${who ? `It's marked as ${who}; change that if it was their partner.` : 'Pick who hit it.'}${x.lastGoodShot !== was ? ` The same team still wins the rally, so the last good shot is now shot ${x.lastGoodShot}.` : ''}${s.tFrom === 'guess' ? ' The time is a guess, halfway between the hits around it. Go to the hit in the video, then tap Use the video\'s spot.' : ''}` };
}
// "+ Add hit here": a missed hit at the moment the video shows. Its place in the list comes from its time.
function addHitHere(v) {
  const R = ui.review;
  if (!R?.draft || v?.tagName !== 'VIDEO') return;
  v.pause();
  const { m, g, r, x, sv } = draftPlace();
  const t = v.currentTime;
  const rallies = m.games[g].rallies;
  const lo = rallies[r - 1]?.shots.at(-1)?.t ?? 0; const hi = rallies[r + 1]?.shots[0]?.t ?? Infinity;
  R.added = null; R.vmsg = ''; R.timeMsg = '';
  if (t <= lo || t >= hi || t < (x.tStart ?? t) - 6 || t > (x.tEnd ?? t) + 6) R.vmsg = `The video is at ${mt1(t)}, outside this rally. Go to the missed hit first.`;
  else {
    const was = x.lastGoodShot;
    const res = insertHitAt(x, t, m, sv);
    if (res.near != null) R.vmsg = `Shot ${res.near + 1} is already at ${mt1(t)}. Go to the exact moment of the missed hit first.`;
    else {
      R.added = addedNote(x, res.i, was);
      R.timeFor = res.i;
      if (ui.bigVid) { ui.ovOn = true; ui.ovEdit = { mid: m.id, g, r, k: res.i }; } // the list is hidden: pick the hitter on the video
    }
  }
  route();
  const row = ui.bigVid ? null : document.querySelector('.shot1.isnew')?.getBoundingClientRect();
  if (row && (row.top < 120 || row.bottom > window.innerHeight - 90)) document.querySelector('.shot1.isnew').scrollIntoView({ block: 'center' });
}
// The serve here doesn't fit the score because an earlier rally went to the wrong team: open that rally with its
// winner turned around. Nothing is saved until Save is tapped there.
function fixServe(k) {
  const R = ui.review;
  if (draftChanged()) { R.note = 'This rally has changes you haven\'t saved. Save them or undo them first.'; route(); return; }
  const [g, r] = R.queue[R.pos];
  const rm = DB.rm.get(R.matchId);
  const m = rm.match;
  const at = R.queue.findIndex(([a, b]) => a === g && b === k);
  if (R.all) R.pos = at;
  else { // look at it first, then come straight back to this one
    if (at >= 0) R.queue.splice(at, 1);
    R.pos = R.queue.findIndex(([a, b]) => a === g && b === r);
    R.queue.splice(R.pos, 0, [g, k]);
  }
  loadDraft();
  const d = rm.games[g].rallies[k].derived;
  const won = d.winnerTeam === 'A' ? 'B' : 'A';
  setWinnerSide(R.draft, won === d.servingTeam ? 'servers' : 'receivers', m, d);
  R.note = `Rally ${k + 1} now goes to ${teamList(m, won)}, so that rally ${r + 1}'s serve fits. Check how it ended, then save. If the point was right before, tap Undo my changes.`;
  route();
  showWalk();
}
// Progress, a way to jump to any rally, and checked rallies that stopped adding up after a fix somewhere else.
function walkBar(rm) {
  const R = ui.review;
  const { checked, total } = checkedCount(rm);
  const at = (i) => { const [g, r] = R.queue[i]; return rm.games[g].rallies[r]; };
  const name = (i) => { const [g, r] = R.queue[i]; return `${rm.games.length > 1 ? `Game ${g + 1}, rally` : 'Rally'} ${r + 1}`; };
  const bad = checkedConflicts(rm);
  const cut = cutOff(rm);
  return `<div class="walk"><div class="walk-row"><b>${checked} of ${total} checked</b>
      <label>Go to <select data-walk="1">${R.pos < 0 ? '<option value="">Pick a rally</option>' : ''}${R.queue.map((_, i) => `<option value="${i}"${i === R.pos ? ' selected' : ''}>${isChecked(at(i)) ? '✓ ' : ''}${name(i)} (${esc(at(i).derived.scoreCall)})</option>`).join('')}</select></label></div>
    <div class="walk-track" role="progressbar" aria-label="Rallies checked" aria-valuemin="0" aria-valuemax="${total}" aria-valuenow="${checked}"><div style="width:${total ? (checked / total) * 100 : 0}%"></div></div>
    ${R.note ? `<p class="flag" role="status">${esc(R.note)}</p>` : ''}
    ${cut.map((c) => `<p class="flag">The score now ends game ${c.game + 1} at rally ${c.endsAt}, so the ${c.hidden === 1 ? 'rally' : `${c.hidden} rallies`} after it can't be shown. Who won one of the earlier rallies is probably wrong. Fix that and ${c.hidden === 1 ? 'it comes' : 'they come'} back.</p>`).join('')}
    ${bad.length ? `<p class="flag">Checked, but the shots and the score don't agree: ${bad.map((i) => `<button class="mini" data-walkto="${i}">${name(i)}</button>`).join(' ')}</p>` : ''}</div>`;
}
const teamList = (m, t) => m.teams[t].map((p) => DB.players.get(p)?.name || p).join(' and ');
function reviewView() {
  const R = ui.review;
  const rm = DB.rm.get(R?.matchId);
  if (!rm) return '<div class="band wrap empty">Nothing to review.</div>';
  const m = rm.match;
  const left = rm.games.flatMap((gm) => gm.rallies).filter((e) => needsReview(rm, e)).length;
  const head = `<div class="band board slim"><div class="wrap"><h1>${R.all ? 'Review every rally' : 'Review rallies'} <span class="meta">${fmtDate(m)} · ${teamOrder(m).map((t) => teamNames(m, t)).join(' vs ')}</span></h1>
    <p class="meta">${R.all ? 'Saving a rally marks it checked. Stop any time and carry on later.' : `${left} still need a look.`} ${DB.backend?.kind === 'drive' ? 'Fixes save to your Google Drive.' : 'Fixes save in this browser until you connect Google Drive.'}</p></div></div>`;
  if (R.all && !R.draft) {
    return `${head}<div class="band"><div class="wrap review">${walkBar(rm)}${checkedCount(rm).checked === checkedCount(rm).total ? '<p class="ok">Every rally in this match is checked. To look at one again, pick it above.</p>' : '<p>Every rally that can be shown is checked.</p>'}<p><a href="#match-${esc(m.id)}">Back to the match</a></p>${tools(m)}</div></div>`;
  }
  if (!R.queue.length || !R.draft) {
    return `${head}<div class="band wrap"><p class="empty">${R.note ? `${esc(R.note)} ` : ''}All flagged rallies in this match are reviewed.</p><p><a href="#review-${esc(m.id)}-all">Review every rally${walkNote(rm)}</a></p><p><a href="#match-${esc(m.id)}">Back to the match</a></p>${tools(m)}</div>`;
  }
  const [g, r] = R.queue[R.pos];
  const d = rm.games[g].rallies[r].derived;
  const x = R.draft;
  const shots = x.shots;
  // When an earlier wrong winner gave the serve to the other team, list the hits by who really serves here.
  const clash = serveProblem(m, g, r, x);
  const sv = serveView(m, d, x, clash);
  const ws = winnerSideFromLastGoodShot(x.lastGoodShot);
  const wt = ws === 'servers' ? sv.servingTeam : sv.receivingTeam;
  const prob = endingProblem(x, m, sv);
  // Checked against the rally as edited.
  const issues = validateRally(x, { ...d, servingTeam: sv.servingTeam, receivingTeam: sv.receivingTeam, winnerTeam: wt }, m)
    .filter((i) => !prob || !/^(Shot \d+ hitter|A missed shot should|Ending |Miss credited|Winner credited)/.test(i.message)); // the ones about the ending show where they can be fixed
  const outcome = ws === 'servers' ? 'Point to the serving team.' : d.serverNumber === 1 ? 'Serve passes to the second server.' : 'Side-out.';
  const orig = m.games[g].rallies[r];
  const changed = JSON.stringify(orig) !== JSON.stringify(x);
  const isRp = (z) => z.ending?.type === 'replay';
  const flipped = isRp(x) !== isRp(orig) || (!isRp(x) && winnerSideFromLastGoodShot(orig.lastGoodShot) !== ws);
  const wrongTeam = sv.servingTeam !== d.servingTeam;
  const teamPlayers = (n) => (n === 1 && wrongTeam ? [...m.teams[sv.servingTeam], ...m.teams[d.servingTeam]] : m.teams[teamOfShot(n, sv.servingTeam)]);
  const cause = clash?.rally != null ? rm.games[g].rallies[clash.rally].derived : null;
  const serveNote = !clash ? '' : `<div class="servefix"><p><b>${nm(clash.heard)} hits the serve here, but the score has ${nm(d.server)} serving.</b> ${cause
    ? `Rally ${clash.rally + 1} looks like the cause. It gives the point to ${esc(teamList(m, cause.winnerTeam))}, and this serve only fits if ${esc(teamList(m, cause.winnerTeam === 'A' ? 'B' : 'A'))} won it.`
    : 'Either the server below is wrong, or an earlier rally has the wrong winner.'}</p>${cause ? `<button class="primary" data-act="fixserve" data-v="${clash.rally}">Fix rally ${clash.rally + 1}</button>` : ''}</div>`;
  const nextBreaks = flipped && breaksNextServe(m, g, r, x);
  const chip = (attrs, label, on, cls = '') => `<button class="chip ${cls}" ${attrs} aria-pressed="${!!on}">${label}</button>`;
  const typeOpts = typesForShot;
  // One compact line per shot: number and time, hitter, type, wing, side, specials, add/remove.
  const first0 = (pid) => DB.players.get(pid)?.firstName || DB.players.get(pid)?.name?.split(' ')[0] || pid;
  // First names keep the line short; use full names when partners share a first name.
  const first = (pid) => { const mates = m.teams[teamOf(m, pid)]; return mates.filter((q) => first0(q) === first0(pid)).length > 1 ? nm(pid) : esc(first0(pid)); };
  const sc = (attrs, label, on, cls = '', title = '') => `<button class="chip sm ${cls}" ${attrs} aria-pressed="${!!on}"${title ? ` title="${title}"` : ''}>${label}</button>`;
  // One-button toggles for wing and court: tap cycles blank -> first -> second -> blank. Teal = F / L, coral = B / R.
  const tog = (act, i, cur, a, b, la, lb, ta, tb) => `<button class="chip sm tg ${cur === a ? 'ta' : cur === b ? 'tb' : ''}" data-act="${act}cyc" data-i="${i}" data-a="${a}" data-b="${b}" title="${esc(cur === a ? ta : cur === b ? tb : 'Not set')}: tap to change">${cur === a ? la : cur === b ? lb : '?'}</button>`;
  const timeBtn = (s, i) => `<button class="st timeb num" data-act="time" data-i="${i}" aria-expanded="${R.timeFor === i}" title="Change when this hit happened">${s.t != null ? `${mt1(s.t)}${s.tFrom === 'guess' ? '?' : ''}` : 'Set'}</button>`;
  // Opened by tapping a hit's time, and after adding a hit.
  const timeRow = (s, i) => `<div class="timerow"><b>Time of shot ${i + 1}</b> <button class="mini" data-act="tvideo" data-i="${i}">Use the video's spot</button> ${s.t != null ? `<button class="mini" data-act="tmove" data-i="${i}" data-v="-0.1">0.1 s earlier</button> <button class="mini" data-act="tmove" data-i="${i}" data-v="0.1">0.1 s later</button>` : ''} <button class="mini" data-act="time" data-i="${i}">Done</button>${R.timeMsg ? `<p class="flag" role="status">${esc(R.timeMsg)}</p>` : ''}</div>`;
  const shotRow = (s, i) => {
    const n = i + 1;
    const lbl = `${n}${n === 1 ? ' S' : n === 2 ? ' R' : ''}`;
    const what = n === 1 ? 'the serve' : n === 2 ? 'the return' : `shot ${n}`;
    const odd = s.hitter && !teamPlayers(n).includes(s.hitter); // marked as a player who can't hit this shot
    return `<div class="shot1${x.lastGoodShot === n ? ' lgs' : ''}${R.added?.i === i ? ' isnew' : ''}">${s.t != null
      ? `<button class="jump sjump sn num" data-t="${Number(s.t)}" data-lead="1.5" title="Play the video from just before ${what}">▶ ${lbl}</button>${timeBtn(s, i)}`
      : `<span class="sn num">${lbl}</span>${timeBtn(s, i)}`}
      <span class="sg"><i class="gl">Hitter</i>${teamPlayers(n).map((p) => sc(`data-act="hit" data-i="${i}" data-v="${esc(p)}"`, first(p), s.hitter === p, `t${spot(m, p)}`, nm(p))).join('')}${odd ? `<span class="flag odd">${first(s.hitter)}?</span>` : ''}</span>
      <span class="sg">${typeOpts(n).length ? '<i class="gl">Type</i>' : ''}${typeOpts(n).map((t) => sc(`data-act="type" data-i="${i}" data-v="${t}"`, TYPE_SHORT[t], s.type === t, '', TYPE_FULL[t])).join('')}</span>
      <span class="sg"><i class="gl">Wing</i>${tog('wing', i, s.wing, 'forehand', 'backhand', 'F', 'B', 'Forehand', 'Backhand')}</span>
      <span class="sg"><i class="gl">Court</i>${tog('side', i, s.courtSide, 'left', 'right', 'L', 'R', 'Left court (left of partner)', 'Right court (right of partner)')}</span>
      <span class="sg">${n >= 2 ? `<i class="gl">Bnce</i>${tog('contact', i, contactOf(s, n), 'bounce', 'volley', 'B', 'V', 'Bounce: hit after it bounced', 'Volley: hit out of the air')}` : ''}</span>
      <span class="sg"><i class="gl">Extra</i>${n >= 3 ? `${sc(`data-act="special" data-i="${i}" data-v="atp"`, 'A', s.special === 'atp', '', 'ATP (around the post)')}${sc(`data-act="special" data-i="${i}" data-v="erne"`, 'E', s.special === 'erne', '', 'Erne')}` : ''}${sc(`data-act="netcord" data-i="${i}"`, 'N', !!s.netCord, '', 'Net cord: clipped the net and still went over')}</span>
      <span class="sx"><button class="mini sm" data-act="ins" data-i="${i}" title="Add a shot after this one">+</button>${shots.length > 1 ? `<button class="mini sm" data-act="del" data-i="${i}" title="Remove this shot">×</button>` : ''}</span></div>`;
  };
  const e = x.ending || {};
  // What about the ending doesn't add up, with the ways to settle it. Saving waits until nothing is left.
  const L = shots.length; const N = x.lastGoodShot;
  const fixBtn = (act, label) => `<button class="jump" data-act="${act}">${label}</button>`;
  const fits = prob === 'unheard' && !clash ? nextServeFits(m, g, r, x) : null;
  const wonBy = (n) => esc(teamList(m, teamOfShot(n, sv.servingTeam)));
  const many = (a, b) => (a === b ? `Shot ${a} is` : `Shots ${a} to ${b} are`);
  const over = e.type === 'error' || !e.touch ? N + 1 : N;
  const late = e.type === 'winner' && !e.touch && L === N + 1 ? shots[N] : null; // still in the list: the other team's missed touch
  const touch = e.touch ?? late; const touchMiss = e.touchMiss ?? (late ? e.missLocation : null);
  const probBox = !prob ? '' : `<div class="servefix">${{
    pick: '<p><b>Pick how the rally ended.</b></p>',
    turns: '<p><b>Fix the hits first.</b> Some are marked as a player whose team can\'t hit that shot (the names with a question mark above).</p>',
    unheard: `<p><b>Shot ${L} can't be both the last good shot and the error.</b> Which was it?${fits == null ? '' : ` The next serve fits if ${esc(teamList(m, fits ? wt : wt === 'A' ? 'B' : 'A'))} won this rally.`}</p>
      <p>${fixBtn('lastmiss', `Shot ${L} was the miss (${wonBy(L + 1)} win)`)} ${fixBtn('lastwin', `Shot ${L} was a winner (${wonBy(L)} win)`)}</p>
      <p>Or shot ${L} was good and the miss after it wasn't heard (${wonBy(L)} win). Who missed it? ${m.teams[teamOfShot(L + 1, sv.servingTeam)].map((p) => chip(`data-act="eplayer" data-v="${esc(p)}"`, nm(p), false, `t${spot(m, p)}`)).join(' ')}</p>`,
    after: `<p><b>${many(over + 1, L)} listed after the rally was over.</b></p><p>${fixBtn('dropafter', over + 1 === L ? `Remove shot ${L}` : `Remove shots ${over + 1} to ${L}`)} ${fixBtn('lastmiss', `Shot ${L} was the miss (${wonBy(L + 1)} win)`)} ${fixBtn('lastwin', `Shot ${L} was a winner (${wonBy(L)} win)`)}</p>`,
    who: `<p><b>Pick who it's credited to.</b></p>`,
    mixed: '<p><b>The ending and the last good shot don\'t go together.</b> Tap the ending again, or the last good shot.</p>',
  }[prob]}</div>`;
  const CONF = { ending: 'how the rally ended', hitters: 'who hit each shot', shots: 'the shot count', types: 'the shot types' };
  const conf = x.confidence ? Object.entries(x.confidence).map(([k, v]) => `${Math.round(v * 100)}% sure of ${esc(CONF[k] ?? k)}`).join(', ') : '';
  return `${head}<div class="band"><div class="wrap review">
    ${R.all ? walkBar(rm) : ''}
    <div class="rv-nav"><button class="jump" data-act="prev" ${R.pos === 0 ? 'disabled' : ''}>Previous</button>
      <span>${R.all ? '' : `<b>${R.pos + 1}</b> of ${R.queue.length} · `}Game ${g + 1}, rally ${r + 1} · <span class="num">${esc(d.scoreCall)}</span>${R.all && isChecked(rm.games[g].rallies[r]) ? ' <b class="ok">✓ Checked</b>' : ''}</span>
      <button class="jump" data-act="next" ${R.pos >= R.queue.length - 1 ? 'disabled' : ''}>Skip</button></div>
    ${!R.all && R.note ? `<p class="flag" role="status">${esc(R.note)}</p>` : ''}
    <div class="rv-grid">
      <div class="rv-main">
        ${serveNote}
        <section><h2>Shots</h2><p class="lead">Tap ▶ to play the video from that shot. × removes a double count. The last good shot is highlighted.</p>
          <p class="lead"><b>Missed hit?</b> Pause the video on it and tap <b>+ Add hit here</b> under the video. Tap any time in the list to change it.</p>
          <p class="dim legend">Type: Dv drive, Dp drop, Kr kitchen drive, Kd kitchen drop, Dk dink, SU speed-up, Ct counter, RS reset, Ov overhand, Lb lob. Wing: tap to switch F forehand / B backhand. Court: tap to switch L / R, where the hitter stood relative to their partner, not which hand. Bnce: tap to switch B bounce / V volley (shots 2 and 3 start as B). Extra: A ATP, E Erne, N net cord.</p>
          <div class="shotlist"><div class="shot1 shead"><span title="Shot number; ▶ plays from just before it">Shot</span><span>Time</span><span title="Who hit it">Hitter</span><span title="Dv drive, Dp drop, Kr kitchen drive, Kd kitchen drop, Dk dink, SU speed-up, Ct counter, RS reset, Ov overhand, Lb lob">Type</span><span title="Tap to switch: F forehand, B backhand">Wing</span><span title="Tap to switch L / R: where the hitter stood relative to their partner, not which hand">Court</span><span title="Tap to switch B bounce / V volley. Shots 2 and 3 must bounce, so they start as B">Bnce</span><span title="A ATP, E Erne, N net cord">Extra</span><span></span></div>${shots.map((s, i) => shotRow(s, i) + (R.added?.at === i ? `<p class="addnote" role="status">${esc(R.added.text)}</p>` : '') + (R.timeFor === i ? timeRow(s, i) : '')).join('')}</div>
          ${shots.some((s, i) => s.hitter && !teamPlayers(i + 1).includes(s.hitter)) ? '<p class="flag">A name with a question mark is a player whose team can\'t hit that shot, because the teams take turns. Usually a hit is missing just before it (tap + on the line above) or one is counted twice (tap ×).</p>' : ''}
          <div class="rv-struct"><span class="dim">Rally boundaries wrong?</span>
            ${shots.length > 1 ? `<label>Split before shot <select data-splitat="1">${shots.slice(1).map((s, k) => `<option value="${k + 1}">${k + 2}${s.t != null ? ` (${mt(s.t)})` : ''}</option>`).join('')}</select></label><button class="mini" data-act="split">Split</button>` : ''}
            ${r < m.games[g].rallies.length - 1 ? '<button class="mini" data-act="merge">Merge with next rally</button>' : ''}
            ${ui.review.confirmDrop ? '<span class="flag">Delete this rally as noise?</span> <button class="mini" data-act="dropyes">Yes, not a rally</button> <button class="mini" data-act="dropno">Keep</button>' : '<button class="mini" data-act="drop">Not a rally</button>'}</div></section>
        <section><h2>How it ended</h2>
        ${probBox}
        <h3>Last good shot</h3><div class="chips">${Array.from({ length: shots.length + (e.touch ? 2 : 1) }, (_, k) => chip(`data-act="lgs" data-v="${k}"`, k === 0 ? '0 (serve fault)' : String(k), x.lastGoodShot === k)).join('')}</div>
        <h3>Ending</h3><div class="chips">${ENDING_TYPES.map((t) => chip(`data-act="etype" data-v="${t}"`, ENDING[t], e.type === t)).join('')}</div>
        ${!e.type || e.type === 'replay' || prob === 'unheard' || prob === 'after' ? '' : `<h3>Credited to</h3><div class="chips">${(e.type === 'serve_fault' ? [sv.server] : m.teams[creditTeam(x, sv)]).map((p) => chip(`data-act="eplayer" data-v="${esc(p)}"`, nm(p), e.player === p, `t${spot(m, p)}`)).join('')}</div>`}
        ${e.type === 'winner' ? `<h3>Body bag</h3><div class="chips">${chip('data-act="bodybag"', 'The winner hit an opponent', e.bodyBag)}</div>
          ${e.bodyBag ? `<h3>Who was hit</h3><div class="chips">${m.teams[wt === 'A' ? 'B' : 'A'].map((p) => chip(`data-act="bbhit" data-v="${esc(p)}"`, nm(p), e.bodyBagHit === p, `t${spot(m, p)}`)).join('')}</div>` : ''}` : ''}
        ${e.type === 'winner' && x.lastGoodShot >= 2 && shots[x.lastGoodShot - 2]?.hitter ? `<h3>Set-up error</h3><div class="chips">${chip('data-act="setup"', `${nm(shots[x.lastGoodShot - 2].hitter)} set it up with a bad shot (shot ${x.lastGoodShot - 1})`, e.setupError)}</div>` : ''}
        ${e.type === 'winner' ? `<h3>Got a paddle on it <span class="dim">(optional)</span></h3><div class="chips">${m.teams[wt === 'A' ? 'B' : 'A'].map((p) => chip(`data-act="touch" data-v="${esc(p)}"`, nm(p), touch?.hitter === p, `t${spot(m, p)}`)).join('')}</div>
          ${touch ? `<h3>Where it went <span class="dim">(optional)</span></h3><div class="chips">${MISS_LOCATIONS.map((l) => chip(`data-act="touchloc" data-v="${l}"`, LOC[l], touchMiss === l)).join('')}</div>
          <p class="dim">${late ? `Shot ${L} is the missed touch, and stays out of the shot count once you save. ` : ''}Still a winner: the touch doesn't count as a shot or an error. Tap the name again if nobody touched it.</p>` : ''}` : ''}
        ${MISS_ENDINGS.has(e.type) ? `<h3>Miss location</h3><div class="chips">${MISS_LOCATIONS.map((l) => chip(`data-act="loc" data-v="${l}"`, LOC[l], e.missLocation === l)).join('')}</div>` : ''}
        ${prob ? '' : `<p class="result">${e.type === 'replay' ? 'Replay: no point, and the same player serves again from the same side.' : `${teamNames(m, wt)} win the rally. ${outcome}`}${flipped ? ' <b>This changes the result, so every later score in the game will be recalculated.</b>' : ''}</p>`}
        ${nextBreaks ? `<p class="flag">Check who won: ${nm(m.games[g].rallies[r + 1].shots[0].hitter)} serves the next rally, and that only fits if ${esc(teamList(m, wt === 'A' ? 'B' : 'A'))} won this one.</p>` : ''}
        <div class="rv-save"><button class="primary" data-act="save"${prob ? ' disabled' : ''}>${prob ? 'Settle how it ended to save' : changed ? 'Save fix and go to next' : 'Looks right, next'}</button>${changed ? '<button class="jump" data-act="reset">Undo my changes</button>' : ''}</div>
      </section>
      </div>
      <aside class="rv-side">
        ${videoBox(m, Number(x.tStart) || 0, `Video plays here once the match comes from your Drive. This rally starts at ${mt(Number(x.tStart) || 0)}.`)}
        ${R.vmsg ? `<p class="flag" role="status">${esc(R.vmsg)}</p>` : ''}
        ${x.tStart != null ? `<p><button class="jump" data-t="${Number(x.tStart) || 0}">Replay this rally</button></p>` : ''}
        <p>${nm(d.server)} serves (server ${d.serverNumber}) to ${nm(d.returner)}.</p>
        <div class="why">${conf ? `<p>${R.all ? '<b>How sure the system was:</b> ' : '<b>Why it\'s here:</b> the system is only '}${conf}.</p>` : ''}${issues.length ? issues.map((i) => `<p class="flag">${esc(namedMsg(i.message, m))}</p>`).join('') : prob ? '' : '<p class="ok">No consistency problems.</p>'}</div>
      </aside>
    </div>
    ${tools(m)}
  </div></div>`;
}
function tools(m) {
  return `<section class="tools"><h3>Your corrections for this match</h3><p class="lead">${m.edited ? `This match includes your corrections${DB.backend?.kind === 'drive' ? ', saved in your Drive' : ', saved in this browser'}.` : 'No corrections saved yet.'}</p>
    <label class="check"><input type="checkbox" data-learn="1"${m.learn === false ? '' : ' checked'}> Use this match's corrections to tune the system (untick for test clips or unusual videos)</label>
    ${endsSection(m)}
    <h3>Partners mixed up?</h3><p class="lead">If the video swapped two partners for the whole match (every shot of one credited to the other), swap them here. It changes every rally of this match, and tapping it again swaps them back.</p>
    <p>${teamOrder(m).map((t) => `<button class="jump" data-act="swap" data-v="${t}">Swap ${nm(m.teams[t][0])} and ${nm(m.teams[t][1])}</button>`).join(' ')}</p>
    <button class="jump" data-act="copy">Copy the corrected match file</button> ${m.edited ? '<button class="jump" data-act="discard">Discard all corrections</button>' : ''}<span id="copyNote" class="dim"></span></section>`;
}
// Where the teams changed ends. The processing worked these out from the setup's rule; fixing them here asks the
// next notebook run to score the match again from its saved readings (no video needed).
function endsSwitchList(m) {
  return (m.rescore?.endSwitches ?? m.endSwitches ?? []).map(Number);
}
function endsSection(m) {
  const R = ui.review;
  const rm = DB.rm.get(m.id);
  const cur = R.ends ?? endsSwitchList(m);
  const near = (t) => cur.some((x) => Math.abs(x - t) < 0.05);
  const call = (g, r) => rm?.games[g]?.rallies[r]?.derived?.scoreCall || '';
  const rows = m.games.map((gm, g) => {
    const t0 = gm.rallies[0]?.tStart;
    const during = gm.rallies.findIndex((x, r) => r > 0 && near(x.tStart));
    return `<div class="row ends-row"><b>Game ${g + 1}</b>
      ${g > 0 && t0 != null ? `<label class="check"><input type="checkbox" data-ends="before" data-g="${g}"${near(t0) ? ' checked' : ''}> Switched before this game</label>` : ''}
      <label>During the game<select data-ends="during" data-g="${g}"><option value="">No switch</option>${gm.rallies.map((x, r) => r === 0 || x.tStart == null ? '' : `<option value="${r}"${during === r ? ' selected' : ''}>Before rally ${r + 1} (${mt(x.tStart)}, ${esc(call(g, r))})</option>`).join('')}</select></label></div>`;
  }).join('');
  const changed = R.ends && JSON.stringify([...R.ends].sort((a, b) => a - b)) !== JSON.stringify(endsSwitchList(m).sort((a, b) => a - b));
  const drive = DB.backend?.kind === 'drive';
  return `<h3>Teams changed ends?</h3><p class="lead">${m.endSwitches?.length ? `The processing has the teams changing ends ${m.endSwitches.length === 1 ? 'once' : `${m.endSwitches.length} times`}${m.endSwitchesFrom === 'review' ? ', where you marked' : ''}.` : 'The processing has the teams on the same ends for the whole video.'} If that's wrong, mark where they really switched. The whole match is then scored again automatically, usually within about 15 minutes. Any other fixes you made to this match are set aside then, so do this first.</p>
    ${m.rescore?.requested && !changed ? `<p class="flag">Waiting to be re-scored with ${m.rescore.endSwitches.length ? `${m.rescore.endSwitches.length} change${m.rescore.endSwitches.length > 1 ? 's' : ''} of ends` : 'no changes of ends'}. <button class="mini" data-act="endscancel">Cancel</button></p>` : ''}
    ${rows}
    ${changed ? `<p>${drive ? '<button class="primary" data-act="endssave">Re-score with these changes</button>' : '<span class="dim">Connect Google Drive to save this.</span>'} <button class="jump" data-act="endsundo">Undo</button></p>` : ''}`;
}
function endsInput(t) {
  const R = ui.review;
  const m = DB.rm.get(R.matchId).match;
  const g = Number(t.dataset.g);
  const gm = m.games[g];
  let cur = R.ends ?? endsSwitchList(m);
  const inGame = (x) => gm.rallies.some((y, r) => r > 0 && Math.abs(y.tStart - x) < 0.05);
  if (t.dataset.ends === 'before') {
    const t0 = gm.rallies[0].tStart;
    cur = cur.filter((x) => Math.abs(x - t0) >= 0.05);
    if (t.checked) cur.push(t0);
  } else {
    cur = cur.filter((x) => !inGame(x));
    if (t.value !== '') cur.push(gm.rallies[Number(t.value)].tStart);
  }
  R.ends = cur.sort((a, b) => a - b);
}
function reviewAct(btn) {
  const R = ui.review;
  const m = DB.rm.get(R.matchId).match;
  const x = R.draft;
  const act = btn.dataset.act;
  const v = btn.dataset.v;
  const i = Number(btn.dataset.i);
  const [g, r] = R.queue[R.pos] ?? [];
  const d = g != null ? DB.rm.get(R.matchId).games[g].rallies[r].derived : null;
  const sv = d && x ? serveView(m, d, x, serveProblem(m, g, r, x)) : d;
  const fixTeams = (from) => {
    // A touch put back in the list may be on the wrong team: keep it on the same court side if possible.
    for (let k = from; k < x.shots.length; k++) {
      const s = x.shots[k];
      const team = teamOfShot(k + 1, sv.servingTeam);
      if (!m.teams[team].includes(s.hitter)) s.hitter = sv.positions[team][s.courtSide === 'left' ? 'left' : 'right'];
      s.n = k + 1;
      if (s.type && !typesForShot(k + 1).includes(s.type)) s.type = null;
    }
    if (x.lastGoodShot > x.shots.length) x.lastGoodShot = x.shots.length;
  };
  if (act === 'fixserve') { fixServe(Number(v)); return; }
  R.timeMsg = ''; R.vmsg = '';
  if (act === 'time') { R.timeFor = R.timeFor === i ? null : i; route(); return; }
  if (act === 'tvideo' || act === 'tmove') {
    const vid = document.querySelector('video#vid');
    const to = act === 'tmove' ? x.shots[i].t + Number(v) : vid?.currentTime;
    if (to == null) R.timeMsg = 'The video isn\'t loaded.';
    else if (!moveHit(x, i, to)) R.timeMsg = `${mt1(to)} isn't between the hits before and after it.`;
    else if (act === 'tmove' && vid) { vid.pause(); vid.currentTime = x.shots[i].t; } // show the moment it moved to
    R.added = null;
    route(); return;
  }
  R.added = null;
  if (['ins', 'del', 'etype', 'lgs', 'dropafter', 'eplayer', 'touch'].includes(act)) R.timeFor = null;
  if (R.all && (act === 'prev' || act === 'next')) { walkTo(R.pos + (act === 'next' ? 1 : -1)); return; }
  if (act === 'prev') { R.note = ''; R.pos -= 1; loadDraft(); }
  else if (act === 'next') { R.note = ''; R.pos += 1; loadDraft(); }
  else if (act === 'hit') { x.shots[i].hitter = v; syncEnding(x, m, serveView(m, d, x, serveProblem(m, g, r, x))); }
  else if (act === 'type') x.shots[i].type = x.shots[i].type === v ? null : v;
  else if (act === 'wing') x.shots[i].wing = x.shots[i].wing === v ? null : v;
  else if (act === 'wingcyc' || act === 'sidecyc' || act === 'contactcyc') {
    const key = act === 'wingcyc' ? 'wing' : act === 'sidecyc' ? 'courtSide' : 'contact';
    const { a, b } = btn.dataset;
    const cur = key === 'contact' ? contactOf(x.shots[i], i + 1) : x.shots[i][key];
    x.shots[i][key] = cur === a ? b : cur === b ? null : a;
  }
  else if (act === 'side') x.shots[i].courtSide = x.shots[i].courtSide === v ? null : v;
  else if (act === 'netcord') { if (x.shots[i].netCord) delete x.shots[i].netCord; else x.shots[i].netCord = true; } // ball clipped the net cord and went over
  else if (act === 'special') { if (x.shots[i].special === v) delete x.shots[i].special; else x.shots[i].special = v; }
  else if (act === 'bodybag') { if (x.ending.bodyBag) { delete x.ending.bodyBag; delete x.ending.bodyBagHit; } else x.ending = { ...x.ending, bodyBag: true }; }
  else if (act === 'bbhit') { if (x.ending.bodyBagHit === v) delete x.ending.bodyBagHit; else x.ending = { ...x.ending, bodyBagHit: v }; }
  else if (act === 'touch') {
    setTouchAside(x);
    // Keep a touch that is turned off until the next rally, so turning it back on (or picking Error) has its real time.
    const off = x.ending.touch?.hitter === v;
    if (off) R.offTouch = { touch: x.ending.touch, miss: x.ending.touchMiss };
    markTouch(x, off ? null : v, R.offTouch?.touch);
  } else if (act === 'touchloc') { setTouchAside(x); if (x.ending.touchMiss === v) delete x.ending.touchMiss; else x.ending = { ...x.ending, touchMiss: v }; }
  else if (act === 'setup') { if (x.ending.setupError) delete x.ending.setupError; else x.ending = { ...x.ending, setupError: true }; }
  else if (act === 'ins' && i === x.shots.length - 1 && x.ending?.touch) restoreTouch(x, fixTeams); // the missing hit is the touch that was kept aside
  else if (act === 'ins') {
    const was = x.lastGoodShot;
    const vid = document.querySelector('video#vid');
    insertHit(x, i, m, sv, vid?.paused ? vid.currentTime : null); // while it plays, the spot is whatever it has reached
    const s = x.shots[i + 1];
    R.added = addedNote(x, i + 1, was);
    R.timeFor = i + 1;
    if (vid && s.tFrom === 'guess' && s.t != null) { vid.pause(); vid.currentTime = s.t; }
  } else if (act === 'del') {
    const was = x.lastGoodShot;
    dropHit(x, i, m, sv);
    R.added = { i: -1, at: Math.max(0, i - 1), text: `Removed shot ${i + 1}.${x.lastGoodShot !== was ? ` The same team still wins the rally, so the last good shot is now ${x.lastGoodShot === 0 ? '0 (a serve fault)' : `shot ${x.lastGoodShot}`}.` : ''}` };
  }
  else if (act === 'lgs') pickLastGoodShot(x, Number(v), m, sv, fixTeams);
  else if (act === 'lastmiss') lastWasMiss(x, m, sv);
  else if (act === 'lastwin') lastWasWinner(x, m, sv);
  else if (act === 'dropafter') dropAfter(x, m, sv);
  else if (act === 'etype') {
    if (v === 'error' && x.ending?.type === 'winner' && !x.ending.touch && R.offTouch && x.shots.length === x.lastGoodShot) {
      markTouch(x, R.offTouch.touch.hitter, R.offTouch.touch);
      if (R.offTouch.miss) x.ending.touchMiss = R.offTouch.miss;
    }
    pickEnding(x, v, m, g, r, sv, fixTeams);
  } else if (act === 'eplayer') credit(x, v, m, sv);
  else if (act === 'loc') x.ending = { ...x.ending, missLocation: v };
  else if (act === 'reset') { R.note = ''; loadDraft(); }
  else if (act === 'save') {
    setTouchAside(x);
    if (endingProblem(x, m, sv)) { route(); return; }
    const orig = m.games[g].rallies[r];
    const changed = JSON.stringify(orig) !== JSON.stringify(x);
    x.review = { ...(x.review || {}), flagged: false, reviewed: true, edited: !!(orig.review?.edited || changed) };
    m.games[g].rallies[r] = x;
    m.edited = true;
    refresh(m);
    R.note = '';
    saveMatch(m);
    if (R.all) { R.queue = everyRally(DB.rm.get(m.id)); R.pos = nextUnchecked(DB.rm.get(m.id), R.pos); loadDraft(); route(); showWalk(); return; }
    R.queue.splice(R.pos, 1);
    if (R.pos >= R.queue.length) R.pos = Math.max(0, R.queue.length - 1);
    loadDraft();
  } else if (['split', 'merge', 'dropyes'].includes(act)) {
    restructure(m, g, r, act, Number(document.querySelector('[data-splitat]')?.value || 0));
    return;
  } else if (act === 'drop' || act === 'dropno') {
    R.confirmDrop = act === 'drop';
  } else if (act === 'swap') {
    // Exchange the two partners' ids everywhere in the games (shots, endings, game starts). Teams keep the same members.
    const [a, b] = m.teams[v];
    const tmp = '\u0000swap\u0000';
    const q = (id) => JSON.stringify(id).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const text = JSON.stringify(m.games).replace(new RegExp(q(a), 'g'), JSON.stringify(tmp)).replace(new RegExp(q(b), 'g'), JSON.stringify(a)).replace(new RegExp(q(tmp), 'g'), JSON.stringify(b));
    m.games = JSON.parse(text);
    m.edited = true;
    (m.playerSwaps ??= []).push({ team: v, players: [a, b], at: new Date().toISOString() });
    refresh(m);
    saveMatch(m);
    if (R.queue.length) loadDraft();
  } else if (act === 'endssave' || act === 'endscancel') {
    if (act === 'endssave') m.rescore = { endSwitches: [...ui.review.ends], requested: new Date().toISOString() };
    else delete m.rescore;
    ui.review.ends = null;
    m.edited = true;
    saveMatch(m);
  } else if (act === 'endsundo') {
    ui.review.ends = null;
  } else if (act === 'copy') {
    navigator.clipboard.writeText(JSON.stringify(m, null, 2))
      .then(() => { document.getElementById('copyNote').textContent = ' Copied.'; })
      .catch(() => { document.getElementById('copyNote').textContent = ' This browser blocked copying.'; });
    return;
  } else if (act === 'discard') {
    DB.backend.dropCorrection(m.id).then((raw) => {
      clearTimeout(ovSaveTimers.get(m.id));
      saves.drop(`match ${m.id}`);
      const fresh = applyMerges(raw, mergeMap(DB.merged));
      DB.matches[DB.matches.findIndex((q) => q.id === m.id)] = fresh;
      refresh(fresh);
      ui.review = null;
      route();
    }).catch(() => { document.getElementById('copyNote').textContent = ' Could not reload the original file.'; });
    return;
  }
  route();
}

// ---------- match setup ----------
const SHIRTS = ['white', 'black', 'gray', 'red', 'orange', 'yellow', 'green', 'blue', 'navy', 'purple', 'pink', 'teal'];
const SLOTS = [['A', 0], ['A', 1], ['B', 0], ['B', 1]];
const normName = (s) => String(s ?? '').toLowerCase().replace(/[^a-z0-9 ]/g, '').replace(/\s+/g, ' ').trim();
function similarPlayers(name) {
  const q = normName(name);
  if (!q) return [];
  return [...DB.players.values()].filter((p) => [p.name, ...(p.nicknames || [])].some((x) => {
    const y = normName(x);
    return y && (y === q || y.startsWith(`${q} `) || q.startsWith(`${y} `) || y.split(' ')[0] === q.split(' ')[0]);
  }));
}
function nextId(prefix, ids) {
  const max = Math.max(0, ...[...ids].map((id) => Number(String(id).slice(prefix.length)) || 0));
  return `${prefix}${String(max + 1).padStart(4, '0')}`;
}
// When the teams change ends during the video (the pipeline relabels the near team from then on).
const SWITCH_RULES = {
  never: null,
  games: { betweenGames: true, midpoint: 'none' },
  games_deciding: { betweenGames: true, midpoint: 'deciding' },
  games_every: { betweenGames: true, midpoint: 'every' },
  every: { betweenGames: false, midpoint: 'every' },
};
const SWITCH_OPTS = (ptw) => {
  const mid = Math.ceil((ptw || 11) / 2);
  return [['never', 'Never (same ends the whole video)'], ['games', 'After each game'],
    ['games_deciding', `After each game, and at ${mid} in the deciding game`], ['games_every', `After each game, and at ${mid} in every game`],
    ['every', `Only at ${mid} in every game`]];
};
// Inbox videos not already named by another waiting setup (the one being edited keeps its own).
function inboxChoices(S) {
  const taken = new Set(DB.pending.filter((p) => p.id !== S.editId).map((p) => p.video?.fileName).filter(Boolean));
  return (DB.inbox || []).filter((v) => !taken.has(v.name)).sort((a, b) => a.name.localeCompare(b.name));
}
// Load a waiting setup back into the form to change it.
function setupFromPending(m) {
  const S = blankSetup();
  const rule = Object.entries(SWITCH_RULES).find(([, r]) => JSON.stringify(r) === JSON.stringify(m.switchEnds ?? null))?.[0] ?? 'never';
  const st = m.midGame ? m.midGameStart : m.firstGameStart;
  const recv = st ? (st.servingTeam === 'A' ? 'B' : 'A') : null;
  Object.assign(S, {
    editId: m.id, video: m.video ? { ...m.video } : null, date: m.date || '', startTime: m.startTime || '', courtId: m.venue?.courtId || '',
    temperatureF: m.temperatureF ?? '', windMph: m.weather?.windMph ?? '', gustMph: m.weather?.gustMph ?? '', conditions: m.weather?.conditions ?? '', slots: { A: [...m.teams.A], B: [...m.teams.B] }, shirts: { ...(m.shirts || {}) },
    firstServer: m.midGame ? (st?.server || '') : (st ? st.right[st.servingTeam] : ''), receiverRight: m.midGame ? (st?.receiverRight || '') : (st ? st.right[recv] : ''),
    midGame: !!m.midGame, mgCall: m.midGameStart?.call || '', pointsToWin: m.format?.pointsToWin ?? 11, gamesToWin: m.format?.gamesToWin ?? 2,
    switchEnds: rule, answer: (m.answerKey?.scores || []).map((x) => x.join('-')).join(', '), notes: m.answerKey?.notes || '',
    reprocess: !!m.reprocess,
    corners: (m.court?.corners || []).map((c) => [...c]), cornersFrom: m.court?.from === 'previous' ? (m.court.fromLabel || 'an earlier match') : null,
  });
  for (const k of Object.keys(S.shirts)) if (S.shirts[k] == null) delete S.shirts[k];
  for (const k of m.weather?.auto || []) S.wxAuto[k] = S[k]; // filled in by a lookup, not typed: a new date or court may change them
  if (WX.every((k) => S[k] !== '')) S.wxKey = wxKeyOf(S);
  weatherSoon(S);
  return S;
}
// "Process again": a setup rebuilt from a processed match (same id), so the notebook runs its video again.
function setupFromMatch(m) {
  const su = m.setup || {};
  const g0 = m.games?.[0]?.start || {};
  const mid = su.midGame ?? ('score' in g0);
  const fg = su.firstGameStart || (!mid && g0.servingTeam ? { servingTeam: g0.servingTeam, right: g0.right } : null);
  const mg = su.midGameStart || (mid ? { servingTeam: g0.servingTeam, server: g0.server, receiverRight: g0.right?.[other(g0.servingTeam)], call: null } : null);
  const S = setupFromPending({ ...m, midGame: mid, firstGameStart: fg, midGameStart: mg, court: su.court || null, video: m.video ? { fileName: m.video.fileName, size: m.video.size ?? null, durationSec: m.video.durationSec ?? null } : null });
  S.reprocess = true;
  S._src = DB.backend?.videoSrc?.(m) || null; // the 720p playback copy in Drive: plays in any browser
  if (S._src) setTimeout(() => loadFrame(S), 0);
  if (!S.courtId && m.venue?.court) S.courtId = DB.courts.find((c) => normName(c.name) === normName(m.venue.court))?.id || '';
  return S;
}
function blankSetup() {
  return {
    video: null, date: '', startTime: '', courtId: '', newCourt: blankCourtForm(), temperatureF: '', windMph: '', gustMph: '', conditions: '',
    gps: null, wxAuto: {}, wxKey: '', wxNote: '', dtAuto: null,
    slots: { A: ['', ''], B: ['', ''] }, shirts: {}, firstServer: '', receiverRight: '',
    corners: [], cornersFrom: null, frame: null, frameMsg: '', frameAt: 20,
    pointsToWin: 11, gamesToWin: 2, answer: '', notes: '', adding: null, newP: { firstName: '', lastName: '', nicknames: '', hand: 'right' }, dupes: [], errors: [], saved: null,
  };
}
// ---------- weather ----------
// Fills temperature, wind and conditions from the date, start time and place, as soon as all three are known. The
// place is the video's own GPS position when the file has one, else the court's city. A value you typed is never
// replaced; one an earlier lookup filled in is.
const WX = ['temperatureF', 'windMph', 'gustMph', 'conditions'];
const setupCourt = (S) => (S.courtId === '__new' ? S.newCourt : DB.courts.find((c) => c.id === S.courtId));
function wxKeyOf(S) {
  const c = setupCourt(S);
  if (!c || !S.date || !S.startTime) return '';
  return JSON.stringify([S.date, S.startTime, c.setting, S.gps ? [S.gps.lat, S.gps.lon] : [c.city?.trim(), c.state?.trim()]]);
}
let wxTimer = null;
function wxShow(S, note) {
  S.wxNote = note;
  if (ui.setup !== S) return;
  // Update the boxes in place: redrawing the page would interrupt typing.
  for (const k of WX) { const el = view.querySelector(`[data-s="${k}"]`); if (el && el.value !== String(S[k])) el.value = S[k]; }
  const el = document.getElementById('wxNote');
  if (el) el.textContent = note;
}
function wxPut(S, got) {
  for (const k of WX) {
    if (S[k] !== '' && String(S[k]) !== String(S.wxAuto[k])) continue; // typed by hand
    S[k] = got?.[k] ?? '';
    if (S[k] === '') delete S.wxAuto[k]; else S.wxAuto[k] = S[k];
  }
}
function weatherSoon(S, wait = 700) { clearTimeout(wxTimer); wxTimer = setTimeout(() => lookupWeather(S), wait); }
async function lookupWeather(S, force) {
  const key = wxKeyOf(S);
  if (S.saved || (key === S.wxKey && !force)) return;
  S.wxKey = key;
  wxPut(S, null); // values from the old date or place no longer apply
  const c = setupCourt(S);
  if (!key) return wxShow(S, '');
  if (c.setting === 'indoor') return wxShow(S, 'Indoor court, so the weather is not looked up.');
  if (!S.gps && !(c.city?.trim() && c.state?.trim())) return wxShow(S, 'Add this court\'s city and state to fill in the weather.');
  if (new Date(`${S.date}T${S.startTime}`) > new Date()) return wxShow(S, 'This date and time are in the future, so there is no weather to look up yet.');
  wxShow(S, 'Looking up the weather...');
  try {
    const at = S.gps ? { ...S.gps, name: 'the place the video was recorded' } : await findCity(c.city, c.state);
    if (S.wxKey !== key) return;
    if (!at) return wxShow(S, `Couldn't find ${c.city}, ${c.state} on the map. Check the spelling, or type the weather in.`);
    const got = await weatherFor({ ...at, date: S.date, time: S.startTime });
    if (S.wxKey !== key) return;
    if (!got) return wxShow(S, 'No weather was recorded for that date. You can type it in.');
    wxPut(S, got);
    wxShow(S, `Filled in for ${at.name} at ${fmtTime(S.startTime)}, from Open-Meteo. Change anything that looks wrong.`);
  } catch (e) {
    if (S.wxKey === key) { S.wxKey = ''; wxShow(S, `Couldn't look up the weather (${e.message}). You can type it in, or try again.`); }
  }
}
// The recording's own date, time and GPS position. They replace a date and time guessed from the file, not typed ones.
async function readVideoFacts(S, read, size) {
  const vid = S.video;
  const f = await videoFacts(read, size).catch(() => null);
  if (!f || S.video !== vid) return;
  if (f.lat != null) S.gps = { lat: f.lat, lon: f.lon };
  if (f.date && (!S.date || S.date === S.dtAuto?.date) && (!S.startTime || S.startTime === S.dtAuto?.time)) {
    S.date = f.date; S.startTime = f.time; S.dtAuto = { date: f.date, time: f.time };
    if (ui.setup === S) for (const k of ['date', 'startTime']) { const el = view.querySelector(`[data-s="${k}"]`); if (el) el.value = S[k]; }
  }
  weatherSoon(S, 0);
}
// ---------- court corners ----------
// Four taps on a frame of the video map the court (near-left, near-right, far-right, far-left from the phone's
// view). The notebook snaps them onto the painted lines and uses the map to pick out the players on this court
// (and later the ball). Corners are fractions of the picture, so they work at any resolution.
const CORNER_NAMES = ['near-left', 'near-right', 'far-right', 'far-left'];
function lastCorners(S) {
  const c = DB.courts.find((x) => x.id === S.courtId);
  return c?.camera?.corners ? c : null;
}
function reuseCorners(S) {
  const c = lastCorners(S);
  if (!c) return;
  S.corners = c.camera.corners.map((p) => [...p]);
  S.cornersFrom = `your ${c.camera.date ? fmtDate({ date: c.camera.date }) : 'last'} match at this court`;
}
function frameSource(S) {
  if (S._src && !S._file) return S._src;
  if (S._file) return URL.createObjectURL(S._file);
  if (S._driveId && navigator.serviceWorker?.controller) return `drive-video/${S._driveId}`;
  return null;
}
async function loadFrame(S, next) {
  const src = frameSource(S);
  if (!src) { S.frameMsg = S._driveId || S.reprocess ? 'Connect Google Drive and reload to see a frame of this video, or pick the file from your phone.' : ''; return; }
  if (next) S.frameAt += 47;
  S.frameMsg = 'Loading a frame of the video...';
  try {
    S.frame = await grabFrame(src, S.frameAt);
    S.frameMsg = '';
  } catch (e) {
    S.frame = null;
    S.frameMsg = 'This browser could not show a frame of this video (iPhone videos often only play on the iPhone or a Mac). Pick it on your phone instead, or skip this.';
  } finally {
    if (src.startsWith('blob:')) URL.revokeObjectURL(src);
  }
  if (ui.setup === S && location.hash.startsWith('#admin-match')) route();
}
function grabFrame(src, at) {
  return new Promise((resolve, reject) => {
    const v = document.createElement('video');
    const done = (f) => { clearTimeout(timer); v.removeAttribute('src'); v.load(); f(); };
    const timer = setTimeout(() => done(() => reject(new Error('timeout'))), 20000);
    v.muted = true; v.playsInline = true; v.preload = 'auto';
    v.onerror = () => done(() => reject(new Error('video error')));
    v.onloadedmetadata = () => {
      const d = v.duration || 0;
      v.currentTime = d && isFinite(d) ? Math.min(at % Math.max(1, d - 1), d - 0.5) : at;
    };
    v.onseeked = () => {
      try {
        const w = Math.min(1280, v.videoWidth); const h = Math.round((v.videoHeight * w) / v.videoWidth);
        const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
        cv.getContext('2d').drawImage(v, 0, 0, w, h);
        const url = cv.toDataURL('image/jpeg', 0.85);
        done(() => resolve({ url, w, h, t: v.currentTime }));
      } catch (e) { done(() => reject(e)); }
    };
    v.src = src;
  });
}
function cornersSection(S) {
  const pts = S.corners;
  const next = pts.length < 4 ? CORNER_NAMES[pts.length] : null;
  const dots = pts.map(([u, v], i) => `<span class="cc-dot" style="left:${u * 100}%;top:${v * 100}%"><i>${i + 1}</i></span>`).join('');
  const poly = pts.length > 1 ? `<svg class="cc-lines" viewBox="0 0 100 100" preserveAspectRatio="none"><polyline points="${[...pts, ...(pts.length === 4 ? [pts[0]] : [])].map(([u, v]) => `${u * 100},${v * 100}`).join(' ')}" vector-effect="non-scaling-stroke"/></svg>` : '';
  return `<section><h2>Court corners</h2>
    <p class="lead">Tap the four outside corners of your court on this frame, in order: near-left, near-right, far-right, far-left. "Near" is the baseline closest to the phone. Hold and slide your finger to fine-tune, and the magnifier shows the exact spot.</p>
    ${S.frame ? `<div class="cc" data-cc style="aspect-ratio:${S.frame.w}/${S.frame.h}"><img src="${S.frame.url}" alt="A frame of the video" draggable="false">${poly}${dots}<div class="cc-loupe" hidden></div></div>
      <p class="cc-bar">${next ? `Next: <b>${next}</b> corner.` : '<b>All four corners set.</b> Drag a dot to move it.'}
        <button class="mini" data-su="cc-undo"${pts.length ? '' : ' disabled'}>Undo</button> <button class="mini" data-su="cc-clear"${pts.length ? '' : ' disabled'}>Start over</button>
        <button class="mini" data-su="cc-frame">Show another moment</button>${lastCorners(S) && !S.cornersFrom ? ' <button class="mini" data-su="cc-last">Use last time\'s corners</button>' : ''}</p>`
      : `<p class="dim">${esc(S.frameMsg || (S.video ? 'No frame to show for this video yet.' : 'Pick the video above to see a frame here.'))}</p>${pts.length === 4 ? '<p><b>Corners set.</b> <button class="mini" data-su="cc-clear">Clear them</button></p>' : ''}`}
    ${S.cornersFrom && pts.length === 4 ? `<p class="flag">These corners come from ${esc(S.cornersFrom)}. Keep them only if the yellow outline sits on this court's outside lines in the frame above (a different court or a moved phone needs fresh taps: Start over). The processing corrects only a few pixels, and ignores corners that don't land on lines.</p>` : ''}
    <p class="dim">Optional, but it lets the processing pick out the players on your court and ignore everyone else, and ball tracking will need it.</p>
  </section>`;
}
// Dragging on the frame: a magnifier follows the finger, the corner is placed (or moved) on release.
let ccDrag = null;
function ccPoint(ev, box) {
  const r = box.getBoundingClientRect();
  return [Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (ev.clientY - r.top) / r.height)), r];
}
function ccLoupe(box, u, v, r) {
  const L = box.querySelector('.cc-loupe');
  const S = ui.setup;
  if (!L || !S?.frame) return;
  const Z = 3; const size = 120;
  L.hidden = false;
  L.style.backgroundImage = `url(${S.frame.url})`;
  L.style.backgroundSize = `${r.width * Z}px ${r.height * Z}px`;
  L.style.backgroundPosition = `${size / 2 - u * r.width * Z}px ${size / 2 - v * r.height * Z}px`;
  const x = u * r.width; const y = v * r.height;
  L.style.left = `${Math.min(r.width - size, Math.max(0, x - size / 2))}px`;
  L.style.top = `${y - size - 34 >= 0 ? y - size - 34 : y + 34}px`;
}
function setupView() {
  const S = (ui.setup ??= blankSetup());
  if (S.saved) {
    return `<div class="band board"><div class="wrap"><h1>${S.editId ? 'Changes saved' : 'Match saved'}</h1></div></div><div class="band"><div class="wrap form">
      <p><b>${esc(S.saved.id)}</b> is waiting for its video to be processed. It shows at the top of the match list until then.</p>
      ${S.saved.reprocess ? '<p>There\'s nothing else to do. The video is processed again automatically, and the new results replace this match\'s current ones.</p>' : `<p>Next, share the video to the <b>Pickleball/Inbox</b> folder with the Google Drive app${S.saved.video ? ` (the file is ${esc(S.saved.video.fileName)})` : ''}. Processing starts on its own, usually within about 15 minutes of the upload finishing, and this match fills in when it's done.</p>`}
      <p><button class="jump" data-su="copy">Copy the setup file</button> <span id="copyNote" class="dim"></span></p>
      <p><button class="primary" data-su="another">Set up another match</button> <a class="jump" href="#matches">Go to matches</a></p></div></div>`;
  }
  const players = [...DB.players.values()].filter((p) => p.active !== false).sort((a, b) => a.name.localeCompare(b.name));
  const chosen = SLOTS.map(([t, i]) => S.slots[t][i]).filter(Boolean);
  const slot = (t, i) => {
    const v = S.slots[t][i];
    const key = `${t}${i}`;
    return `<div class="slot"><label>Player ${i + 1}<select data-s="slot" data-k="${key}"><option value="">Choose a player</option>${players.map((p) => `<option value="${esc(p.id)}"${v === p.id ? ' selected' : ''}${v !== p.id && chosen.includes(p.id) ? ' disabled' : ''}>${esc(p.name)}${p.nicknames?.length ? ` (${esc(p.nicknames.join(', '))})` : ''}</option>`).join('')}<option value="__new">+ Add a new player</option></select></label>
      <label>Shirt<select data-s="shirt" data-k="${esc(v)}" ${v ? '' : 'disabled'}><option value="">Color</option>${SHIRTS.map((c) => `<option${S.shirts[v] === c ? ' selected' : ''}>${c}</option>`).join('')}</select></label></div>
      ${S.adding === key ? newPlayerForm() : ''}`;
  };
  const all4 = SLOTS.every(([t, i]) => S.slots[t][i]);
  const serverTeam = S.firstServer ? (S.slots.A.includes(S.firstServer) ? 'A' : 'B') : '';
  const recv = serverTeam ? S.slots[other(serverTeam)] : [];
  const courts = [...DB.courts].sort((a, b) => a.name.localeCompare(b.name));
  const shirtClash = (() => { const c = chosen.map((p) => S.shirts[p]).filter(Boolean); return c.length !== new Set(c).size; })();
  return `<div class="band board"><div class="wrap"><h1>${S.reprocess ? `Process match ${esc(S.editId)} again` : S.editId ? `Edit match ${esc(S.editId)}` : 'Add a match'}</h1>${S.reprocess ? '<p class="meta" style="margin-top:8px">Check the details, add the court corners if they are missing, and save. The video is then processed again automatically. The current results stay until then; your review fixes for this match are set aside, because the rallies will change.</p>' : ''}<p class="meta" style="margin-top:8px">Fill this in after you record. It tells the video processing who is who.</p></div></div>
  <div class="band"><div class="wrap">${adminTabs('admin-match')}<div class="form">
    ${S.reprocess ? `<section><h2>Video</h2><p>${S.video?.fileName ? esc(S.video.fileName) : 'This match\'s video'} is already in your Drive. The frame for the court corners below comes from the copy there, so there's nothing to pick here.</p></section>` : `<section><h2>Video</h2>
      <label class="file">Pick the video from your phone<input type="file" accept="video/*" data-s="video"></label>
      <p class="dim">${S.reprocess ? 'The video is already in your Drive, and the frame for the court corners below comes from the copy there. You don\'t need to pick anything here.' : 'Picking it here only reads its name, date and length. Nothing uploads. Upload it afterwards with the Google Drive app, into Pickleball/Inbox.'}</p>
      ${inboxChoices(S).length ? `<label class="wide">Or choose a video already in your Drive Inbox<select data-s="inboxVideo"><option value="">Choose</option>${inboxChoices(S).map((v) => `<option value="${esc(v.name)}"${S.video?.fileName === v.name ? ' selected' : ''}>${esc(v.name)}${v.size ? ` · ${(v.size / 1e9).toFixed(2)} GB` : ''}${v.durationSec ? ` · ${mt(v.durationSec)}` : ''}</option>`).join('')}</select></label>` : ''}
      ${S.video ? `<p>${esc(S.video.fileName)} · ${(S.video.size / 1e9).toFixed(2)} GB${S.video.durationSec ? ` · ${mt(S.video.durationSec)} long` : ''}. The date and time below were filled in from the file. Check them.</p>` : '<p class="dim">Optional now. The date and time fill in from the file.</p>'}${S.editId ? ' <span class="dim">Picking a file on this screen fills the date and time only if they are blank.</span>' : ''}
    </section>`}
    ${cornersSection(S)}
    <section><h2>When and where</h2><div class="row">
      <label>Date<input type="date" data-s="date" value="${esc(S.date)}"></label>
      <label>Start time<input type="time" data-s="startTime" value="${esc(S.startTime)}"></label></div>
      <div class="row"><label class="wide">Court<select data-s="courtId"><option value="">Choose a court</option>${courts.map((c) => `<option value="${esc(c.id)}"${S.courtId === c.id ? ' selected' : ''}>${esc(c.name)}${c.city ? ` · ${esc(c.city)}` : ''} (${c.setting === 'indoor' ? 'indoor' : 'outdoor'})</option>`).join('')}<option value="__new"${S.courtId === '__new' ? ' selected' : ''}>+ Add a new court</option></select></label></div>
      ${S.courtId === '__new' ? `<div class="newp"><h3>New court</h3>${courtFields(S.newCourt, 'data-sc')}<p class="dim">It is added to your court list when you save the match.</p></div>` : ''}
      <h3>Weather</h3><div class="row wx">
      <label>Temperature (°F)<input type="number" inputmode="numeric" data-s="temperatureF" value="${esc(S.temperatureF)}"></label>
      ${setupCourt(S)?.setting === 'indoor' ? '' : `<label>Conditions<select data-s="conditions"><option value="">Choose</option>${CONDITIONS.map((c) => `<option${S.conditions === c ? ' selected' : ''}>${c}</option>`).join('')}</select></label>
      <label>Wind (mph)<input type="number" inputmode="numeric" min="0" data-s="windMph" value="${esc(S.windMph)}"></label>
      <label>Gusts (mph)<input type="number" inputmode="numeric" min="0" data-s="gustMph" value="${esc(S.gustMph)}"></label>`}</div>
      <p class="dim"><span id="wxNote">${esc(S.wxNote || 'Fills in by itself once the date, start time and court are set.')}</span>${setupCourt(S)?.setting === 'indoor' ? '' : ' <button class="mini" data-su="weather">Look up again</button>'}</p>
    </section>
    <section><h2>Players</h2><p class="lead">The camera-side team is the one nearest the phone at the start.</p>
      <div class="grid2"><div><h3>Camera-side team</h3>${slot('A', 0)}${slot('A', 1)}</div><div><h3>Far-side team</h3>${slot('B', 0)}${slot('B', 1)}</div></div>
      ${shirtClash ? '<p class="flag">Two players have the same shirt color. Different colors are what lets the video tell them apart.</p>' : ''}
    </section>
    <section><h2>First game</h2>
      <label class="check"><input type="checkbox" data-s="midGame"${S.midGame ? ' checked' : ''}> The video starts in the middle of a game</label>
      ${S.midGame ? `<div class="row"><label>Score call at the first serve in the video<input data-s="mgCall" placeholder="4-2-1" value="${esc(S.mgCall || '')}"></label></div>
      <p class="dim">Serving team's score, then the other team's, then server 1 or 2. The video shows who stands where but not the score or names, so these entries are what keep the score and the players straight.</p>` : ''}<div class="row">
      <label>${S.midGame ? 'Who serves first in the video' : 'First server'}<select data-s="firstServer" ${all4 ? '' : 'disabled'}><option value="">Choose</option>${chosen.map((p) => `<option value="${esc(p)}"${S.firstServer === p ? ' selected' : ''}>${nm(p)}</option>`).join('')}</select></label>
      <label>${S.midGame ? 'Receiving team: who is on the right at that serve?' : 'Receiving team: who starts on the right?'}<select data-s="receiverRight" ${recv.length ? '' : 'disabled'}><option value="">Choose</option>${recv.map((p) => `<option value="${esc(p)}"${S.receiverRight === p ? ' selected' : ''}>${nm(p)}</option>`).join('')}</select></label></div>
      ${S.midGame ? '' : '<p class="dim">The first server always starts on the right, at 0-0-2. Later games are picked up from the video.</p>'}
      <div class="row"><label>Games to<select data-s="pointsToWin">${[11, 15, 21].map((x) => `<option${S.pointsToWin === x ? ' selected' : ''}>${x}</option>`).join('')}</select></label>
      <label>Match format<select data-s="gamesToWin"><option value="1"${S.gamesToWin === 1 ? ' selected' : ''}>One game</option><option value="2"${S.gamesToWin === 2 ? ' selected' : ''}>Best of 3</option><option value="3"${S.gamesToWin === 3 ? ' selected' : ''}>Best of 5</option></select></label></div>
      <div class="row"><label class="wide">Teams switch ends<select data-s="switchEnds">${SWITCH_OPTS(S.pointsToWin).map(([v, l]) => `<option value="${v}"${(S.switchEnds || 'never') === v ? ' selected' : ''}>${esc(l)}</option>`).join('')}</select></label></div>
      <p class="dim">The camera side team is the one nearest the camera at the start of the video. If the teams change ends some other way, process as "Never" and mark where they switched on the review page.</p>
    </section>
    <section><h2>Answer key</h2><p class="lead">Optional. Used to check the system's scoring.</p>
      <label class="wide">Final scores, camera-side team (at the start) first<input data-s="answer" placeholder="11-8, 9-11, 11-6" value="${esc(S.answer)}"></label>
      <label class="wide">Notes<textarea data-s="notes" rows="3">${esc(S.notes)}</textarea></label>
    </section>
    ${S.errors.length ? `<div class="why">${S.errors.map((e) => `<p class="flag">${esc(e)}</p>`).join('')}</div>` : ''}
    <p><button class="primary" data-su="save">${S.editId ? 'Save changes' : 'Save match'}</button>${S.editId ? ' <button class="jump" data-su="another">Cancel editing</button>' : ''}</p>
  </div></div></div>`;
}
function newPlayerForm() {
  const S = ui.setup;
  const N2 = S.newP;
  return `<div class="newp"><h3>New player</h3><div class="row">
    <label>First name<input data-s="np-firstName" value="${esc(N2.firstName)}" autocomplete="off"></label>
    <label>Last name<input data-s="np-lastName" value="${esc(N2.lastName)}" autocomplete="off"></label>
    <label>Nicknames<input data-s="np-nicknames" value="${esc(N2.nicknames)}" placeholder="comma separated"></label>
    <label>Hand<select data-s="np-hand"><option value="right"${N2.hand === 'right' ? ' selected' : ''}>Right</option><option value="left"${N2.hand === 'left' ? ' selected' : ''}>Left</option></select></label></div>
    ${S.dupes.length ? `<div class="why"><p><b>Already in your list?</b></p>${S.dupes.map((p) => `<p>${esc(p.name)}${p.nicknames?.length ? ` (${esc(p.nicknames.join(', '))})` : ''} <button class="mini" data-su="use" data-v="${esc(p.id)}">Use this player</button></p>`).join('')}<p><button class="mini" data-su="force">No, add a new player</button></p></div>` : ''}
    <p><button class="jump" data-su="addp">Add player</button> <button class="mini" data-su="cancelp">Cancel</button></p></div>`;
}
function setupInput(t) {
  const S = ui.setup;
  const k = t.dataset.s;
  if (k.startsWith('np-')) { S.newP[k.slice(3)] = t.value; return false; }
  if (k === 'date' || k === 'startTime') { S[k] = t.value; weatherSoon(S); return false; }
  if ([...WX, 'answer', 'notes'].includes(k)) { S[k] = t.value; return false; }
  if (k === 'courtId') { S.courtId = t.value; weatherSoon(S, 0); return true; }
  if (k === 'midGame') { S.midGame = t.checked; return true; }
  if (k === 'mgCall') { S[k] = t.value; return false; }
  if (k === 'pointsToWin' || k === 'gamesToWin') { S[k] = Number(t.value); return k === 'pointsToWin'; }
  if (k === 'switchEnds') { S.switchEnds = t.value; return false; }
  if (k === 'slot') {
    const [team, i] = [t.dataset.k[0], Number(t.dataset.k[1])];
    if (t.value === '__new') { S.adding = t.dataset.k; S.newP = { firstName: '', lastName: '', nicknames: '', hand: 'right' }; S.dupes = []; return true; }
    S.slots[team][i] = t.value;
    if (![...S.slots.A, ...S.slots.B].includes(S.firstServer)) S.firstServer = '';
    S.receiverRight = '';
    return true;
  }
  if (k === 'shirt') { S.shirts[t.dataset.k] = t.value; return true; }
  if (k === 'firstServer') { S.firstServer = t.value; S.receiverRight = ''; return true; }
  if (k === 'receiverRight') { S.receiverRight = t.value; return false; }
  if (k === 'inboxVideo') {
    const v = (DB.inbox || []).find((x) => x.name === t.value);
    S.video = v ? { fileName: v.name, size: v.size, durationSec: v.durationSec } : null;
    S._file = null; S._driveId = v?.id || null; S.frame = null; S.frameMsg = ''; S.gps = null;
    if (v) { loadFrame(S); if (v.size && DB.backend.readBytes) readVideoFacts(S, (a, b) => DB.backend.readBytes(v.id, a, b), v.size); }
    weatherSoon(S);
    return true;
  }
  if (k === 'video') {
    const f = t.files?.[0];
    if (!f) return false;
    const d = new Date(f.lastModified);
    S.video = { fileName: f.name, size: f.size, lastModified: f.lastModified, durationSec: null };
    S._file = f; S._driveId = null; S.frame = null; S.frameMsg = ''; S.gps = null;
    loadFrame(S);
    const hadDate = S.date; const hadTime = S.startTime;
    if (!S.date) S.date = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
    if (!S.startTime) S.startTime = `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
    S.dtAuto = { date: hadDate ? S.dtAuto?.date : S.date, time: hadTime ? S.dtAuto?.time : S.startTime };
    readVideoFacts(S, (a, b) => f.slice(a, b).arrayBuffer(), f.size).then(() => weatherSoon(S, 0));
    const v = document.createElement('video');
    v.preload = 'metadata';
    v.onloadedmetadata = () => { S.video.durationSec = Math.round(v.duration) || null; URL.revokeObjectURL(v.src); route(); };
    v.src = URL.createObjectURL(f);
    return true;
  }
  return false;
}
function addPlayer(force) {
  const S = ui.setup;
  const firstName = S.newP.firstName.trim();
  const lastName = S.newP.lastName.trim();
  if (!firstName) { S.dupes = []; S.errors = ['Give the new player a first name.']; return; }
  S.dupes = force ? [] : similarPlayers(`${firstName} ${lastName}`.trim());
  if (S.dupes.length) return;
  const p = withNames({ id: nextId('P', playerIds()), firstName, lastName, nicknames: S.newP.nicknames.split(',').map((x) => x.trim()).filter(Boolean), hand: S.newP.hand, dateAdded: todayIso(), active: true });
  DB.players.set(p.id, p);
  savePlayerFile();
  usePlayer(p.id);
}
function usePlayer(pid) {
  const S = ui.setup;
  const [team, i] = [S.adding[0], Number(S.adding[1])];
  S.slots[team][i] = pid;
  S.adding = null; S.dupes = []; S.errors = [];
}
const todayIso = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`; };
// Wind and sky for the match file (temperatureF stays on its own, where older matches have it). `auto` lists what a
// lookup filled in, so editing the setup later knows which values were typed.
function setupWeather(S, court) {
  const num = (v) => (v === '' ? null : Number(v));
  const out = court.setting !== 'indoor';
  const w = { windMph: out ? num(S.windMph) : null, gustMph: out ? num(S.gustMph) : null, conditions: (out && S.conditions) || null };
  const auto = WX.filter((k) => S[k] !== '' && String(S[k]) === String(S.wxAuto[k]) && (out || k === 'temperatureF'));
  if (Object.values(w).every((v) => v == null) && !auto.length) return null;
  return { ...w, auto };
}
function saveSetup() {
  const S = ui.setup;
  const errs = [];
  const ids = [...S.slots.A, ...S.slots.B];
  if (ids.some((x) => !x)) errs.push('Choose all four players.');
  if (new Set(ids.filter(Boolean)).size !== ids.filter(Boolean).length) errs.push('A player is picked twice.');
  if (!S.date) errs.push('Add the date.');
  if (!S.courtId) errs.push('Choose the court.');
  if (S.courtId === '__new' && !S.newCourt.name.trim()) errs.push('Add the new court\'s name.');
  if (!S.firstServer) errs.push(S.midGame ? 'Choose who serves first in the video.' : 'Choose who serves first.');
  if (!S.receiverRight) errs.push(S.midGame ? 'Choose which receiver is on the right at that serve.' : 'Choose which receiver starts on the right.');
  if (S.midGame && S.mgCall && !/^\s*\d+\s*-\s*\d+\s*-\s*[12]\s*$/.test(S.mgCall)) errs.push('Write the score call like 4-2-1 (the last number is 1 or 2).');
  if (S.answer && !/^\s*\d+\s*-\s*\d+(\s*,\s*\d+\s*-\s*\d+)*\s*$/.test(S.answer)) errs.push('Write the final scores like 11-8, 9-11, 11-6.');
  S.errors = errs;
  if (errs.length) return;
  const servingTeam = S.firstServer ? (S.slots.A.includes(S.firstServer) ? 'A' : 'B') : null;
  if (S.courtId === '__new') {
    const F = S.newCourt;
    const same = DB.courts.find((c) => normName(c.name) === normName(F.name));
    const c = same ?? { id: nextId('C', DB.courts.map((x) => x.id)), name: F.name.trim(), city: F.city.trim(), state: F.state.trim().toUpperCase(), setting: F.setting };
    if (!same) { DB.courts.push(c); saveCourtList(); }
    S.courtId = c.id;
  }
  const court = DB.courts.find((c) => c.id === S.courtId);
  const m = {
    id: S.editId || nextId('M', [...DB.matches, ...DB.pending].map((x) => x.id).concat(DB.deleted)),
    status: 'awaiting_video',
    date: S.date, startTime: S.startTime || null,
    venue: { courtId: court.id, setting: court.setting, court: court.name, city: court.city, state: court.state },
    temperatureF: S.temperatureF === '' ? null : Number(S.temperatureF),
    weather: setupWeather(S, court),
    teams: { A: [...S.slots.A], B: [...S.slots.B] },
    cameraSide: 'A',
    shirts: Object.fromEntries(ids.map((p) => [p, S.shirts[p] || null])),
    format: { pointsToWin: S.pointsToWin, winBy: 2, gamesToWin: S.gamesToWin },
    switchEnds: SWITCH_RULES[S.switchEnds || 'never'],
    midGame: !!S.midGame,
    midGameStart: S.midGame ? { servingTeam, server: S.firstServer, receiverRight: S.receiverRight, call: (S.mgCall || '').replace(/\s/g, '') || null } : null,
    firstGameStart: !S.midGame && servingTeam && S.receiverRight ? { servingTeam, right: { [servingTeam]: S.firstServer, [other(servingTeam)]: S.receiverRight } } : null,
    video: S.video ? { fileName: S.video.fileName, size: S.video.size, durationSec: S.video.durationSec } : null,
    court: S.corners.length === 4 ? { corners: S.corners.map(([u, v]) => [Math.round(u * 1e4) / 1e4, Math.round(v * 1e4) / 1e4]), order: 'NL,NR,FR,FL', from: S.cornersFrom ? 'previous' : 'tap', ...(S.cornersFrom ? { fromLabel: S.cornersFrom } : {}) } : null,
    ...(S.reprocess ? { reprocess: new Date().toISOString().replace(/\.\d+Z$/, '+00:00') } : {}),
    answerKey: S.answer ? { scores: S.answer.split(',').map((x) => x.trim().split('-').map(Number)), notes: S.notes } : (S.notes ? { scores: null, notes: S.notes } : null),
    games: [],
  };
  if (m.court && !S.cornersFrom) { // remember the corners for the next match at this court (same fence spot)
    court.camera = { corners: m.court.corners, date: m.date, matchId: m.id };
    saveCourtList();
  }
  const at = DB.pending.findIndex((p) => p.id === m.id);
  if (at >= 0) DB.pending[at] = m; else DB.pending.unshift(m);
  saveSetups();
  S.saved = m;
}
function setupClick(b) {
  const S = ui.setup;
  const a = b.dataset.su;
  if (a === 'save') saveSetup();
  else if (a === 'addp') addPlayer(false);
  else if (a === 'force') addPlayer(true);
  else if (a === 'use') usePlayer(b.dataset.v);
  else if (a === 'cancelp') { S.adding = null; S.dupes = []; }
  else if (a === 'weather') { S.wxKey = ''; if (wxKeyOf(S)) lookupWeather(S, true); else S.wxNote = 'Set the date, start time and court first.'; }
  else if (a === 'cc-undo') { S.corners.pop(); S.cornersFrom = null; }
  else if (a === 'cc-clear') { S.corners = []; S.cornersFrom = null; }
  else if (a === 'cc-frame') { loadFrame(S, true); }
  else if (a === 'cc-last') { S.corners = []; reuseCorners(S); }
  else if (a === 'another') ui.setup = blankSetup();
  else if (a === 'copy') {
    navigator.clipboard.writeText(JSON.stringify(S.saved, null, 2))
      .then(() => { document.getElementById('copyNote').textContent = ' Copied.'; })
      .catch(() => { document.getElementById('copyNote').textContent = ' This browser blocked copying.'; });
    return;
  }
  route();
  if (a === 'save' && S.errors.length) document.querySelector('.form .why')?.scrollIntoView({ block: 'center' });
}

// ---------- admin ----------
const ADMIN_TABS = [['admin-match', 'Add a match'], ['admin-players', 'Players'], ['admin-courts', 'Courts']];
const adminTabs = (cur) => `<div class="seg" role="navigation" aria-label="Admin">${ADMIN_TABS.map(([h, l]) => `<a class="segl" href="#${h}"${h === cur ? ' aria-current="page"' : ''}>${l}</a>`).join('')}</div>`;
const GENDERS = [['', 'Not set'], ['F', 'Female'], ['M', 'Male'], ['X', 'Other']];
const blankPlayerForm = () => ({ firstName: '', lastName: '', nicknames: '', gender: '', birthYear: '', hand: 'right', photo: null });

function adminHome() {
  return `<div class="band board"><div class="wrap"><h1>Admin</h1></div></div><div class="band"><div class="wrap">${adminTabs('')}
    <div class="tiles">
      <a class="tile go-tile" href="#admin-match"><div class="num">+</div><div class="lab">Add a match after you record it</div></a>
      <a class="tile go-tile" href="#admin-players"><div class="num">${DB.players.size}</div><div class="lab">Players</div></a>
      <a class="tile go-tile" href="#admin-courts"><div class="num">${DB.courts.length}</div><div class="lab">Courts</div></a>
    </div>${learningSection()}</div></div>`;
}

// What the notebook learned from review corrections (App/model.json, written on each notebook run).
function learningSection() {
  const M = DB.model;
  const head = '<section style="margin-top:28px"><h2>Learning From Your Corrections</h2>';
  if (!M) return `${head}<p class="lead">Each time a video is processed, the app compares the matches you reviewed with what it had guessed, and tunes itself. Nothing reviewed yet.</p></section>`;
  const v = (x) => n(x == null ? '–' : `${x}%`);
  const rows = M.report.matches.map((m) => tr([esc(m.id), n(m.reviewedRallies), v(m.winnerRightPct), v(m.shotCountRightPct), v(m.hittersRightPct), v(m.thirdShotTypeRightPct)]));
  const LBL = { rise_db: 'Paddle-sound loudness (dB)', drive_max_gap: 'Drive: next hit within (s)', drop_min_gap: 'Drop: next hit after (s)', lob_min_gap: 'Lob: next hit after (s)', dink_min_gap: 'Dink: gaps at least (s)', q_server_side: 'Server-side reading accuracy', q_server_id: 'Server reading accuracy' };
  const set = Object.entries(M.settings).map(([k, x]) => tr([LBL[k] ?? esc(k), n(+(+M.defaults[k]).toFixed(2)), n(+(+x).toFixed(2))]));
  return `${head}<p class="lead">Updated ${esc(new Date(M.updated).toLocaleString('en-US', { month: 'short', day: 'numeric', year: 'numeric', hour: 'numeric', minute: '2-digit' }))} from ${M.basedOn.reviewedRallies} reviewed rallies. "System Had Right" compares its first guess with your fixes, on the rallies you reviewed (mostly ones it flagged, so this understates overall accuracy).</p>
    ${table(['Match', N('Reviewed'), N('Rally Winners Right'), N('Shot Counts Right'), N('Hitters Right'), N('3rd Shot Types Right')], rows)}
    <h3 style="margin-top:18px">Settings</h3><p class="lead">Each setting moves from its default only as far as the evidence supports.</p>${table(['Setting', N('Default'), N('Now')], set)}</section>`;
}

// Pick who the duplicate really is, see what will move, then merge.
function mergeForm(A) {
  const G = A.merge;
  const p = G && DB.players.get(G.from);
  if (!p) return '';
  const all = [...DB.matches, ...DB.pending];
  const others = [...DB.players.values()].filter((q) => q.id !== p.id).sort((a, b) => a.name.localeCompare(b.name));
  const k = DB.matches.filter((m) => teamOf(m, p.id)).length;
  const w = DB.pending.filter((m) => teamOf(m, p.id) && !DB.matches.some((x) => x.id === m.id)).length;
  const what = [k ? `${k} match${k === 1 ? '' : 'es'}` : '', w ? `${w} waiting for processing` : ''].filter(Boolean).join(' and ');
  return `<section class="newp" id="mergeBox"><h3>Merge ${esc(p.name)} into another player</h3>
    <div class="row"><label class="wide">Player to keep<select data-mergeto="1"${G.busy ? ' disabled' : ''}><option value="">Choose</option>${others.map((q) => { const both = matchesWithBoth(all, p.id, q.id).length > 0; return `<option value="${esc(q.id)}"${G.to === q.id ? ' selected' : ''}${both ? ' disabled' : ''}>${esc(q.name)}${both ? ' (in a match together)' : ''}</option>`; }).join('')}</select></label></div>
    ${G.to ? `<p>${what ? `${what} will move from ${esc(p.name)} to <b>${nm(G.to)}</b>, with all their stats.` : `${esc(p.name)} has no matches to move.`} ${esc(p.name)} then leaves the player list. The app can't undo a merge.</p>` : ''}
    <p><button class="primary" data-aa="domerge"${G.to && !G.busy ? '' : ' disabled'}>${G.busy ? 'Merging…' : 'Merge players'}</button> <button class="mini" data-aa="cancelmerge"${G.busy ? ' disabled' : ''}>Cancel</button></p></section>`;
}
function adminPlayersView() {
  const A = (ui.adminP ??= { editing: null, form: blankPlayerForm(), dupes: [], errors: [] });
  const count = (pid) => DB.matches.filter((m) => teamOf(m, pid)).length;
  const list = [...DB.players.values()].sort((a, b) => (a.lastName || a.name).localeCompare(b.lastName || b.name));
  const F = A.form;
  const form = A.editing ? `<section class="newp"><h3>${A.editing === 'new' ? 'New player' : `Edit ${esc(DB.players.get(A.editing)?.name)}`}</h3>
    <div class="row"><label>First name<input data-ap="firstName" value="${esc(F.firstName)}" autocomplete="off"></label>
      <label>Last name<input data-ap="lastName" value="${esc(F.lastName)}" autocomplete="off"></label>
      <label>Nicknames<input data-ap="nicknames" value="${esc(F.nicknames)}" placeholder="comma separated"></label></div>
    <div class="row"><label>Gender<select data-ap="gender">${GENDERS.map(([v, l]) => `<option value="${v}"${F.gender === v ? ' selected' : ''}>${l}</option>`).join('')}</select></label>
      <label>Year of birth<input type="number" inputmode="numeric" data-ap="birthYear" value="${esc(F.birthYear)}" min="1920" max="2025" style="width:7em"></label>
      <label>Plays<select data-ap="hand"><option value="right"${F.hand === 'right' ? ' selected' : ''}>Right-handed</option><option value="left"${F.hand === 'left' ? ' selected' : ''}>Left-handed</option></select></label></div>
    <div class="row" style="align-items:center">${F.photo ? `<img class="av big" src="${esc(F.photo)}" alt="">` : ''}
      <label class="file">${F.photo ? 'Change picture' : 'Add a picture'}<input type="file" accept="image/*" data-ap="photo"></label>
      ${F.photo ? '<button class="mini" data-aa="nophoto">Remove picture</button>' : ''}</div>
    ${A.dupes.length ? `<div class="why"><p><b>Already in your list?</b></p>${A.dupes.map((p) => `<p>${esc(p.name)} <button class="mini" data-aa="edit" data-v="${esc(p.id)}">Edit that player instead</button></p>`).join('')}<p><button class="mini" data-aa="force">No, this is someone new</button></p></div>` : ''}
    ${A.errors.map((e) => `<p class="flag">${esc(e)}</p>`).join('')}
    <p><button class="primary" data-aa="save">Save player</button> <button class="mini" data-aa="cancel">Cancel</button></p></section>` : '<p><button class="primary" data-aa="new">Add a player</button></p>';
  return `<div class="band board"><div class="wrap"><h1>Players</h1></div></div><div class="band"><div class="wrap">${adminTabs('admin-players')}${form}
    ${A.note ? `<p class="flag" role="status">${esc(A.note)}</p>` : ''}${mergeForm(A)}
    <p class="lead">You can delete a player who isn't in any match. If someone is in the list twice, use Merge to move the duplicate's matches to the right player.</p>
    ${table(['', 'Name', 'Gender', N('Born'), 'Plays', N('Matches'), ''], list.map((p) => tr([photo(p.id), `${plink(p.id)}${p.nicknames?.length ? `<br><span class="dim">${esc(p.nicknames.join(', '))}</span>` : ''}`,
      esc(GENDERS.find(([v]) => v === (p.gender ?? ''))?.[1] ?? ''), n(esc(p.birthYear ?? '')), esc(p.hand === 'left' ? 'Left' : 'Right'), n(count(p.id)), `<button class="mini" data-aa="edit" data-v="${esc(p.id)}">Edit</button> ${DB.players.size > 1 ? `<button class="mini" data-aa="merge" data-v="${esc(p.id)}">Merge</button> ` : ''}${{ match: '', pending: '<span class="dim">In a match waiting for processing</span>', owner: '<span class="dim">You</span>' }[playerInUse(p.id)] ?? delControl(p.id, 'player')}`])), 'stack')}
  </div></div>`;
}

// Shrink a picture to 240px on its long side so it fits comfortably in the player file.
function shrinkImage(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const k = 240 / Math.max(img.width, img.height, 1);
      const c = document.createElement('canvas');
      c.width = Math.round(img.width * Math.min(1, k)); c.height = Math.round(img.height * Math.min(1, k));
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(img.src);
      resolve(c.toDataURL('image/jpeg', 0.82));
    };
    img.onerror = () => reject(new Error('That file could not be read as a picture.'));
    img.src = URL.createObjectURL(file);
  });
}

function adminPlayerAct(b) {
  const A = ui.adminP;
  const a = b.dataset.aa;
  A.note = '';
  ui.confirmDel = null;
  if (a === 'domerge') { mergePlayers(A.merge.from, A.merge.to); return; }
  if (A.merge?.busy) return;
  if (a !== 'merge') A.merge = null;
  if (a === 'merge') { A.merge = { from: b.dataset.v, to: '' }; A.editing = null; route(); document.getElementById('mergeBox')?.scrollIntoView({ behavior: 'smooth', block: 'center' }); return; }
  if (a === 'new') { A.editing = 'new'; A.form = blankPlayerForm(); A.dupes = []; A.errors = []; }
  else if (a === 'edit') {
    const p = DB.players.get(b.dataset.v);
    A.editing = p.id; A.dupes = []; A.errors = [];
    A.form = { firstName: p.firstName ?? '', lastName: p.lastName ?? '', nicknames: (p.nicknames || []).join(', '), gender: p.gender ?? '', birthYear: p.birthYear ?? '', hand: p.hand ?? 'right', photo: p.photo ?? null };
  } else if (a === 'cancel') { A.editing = null; }
  else if (a === 'nophoto') { A.form.photo = null; }
  else if (a === 'save' || a === 'force') {
    const F = A.form;
    A.errors = [];
    if (!F.firstName.trim()) A.errors.push('Add a first name.');
    const by = F.birthYear === '' ? null : Number(F.birthYear);
    if (by != null && !(by > 1900 && by <= new Date().getFullYear())) A.errors.push('The year of birth looks wrong.');
    if (A.errors.length) { route(); return; }
    const fields = { firstName: F.firstName.trim(), lastName: F.lastName.trim(), nicknames: F.nicknames.split(',').map((x) => x.trim()).filter(Boolean), gender: F.gender || null, birthYear: by, hand: F.hand, photo: F.photo };
    if (A.editing === 'new') {
      if (a === 'save') { A.dupes = similarPlayers(`${fields.firstName} ${fields.lastName}`.trim()); if (A.dupes.length) { route(); return; } }
      const p = withNames({ id: nextId('P', playerIds()), ...fields, dateAdded: todayIso(), active: true });
      DB.players.set(p.id, p);
    } else {
      DB.players.set(A.editing, withNames({ ...DB.players.get(A.editing), ...fields }));
    }
    A.editing = null; A.dupes = [];
    savePlayerFile();
  }
  route();
}

const blankCourtForm = () => ({ name: '', city: '', state: '', setting: 'outdoor' });
function courtFields(F, attr) {
  return `<div class="row"><label class="wide">Court name<input ${attr}="name" value="${esc(F.name)}" autocomplete="off"></label></div>
    <div class="row"><label>City<input ${attr}="city" value="${esc(F.city)}"></label><label>State<input ${attr}="state" value="${esc(F.state)}" maxlength="2" style="width:5em"></label>
    <label>Setting<select ${attr}="setting"><option value="outdoor"${F.setting === 'outdoor' ? ' selected' : ''}>Outdoor</option><option value="indoor"${F.setting === 'indoor' ? ' selected' : ''}>Indoor</option></select></label></div>`;
}
function adminCourtsView() {
  const A = (ui.adminC ??= { editing: null, form: blankCourtForm(), errors: [] });
  const count = (c) => DB.matches.filter((m) => m.venue?.courtId === c.id || (!m.venue?.courtId && m.venue?.court === c.name)).length;
  const form = A.editing ? `<section class="newp"><h3>${A.editing === 'new' ? 'New court' : 'Edit court'}</h3>${courtFields(A.form, 'data-ac')}
    ${A.errors.map((e) => `<p class="flag">${esc(e)}</p>`).join('')}
    <p><button class="primary" data-ca="save">Save court</button> <button class="mini" data-ca="cancel">Cancel</button></p></section>` : '<p><button class="primary" data-ca="new">Add a court</button></p>';
  return `<div class="band board"><div class="wrap"><h1>Courts</h1></div></div><div class="band"><div class="wrap">${adminTabs('admin-courts')}${form}
    ${table(['Court', 'City', 'State', 'Setting', N('Matches'), ''], [...DB.courts].sort((a, b) => a.name.localeCompare(b.name)).map((c) => tr([esc(c.name), esc(c.city), esc(c.state), c.setting === 'indoor' ? 'Indoor' : 'Outdoor', n(count(c)), `<button class="mini" data-ca="edit" data-v="${esc(c.id)}">Edit</button>`])), 'stack')}
  </div></div>`;
}
function adminCourtAct(b) {
  const A = ui.adminC;
  const a = b.dataset.ca;
  if (a === 'new') { A.editing = 'new'; A.form = blankCourtForm(); A.errors = []; }
  else if (a === 'edit') { const c = DB.courts.find((x) => x.id === b.dataset.v); A.editing = c.id; A.form = { ...c }; A.errors = []; }
  else if (a === 'cancel') A.editing = null;
  else if (a === 'save') {
    const F = A.form;
    const name = F.name.trim();
    A.errors = [];
    if (!name) A.errors.push('Add the court name.');
    if (DB.courts.some((c) => c.id !== A.editing && normName(c.name) === normName(name))) A.errors.push('There is already a court with that name.');
    if (A.errors.length) { route(); return; }
    const rec = { name, city: F.city.trim(), state: F.state.trim().toUpperCase(), setting: F.setting };
    if (A.editing === 'new') DB.courts.push({ id: nextId('C', DB.courts.map((c) => c.id)), ...rec });
    else Object.assign(DB.courts.find((c) => c.id === A.editing), rec);
    A.editing = null;
    saveCourtList();
  }
  route();
}

// ---------- router ----------
function route() {
  const h = location.hash.slice(1) || 'matches';
  let html; let nav = '';
  if (DB.backend?.kind === 'drive' && !DB.owner) {
    view.innerHTML = ownerView();
    return;
  }
  if (h === 'latest' || h === '') { nav = 'matches'; html = DB.matches.length ? matchView(DB.matches[0].id) : `<div class="band wrap empty"><h1>No processed matches yet</h1><p>Record a match, then add it under <a href="#admin-match">Admin › Add a match</a>. ${DB.pending.length ? `${DB.pending.length} match${DB.pending.length === 1 ? ' is' : 'es are'} waiting for video processing.` : ''}</p></div>`; }
  else if (h === 'matches') { nav = 'matches'; html = matchesView(); }
  else if (h === 'players') { nav = 'players'; html = playerSearchView(); }
  else if (h === 'stats') { nav = 'stats'; html = playersView(); }
  else if (h === 'admin') { nav = 'admin'; html = adminHome(); }
  else if (h === 'admin-match' || h === 'new-match') { nav = 'admin'; html = setupView(); }
  else if (h === 'admin-players') { nav = 'admin'; html = adminPlayersView(); }
  else if (h === 'admin-courts') { nav = 'admin'; html = adminCourtsView(); }
  else if (h.startsWith('match-')) { html = matchView(h.slice(6)); nav = 'matches'; }
  else if (h.startsWith('player-')) { nav = 'players'; html = playerView(h.slice(7)); }
  else if (h.startsWith('review-')) {
    nav = 'matches';
    const mm = h.match(/^review-([A-Za-z0-9]+)(?:-(all)|-g(\d+)-r(\d+))?$/);
    if (mm && ui.review?.hash !== h) { startReview(mm[1], mm[3] ? Number(mm[3]) - 1 : null, mm[4] ? Number(mm[4]) - 1 : null, !!mm[2]); if (ui.review) ui.review.hash = h; }
    html = reviewView();
  }
  else { html = '<div class="band wrap empty">Page not found.</div>'; }
  // Keep a playing video across redraws (each tap in review redraws the page) when the new page shows the same video.
  const oldVid = document.querySelector('video#vid');
  const wasPlaying = oldVid && !oldVid.paused;
  view.innerHTML = (DB.error ? `<div class="band wrap"><div class="flagbar errbar">${esc(DB.error)} <button class="hbtn" id="dismissErr">Dismiss</button></div></div>` : '') + html;
  const newVid = document.querySelector('video#vid');
  const base = (v) => (v.getAttribute('src') ?? '').split('#')[0];
  const at = (v) => v.dataset.at ?? ((v.getAttribute('src') ?? '').split('#t=')[1] || '');
  if (oldVid && newVid && base(oldVid) === base(newVid)) {
    const t = at(newVid);
    const moved = t !== at(oldVid);
    newVid.replaceWith(oldVid);
    oldVid.dataset.at = t;
    if (moved && t) oldVid.currentTime = Number(t);  // review moved to another rally: go to its start
    if (wasPlaying && oldVid.paused) oldVid.play().catch(() => {});
  }
  const vv = document.querySelector('video#vid');
  if (vv) { if (vv.playbackRate !== ui.rate) vv.playbackRate = ui.rate; vv.defaultPlaybackRate = ui.rate; }
  document.body.classList.toggle('bigvid', !!document.querySelector('.vwrap.big'));
  updateOverlay();
  applyZoom();
  markClip();
  for (const a of document.querySelectorAll('[data-nav]')) {
    if (a.dataset.nav === nav) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  }
}
window.addEventListener('hashchange', () => {
  if (!location.hash.startsWith('#review-')) ui.review = null;
  ui.game = null; ui.smap = { ...ui.smap, game: '', pid: null, sel: null }; ui.ovEdit = null; ui.bigVid = false; ui.search = null; ui.clip = null; ui.playAll = false; ui.zoom = { z: 1, tx: 0, ty: 0 }; ui.mag = false; ui.magAt = null;
  ui.playerFilter = { partner: '', opponent: '', setting: '' };
  route();
  window.scrollTo(0, 0);
});
view.addEventListener('click', (ev) => {
  const qm = ev.target.closest('[data-qmic]');
  if (qm) { voiceSearch(qm); return; }
  const qx = ev.target.closest('[data-qex]');
  if (qx) { ui.clip = null; ui.search = { page: qx.dataset.qpage, text: qx.dataset.qex, cur: null }; ui.drill = null; ui.pdrill = null; route(); document.querySelector('.qres')?.scrollIntoView({ behavior: 'smooth', block: 'start' }); return; }
  if (ev.target.dataset.qclose) { ui.search = null; ui.clip = null; route(); return; }
  const ovb = ev.target.closest('[data-ov]');
  if (ovb) { ovAct(ovb); return; }
  const rpb = ev.target.closest('[data-reprocess]');
  if (rpb) {
    const pm = DB.pending.find((p) => p.id === rpb.dataset.reprocess);
    const m = DB.matches.find((x) => x.id === rpb.dataset.reprocess);
    if (pm || m) { ui.setup = pm ? setupFromPending(pm) : setupFromMatch(m); location.hash = 'admin-match'; window.scrollTo(0, 0); }
    return;
  }
  const cr = ev.target.closest('[data-cancelre]');
  if (cr) { // only drops the request: the processed match stays
    DB.pending = DB.pending.filter((p) => p.id !== cr.dataset.cancelre);
    saveSetups();
    route();
    return;
  }
  const es = ev.target.closest('[data-editsetup]');
  if (es) {
    const pm = DB.pending.find((p) => p.id === es.dataset.editsetup);
    if (pm) { ui.setup = setupFromPending(pm); if (location.hash === '#admin-match') route(); else location.hash = 'admin-match'; window.scrollTo(0, 0); }
    return;
  }
  const vcb = ev.target.closest('[data-vc]');
  if (vcb) { vctl(vcb); return; }
  if (ev.target.id === 'dismissErr') { DB.error = null; route(); return; }
  if (ev.target.dataset.clearmf) { ui.matchFilter = {}; route(); return; }
  if (ev.target.dataset.del) { ev.stopPropagation(); ui.confirmDel = ev.target.dataset.del; route(); return; }
  if (ev.target.dataset.delno) { ui.confirmDel = null; route(); return; }
  if (ev.target.dataset.delyes) { const id = ev.target.dataset.delyes; if (DB.players.has(id)) deletePlayer(id); else deleteMatch(id); return; }
  const dn = ev.target.closest('[data-drill]');
  if (dn) {
    const id = dn.dataset.mid;
    const parts = [...dn.parentElement.querySelectorAll('[data-drill], .dn0')];
    ui.search = null;
    ui.clip = null;
    ui.drill = { matchId: id, key: dn.dataset.drill, who: dn.dataset.who, label: dn.dataset.label, part: parts.indexOf(dn) };
    route();
    document.querySelector('.drill')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    return;
  }
  const cl = ev.target.closest('[data-close]');
  if (cl) {
    ui.search = null; ui.clip = null; ui.playAll = false; ui.drill = { matchId: cl.dataset.close, key: 'close' };
    route();
    document.querySelector('.drill')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    return;
  }
  if (ev.target.dataset.closeft) { ui.closeFt = Number(ev.target.dataset.closeft); ui.clip = null; ui.playAll = false; route(); return; }
  const bn = ev.target.closest('[data-bounce]');
  if (bn) { showBounce(bn); return; }
  if (ev.target.dataset.drillclose) { ui.drill = null; ui.clip = null; route(); return; }
  const sb = ev.target.closest('[data-sort]');
  if (sb) {
    ev.stopPropagation();
    const page = sortKey(ui.pp);
    const col = sb.dataset.sort === 'name' ? 'name' : Number(sb.dataset.sort);
    const cur = ui.sort?.page === page && ui.sort.col === col ? ui.sort : null;
    // First click: high to low (names A to Z); next click flips.
    ui.sort = { page, col, dir: cur ? -cur.dir : (col === 'name' ? 1 : -1) };
    route(); return;
  }
  const pdn = ev.target.closest('[data-pdrill]');
  if (pdn) {
    const pid = location.hash.replace(/^#player-/, '');
    ui.search = null;
    ui.clip = null;
    ui.pdrill = { pid, path: pdn.dataset.pdrill, flt: pdn.dataset.pflt, sec: pdn.dataset.sec, label: pdn.dataset.label || '', cur: null };
    route();
    document.querySelector('.drill')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    return;
  }
  if (ev.target.dataset.pdrillclose) { ui.pdrill = null; ui.clip = null; route(); return; }
  const pt0 = ev.target.closest('[data-ptab]');
  if (pt0) { ui.playerTab = pt0.dataset.ptab; ui.smap.sel = null; ui.clip = null; ui.playAll = false; route(); return; }
  const mk = ev.target.closest('[data-smk]');
  if (mk) { openMapShot(mk.dataset.smk); return; }
  const pp = ev.target.closest('[data-pp]');
  if (pp) { ui.pp[pp.dataset.pp] = pp.dataset.v; route(); return; }
  const pt = ev.target.closest('[data-ptype]');
  if (pt) {
    const T = ui.pp.types; const t = pt.dataset.ptype;
    ui.pp.types = T.includes(t) ? (T.length > 1 ? T.filter((x) => x !== t) : T) : [...T, t];
    route(); return;
  }
  if (ev.target.id === 'ownerSave') { saveOwner().catch((e) => { DB.error = e.message; route(); }); return; }
  const aa = ev.target.closest('[data-aa]');
  if (aa && ui.adminP) { adminPlayerAct(aa); return; }
  const ca = ev.target.closest('[data-ca]');
  if (ca && ui.adminC) { adminCourtAct(ca); return; }
  const su = ev.target.closest('[data-su]');
  if (su && ui.setup) { setupClick(su); return; }
  const wt = ev.target.closest('[data-walkto]');
  if (wt && ui.review) { walkTo(Number(wt.dataset.walkto)); return; }
  const ra = ev.target.closest('.review [data-act], .tools [data-act]');
  if (ra && ui.review) { reviewAct(ra); return; }
  const g = ev.target.closest('[data-game]');
  if (g) { ui.smap.sel = null; ui.game = g.dataset.game === '' ? null : Number(g.dataset.game); route(); return; }
  const rp = ev.target.closest('[data-report]');
  if (rp) {
    const act = rp.dataset.report;
    const rm = DB.rm.get(ui.report?.matchId) || DB.rm.get(location.hash.replace(/^#match-/, ''));
    if (act === 'make' && rm) makeReport(rm.match, rm, ui.game);
    else if (act === 'share') shareReport();
    else if (act === 'close') { if (ui.report?.url) URL.revokeObjectURL(ui.report.url); ui.report = null; route(); }
    return;
  }
  if (ev.target.closest('[data-playall]')) {
    ui.playAll = !ui.playAll;
    if (!ui.playAll) { route(); return; }   // the video runs on; the clip is remembered, so turning it back on carries on from there
    route();
    const list = [...document.querySelectorAll('.drill .jump[data-end]')];
    const v = document.getElementById('vid');
    // Carry on from the clip last played (without a jump while the video is still inside it), else start at the top.
    // If the video has run past that clip, go on with the next one.
    const past = !!ui.clip && v?.tagName === 'VIDEO' && v.currentTime >= ui.clip.end;
    const at = (ui.clip && list[ui.clip.idx + (past ? 1 : 0)]) || list[0];
    if (!at) return;
    const inside = !!ui.clip && !past && v?.tagName === 'VIDEO' && v.currentTime >= Number(at.dataset.t) - Number(at.dataset.lead ?? 1) - 0.5;
    doJump(at, inside ? 'keep' : null);
    if (inside && v.paused) v.play().catch(() => {});
    return;
  }
  const j = ev.target.closest('.jump');
  if (j) { doJump(j); return; }
  const r = ev.target.closest('tr.go');
  if (r && !ev.target.closest('a')) location.hash = r.dataset.href;
});
function doJump(j, mode) {
  {
    // Player-page plays come from many matches: switch the video to this play's match first.
    const list = [...document.querySelectorAll('.drill .jump[data-end]')];
    const idx = list.indexOf(j);
    ui.clip = idx >= 0 && j.dataset.end ? { idx, end: Number(j.dataset.end), n: list.length } : null;
    const PS = j.closest('[data-panel="search"]') ? ui.search : j.closest('[data-panel="map"]') ? ui.smap : ui.pdrill;
    if (j.dataset.mid && PS) {
      const firstMid = j.closest('.drill')?.querySelector('.jump[data-mid]')?.dataset.mid;
      if (j.dataset.mid !== (PS.cur ?? firstMid)) { PS.cur = j.dataset.mid; route(); }
    }
    markClip();
    if (mode === 'keep') return;
    const v = document.getElementById('vid');
    const t = Number(j.dataset.t);
    const lead = j.dataset.lead != null ? Number(j.dataset.lead) : 1;
    if (v?.tagName === 'VIDEO') {
      const at = Math.max(0, t - lead);
      // iPhone ignores a seek before the video has loaded its header: seek again once it has.
      if (v.readyState < 1) v.addEventListener('loadedmetadata', () => { v.currentTime = at; }, { once: true });
      v.currentTime = at; v.play().catch(() => {});
    }
    else if (v) v.textContent = `With video loaded, playback would start at ${mt(Math.max(0, t - lead))}.`;
    const box = v?.getBoundingClientRect();
    if (!ui.bigVid && box && (box.top < 0 || box.bottom > window.innerHeight)) v.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
}
// Highlight the clip that's playing in its list, and say where Play all is.
function markClip() {
  const list = [...document.querySelectorAll('.drill .jump[data-end]')];
  list.forEach((b, i) => b.closest('.dr')?.classList.toggle('now', !!ui.clip && i === ui.clip.idx));
  for (const pb of document.querySelectorAll('[data-playall]')) {
    if (pb.closest('.vctl')) pb.hidden = !list.length;   // Big mode's copy: only when there's a list to play
    if (ui.clip && list.length) pb.textContent = `${ui.playAll ? '❚❚ Stop' : '▶ Play all'} (${ui.clip.idx + 1} of ${list.length})`;
  }
}
function nextClip(v) {
  if (!ui.playAll || !ui.clip || v.paused || v.seeking || v.currentTime < ui.clip.end) return;
  const list = [...document.querySelectorAll('.drill .jump[data-end]')];
  const nx = list[ui.clip.idx + 1];
  if (nx) doJump(nx);
  else { v.pause(); ui.playAll = false; ui.clip = null; route(); }
}
for (const evn of ['timeupdate', 'seeked', 'loadedmetadata']) view.addEventListener(evn, (ev) => {
  if (ev.target.id !== 'vid') return;
  if (evn === 'loadedmetadata' && ev.target.playbackRate !== ui.rate) ev.target.playbackRate = ui.rate;
  if (evn === 'timeupdate') { if (ui.playAll) nextClip(ev.target); else skipDeadTime(ev.target); }
  if (evn === 'seeked' && ui.mag) drawMag();
  syncScrub(ev.target);
  updateOverlay();
}, true);
view.addEventListener('play', (ev) => { if (ev.target.id === 'vid' && ui.ovEdit) { ui.ovEdit = null; updateOverlay(); } }, true);
view.addEventListener('submit', (ev) => {
  const fm = ev.target.closest('[data-qform]');
  if (!fm) return;
  ev.preventDefault();
  V.kbd = null; clearTimeout(kbdTimer);
  const text = fm.querySelector('input[name=q]').value;
  ui.search = text.trim() ? { page: fm.dataset.qform, text, cur: null } : null; ui.clip = null;
  if (ui.search) { ui.drill = null; ui.pdrill = null; }
  route();
  document.activeElement?.blur?.(); // closes the phone keyboard
  document.querySelector('.qres')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
});
let kbdTimer = null;
view.addEventListener('input', (ev) => {
  const f = ev.target.closest?.('[data-qform]');
  if (f && V.kbd === f.dataset.qform && ev.target.name === 'q') {
    clearTimeout(kbdTimer);
    kbdTimer = setTimeout(() => { if (V.kbd === f.dataset.qform && ev.target.value.trim()) { V.kbd = null; f.requestSubmit(); } }, 2000);
  }
});
view.addEventListener('focusout', (ev) => { if (ev.target.name === 'q') { V.kbd = null; clearTimeout(kbdTimer); } });
view.addEventListener('input', (ev) => {
  if (ev.target.id !== 'vscrub') return;
  const v = document.querySelector('video#vid');
  if (v?.duration) v.currentTime = (Number(ev.target.value) / 1000) * v.duration;
});
// Zoom gestures on the video frame: wheel (PC), pinch (phone), drag to move when zoomed.
const ptrs = new Map(); let pinch0 = null;
view.addEventListener('wheel', (ev) => {
  const st = ev.target.closest?.('.vstage');
  if (!st || ev.target.closest('.vov')) return;
  if (ui.zoom.z <= 1 && ev.deltaY > 0) return;
  ev.preventDefault();
  const r = st.getBoundingClientRect();
  setZoom(Math.exp(-ev.deltaY * 0.0015), ev.clientX - r.left, ev.clientY - r.top);
  syncZoomButtons();
}, { passive: false });
view.addEventListener('pointerdown', (ev) => {
  const st = ev.target.closest?.('.vstage');
  if (!st || ev.target.closest('.vov')) return;
  ptrs.set(ev.pointerId, { x: ev.clientX, y: ev.clientY, x0: ev.clientX, y0: ev.clientY });
  if (ptrs.size === 2) { const [a, b] = [...ptrs.values()]; pinch0 = { d: Math.hypot(a.x - b.x, a.y - b.y), z: ui.zoom.z }; }
});
view.addEventListener('pointermove', (ev) => {
  const p = ptrs.get(ev.pointerId);
  if (ui.mag && ev.pointerType === 'mouse') {
    const over = ev.target.closest?.('.vstage');
    if (over && !ev.target.closest('.vov')) moveMag(ev, over); else if (ui.magAt && !ui.magAt.pin) { ui.magAt = null; drawMag(); }
  }
  if (!p) return;
  const st = document.querySelector('.vstage'); const r = st?.getBoundingClientRect();
  const dx = ev.clientX - p.x; const dy = ev.clientY - p.y;
  p.x = ev.clientX; p.y = ev.clientY;
  if (ptrs.size === 2 && pinch0 && r) {
    const [a, b] = [...ptrs.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    setZoom((pinch0.z * d) / Math.max(1, pinch0.d) / ui.zoom.z, (a.x + b.x) / 2 - r.left, (a.y + b.y) / 2 - r.top);
  } else if (ptrs.size === 1 && ui.mag && ev.pointerType !== 'mouse') {
    if (st && Math.hypot(ev.clientX - p.x0, ev.clientY - p.y0) >= 6) moveMag(ev, st);   // a tap still plays or pauses
  } else if (ptrs.size === 1 && ui.zoom.z > 1) panZoom(dx, dy);
});
const ptrEnd = (ev) => {
  const p = ptrs.get(ev.pointerId);
  ptrs.delete(ev.pointerId);
  if (ptrs.size < 2) { if (pinch0) syncZoomButtons(); pinch0 = null; }
  // A tap (no drag) on the zoomed video plays or pauses it, since its own controls are hidden then.
  if (p && ownControls() && Math.hypot(ev.clientX - p.x0, ev.clientY - p.y0) < 6 && ev.type === 'pointerup') {
    const v = document.querySelector('video#vid'); if (v) { if (v.paused) v.play().catch(() => {}); else v.pause(); }
  }
};
view.addEventListener('pointerleave', (ev) => { if (ui.mag && ev.pointerType === 'mouse' && !ui.magAt?.pin) { ui.magAt = null; drawMag(); } });
view.addEventListener('pointerup', ptrEnd); view.addEventListener('pointercancel', ptrEnd);
view.addEventListener('pointerdown', (ev) => {
  const box = ev.target.closest?.('[data-cc]');
  const S = ui.setup;
  if (!box || !S) return;
  ev.preventDefault();
  const [u, v, r] = ccPoint(ev, box);
  // near an existing dot (within ~24 px): move it; otherwise this is the next corner
  let idx = S.corners.findIndex(([a, b]) => Math.hypot((a - u) * r.width, (b - v) * r.height) < 24);
  if (idx < 0 && S.corners.length >= 4) return;
  if (idx < 0) idx = S.corners.length;
  ccDrag = { id: ev.pointerId, idx, box };
  box.setPointerCapture?.(ev.pointerId);
  ccLoupe(box, u, v, r);
});
view.addEventListener('pointermove', (ev) => {
  if (!ccDrag || ev.pointerId !== ccDrag.id) return;
  const [u, v, r] = ccPoint(ev, ccDrag.box);
  ccLoupe(ccDrag.box, u, v, r);
  const dot = ccDrag.box.querySelectorAll('.cc-dot')[ccDrag.idx];
  if (dot) { dot.style.left = `${u * 100}%`; dot.style.top = `${v * 100}%`; }
});
const ccEnd = (ev) => {
  if (!ccDrag || ev.pointerId !== ccDrag.id) return;
  const S = ui.setup;
  const { idx, box } = ccDrag;
  ccDrag = null;
  if (ev.type === 'pointerup' && S) {
    const [u, v] = ccPoint(ev, box);
    S.corners[idx] = [u, v];
    S.cornersFrom = null;
  }
  route();
};
view.addEventListener('pointerup', ccEnd); view.addEventListener('pointercancel', ccEnd);
function syncZoomButtons() {
  for (const bt of document.querySelectorAll('[data-vc^="zoom:"]')) {
    const on = Math.round(ui.zoom.z * 10) === Number(bt.dataset.vc.slice(5)) * 10;
    bt.classList.toggle('on', on); bt.setAttribute('aria-pressed', String(on));
  }
}
document.addEventListener('keydown', (ev) => {
  const v = document.querySelector('video#vid');
  if (!v || v.tagName !== 'VIDEO' || ev.metaKey || ev.ctrlKey || ev.altKey || ev.target.closest?.('input, select, textarea')) return;
  const onPage = ev.target === document.body || ev.target === v;
  if (ev.key === 'Escape' && ui.bigVid) { ui.bigVid = false; route(); }
  else if (ev.key === 'ArrowLeft') { ev.preventDefault(); vstep(v, 'back'); }
  else if (ev.key === 'ArrowRight') { ev.preventDefault(); vstep(v, 'fwd'); }
  else if (ev.key === '+' || ev.key === '=' || ev.key === '-' || ev.key === '0') {
    const st = v.closest('.vstage');
    if (ev.key === '0') setZoom(1, 0, 0, true); else setZoom(ev.key === '-' ? 1 / 1.25 : 1.25, (st?.clientWidth ?? 0) / 2, (st?.clientHeight ?? 0) / 2);
    syncZoomButtons();
  }
  else if (ev.key === 'm' || ev.key === 'M') toggleMag();
  else if (ev.key === 't' || ev.key === 'T') toggleTrace();
  else if (ev.key === ',') vstep(v, 'fb');
  else if (ev.key === '.') vstep(v, 'ff');
  else if (ev.key === ' ' && onPage) { ev.preventDefault(); if (v.paused) v.play().catch(() => {}); else v.pause(); }
});
view.addEventListener('keydown', (ev) => { const r = ev.target.closest?.('tr.go'); if (r && ev.key === 'Enter') location.hash = r.dataset.href; const mk = ev.target.closest?.('.smap [data-smk]'); if (mk && ev.key === 'Enter') openMapShot(mk.dataset.smk); });
view.addEventListener('input', (ev) => {
  const t = ev.target;
  if (t.dataset.ap && t.type !== 'file' && ui.adminP) ui.adminP.form[t.dataset.ap] = t.value;
  if (t.dataset.ac && ui.adminC) ui.adminC.form[t.dataset.ac] = t.value;
  if (t.dataset.sc && ui.setup) { ui.setup.newCourt[t.dataset.sc] = t.value; if (t.dataset.sc !== 'name') weatherSoon(ui.setup, 1000); }
  if (t.dataset.s && t.tagName !== 'SELECT' && t.type !== 'file' && setupInput(t)) route();
  // Player search: results update as you type; the box keeps focus and the cursor across the redraw.
  if (t.dataset.ps === 'q') {
    ui.ps.q = t.value;
    const pos = t.selectionStart;
    route();
    const box = document.querySelector('[data-ps="q"]');
    if (box) { box.focus(); box.setSelectionRange(pos, pos); }
  }
});
view.addEventListener('change', (ev) => {
  const t = ev.target;
  if (t.dataset.walk && ui.review) { if (t.value !== '') walkTo(Number(t.value)); return; }
  if (t.dataset.ends && ui.review) { endsInput(t); route(); return; }
  if (t.dataset.learn && ui.review) {
    const m = DB.rm.get(ui.review.matchId)?.match;
    if (m) { m.learn = t.checked; saveMatch(m); }
    return;
  }
  if (t.dataset.s && (t.tagName === 'SELECT' || t.type === 'file')) { if (setupInput(t)) route(); return; }
  if (t.dataset.ap === 'photo' && t.files?.[0]) {
    shrinkImage(t.files[0]).then((url) => { ui.adminP.form.photo = url; route(); }).catch((e) => { ui.adminP.errors = [e.message]; route(); });
    return;
  }
  if (t.dataset.mergeto && ui.adminP?.merge) { ui.adminP.merge.to = t.value; route(); return; }
  if (t.dataset.mf) {
    ui.matchFilter[t.dataset.mf] = t.value;
    if (t.dataset.mf === 'player') { ui.matchFilter.partner = ''; ui.matchFilter.opponent = ''; }
    route();
  }
  if (t.dataset.sm) { ui.smap[t.dataset.sm] = t.value; ui.smap.sel = null; ui.clip = null; ui.playAll = false; route(); return; }
  if (t.dataset.pf) { ui.playerFilter[t.dataset.pf] = t.value; route(); }
  if (t.dataset.ps && t.dataset.ps !== 'q') { ui.ps[t.dataset.ps] = t.value; route(); }
});

// Video playback helper (see sw.js): it asks the page for the Google sign-in when it needs one.
if ('serviceWorker' in navigator) {
  // (pbs-sw-api lets a local test point the helper at a stand-in for Google's server)
  const api = (() => { try { return localStorage.getItem('pbs-sw-api'); } catch { return null; } })();
  navigator.serviceWorker.register(api ? `sw.js?api=${encodeURIComponent(api)}` : 'sw.js').catch(() => {});
  navigator.serviceWorker.addEventListener('message', (e) => { if (e.data?.type === 'need-token') e.ports[0]?.postMessage({ token: driveAuth.token() }); });
  // The first visit has no helper yet; once it takes over, redraw so videos can play in the app.
  navigator.serviceWorker.addEventListener('controllerchange', () => { if (DB.backend?.kind === 'drive') route(); });
}

load().catch(async (e) => {
  const msg = e.code === 'auth' ? e.message : `Could not load your Drive data: ${e.message}`;
  DB.backend = sampleBackend();
  await load().catch(() => {});
  DB.error = msg;
}).then(() => { renderHeader(); route(); });
}
