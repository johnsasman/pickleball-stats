// Where the app's data lives.
//   Sample backend: the invented matches shipped with the site, plus this browser's storage.
//   Drive backend: the owner's Google Drive, laid out as
//     Pickleball/Inbox/                  videos uploaded from the phone (Colab reads these)
//     Pickleball/Data/matches/<id>.json  processed matches written by the Colab notebook
//     Pickleball/Data/video/<id>.mp4     720p playback copy made by the notebook
//     Pickleball/Processed/              original videos, moved here once processed
//     Pickleball/App/players.json        player database (written by this app)
//     Pickleball/App/setups.json         match setups waiting for processing (written by this app)
//     Pickleball/App/courts.json         court list (written by this app)
//     Pickleball/App/config.json         { ownerId } (written by this app)
//     Pickleball/App/corrections/<id>.json  a match with review fixes applied (written by this app)
import { CONFIG } from './config.js';

const local = {
  get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); return true; } catch { return false; } },
  del(k) { try { localStorage.removeItem(k); } catch { /* storage unavailable */ } },
};

// ---------- sample ----------
export function sampleBackend() {
  const get = async (p) => { const r = await fetch(p); if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.json(); };
  return {
    kind: 'sample',
    async loadAll() {
      const idx = await get('data/index.json');
      const cut = local.get('pbs-players-deleted', []);
      const players = (await get('data/players.json')).filter((p) => !cut.includes(p.id));
      for (const p of local.get('pbs-players-added', [])) { const i = players.findIndex((q) => q.id === p.id); if (i >= 0) players[i] = p; else players.push(p); }
      const deleted = local.get('pbs-deleted', []);
      const matches = (await Promise.all(idx.matches.filter((id) => !deleted.includes(id)).map((id) => get(`data/${id}.json`)))).map((m) => local.get(`pbs-match-${m.id}`, null) ?? m);
      return { owner: idx.owner, sample: !!idx.sample, players, matches, pending: local.get('pbs-pending', []), courts: local.get('pbs-courts', null), deleted, model: local.get('pbs-model', null) };
    },
    async savePlayers(players) {
      // Sample mode keeps every player record (including edits to the sample players) in this browser.
      if (!local.set('pbs-players-added', players)) throw new Error('This browser would not save. A photo may be too large.');
      // Sample players come with the site, so note the deleted ones or they would return on the next load.
      const kept = new Set(players.map((p) => p.id));
      local.set('pbs-players-deleted', (await get('data/players.json')).map((p) => p.id).filter((id) => !kept.has(id)));
    },
    async savePending(pending) { if (!local.set('pbs-pending', pending)) throw new Error('This browser would not save.'); },
    async saveCourts(courts) { if (!local.set('pbs-courts', courts)) throw new Error('This browser would not save.'); },
    async saveDeleted(ids) { if (!local.set('pbs-deleted', ids)) throw new Error('This browser would not save.'); },
    async saveCorrection(m) { if (!local.set(`pbs-match-${m.id}`, m)) throw new Error('This browser would not save.'); },
    async dropCorrection(id) { local.del(`pbs-match-${id}`); return get(`data/${id}.json`); },
    async saveConfig() {},
    async tracks(m) { const r = await fetch(`data/${m.id}.tracks.json`); return r.ok ? r.json() : null; },
    videoSrc() { return null; },
    videoLink() { return null; },
  };
}

// ---------- Google sign-in ----------
const auth = { token: null, expires: 0, client: null, waiting: null };
// Google gives a browser-only app a token that lasts about an hour. Keep it in localStorage (not per tab), so a new
// tab, a reload or the phone reopening Safari within that hour doesn't ask again.
try {
  const t = JSON.parse(localStorage.getItem('pbs-token') || sessionStorage.getItem('pbs-token') || 'null');
  if (t && t.expires > Date.now() + 60_000) Object.assign(auth, t);
} catch { /* no session storage */ }

let gis = null;
function loadGis() {
  if (window.google?.accounts?.oauth2) return Promise.resolve();
  gis ??= new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = 'https://accounts.google.com/gsi/client';
    s.onload = () => resolve();
    s.onerror = () => { gis = null; s.remove(); reject(new Error('Could not load Google sign-in.')); };
    document.head.appendChild(s);
  });
  return gis;
}

function forgetToken() {
  auth.token = null; auth.expires = 0;
  try { localStorage.removeItem('pbs-token'); sessionStorage.removeItem('pbs-token'); } catch { /* ignore */ }
}

export const driveAuth = {
  token: () => (auth.token && auth.expires > Date.now() + 60_000 ? auth.token : null),
  hasToken: () => !!auth.token && auth.expires > Date.now() + 60_000,
  // Load Google's script ahead of the tap that signs in.
  prepare() { loadGis().catch(() => {}); },
  wasConnected: () => local.get('pbs-drive', false),
  // Must be called from a click so the browser allows Google's sign-in popup.
  async signIn() {
    await loadGis();
    auth.client ??= window.google.accounts.oauth2.initTokenClient({
      client_id: CONFIG.googleClientId,
      scope: CONFIG.scopes,
      callback: (resp) => {
        const w = auth.waiting; auth.waiting = null;
        if (resp.error) { w?.reject(new Error(resp.error_description || resp.error)); return; }
        auth.token = resp.access_token;
        auth.expires = Date.now() + (Number(resp.expires_in) || 3600) * 1000;
        try { localStorage.setItem('pbs-token', JSON.stringify({ token: auth.token, expires: auth.expires })); } catch { /* ignore */ }
        local.set('pbs-drive', true);
        w?.resolve();
      },
      error_callback: (err) => { const w = auth.waiting; auth.waiting = null; w?.reject(new Error(err?.message || err?.type || 'Sign-in was closed.')); },
    });
    return new Promise((resolve, reject) => {
      auth.waiting = { resolve, reject };
      auth.client.requestAccessToken({ prompt: local.get('pbs-drive', false) ? '' : 'consent' });
    });
  },
  // Only this browser forgets its sign-in. Never call Google's revoke() here: it cancels every sign-in of the whole
  // Google project, including the one the video processing on Modal uses to read and write Drive.
  signOut() {
    forgetToken();
    local.set('pbs-drive', false);
  },
};

// ---------- Drive ----------
const API = 'https://www.googleapis.com/drive/v3';
const UPLOAD = 'https://www.googleapis.com/upload/drive/v3';
const FOLDER = 'application/vnd.google-apps.folder';
const q = (s) => s.replace(/\\/g, '\\\\').replace(/'/g, "\\'");

async function gfetch(url, opts = {}) {
  if (!driveAuth.hasToken()) throw Object.assign(new Error('Your Google sign-in expired. Connect Google Drive again.'), { code: 'auth' });
  const r = await fetch(url, { ...opts, headers: { ...(opts.headers || {}), Authorization: `Bearer ${auth.token}` } });
  if (r.status === 401) { forgetToken(); throw Object.assign(new Error('Your Google sign-in expired. Connect Google Drive again.'), { code: 'auth' }); }
  if (!r.ok) throw new Error(`Google Drive said ${r.status}: ${(await r.text()).slice(0, 200)}`);
  return r;
}
async function list(query, fields = 'files(id,name,modifiedTime,webViewLink)') {
  const out = [];
  let page = '';
  do {
    const u = `${API}/files?q=${encodeURIComponent(query)}&fields=nextPageToken,${encodeURIComponent(fields)}&pageSize=1000&spaces=drive${page ? `&pageToken=${page}` : ''}`;
    const j = await (await gfetch(u)).json();
    out.push(...(j.files || []));
    page = j.nextPageToken || '';
  } while (page);
  return out;
}
async function folder(name, parent, create) {
  const found = await list(`name='${q(name)}' and mimeType='${FOLDER}' and '${parent}' in parents and trashed=false`, 'files(id,name)');
  if (found.length) return found[0].id;
  if (!create) return null;
  const r = await gfetch(`${API}/files?fields=id`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, mimeType: FOLDER, parents: [parent] }),
  });
  return (await r.json()).id;
}
const readJson = async (id) => (await gfetch(`${API}/files/${id}?alt=media`)).json();
async function jsonFiles(folderId) {
  if (!folderId) return [];
  return list(`'${folderId}' in parents and trashed=false and (mimeType='application/json' or name contains '.json')`);
}
async function writeJson(folderId, name, data, existingId) {
  const body = JSON.stringify(data, null, 2);
  if (existingId) {
    await gfetch(`${UPLOAD}/files/${existingId}?uploadType=media`, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body });
    return existingId;
  }
  const boundary = `pbs${Math.random().toString(36).slice(2)}`;
  const meta = JSON.stringify({ name, parents: [folderId], mimeType: 'application/json' });
  const multipart = `--${boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n${meta}\r\n--${boundary}\r\nContent-Type: application/json\r\n\r\n${body}\r\n--${boundary}--`;
  const r = await gfetch(`${UPLOAD}/files?uploadType=multipart&fields=id`, { method: 'POST', headers: { 'Content-Type': `multipart/related; boundary=${boundary}` }, body: multipart });
  return (await r.json()).id;
}

export function driveBackend() {
  const F = {};       // folder ids
  const files = {};   // app file ids by name, so saves update in place
  const videos = {};  // video file name -> webViewLink
  const videoIds = {}; // video file name -> Drive file id, for playing inside the app
  const originals = {};
  return {
    kind: 'drive',
    async loadAll() {
      F.root = await folder(CONFIG.rootFolder, 'root', true);
      F.inbox = await folder('Inbox', F.root, true);
      F.data = await folder('Data', F.root, true);
      F.matches = await folder('matches', F.data, true);
      F.app = await folder('App', F.root, true);
      F.corr = await folder('corrections', F.app, true);
      // Playback copies the notebook made (Data/video/<id>.mp4), and originals in Inbox or Processed.
      const [fv, fp] = await Promise.all([folder('video', F.data, false), folder('Processed', F.root, false)]);
      const vidsIn = (id) => (id ? list(`'${id}' in parents and trashed=false and mimeType contains 'video/'`, 'files(id,name,size,modifiedTime,webViewLink,videoMediaMetadata(durationMillis))').catch(() => []) : Promise.resolve([]));
      const [appFiles, matchFiles, corrFiles, inboxV, procV, playV] = await Promise.all([
        jsonFiles(F.app), jsonFiles(F.matches), jsonFiles(F.corr), vidsIn(F.inbox), vidsIn(fp), vidsIn(fv),
      ]);
      for (const f of appFiles) files[f.name] = f.id;
      for (const v of [...inboxV, ...procV]) { videos[v.name] = v.webViewLink; videoIds[v.name] = v.id; }
      for (const v of playV) { videos[`playback:${v.name}`] = v.webViewLink; videoIds[`playback:${v.name}`] = v.id; }
      const readApp = async (name, d) => (files[name] ? readJson(files[name]) : d);
      const [players, pending, config, courts, deleted, model] = await Promise.all([readApp('players.json', []), readApp('setups.json', []), readApp('config.json', {}), readApp('courts.json', null), readApp('deleted.json', []), readApp('model.json', null)]);
      const gone = new Set(deleted);
      const corr = Object.fromEntries(corrFiles.map((f) => [f.name, f.id]));
      for (const f of corrFiles) files[`corrections/${f.name}`] = f.id;
      const matches = [];
      await Promise.all(matchFiles.map(async (f) => {
        const m = await readJson(f.id);
        if (!m?.id || gone.has(m.id)) return;
        originals[m.id] = f.id;
        matches.push(corr[`${m.id}.json`] ? await readJson(corr[`${m.id}.json`]) : m);
      }));
      const done = new Set(matches.map((m) => m.id));
      const doneAt = Object.fromEntries(matches.map((m) => [m.id, m.processing?.at || '']));
      const inbox = inboxV.map((v) => ({ id: v.id, name: v.name, size: Number(v.size) || null, durationSec: v.videoMediaMetadata?.durationMillis ? Math.round(v.videoMediaMetadata.durationMillis / 1000) : null }));
      return { owner: config.ownerId ?? null, sample: false, inbox, players, matches, pending: pending.filter((p) => (!done.has(p.id) || (p.reprocess && p.reprocess > (doneAt[p.id] || ''))) && !gone.has(p.id)), courts, deleted, model };
    },
    async savePlayers(players) { files['players.json'] = await writeJson(F.app, 'players.json', players, files['players.json']); },
    async savePending(pending) { files['setups.json'] = await writeJson(F.app, 'setups.json', pending, files['setups.json']); },
    async saveCourts(courts) { files['courts.json'] = await writeJson(F.app, 'courts.json', courts, files['courts.json']); },
    // The app can't delete files the notebook wrote (drive.file scope), so it lists deleted ids; the notebook tidies up.
    async saveDeleted(ids) { files['deleted.json'] = await writeJson(F.app, 'deleted.json', ids, files['deleted.json']); },
    async saveConfig(cfg) { files['config.json'] = await writeJson(F.app, 'config.json', cfg, files['config.json']); },
    async saveCorrection(m) {
      const k = `corrections/${m.id}.json`;
      files[k] = await writeJson(F.corr, `${m.id}.json`, m, files[k]);
    },
    async dropCorrection(id) {
      const k = `corrections/${id}.json`;
      if (files[k]) { await gfetch(`${API}/files/${files[k]}`, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ trashed: true }) }); delete files[k]; }
      return readJson(originals[id]);
    },
    // A few bytes of a video (end exclusive), for reading what the file says about itself without downloading it.
    async readBytes(id, start, end) {
      const r = await gfetch(`${API}/files/${id}?alt=media`, { headers: { Range: `bytes=${start}-${end - 1}` } });
      if (r.status !== 206) { r.body?.cancel(); throw new Error('Google Drive did not send part of the file.'); }
      return r.arrayBuffer();
    },
    // The ball's path after each shot (Data/tracks/<id>.json, written by processing), for the player's tracer.
    async tracks(m) {
      if (F.tracks === undefined) F.tracks = await folder('tracks', F.data, false);
      if (!F.tracks) return null;
      const f = (await list(`name='${q(`${m.id}.json`)}' and '${F.tracks}' in parents and trashed=false`, 'files(id,name)'))[0];
      return f ? readJson(f.id) : null;
    },
    // In-app playback goes through sw.js. Prefer the notebook's 720p MP4 copy: iPhone originals (HEVC .mov) don't play in every browser.
    videoSrc(m) {
      const id = (m.video?.playback && videoIds[`playback:${m.video.playback}`]) || (/\.mp4$/i.test(m.video?.fileName ?? '') && videoIds[m.video.fileName]) || null;
      return id && navigator.serviceWorker?.controller ? `drive-video/${id}` : null;
    },
    videoLink(m) {
      return (m.video?.playback && videos[`playback:${m.video.playback}`]) || (m.video?.fileName && videos[m.video.fileName]) || null;
    },
  };
}
