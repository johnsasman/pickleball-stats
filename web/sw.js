// Streams match videos from Google Drive into the app's own <video> player.
// A <video> tag can't send a Google sign-in header, so the page points it at ./drive-video/<fileId>
// and this worker fetches the bytes from Drive with the header.
//
// Video players need byte ranges (to start, seek and, on iPhone, to play at all) and a Content-Range header on each
// reply. A cross-site reply only shows the page a few safe headers, so Drive's own Content-Range is invisible here.
// This worker therefore asks Drive for the file size once, then builds every 206 reply's headers itself.
const API = new URL(self.location).searchParams.get('api') || 'https://www.googleapis.com/drive/v3';
const CHUNK = 4 * 1024 * 1024; // open-ended requests ("bytes=0-") get at most this much per reply
let token = null;
const meta = new Map(); // fileId -> { size, type }

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('message', (e) => { if (e.data?.type === 'token') token = e.data.token; });

// The browser may stop this worker when idle, which forgets the token: ask an open page for it again.
async function askForToken() {
  for (const c of await self.clients.matchAll({ type: 'window', includeUncontrolled: true })) {
    const t = await new Promise((resolve) => {
      const ch = new MessageChannel();
      ch.port1.onmessage = (e) => resolve(e.data?.token ?? null);
      c.postMessage({ type: 'need-token' }, [ch.port2]);
      setTimeout(() => resolve(null), 2000);
    });
    if (t) return t;
  }
  return null;
}

async function drive(url, headers = {}) {
  token = token || await askForToken();
  if (!token) return null;
  let r = await fetch(url, { headers: { ...headers, Authorization: `Bearer ${token}` } });
  if (r.status === 401) { // stale token: ask the page for a fresh one once
    token = await askForToken();
    if (!token) return r;
    r = await fetch(url, { headers: { ...headers, Authorization: `Bearer ${token}` } });
  }
  return r;
}

async function serve(id, rangeHeader) {
  if (!meta.has(id)) {
    const r = await drive(`${API}/files/${id}?fields=size,mimeType`);
    if (!r) return new Response('Connect Google Drive in the app to play this video.', { status: 401 });
    if (!r.ok) return new Response(`Google Drive said ${r.status}`, { status: r.status });
    const j = await r.json();
    if (!(Number(j.size) > 0)) return new Response('Google Drive did not give this video\'s size.', { status: 502 });
    meta.set(id, { size: Number(j.size), type: j.mimeType || 'video/mp4' });
  }
  const { size, type } = meta.get(id);
  const m = /bytes=(\d*)-(\d*)/.exec(rangeHeader || '');
  let start = 0; let end = size - 1;
  if (m) {
    if (m[1] === '' && m[2] !== '') { start = Math.max(0, size - Number(m[2])); } // "bytes=-500": the last 500 bytes
    else {
      start = Number(m[1] || 0);
      end = m[2] !== '' ? Math.min(Number(m[2]), size - 1) : Math.min(size - 1, start + CHUNK - 1);
    }
  } else {
    end = Math.min(size - 1, CHUNK - 1);
  }
  if (start >= size) return new Response(null, { status: 416, headers: { 'Content-Range': `bytes */${size}` } });
  const r = await drive(`${API}/files/${id}?alt=media`, { Range: `bytes=${start}-${end}` });
  if (!r) return new Response('Connect Google Drive in the app to play this video.', { status: 401 });
  if (!r.ok) return new Response(`Google Drive said ${r.status}`, { status: r.status });
  // Drive may answer a range with the whole file (200): cut it to the range asked for.
  let body = r.body;
  if (r.status === 200 && (start > 0 || end < size - 1)) body = (await r.blob()).slice(start, end + 1);
  return new Response(body, {
    status: 206,
    headers: { 'Content-Type': type, 'Content-Length': String(end - start + 1), 'Content-Range': `bytes ${start}-${end}/${size}`, 'Accept-Ranges': 'bytes' },
  });
}

self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url);
  const m = u.origin === self.location.origin && u.pathname.match(/\/drive-video\/([\w-]+)$/);
  if (!m) return;
  e.respondWith(serve(m[1], e.request.headers.get('Range')).catch((err) => new Response(String(err), { status: 502 })));
});
