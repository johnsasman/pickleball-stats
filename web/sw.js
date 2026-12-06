// Streams match videos from Google Drive into the app's own <video> player.
// A <video> tag can't send a Google sign-in header, so the page points it at ./drive-video/<fileId>
// and this worker adds the header (and passes the seek range through) when it fetches from Drive.
let token = null;

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('message', (e) => { if (e.data?.type === 'token') token = e.data.token; });

// The browser may stop this worker when idle, which forgets the token: ask an open page for it again.
async function askForToken() {
  for (const c of await self.clients.matchAll({ type: 'window' })) {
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

self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url);
  const m = u.origin === self.location.origin && u.pathname.match(/\/drive-video\/([\w-]+)$/);
  if (!m) return;
  e.respondWith((async () => {
    token = token || await askForToken();
    if (!token) return new Response('Connect Google Drive in the app to play this video.', { status: 401 });
    const headers = { Authorization: `Bearer ${token}` };
    const range = e.request.headers.get('Range');
    if (range) headers.Range = range;
    const r = await fetch(`https://www.googleapis.com/drive/v3/files/${m[1]}?alt=media`, { headers });
    if (r.status === 401) token = null;
    return r;
  })());
});
