// Fills in the weather for a match: where and when the video was recorded (read from the file itself), then the
// temperature, wind and sky at that place and hour from Open-Meteo (free for personal use, no key).
// Open-Meteo gets a position (or a city name) and a date, nothing else.

// ---------- what an iPhone video says about itself ----------
// iPhone files keep "com.apple.quicktime.creationdate" (local time with its offset) and
// "com.apple.quicktime.location.ISO6709" in moov/meta. The moov box is usually after the video itself, so this walks
// the box headers and reads only the few bytes it needs. `read(start, end)` returns an ArrayBuffer (end exclusive).
const cc = (v, o) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));
async function boxes(read, start, end) {
  const out = [];
  let at = start;
  while (at + 8 <= end && out.length < 1000) {
    const v = new DataView(await read(at, Math.min(at + 16, end)));
    let size = v.getUint32(0); let head = 8;
    if (size === 1 && v.byteLength >= 16) { size = v.getUint32(8) * 2 ** 32 + v.getUint32(12); head = 16; } else if (size === 0) size = end - at;
    if (size < head || at + size > end) break;
    out.push({ type: cc(v, 4), start: at + head, end: at + size });
    at += size;
  }
  return out;
}
const MAX_META = 1 << 20;
export async function videoFacts(read, size) {
  const facts = { date: null, time: null, lat: null, lon: null };
  const moov = (await boxes(read, 0, size)).find((b) => b.type === 'moov');
  if (!moov) return facts;
  const inside = await boxes(read, moov.start, moov.end);
  const text = {};
  const udta = inside.find((b) => b.type === 'udta');
  const extra = udta ? await boxes(read, udta.start, udta.end) : [];
  for (const meta of [...inside, ...extra].filter((b) => b.type === 'meta' && b.end - b.start < MAX_META)) { // iPhones: moov/meta; some converters: moov/udta/meta
    const buf = await read(meta.start, meta.end);
    const sub = async (s, e) => buf.slice(s, e);
    // MP4 files put 4 bytes of version and flags before the boxes in "meta"; QuickTime files don't.
    let kids = await boxes(sub, 0, buf.byteLength);
    if (!kids.some((b) => b.type === 'keys')) kids = await boxes(sub, 4, buf.byteLength);
    const keys = kids.find((b) => b.type === 'keys'); const ilst = kids.find((b) => b.type === 'ilst');
    if (keys && ilst) {
      const v = new DataView(buf); const dec = new TextDecoder();
      const names = [];
      for (let at = keys.start + 8; at + 8 <= keys.end;) {
        const n = v.getUint32(at);
        if (n < 8) break;
        names.push(dec.decode(buf.slice(at + 8, at + n)));
        at += n;
      }
      for (let at = ilst.start; at + 24 <= ilst.end;) {
        const n = v.getUint32(at);
        if (n < 8) break;
        const name = names[v.getUint32(at + 4) - 1];
        if (name && n >= 24) text[name] = dec.decode(buf.slice(at + 24, Math.min(at + n, at + 8 + v.getUint32(at + 8))));
        at += n;
      }
    }
  }
  let place = text['com.apple.quicktime.location.ISO6709'];
  if (!place) { // other cameras and converters: moov/udta/©xyz
    const xyz = extra.find((b) => b.type === '\u00a9xyz');
    if (xyz && xyz.end - xyz.start < 200) place = new TextDecoder().decode((await read(xyz.start, xyz.end)).slice(4));
  }
  const p = /^([+-]\d{1,2}(?:\.\d+)?)([+-]\d{1,3}(?:\.\d+)?)/.exec(place || '');
  if (p && Math.abs(p[1]) <= 90 && Math.abs(p[2]) <= 180 && (Number(p[1]) || Number(p[2]))) { facts.lat = Number(p[1]); facts.lon = Number(p[2]); }
  const d = /^(\d{4}-\d\d-\d\d)T(\d\d:\d\d)/.exec(text['com.apple.quicktime.creationdate'] || '');
  if (d) { facts.date = d[1]; facts.time = d[2]; }
  return facts;
}

// ---------- the weather ----------
export const CONDITIONS = ['Sunny', 'Mostly sunny', 'Partly cloudy', 'Overcast', 'Clear night', 'Fog', 'Drizzle', 'Rain', 'Snow', 'Thunderstorms'];
// World Meteorological Organization weather codes, as Open-Meteo reports them.
export function conditionOf(code, isDay = 1) {
  if (code == null) return null;
  if (code <= 1) return isDay ? (code === 0 ? 'Sunny' : 'Mostly sunny') : 'Clear night';
  if (code === 2) return 'Partly cloudy';
  if (code === 3) return 'Overcast';
  if (code === 45 || code === 48) return 'Fog';
  if (code >= 51 && code <= 57) return 'Drizzle';
  if ((code >= 61 && code <= 67) || (code >= 80 && code <= 82)) return 'Rain';
  if ((code >= 71 && code <= 77) || code === 85 || code === 86) return 'Snow';
  if (code >= 95) return 'Thunderstorms';
  return null;
}
async function getJson(url) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), 15000);
  try {
    const r = await fetch(url, { signal: ctl.signal });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.reason || `the weather service said ${r.status}`);
    return j;
  } catch (e) {
    throw new Error(e.name === 'AbortError' ? 'the weather service took too long' : e.message);
  } finally { clearTimeout(timer); }
}
const plain = (s) => String(s).toLowerCase().normalize('NFD').replace(/[^a-z]/g, '');
// { lat, lon, name } of a city, or null when the service doesn't know it. The state is needed: there are 20+ Lakewoods.
export async function findCity(city, state, get = getJson) {
  const name = city.split(',')[0].trim().replace(/^St\.?\s/i, 'Saint ').replace(/^Ft\.?\s/i, 'Fort ').replace(/^Mt\.?\s/i, 'Mount ');
  const j = await get(`https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(`${name}, ${state.trim()}`)}&count=20&language=en&format=json`);
  // The search also returns longer names ("Aurora" finds "Aurora Hills"): only an exact name will do.
  const hit = (j.results || []).filter((r) => plain(r.name) === plain(name)).sort((a, b) => (b.population || 0) - (a.population || 0))[0];
  return hit ? { lat: hit.latitude, lon: hit.longitude, name: [hit.name, hit.admin1].filter(Boolean).join(', ') } : null;
}
// The forecast service covers the last three months, today included; the archive covers everything older.
const RECENT_DAYS = 85;
export function weatherUrl({ lat, lon, date }, now = new Date()) {
  const recent = (now - new Date(`${date}T12:00:00`)) / 864e5 < RECENT_DAYS;
  // Two decimals is about half a mile: plenty for weather, and it doesn't send the exact spot.
  return `${recent ? 'https://api.open-meteo.com/v1/forecast' : 'https://archive-api.open-meteo.com/v1/archive'}?latitude=${lat.toFixed(2)}&longitude=${lon.toFixed(2)}`
    + `&start_date=${date}&end_date=${date}&hourly=temperature_2m,weather_code,wind_speed_10m,wind_gusts_10m,is_day`
    + '&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=auto';
}
// The hourly reading nearest the start time (times are local to the court).
export function readingAt(j, date, time) {
  const h = j?.hourly;
  if (!h?.time?.length) return null;
  const min = (iso) => Number(iso.slice(11, 13)) * 60 + Number(iso.slice(14, 16));
  const want = Number(time.slice(0, 2)) * 60 + Number(time.slice(3, 5));
  let i = -1;
  h.time.forEach((t, k) => { if (t.startsWith(date) && (i < 0 || Math.abs(min(t) - want) < Math.abs(min(h.time[i]) - want))) i = k; });
  if (i < 0 || h.temperature_2m?.[i] == null) return null;
  const round = (v) => (v == null ? null : Math.round(v));
  return { temperatureF: round(h.temperature_2m[i]), windMph: round(h.wind_speed_10m?.[i]), gustMph: round(h.wind_gusts_10m?.[i]), conditions: conditionOf(h.weather_code?.[i], h.is_day?.[i] ?? 1) };
}
export async function weatherFor({ lat, lon, date, time }, get = getJson) {
  return readingAt(await get(weatherUrl({ lat, lon, date })), date, time);
}
// "48°F · Sunny · Wind 8 mph, gusts 15"
export function weatherText(m) {
  const w = m.weather || {};
  const wind = w.windMph != null ? `Wind ${w.windMph} mph${w.gustMph != null ? `, gusts ${w.gustMph}` : ''}` : w.gustMph != null ? `Gusts ${w.gustMph} mph` : '';
  return [m.temperatureF != null ? `${m.temperatureF}°F` : '', w.conditions || '', wind].filter(Boolean).join(' · ');
}
