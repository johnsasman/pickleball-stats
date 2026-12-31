import test from 'node:test';
import assert from 'node:assert/strict';
import { videoFacts, conditionOf, findCity, weatherUrl, readingAt, weatherText } from '../web/weather.js';

const box = (type, ...parts) => { const b = Buffer.concat(parts); const h = Buffer.alloc(8); h.writeUInt32BE(b.length + 8); h.write(type, 4, 'latin1'); return Buffer.concat([h, b]); };
const u32 = (...v) => { const b = Buffer.alloc(4 * v.length); v.forEach((x, i) => b.writeUInt32BE(x, 4 * i)); return b; };
function movie(tags, { iso = false, udta = null } = {}) {
  const names = Object.keys(tags);
  const keys = box('keys', u32(0, names.length), ...names.map((k) => box('mdta', Buffer.from(k))));
  const ilst = box('ilst', ...names.map((k, i) => { const d = box('data', u32(1, 0), Buffer.from(tags[k])); return Buffer.concat([u32(d.length + 8, i + 1), d]); }));
  const meta = box('meta', iso ? u32(0) : Buffer.alloc(0), box('hdlr', Buffer.alloc(24)), keys, ilst);
  // The video itself comes first, with the 64-bit size iPhones use for long recordings.
  const mdat = Buffer.concat([u32(1), Buffer.from('mdat'), u32(0, 16 + 5000), Buffer.alloc(5000)]);
  return Buffer.concat([box('ftyp', Buffer.from('qt  ')), mdat, box('moov', box('mvhd', Buffer.alloc(100)), box('trak', Buffer.alloc(4000)), names.length ? meta : Buffer.alloc(0), udta ? box('udta', box('\u00a9xyz', u32(0), Buffer.from(udta))) : Buffer.alloc(0))]);
}
let bytes = 0;
const facts = (b) => { bytes = 0; return videoFacts(async (s, e) => { bytes += e - s; return new Uint8Array(b.subarray(s, e)).buffer; }, b.length); };
const APPLE = { 'com.apple.quicktime.make': 'Apple', 'com.apple.quicktime.location.ISO6709': '+39.7047-105.0814+1650.000/', 'com.apple.quicktime.creationdate': '2026-12-19T09:05:11-0700' };

test('reads the recording time and place from an iPhone video without reading the video itself', async () => {
  for (const iso of [false, true]) assert.deepEqual(await facts(movie(APPLE, { iso })), { date: '2026-12-19', time: '09:05', lat: 39.7047, lon: -105.0814 });
  assert.ok(bytes < 1000);
});
test('a video without a position, a damaged one and the older position tag', async () => {
  const none = { date: null, time: null, lat: null, lon: null };
  assert.deepEqual(await facts(movie({})), none);
  assert.deepEqual(await facts(movie(APPLE).subarray(0, 3000)), none);
  assert.deepEqual(await facts(Buffer.from('not a video at all')), none);
  const f = await facts(movie({}, { udta: '+39.70-105.08/' }));
  assert.deepEqual([f.lat, f.lon], [39.7, -105.08]);
});
test('weather codes become plain words', () => {
  assert.deepEqual([0, 1, 2, 3, 48, 55, 65, 81, 75, 86, 95].map((c) => conditionOf(c)), ['Sunny', 'Mostly sunny', 'Partly cloudy', 'Overcast', 'Fog', 'Drizzle', 'Rain', 'Rain', 'Snow', 'Snow', 'Thunderstorms']);
  assert.equal(conditionOf(0, 0), 'Clear night');
  assert.equal(conditionOf(null), null);
});
test('a city must match by its whole name', async () => {
  let asked;
  const get = async (u) => { asked = u; return { results: [{ name: 'Aurora Hills', latitude: 1, longitude: 1, population: 9e6 }, { name: 'Aurora', admin1: 'Colorado', latitude: 39.73, longitude: -104.83 }] }; };
  assert.deepEqual(await findCity('Aurora', 'CO', get), { lat: 39.73, lon: -104.83, name: 'Aurora, Colorado' });
  assert.match(asked, /name=Aurora%2C%20CO&/);
  assert.equal(await findCity('Nowhere', 'CO', async () => ({})), null);
});
test('recent days use the forecast service and older ones the archive', () => {
  const now = new Date('2026-12-31T12:00:00');
  const at = { lat: 39.7047, lon: -105.0814 };
  assert.match(weatherUrl({ ...at, date: '2026-12-31' }, now), /^https:\/\/api\.open-meteo\.com\/v1\/forecast\?latitude=39\.70&longitude=-105\.08&/);
  assert.match(weatherUrl({ ...at, date: '2026-08-01' }, now), /^https:\/\/archive-api\.open-meteo\.com\/v1\/archive\?/);
});
test('takes the hour nearest the start', () => {
  const j = { hourly: { time: ['2026-12-19T09:00', '2026-12-19T10:00'], temperature_2m: [40.4, 44.6], weather_code: [0, 3], wind_speed_10m: [3.2, 7.6], wind_gusts_10m: [9, null], is_day: [1, 1] } };
  assert.deepEqual(readingAt(j, '2026-12-19', '09:20'), { temperatureF: 40, windMph: 3, gustMph: 9, conditions: 'Sunny' });
  const later = readingAt(j, '2026-12-19', '09:40');
  assert.deepEqual(later, { temperatureF: 45, windMph: 8, gustMph: null, conditions: 'Overcast' });
  assert.equal(readingAt({ hourly: { time: ['2026-12-19T09:00'], temperature_2m: [null] } }, '2026-12-19', '09:00'), null);
  assert.equal(weatherText({ temperatureF: 40, weather: { windMph: 3, gustMph: 9, conditions: 'Sunny' } }), '40°F · Sunny · Wind 3 mph, gusts 9');
  assert.equal(weatherText({ temperatureF: 68 }), '68°F');
  assert.equal(weatherText({}), '');
});
