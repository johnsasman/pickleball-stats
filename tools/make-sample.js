// Writes a sample player database and a set of synthetic matches for building the dashboard.
// Usage: node tools/make-sample.js [outDir]
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { generateMatch, replayMatch, computeStats, validateMatch } from '../engine/index.js';

const out = process.argv[2] || 'sample-data';
mkdirSync(out, { recursive: true });

const players = [
  { id: 'P0001', name: 'John', nicknames: [], hand: 'right', dateAdded: '2026-12-05', active: true },
  { id: 'P0002', name: 'Partner 1', nicknames: [], hand: 'right', dateAdded: '2026-12-05', active: true },
  { id: 'P0003', name: 'Opponent 1', nicknames: [], hand: 'left', dateAdded: '2026-12-05', active: true },
  { id: 'P0004', name: 'Opponent 2', nicknames: [], hand: 'right', dateAdded: '2026-12-05', active: true },
  { id: 'P0005', name: 'Partner 2', nicknames: [], hand: 'right', dateAdded: '2026-12-05', active: true },
  { id: 'P0006', name: 'Opponent 3', nicknames: [], hand: 'right', dateAdded: '2026-12-05', active: true },
];
const lineups = [
  { A: ['P0001', 'P0002'], B: ['P0003', 'P0004'] },
  { A: ['P0001', 'P0005'], B: ['P0003', 'P0006'] },
  { A: ['P0001', 'P0002'], B: ['P0004', 'P0006'] },
  { A: ['P0001', 'P0005'], B: ['P0002', 'P0003'] },
];
const venues = [
  { setting: 'outdoor', court: 'Washington Park courts', city: 'Denver', state: 'CO' },
  { setting: 'outdoor', court: 'Congress Park courts', city: 'Denver', state: 'CO' },
  { setting: 'indoor', court: 'Rec center gym', city: 'Lakewood', state: 'CO' },
];
const times = ['08:30', '09:15', '17:45', '10:00', '18:30', '07:45', '12:00', '16:15'];
const matches = [];
for (let i = 0; i < 8; i++) {
  const d = new Date(Date.UTC(2026, 11, 6 + i * 3)).toISOString().slice(0, 10);
  const venue = venues[i % venues.length];
  matches.push(generateMatch({
    seed: 100 + i, id: `M${String(i + 1).padStart(4, '0')}`, date: d, startTime: times[i], venue,
    temperatureF: venue.setting === 'indoor' ? 68 : 38 + ((i * 7) % 25),
    teams: lineups[i % lineups.length], players,
  }));
}
const replayed = matches.map(replayMatch);
const issues = replayed.flatMap(validateMatch).filter((x) => x.severity === 'error');
if (issues.length) { console.error(issues); process.exit(1); }

writeFileSync(join(out, 'players.json'), JSON.stringify(players, null, 2));
for (const m of matches) writeFileSync(join(out, `${m.id}.json`), JSON.stringify(m, null, 2));
const stats = computeStats(replayed);
writeFileSync(join(out, 'stats-preview.json'), JSON.stringify(stats, null, 2));
console.log(`Wrote ${players.length} players and ${matches.length} matches to ${out}/`);
const s = stats.players.P0001;
console.log('John, all sample matches:', {
  pointWinRateOnServe: s.rates.pointWinRateOnServe,
  returnRallyWinRate: s.rates.returnRallyWinRate,
  dropWinRate: s.rates.thirdShotPointWinRateByType.drop,
  driveWinRate: s.rates.thirdShotPointWinRateByType.drive,
  unforcedErrorTotal: s.endings.unforcedErrorTotal,
  winners: s.endings.winners,
});
