// Assembles the web app into dist/: the page, the engine, and the data files.
// Usage: node tools/build-web.mjs [dataDir=sample-data] [outDir=dist]
import { cpSync, mkdirSync, readdirSync, writeFileSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
const dataDir = process.argv[2] || 'sample-data';
const out = process.argv[3] || 'dist';
mkdirSync(join(out, 'data'), { recursive: true });
cpSync('web', out, { recursive: true });
cpSync('engine', join(out, 'engine'), { recursive: true });
const matches = readdirSync(dataDir).filter((f) => /^M\d+\.json$/.test(f)).map((f) => f.replace('.json', ''));
for (const f of ['players.json', ...matches.map((m) => `${m}.json`)]) cpSync(join(dataDir, f), join(out, 'data', f));
const sample = JSON.parse(readFileSync(join(dataDir, `${matches[0]}.json`), 'utf8')).synthetic === true;
writeFileSync(join(out, 'data', 'index.json'), JSON.stringify({ owner: 'P0001', sample, matches }, null, 2));
console.log(`Built ${out}/ with ${matches.length} matches`);
