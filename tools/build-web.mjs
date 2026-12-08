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
// Cache busting: GitHub Pages lets browsers keep files for 10 minutes, and phones often longer, so every build
// stamps the page's script and stylesheet and every module import with a version. A new build is then fetched fresh.
const v = Date.now().toString(36);
const stamp = (f) => writeFileSync(f, readFileSync(f, 'utf8')
  .replace(/(from\s+'|import\(\s*')(\.{1,2}\/[^'?]+\.js)'/g, `$1$2?v=${v}'`));
const walk = (d) => readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? (e.name === 'data' ? [] : walk(join(d, e.name))) : [join(d, e.name)]));
for (const f of walk(out)) if (f.endsWith('.js') && !f.endsWith('sw.js')) stamp(f);
const html = join(out, 'index.html');
writeFileSync(html, readFileSync(html, 'utf8').replace('src="app.js"', `src="app.js?v=${v}"`).replace('href="app.css"', `href="app.css?v=${v}"`));
console.log(`Built ${out}/ with ${matches.length} matches (version ${v})`);
