import { test } from 'node:test';
import assert from 'node:assert/strict';
import { generateMatch, replayMatch, computeStats, playerPages, typesForShot } from '../engine/index.js';

const teams = { A: ['P1', 'P2'], B: ['P3', 'P4'] };
// Add review-only tags (body bags with who was hit) so their counts and plays are checked too.
const tagBB = (m) => { let k = 0; for (const g of m.games) for (const r of g.rallies) { k += 1; const e = r.ending || {}; if (k % 3 === 0) for (const i of [1, r.lastGoodShot]) if (r.shots[i]) r.shots[i].netCord = true; if (k % 4 === 0 && e.type === 'winner') { e.bodyBag = true; e.bodyBagHit = (teams.A.includes(e.player) ? teams.B : teams.A)[k % 8 ? 0 : 1]; } } return m; };
const rms = Array.from({ length: 20 }, (_, i) => replayMatch(tagBB(generateMatch({ seed: i + 1, id: `M${i}`, teams }))));

test('player pages agree with the stats engine', () => {
  const pages = playerPages(rms);
  const st = computeStats(rms).players;
  for (const pid of [...teams.A, ...teams.B]) {
    const x = pages[pid]; const s = st[pid];
    assert.equal(x.serving.count, s.serve.serves);
    assert.equal(x.serving.w + x.serving.oe, s.serve.unreturnedServes); // aces
    assert.equal(x.serving.e, s.serve.serveFaults);
    assert.equal(x.serving.ultW, s.serve.pointsWonOnServe);
    assert.equal(x.returning.count, s.return.returnsFaced);
    assert.equal(x.returning.ultW, s.return.ralliesWonOnReturn);
    assert.ok(x.returning.e >= s.return.returnErrors);
    assert.equal(x.winners, s.endings.winners);
    assert.equal(x.bodyBags, s.endings.bodyBags);
    assert.equal(x.netIn, s.endings.netCordsIn);
    assert.equal(x.netOut, s.endings.netCordsOut);
    assert.equal(x.bba, s.endings.bodyBagsAgainst);
    assert.equal(x.errors, s.endings.errorTotal);
    assert.equal(x.speedup.rallies, s.speedup.rallies);
    assert.equal(x.speedup.ultW, s.speedup.ralliesWon);
    assert.equal(x.dink.ultW, s.dink.ralliesWon);
    assert.equal(x.dink.count, s.dink.count);
    assert.equal(x.dink.rallies, s.dink.rallies);
    assert.equal(x.ralliesWon + x.ralliesLost, s.ralliesPlayed);
    assert.equal(x.serveRallies.won, s.rallies.serving.won);
    assert.equal(x.serveRallies.lost, s.rallies.serving.lost);
    assert.equal(x.returnRallies.won, s.rallies.receiving.won);
    assert.equal(x.returnRallies.lost, s.rallies.receiving.lost);
    const ends = Object.values(x.serving.ends).reduce((a, b) => a + b, 0);
    assert.equal(ends + x.serving.e + x.serving.w + x.serving.oe, x.serving.count); // every serve ends somewhere
  }
});

test('forehand and backhand split the shot counts', () => {
  const all = playerPages(rms);
  const fh = playerPages(rms, { wing: 'forehand' });
  const bh = playerPages(rms, { wing: 'backhand' });
  for (const pid of ['P1', 'P3']) {
    assert.equal(fh[pid].dink.count + bh[pid].dink.count, all[pid].dink.count);
    assert.equal(fh[pid].third.all.count + bh[pid].third.all.count, all[pid].third.all.count);
    assert.equal(fh[pid].ralliesWon, all[pid].ralliesWon); // results ignore the shot filter
  }
});

test('LS winners: one per rally not lost on a serve fault, always on the winning team', () => {
  const pages = playerPages(rms);
  const st = computeStats(rms).players;
  let rallies = 0; let faults = 0;
  for (const rm of rms) for (const g of rm.games) for (const e of g.rallies) {
    rallies += 1;
    if (e.rally.lastGoodShot === 0) faults += 1;
    else assert.ok(rm.match.teams[e.derived.winnerTeam].includes(e.rally.shots[e.rally.lastGoodShot - 1].hitter));
  }
  const ids = [...teams.A, ...teams.B];
  for (const pid of ids) assert.equal(pages[pid].lsWins, st[pid].endings.lsWinners);
  assert.equal(ids.reduce((a, p) => a + pages[p].lsWins, 0), rallies - faults);
  for (const pid of ids) assert.ok(pages[pid].lsWins >= pages[pid].winners);
});

test('volley/bounce filter: untagged shots 2 and 3 count as bounce, the serve as neither', () => {
  const all = playerPages(rms);
  const bounce = playerPages(rms, { contact: 'bounce' });
  const volley = playerPages(rms, { contact: 'volley' });
  for (const pid of ['P1', 'P3']) {
    assert.equal(bounce[pid].returning.count, all[pid].returning.count);
    assert.equal(bounce[pid].third.all.count, all[pid].third.all.count);
    assert.equal(volley[pid].third.all.count, 0);
    assert.equal(bounce[pid].serving.count, 0);
  }
  // Tag one dink as a volley: it moves to the volley side.
  const m = JSON.parse(JSON.stringify(rms[0].match));
  const r = m.games[0].rallies.find((x) => x.shots.some((s, i) => i >= 3 && s.type === 'dink'));
  const s = r.shots.find((q, i) => i >= 3 && q.type === 'dink');
  s.contact = 'volley';
  const one = [replayMatch(m)];
  assert.equal(playerPages(one, { contact: 'volley' })[s.hitter].dink.count, 1);
});

test('player drill-down: every number has exactly that many plays', () => {
  for (const filters of [{}, { wing: 'forehand' }, { side: 'left' }]) {
    const out = playerPages(rms.slice(0, 4), filters, { collect: 'P2' });
    const x = out.P2;
    const walk = (o, pre = '') => Object.entries(o).flatMap(([k, v]) => {
      const p = pre ? `${pre}.${k}` : k;
      if (!pre && ['prog', 'matches', 'games', 'matchWins', 'matchLosses', 'gameWins', 'gameLosses', 'pf', 'pa'].includes(k)) return [];
      return typeof v === 'number' ? [[p, v]] : v && typeof v === 'object' ? walk(v, p) : [];
    });
    let checked = 0;
    for (const [p, v] of walk(x)) { assert.equal(out.plays.get(p)?.length ?? 0, v, `${JSON.stringify(filters)} ${p}`); checked += v > 0; }
    assert.ok(checked > 30);
    // Shot-level plays point at a shot hit by the player (or the error shot after the last good one).
    for (const it of out.plays.get('dink.count')) assert.equal(it.entry.rally.shots[it.shot - 1].hitter, 'P2');
  }
});

test('counters, kitchen drops and kitchen drives get their own blocks, and are not allowed before shot 4', () => {
  const hits = { counter: 0, kdrop: 0, kdrive: 0 };
  for (const rm of rms) for (const g of rm.games) for (const { rally } of g.rallies) for (const s of rally.shots) if (s.type in hits) hits[s.type] += 1;
  const pages = playerPages(rms);
  const st = computeStats(rms).players;
  const fh = playerPages(rms, { wing: 'forehand' }); const bh = playerPages(rms, { wing: 'backhand' });
  for (const k of Object.keys(hits)) {
    assert.ok(hits[k] > 0, k);
    const ids = [...teams.A, ...teams.B];
    assert.equal(ids.reduce((a, p) => a + pages[p][k].count, 0), hits[k]);
    for (const p of ids) {
      assert.equal(st[p].shots.byCategory[k].all.shots, pages[p][k].count);
      assert.equal(fh[p][k].count + bh[p][k].count, pages[p][k].count);
      assert.ok(pages[p][k].ultW <= pages[p][k].rallies);
    }
    assert.ok(!typesForShot(3).includes(k) && typesForShot(4).includes(k));
  }
});
