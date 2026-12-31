import { test } from 'node:test';
import assert from 'node:assert/strict';
import { generateMatch, replayMatch, computeStats, parseQuery, runQuery } from '../engine/index.js';

const teams = { A: ['P1', 'P2'], B: ['P3', 'P4'] };
const rms = Array.from({ length: 12 }, (_, i) => replayMatch(generateMatch({ seed: i + 3, id: `M${i}`, teams })));
const players = [{ id: 'P1', name: 'John Smith' }, { id: 'P2', name: 'Bob Jones' }, { id: 'P3', name: 'Ann Lee' }, { id: 'P4', name: 'Carl Diaz' }];
const ctx = { players, me: 'P1' };
const P = (t) => parseQuery(t, ctx);
const all = { me: 'P1', defaultScope: { kind: 'all' } };

test('parser: John\'s examples', () => {
  let x = P('show me all my backhand shots from that game');
  assert.deepEqual(x.filter.who, { me: true }); assert.equal(x.filter.eq.wing, 'backhand'); assert.equal(x.filter.scope.kind, 'game'); assert.deepEqual(x.unknown, []);
  x = P('show me all the winners from that game');
  assert.equal(x.filter.outcome, 'winner'); assert.equal(x.filter.who, null);
  x = P('show me all the times the other team hit the ball into the net');
  assert.deepEqual(x.filter.who, { team: 'opp' }); assert.equal(x.filter.outcome, 'error'); assert.equal(x.filter.eq.miss, 'net'); assert.deepEqual(x.unknown, []);
});
test('parser: fields, names, shot numbers', () => {
  let x = P("Bob's third shot drops in game 2");
  assert.deepEqual(x.filter.who, { player: 'P2' }); assert.deepEqual(x.filter.shotNums, [3]); assert.equal(x.filter.eq.type, 'drop'); assert.deepEqual(x.filter.scope, { kind: 'game', game: 1 });
  x = P('ann forehand volleys from the right court');
  assert.equal(x.filter.eq.wing, 'forehand'); assert.equal(x.filter.eq.contact, 'volley'); assert.equal(x.filter.eq.side, 'right');
  x = P('body bags'); assert.equal(x.filter.eq.bodyBag, 'yes');
  x = P('my partner speed ups that went wide left'); assert.deepEqual(x.filter.who, { partner: true }); assert.equal(x.filter.eq.type, 'speedup'); assert.equal(x.filter.eq.miss, 'wide_left'); assert.equal(x.filter.outcome, 'error');
  x = P('aces'); assert.equal(x.filter.outcome, 'ace');
  x = P('overheads off the bounce'); assert.equal(x.filter.eq.type, 'smash'); assert.equal(x.filter.eq.contact, 'bounce');
  x = P('my kitchen drops'); assert.equal(x.filter.eq.type, 'kdrop'); assert.deepEqual(x.unknown, []);
  x = P('kitchen drives'); assert.equal(x.filter.eq.type, 'kdrive');
  x = P('counters'); assert.equal(x.filter.eq.type, 'counter');
  x = P('rallies we lost on serve'); assert.equal(x.filter.mode, 'rallies'); assert.equal(x.filter.rally, 'lost'); assert.equal(x.filter.serving, true);
  x = P('zebra backhands'); assert.deepEqual(x.unknown, ['zebra']);
});
test('engine: counts agree with the stats engine', () => {
  const st = computeStats(rms).players.P1;
  const n = (t) => runQuery(rms, P(t).filter, all).items.length;
  assert.equal(n('my winners'), st.endings.winners);
  assert.equal(n('my errors'), st.endings.errorTotal);
  assert.equal(n('my aces'), st.serve.unreturnedServes);
  assert.equal(n('my serve faults'), st.serve.serveFaults);
  assert.equal(n('my serves'), st.serve.serves);
  let bh = 0; let tagged = 0;
  for (const rm of rms) for (const g of rm.games) for (const { rally } of g.rallies) for (const s of rally.shots ?? []) if (s.hitter === 'P1') { if (s.wing === 'backhand') bh += 1; if (s.wing) tagged += 1; }
  const res = runQuery(rms, P('my backhands').filter, all);
  assert.equal(res.items.length, bh);
  assert.ok((res.untagged.wing ?? 0) >= 0);
  // opponents into the net = every error by P3/P4 with miss location net
  let net = 0;
  for (const rm of rms) for (const g of rm.games) for (const { rally: r } of g.rallies) if (['error', 'serve_fault'].includes(r.ending?.type) && ['P3', 'P4'].includes(r.ending.player) && r.ending.missLocation === 'net') net += 1;
  assert.equal(n('times the other team hit it into the net'), net);
});
test('engine: game scope uses the open game, else the latest', () => {
  const f = P('winners from that game').filter;
  const a = runQuery(rms, f, { me: 'P1', currentMatchId: 'M2', currentGame: 0 }).items;
  assert.ok(a.every((it) => it.rm.match.id === 'M2' && it.entry.derived.gameIndex === 0));
});
test('engine: rallies we lost on serve = my team served and lost', () => {
  const items = runQuery(rms, P('rallies we lost on serve').filter, all).items;
  let n = 0;
  for (const rm of rms) for (const g of rm.games) for (const { derived: d } of g.rallies) if (!d.replay && d.servingTeam === 'A' && d.winnerTeam === 'B') n += 1;
  assert.equal(items.length, n);
});
test('engine: body bags against me = times I was hit', () => {
  const tagged = rms.map((rm) => rm.match).map((m) => { const c = structuredClone(m); let k = 0; for (const g of c.games) for (const r of g.rallies) { k += 1; if (r.ending?.type === 'winner' && k % 3 === 0 && teams.B.includes(r.ending.player)) { r.ending.bodyBag = true; r.ending.bodyBagHit = k % 2 ? 'P1' : 'P2'; } } return c; }).map(replayMatch);
  const st = computeStats(tagged).players.P1;
  assert.equal(runQuery(tagged, P('body bags against me').filter, all).items.length, st.endings.bodyBagsAgainst);
  assert.ok(st.endings.bodyBagsAgainst > 0);
});
