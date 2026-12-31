import { test } from 'node:test';
import assert from 'node:assert/strict';
import { replayMatch, validateMatch, computeStats, generateMatch } from '../engine/index.js';
import { netCordOf } from '../engine/constants.js';

const S = (hitter, extra = {}) => ({ hitter, ...extra });

// Four hand-built rallies with stats worked out by hand.
const fixture = {
  id: 'FIX1',
  teams: { A: ['a1', 'a2'], B: ['b1', 'b2'] },
  format: { pointsToWin: 11, winBy: 2 },
  games: [{
    start: { servingTeam: 'A', right: { A: 'a1', B: 'b1' } },
    rallies: [
      // 0-0-2: a1 serves into the net. Side-out to B.
      { shots: [S('a1')], lastGoodShot: 0, ending: { type: 'serve_fault', player: 'a1', missLocation: 'net' } },
      // 0-0-1: b1 serves, a1 returns long. B scores.
      { shots: [S('b1'), S('a1')], lastGoodShot: 1, ending: { type: 'unforced_error', player: 'a1', missLocation: 'long' } },
      // 1-0-1: b1 serves from the left to a2. Drop, dinks, a2 speed-up winner. A wins: b2 becomes server 2.
      { shots: [S('b1'), S('a2'), S('b2', { type: 'drop', wing: 'forehand', courtSide: 'right' }), S('a1', { type: 'dink', wing: 'backhand', courtSide: 'right' }), S('b1', { type: 'dink', wing: 'forehand', courtSide: 'left' }), S('a2', { type: 'speedup', wing: 'forehand', courtSide: 'left' })],
        lastGoodShot: 6, ending: { type: 'winner', player: 'a2' }, review: { flagged: true } },
      // 1-0-2: b2 serves to a1. b1 drives, a2 misses into the net under pressure. B scores.
      { shots: [S('b2'), S('a1'), S('b1', { type: 'drive', wing: 'backhand', courtSide: 'left' }), S('a2', { wing: 'backhand', courtSide: 'left' })],
        lastGoodShot: 3, ending: { type: 'forced_error', player: 'a2', missLocation: 'net' } },
    ],
  }],
};

test('fixture replays to the right servers, returners and score', () => {
  const rm = replayMatch(fixture);
  const d = rm.games[0].rallies.map((r) => r.derived);
  assert.deepEqual(d.map((x) => x.scoreCall), ['0-0-2', '0-0-1', '1-0-1', '1-0-2']);
  assert.deepEqual(d.map((x) => x.server), ['a1', 'b1', 'b1', 'b2']);
  assert.deepEqual(d.map((x) => x.returner), ['b1', 'a1', 'a2', 'a1']);
  assert.deepEqual(rm.games[0].finalScore, { A: 0, B: 2 });
  assert.deepEqual(validateMatch(rm).filter((i) => i.severity === 'error'), []);
});

test('fixture stats match the hand count', () => {
  const { players: p } = computeStats([replayMatch(fixture)]);
  // Serve
  assert.equal(p.a1.serve.serves, 1);
  assert.equal(p.a1.serve.serveFaults, 1);
  assert.equal(p.a1.serve.serveFaultsByLocation.net, 1);
  assert.equal(p.b1.serve.serves, 2);
  assert.equal(p.b1.serve.pointsWonOnServe, 1);
  assert.equal(p.b1.serve.unreturnedServes, 1);
  assert.equal(p.b1.serve.pointsWonByLastGoodShot['1'], 1);
  assert.equal(p.b2.serve.pointsWonByLastGoodShot['3'], 1);
  // Return
  assert.equal(p.a1.return.returnsFaced, 2);
  assert.equal(p.a1.return.servesNotPutBackInPlay, 1);
  assert.equal(p.a1.return.returnErrorsByLocation.long, 1);
  assert.equal(p.a1.return.returnsIn, 1);
  assert.equal(p.a2.return.ralliesWonOnReturn, 1);
  assert.equal(p.a2.return.ralliesWonByLastGoodShot['6+'], 1);
  // Third shot
  assert.equal(p.b2.thirdShot.byType.drop.count, 1);
  assert.equal(p.b2.thirdShot.byType.drop.pointsWon, 0);
  assert.equal(p.b1.thirdShot.byType.drive.count, 1);
  assert.equal(p.b1.thirdShot.byType.drive.lastGoodShot, 1);
  assert.equal(p.b1.thirdShot.byType.drive.pointsWonByLastGoodShot['3'], 1);
  // Kitchen
  assert.equal(p.a1.dink.count, 1);
  assert.equal(p.a2.speedup.count, 1);
  assert.equal(p.a2.speedup.won, 1);
  assert.equal(p.a2.speedup.ralliesWon, 1);
  assert.equal(p.a2.speedup.rallies, 1);
  // Endings
  assert.equal(p.a1.endings.serveFaults, 1);
  // The fixture still uses the old forced/unforced tags: both count as plain errors now.
  assert.equal(p.a1.endings.errors, 1);
  assert.equal(p.a1.endings.errorTotal, 2);
  assert.equal(p.a2.endings.winners, 1);
  assert.equal(p.a2.endings.errors, 1);
  assert.equal(p.a2.endings.errorTotal, 1);
  // Forehand/backhand and court side
  assert.equal(p.a2.shots.byCategory.speedup.forehand.winners, 1);
  assert.equal(p.a2.shots.byCategory.other.backhand.errors, 1);
  assert.equal(p.a2.shots.byCategory.other.left.errors, 1);
  assert.equal(p.b1.shots.byCategory.third_drive.backhand.shots, 1);
  assert.equal(p.b1.shots.byCategory.serve.unknownWing.shots, 2);
  // Rallies and review
  assert.equal(p.a1.ralliesPlayed, 4);
  assert.equal(p.a1.ralliesWon, 1);
  assert.equal(p.b2.review.flagged, 1);
});

test('validator catches inconsistent rallies', () => {
  const bad = structuredClone(fixture);
  bad.games[0].rallies[1].ending.player = 'b2'; // error credited to the winning team
  bad.games[0].rallies[3].shots[2].hitter = 'a1'; // shot 3 hit by a receiver
  bad.games[0].rallies[0].ending.missLocation = 'sideways';
  const msgs = validateMatch(replayMatch(bad)).map((i) => i.message).join('\n');
  assert.match(msgs, /not on the losing team/);
  assert.match(msgs, /Shot 3 hitter a1 is not on team B/);
  assert.match(msgs, /Unknown miss location/);
});

test('synthetic matches: valid, complete, and every total reconciles (60 seeds)', () => {
  const rms = [];
  for (let seed = 1; seed <= 60; seed++) {
    const m = generateMatch({ seed });
    const rm = replayMatch(m);
    const errs = validateMatch(rm).filter((i) => i.severity === 'error');
    assert.deepEqual(errs, [], `seed ${seed}`);
    for (const g of rm.games) {
      assert.ok(g.complete, `seed ${seed} game incomplete`);
      const w = g.finalScore[g.winnerTeam];
      const l = g.finalScore[g.winnerTeam === 'A' ? 'B' : 'A'];
      assert.ok(w >= 11 && w - l >= 2 && (w === 11 || w - l === 2), `seed ${seed} bad final ${w}-${l}`);
    }
    rms.push(rm);
  }
  const { players, matches } = computeStats(rms);
  const totalRallies = rms.reduce((s, rm) => s + rm.games.reduce((t, g) => t + g.rallies.length, 0), 0);
  const sum = (f) => Object.values(players).reduce((s, p) => s + f(p), 0);

  assert.equal(sum((p) => p.serve.serves), totalRallies);
  assert.equal(sum((p) => p.serve.servesIn), sum((p) => p.return.returnsFaced));
  assert.equal(sum((p) => p.serve.pointsWonOnServe) + sum((p) => p.return.ralliesWonOnReturn), sum((p) => p.serve.servesIn));
  for (const p of Object.values(players)) {
    const sv = p.serve;
    assert.equal(Object.values(sv.pointsWonByLastGoodShot).reduce((a, b) => a + b, 0), sv.pointsWonOnServe);
    assert.equal(Object.values(p.return.ralliesWonByLastGoodShot).reduce((a, b) => a + b, 0), p.return.ralliesWonOnReturn);
    assert.equal(sv.serves, sv.serveFaults + sv.servesIn);
    assert.equal(sv.byServerNumber[1].serves + sv.byServerNumber[2].serves, sv.serves);
    const tt = Object.values(p.thirdShot.byType).reduce((a, b) => a + b.count, 0);
    assert.equal(tt, p.thirdShot.thirdShots);
    const e = p.endings;
    assert.equal(e.errorTotal, e.errors + e.serveFaults + e.kitchenViolations + e.twoBounceViolations + e.otherViolations);
    assert.equal(e.serveFaults, sv.serveFaults);
    const all = Object.values(p.shots.byCategory).reduce((a, c) => a + c.all.shots, 0);
    assert.equal(all, p.shots.total);
    for (const c of Object.values(p.shots.byCategory)) {
      assert.equal(c.forehand.shots + c.backhand.shots + c.unknownWing.shots, c.all.shots);
      assert.equal(c.left.shots + c.right.shots + c.unknownSide.shots, c.all.shots);
    }
    assert.equal(p.ralliesByStartSide.left + p.ralliesByStartSide.right, p.ralliesPlayed);
  }
  // Exactly one ending per rally
  const endings = sum((p) => p.endings.winners + p.endings.errors + p.endings.serveFaults
    + p.endings.kitchenViolations + p.endings.twoBounceViolations + p.endings.otherViolations);
  assert.equal(endings, totalRallies);
  // Per-match stats add up to the cumulative stats
  const perMatchServes = matches.reduce((s, m) => s + Object.values(m.players).reduce((t, p) => t + p.serve.serves, 0), 0);
  assert.equal(perMatchServes, totalRallies);
});

test('rates carry n and a low-sample flag', () => {
  const { players } = computeStats([replayMatch(fixture)]);
  const r = players.b1.rates.pointWinRateOnServe;
  assert.deepEqual(r, { num: 1, n: 2, value: 0.5, lowSample: true });
});

test('a forced miss counts as the hitter\'s winner with no error for the player who touched it', () => {
  const m = {
    id: 'FORCED', teams: { A: ['a1', 'a2'], B: ['b1', 'b2'] }, format: { pointsToWin: 11, winBy: 2 },
    games: [{ start: { servingTeam: 'A', right: { A: 'a1', B: 'b1' } }, rallies: [
      // a1 serves, b1 returns, a2 drives hard; b2 gets a paddle on it but it goes out (kept aside in ending.touch).
      { shots: [S('a1'), S('b1'), S('a2', { type: 'drive' })], lastGoodShot: 3,
        ending: { type: 'winner', player: 'a2', forced: true, touch: S('b2'), touchMiss: 'long' } },
    ] }],
  };
  const rm = replayMatch(m);
  assert.deepEqual(validateMatch(rm).filter((i) => i.severity === 'error'), []);
  assert.deepEqual(rm.games[0].finalScore, { A: 1, B: 0 });
  const { players: p } = computeStats([rm]);
  assert.equal(p.a2.endings.winners, 1);
  assert.equal(p.a2.endings.lsWinners, 1);
  assert.equal(p.b2.endings.errors ?? 0, 0);
});

test('a net cord is out only when it was the miss that ended the rally', () => {
  const shots = ['a', 'b', 'a', 'b'].map((hitter) => ({ hitter, netCord: true }));
  const of = (lastGoodShot, ending) => shots.map((_, i) => netCordOf({ shots, lastGoodShot, ending }, i));
  assert.deepEqual(of(3, { type: 'error', player: 'b' }), ['in', 'in', 'in', 'out']);
  assert.deepEqual(of(4, { type: 'winner', player: 'b' }), ['in', 'in', 'in', 'in']);
  assert.deepEqual(of(2, { type: 'error', player: 'b' }), ['in', 'in', 'in', 'in']); // the miss is someone else's
  assert.equal(netCordOf({ shots: [{ hitter: 'a' }], lastGoodShot: 1, ending: { type: 'winner' } }, 0), null);
});
