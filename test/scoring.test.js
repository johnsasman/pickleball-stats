import { test } from 'node:test';
import assert from 'node:assert/strict';
import { initialGameState, snapshot, applyRallyResult, winnerSideFromLastGoodShot, replayMatch, firstServingTeam } from '../engine/index.js';

const match = { teams: { A: ['a1', 'a2'], B: ['b1', 'b2'] }, format: { pointsToWin: 11, winBy: 2 } };
const game = { start: { servingTeam: 'A', right: { A: 'a1', B: 'b1' } }, rallies: [] };
const fmt = match.format;

test('last good shot decides the rally winner', () => {
  assert.equal(winnerSideFromLastGoodShot(0), 'receivers');
  assert.equal(winnerSideFromLastGoodShot(1), 'servers');
  assert.equal(winnerSideFromLastGoodShot(2), 'receivers');
  assert.equal(winnerSideFromLastGoodShot(3), 'servers');
  assert.equal(winnerSideFromLastGoodShot(8), 'receivers');
});

test('game starts at 0-0-2 with the right-side player serving to the receiver on the right', () => {
  const s = snapshot(initialGameState(match, game));
  assert.equal(s.scoreCall, '0-0-2');
  assert.equal(s.server, 'a1');
  assert.equal(s.returner, 'b1');
});

test('servers winning scores a point, swaps their sides, and the serve then goes to the left receiver', () => {
  let st = applyRallyResult(initialGameState(match, game), 'servers', fmt);
  const s = snapshot(st);
  assert.equal(s.scoreCall, '1-0-2');
  assert.equal(s.server, 'a1');
  assert.equal(s.serverSide, 'left');
  assert.equal(s.returner, 'b2');
});

test('losing as the opening server is an immediate side-out to the new right-side player as server 1', () => {
  let st = applyRallyResult(initialGameState(match, game), 'receivers', fmt);
  const s = snapshot(st);
  assert.equal(s.servingTeam, 'B');
  assert.equal(s.scoreCall, '0-0-1');
  assert.equal(s.server, 'b1');
});

test('server 1 losing passes the serve to the partner, then a second loss is a side-out', () => {
  let st = applyRallyResult(initialGameState(match, game), 'receivers', fmt); // side-out to B, b1 serves
  st = applyRallyResult(st, 'servers', fmt); // B 1-0, b1 now on the left
  st = applyRallyResult(st, 'receivers', fmt); // second server: b2, who is now on the right
  let s = snapshot(st);
  assert.equal(s.scoreCall, '1-0-2');
  assert.equal(s.server, 'b2');
  assert.equal(s.serverSide, 'right');
  st = applyRallyResult(st, 'receivers', fmt); // side-out back to A
  s = snapshot(st);
  assert.equal(s.servingTeam, 'A');
  assert.equal(s.serverNumber, 1);
  assert.equal(s.scoreCall, '0-1-1');
  assert.equal(s.server, 'a1'); // a1 never moved, still on the right
});

test('games need a two-point lead', () => {
  let st = initialGameState(match, game);
  st = { ...st, score: { A: 10, B: 10 }, serverNumber: 1 };
  st = applyRallyResult(st, 'servers', fmt);
  assert.equal(st.over, false); // 11-10
  st = applyRallyResult(st, 'servers', fmt);
  assert.equal(st.over, true); // 12-10
  assert.equal(st.winnerTeam, 'A');
});

test('replay flags rallies recorded after the game ended', () => {
  const g = { start: game.start, rallies: [] };
  // A serves at 0-0-2 and wins 11 straight (last good shot 1 each time), then one extra rally.
  for (let i = 0; i < 12; i++) g.rallies.push({ shots: [{ hitter: null }], lastGoodShot: 1, ending: { type: 'winner' } });
  const rm = replayMatch({ ...match, games: [g] });
  assert.deepEqual(rm.games[0].finalScore, { A: 11, B: 0 });
  assert.equal(rm.games[0].complete, true);
  assert.ok(rm.issues.some((i) => /after game 1 ended/.test(i.message)));
});

test('a game can start mid-game from a recorded score and server', async () => {
  const { replayMatch } = await import('../engine/index.js');
  const m = { id: 'X', teams: { A: ['a1', 'a2'], B: ['b1', 'b2'] }, format: { pointsToWin: 11, winBy: 2 },
    games: [{ start: { servingTeam: 'B', right: { A: 'a1', B: 'b2' }, score: { A: 10, B: 9 }, serverNumber: 1, server: 'b1' },
      rallies: [{ shots: [{ n: 1, hitter: 'b1' }], lastGoodShot: 1, ending: { type: 'winner', player: 'b1' } }] }] };
  const rm = replayMatch(m);
  const d = rm.games[0].rallies[0].derived;
  assert.equal(d.scoreCall, '9-10-1');
  assert.equal(d.server, 'b1');
  assert.deepEqual(rm.games[0].finalScore, { A: 10, B: 10 });
});

test('the team that served first is found on matches, mid-game videos and waiting setups', () => {
  assert.equal(firstServingTeam({ games: [{ start: { servingTeam: 'B' } }, { start: { servingTeam: 'A' } }] }), 'B');
  assert.equal(firstServingTeam({ firstGameStart: { servingTeam: 'B' }, midGameStart: null }), 'B');
  assert.equal(firstServingTeam({ midGame: true, firstGameStart: null, midGameStart: { servingTeam: 'B' } }), 'B');
  assert.equal(firstServingTeam({ teams: match.teams }), 'A');
});

test('a pair that takes the wrong sides keeps its server and gets no point', () => {
  const rally = (lastGoodShot, more = {}) => ({ shots: [], lastGoodShot, ending: { type: lastGoodShot ? 'winner' : 'serve_fault', player: null }, ...more });
  const rm = replayMatch({ ...match, games: [{ ...game, rallies: [rally(0), rally(0), rally(1, { wrongSides: 'B' }), rally(0)] }] });
  const [, before, wrong, next] = rm.games[0].rallies.map((e) => e.derived);
  assert.equal(before.serverSide, 'right');
  assert.equal(wrong.server, 'b2'); // still the partner's turn
  assert.equal(wrong.serverSide, 'right'); // from the side the rules give to b1
  assert.equal(wrong.scoreCall, '0-0-2');
  assert.equal(next.serverSide, 'left');
  assert.deepEqual(rm.games[0].finalScore, { A: 0, B: 1 });
});
