import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chooseEnding, chooseLastGoodShot, markTouch, restoreTouch, setTouchAside } from '../engine/index.js';

const S = (hitter, t) => ({ hitter, t });
// Three shots: a1 serves, b1 returns, a2 hits a great third, b2 gets a paddle on it and misses long.
const miss = () => ({ shots: [S('a1', 1), S('b1', 2), S('a2', 3), S('b2', 4)], lastGoodShot: 3, ending: { type: 'error', player: 'b2', missLocation: 'long' } });
const who = (x) => x.shots.map((s) => s.hitter).join(' ');

test('Winner on a missed touch sets the touch aside, and Error puts it all back', () => {
  const x = miss();
  chooseEnding(x, 'winner', 'a1');
  assert.deepEqual(x.ending, { type: 'winner', player: 'a2', forced: true, touch: S('b2', 4), touchMiss: 'long' });
  assert.equal(who(x), 'a1 b1 a2');
  chooseEnding(x, 'winner', 'a1'); // tapping it again changes nothing
  assert.equal(x.ending.touchMiss, 'long');
  assert.equal(x.shots.length, 3);
  chooseEnding(x, 'error', 'a1');
  assert.deepEqual(x.ending, { type: 'error', player: 'b2', missLocation: 'long' });
  assert.equal(who(x), 'a1 b1 a2 b2');
});

test('a touched winner from the processing turns into an error in one tap', () => {
  const x = { shots: [S('a1', 1), S('b1', 2), S('a2', 3)], lastGoodShot: 3, ending: { type: 'winner', player: 'a2', missLocation: null, forced: true, touch: S('b2', 4), touchMiss: 'net' } };
  chooseEnding(x, 'error', 'a1');
  assert.deepEqual(x.ending, { type: 'error', player: 'b2', missLocation: 'net' });
  assert.equal(x.shots.length, 4);
});

test('a plain winner has nothing set aside', () => {
  const x = { shots: [S('a1', 1), S('b1', 2), S('a2', 3)], lastGoodShot: 3, ending: { type: null, player: null } };
  chooseEnding(x, 'winner', 'a1');
  assert.deepEqual(x.ending, { type: 'winner', player: 'a2' });
});

test('Winner and the last good shot can be picked in either order', () => {
  const a = miss(); chooseEnding(a, 'winner', 'a1'); chooseLastGoodShot(a, 4, 'a1');
  const b = miss(); chooseLastGoodShot(b, 4, 'a1'); chooseEnding(b, 'winner', 'a1');
  for (const x of [a, b]) { assert.equal(who(x), 'a1 b1 a2 b2'); assert.deepEqual(x.ending, { type: 'winner', player: 'b2' }); }
});

test('the other endings and a serve fault bring the touch back too', () => {
  const x = miss(); chooseEnding(x, 'winner', 'a1'); chooseEnding(x, 'kitchen_violation', 'a1');
  assert.deepEqual(x.ending, { type: 'kitchen_violation', player: 'b2' });
  assert.equal(x.shots.length, 4);
  const y = miss(); chooseEnding(y, 'winner', 'a1'); chooseLastGoodShot(y, 0, 'a1');
  assert.deepEqual(y.ending, { type: 'serve_fault', player: 'a1', missLocation: 'long' });
  assert.equal(y.shots.length, 4);
});

test('saving tidies a winner whose touch was added back to the list, and nothing else', () => {
  const x = miss(); chooseEnding(x, 'winner', 'a1'); x.ending.setupError = true; restoreTouch(x);
  assert.equal(x.shots.length, 4);
  assert.ok(setTouchAside(x));
  assert.ok(x.ending.forced && x.ending.setupError);
  const y = miss(); y.ending = { type: 'winner', player: 'b2' }; // credited to the last hit: not ours to guess
  assert.equal(setTouchAside(y), false);
  assert.equal(setTouchAside(miss()), false);
});

test('on a winner, who got a paddle on it can be marked, changed and cleared', () => {
  const x = { shots: [S('a1', 1), S('b1', 2), S('a2', 3)], lastGoodShot: 3, ending: { type: 'winner', player: 'a2' } };
  markTouch(x, 'b1');
  assert.ok(x.ending.forced);
  assert.equal(x.ending.touch.hitter, 'b1');
  x.ending.touchMiss = 'wide_left';
  markTouch(x, 'b2'); // the other partner: same touch, same place
  assert.equal(x.ending.touch.hitter, 'b2');
  assert.equal(x.ending.touchMiss, 'wide_left');
  assert.equal(x.shots.length, 3);
  markTouch(x, null);
  assert.deepEqual(x.ending, { type: 'winner', player: 'a2' });
});
