import { test } from 'node:test';
import assert from 'node:assert/strict';
import { closeCalls, hasLandings, lineCall } from '../engine/index.js';

const near = (got, off, line) => { assert.ok(Math.abs(got.off - off) < 1e-9, `${got.off}`); assert.equal(got.line, line); };

test('rally balls are measured to the sidelines and the baseline', () => {
  near(lineCall({ x: 20.5, y: 35 }), 0.5, 'right sideline');
  near(lineCall({ x: 0.25, y: 5 }), -0.25, 'left sideline');
  near(lineCall({ x: 8, y: 44.5 }), 0.5, 'baseline');
  near(lineCall({ x: 8, y: 0.5 }), -0.5, 'baseline');
  near(lineCall({ x: 9.9, y: 30 }), -9.9, 'left sideline'); // the kitchen and center lines don't matter after the serve
});

test('a serve has to land in the box across from the server', () => {
  // near server on the right: the far box on the camera's left
  near(lineCall({ x: 10.5, y: 35 }, { serve: true, serverSide: 'right' }), 0.5, 'center line');
  near(lineCall({ x: 5, y: 28.5 }, { serve: true, serverSide: 'right' }), 0.5, 'kitchen line');
  near(lineCall({ x: 10.5, y: 35 }, { serve: true, serverSide: 'left' }), -0.5, 'center line');
  // far server on their right (the camera's left): the near box on the camera's right
  near(lineCall({ x: 10.5, y: 8 }, { serve: true, serverSide: 'right' }), -0.5, 'center line');
  near(lineCall({ x: 5, y: 15.5 }, { serve: true, serverSide: 'left' }), 0.5, 'kitchen line');
});

test('the list keeps only balls near a line, in order, and knows which one ended the rally', () => {
  const shots = [{ land: { t: 1, x: 5, y: 40 } }, { land: { t: 2, x: 19.5, y: 5 } }, {}, { land: { t: 4, x: 5, y: 45.5 } }];
  const rm = { games: [{ rallies: [{ rally: { shots }, derived: { gameIndex: 0, serverSide: 'right' } }] }] };
  assert.equal(hasLandings(rm), true);
  assert.deepEqual(closeCalls(rm, 1).map((c) => [c.shot, c.last]), [[2, false]]);
  assert.deepEqual(closeCalls(rm, 2).map((c) => [c.shot, c.last]), [[2, false], [4, true]]);
  assert.equal(closeCalls(rm, 2, (g) => g === 1).length, 0);
  assert.equal(hasLandings({ games: [{ rallies: [{ rally: { shots: [{}] }, derived: {} }] }] }), false);
});
