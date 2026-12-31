import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { mergeMap, applyMerges, matchesWithBoth, mergeRecords, replayMatch, computeStats } from '../engine/index.js';

const read = (f) => JSON.parse(readFileSync(new URL(`../sample-data/${f}`, import.meta.url), 'utf8'));

test('merges follow chains and ignore loops', () => {
  const map = mergeMap([{ id: 'P1', mergedInto: 'P2' }, { id: 'P2', mergedInto: 'P3' }, { id: 'P3' }, { id: 'P8', mergedInto: 'P9' }, { id: 'P9', mergedInto: 'P8' }]);
  assert.deepEqual([...map], [['P1', 'P3'], ['P2', 'P3']]);
});

test('a merged match gives the kept player exactly the duplicate\'s stats', () => {
  const m = read('M0001.json');
  const dup = m.teams.B[0];
  const merged = applyMerges(m, new Map([[dup, 'P0099']]));
  assert.ok(!JSON.stringify(merged).includes(`"${dup}"`));
  assert.ok(JSON.stringify(m).includes(`"${dup}"`)); // the original is untouched
  const before = JSON.stringify(computeStats([replayMatch(m)]).players).replaceAll(dup, 'P0099');
  assert.equal(JSON.stringify(computeStats([replayMatch(merged)]).players), before);
});

test('two players from the same match are found', () => {
  const m = read('M0001.json');
  assert.equal(matchesWithBoth([m], m.teams.A[0], m.teams.B[1]).length, 1);
  assert.equal(matchesWithBoth([m], m.teams.A[0], 'P0099').length, 0);
});

test('merging records keeps the chosen player\'s details and fills the blanks', () => {
  const out = mergeRecords([
    { id: 'P1', name: 'Bob', nicknames: ['B'], gender: null, birthYear: 1970, hand: 'right' },
    { id: 'P2', name: 'Robert', nicknames: ['Rob'], gender: 'M', birthYear: 1980, hand: 'left' }], 'P2', 'P1');
  assert.deepEqual(out[0], { id: 'P1', name: 'Bob', nicknames: ['B', 'Rob'], gender: 'M', birthYear: 1970, hand: 'right', photo: null });
  assert.equal(out[1].mergedInto, 'P1');
  assert.throws(() => mergeRecords(out, 'P2', 'P1'));
  assert.throws(() => mergeRecords(out, 'P1', 'P1'));
});
