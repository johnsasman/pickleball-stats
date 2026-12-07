// Test helper: prints synthetic matches from the JS engine with the scoring truth for every rally,
// or validates a match file produced by the Python pipeline.
//   node pipeline/tests/js_bridge.mjs synth <seed>
//   node pipeline/tests/js_bridge.mjs validate <match.json>
import { readFileSync } from 'node:fs';
import { generateMatch, replayMatch, validateMatch } from '../../engine/index.js';

const [cmd, arg] = process.argv.slice(2);
if (cmd === 'synth') {
  const m = generateMatch({ seed: Number(arg), id: `S${arg}`, teams: { A: ['P1', 'P2'], B: ['P3', 'P4'] } });
  const rm = replayMatch(m);
  const truth = rm.games.map((g) => ({
    finalScore: g.finalScore,
    rallies: g.rallies.map(({ derived: d }) => ({ servingTeam: d.servingTeam, server: d.server, serverSide: d.serverSide, right: { A: d.positions.A.right, B: d.positions.B.right }, winnerTeam: d.winnerTeam, scoreBefore: d.scoreBefore, serverNumber: d.serverNumber })),
  }));
  console.log(JSON.stringify({ match: m, truth }));
} else if (cmd === 'validate') {
  const m = JSON.parse(readFileSync(arg, 'utf8'));
  const rm = replayMatch(m);
  const issues = validateMatch(rm);
  console.log(JSON.stringify({ issues, finalScores: rm.games.map((g) => g.finalScore) }));
}
