// Doubles side-out scoring. Replays a match's rallies to derive, for every rally:
// who served, server number, who returned, the score before the rally, and who won.
//
// Rules implemented:
// - A game starts at 0-0-2: the first serving team gets only one server.
// - Only the serving team scores. When it wins a rally, its two players swap sides.
// - When the receiving team wins: server 1 -> server 2 (partner serves from where they stand);
//   server 2 -> side-out, and the new serving team's right-side player serves first.
// - The serve goes crosscourt, so the returner is the receiver on the same side as the server.
// - A game ends when a team reaches the target score with a lead of at least winBy.
//
// The rally winner comes only from the rally's last good shot:
//   0 (serve fault) -> receivers; odd -> servers; even -> receivers.

import { normalizeEnding, isReplay, otherTeam } from './constants.js';

export function winnerSideFromLastGoodShot(lastGoodShot) {
  if (lastGoodShot === 0) return 'receivers';
  return lastGoodShot % 2 === 1 ? 'servers' : 'receivers';
}

export function teamOfShot(n, servingTeam) {
  // Shot 1 is the serve. Odd shots belong to the serving team.
  return n % 2 === 1 ? servingTeam : otherTeam(servingTeam);
}

export function initialGameState(match, game) {
  const { servingTeam, right } = game.start;
  const pos = {};
  for (const team of ['A', 'B']) {
    const [p1, p2] = match.teams[team];
    const r = right[team];
    if (r !== p1 && r !== p2) throw new Error(`Game start: right-side player ${r} is not on team ${team}`);
    pos[team] = { right: r, left: r === p1 ? p2 : p1 };
  }
  // A game normally starts at 0-0-2 with the right-side player serving. A video that starts mid-game
  // records the score, server number and server it picked up from.
  const server = game.start.server ?? pos[servingTeam].right;
  if (!match.teams[servingTeam].includes(server)) throw new Error(`Game start: server ${server} is not on team ${servingTeam}`);
  return {
    servingTeam,
    serverNumber: game.start.serverNumber ?? 2,
    server,
    score: { A: game.start.score?.A ?? 0, B: game.start.score?.B ?? 0 },
    pos,
    over: false,
    winnerTeam: null,
  };
}

function sideOf(pos, team, player) {
  return pos[team].right === player ? 'right' : 'left';
}

export function snapshot(state) {
  const receivingTeam = otherTeam(state.servingTeam);
  const serverSide = sideOf(state.pos, state.servingTeam, state.server);
  return {
    servingTeam: state.servingTeam,
    receivingTeam,
    server: state.server,
    serverNumber: state.serverNumber,
    serverSide,
    returner: state.pos[receivingTeam][serverSide],
    serverPartner: state.pos[state.servingTeam][serverSide === 'right' ? 'left' : 'right'],
    scoreBefore: { ...state.score },
    scoreCall: `${state.score[state.servingTeam]}-${state.score[receivingTeam]}-${state.serverNumber}`,
    positions: { A: { ...state.pos.A }, B: { ...state.pos.B } },
  };
}

export function applyRallyResult(state, winnerSide, format) {
  const s = structuredClone(state);
  if (s.over) throw new Error('Rally applied after the game was already over');
  if (winnerSide === 'servers') {
    s.score[s.servingTeam] += 1;
    const p = s.pos[s.servingTeam];
    s.pos[s.servingTeam] = { right: p.left, left: p.right };
    const t = s.servingTeam;
    const o = otherTeam(t);
    if (s.score[t] >= format.pointsToWin && s.score[t] - s.score[o] >= format.winBy) {
      s.over = true;
      s.winnerTeam = t;
    }
  } else if (s.serverNumber === 1) {
    s.serverNumber = 2;
    const p = s.pos[s.servingTeam];
    s.server = p.right === s.server ? p.left : p.right;
  } else {
    s.servingTeam = otherTeam(s.servingTeam);
    s.serverNumber = 1;
    s.server = s.pos[s.servingTeam].right;
  }
  return s;
}

// The team that served first in the match (for a video that starts mid-game: first in the video).
// Works on processed matches and on setups still waiting for their video.
export function firstServingTeam(match) {
  return match.games?.[0]?.start?.servingTeam ?? (match.midGame ? match.midGameStart : match.firstGameStart)?.servingTeam ?? 'A';
}

// Replays every game. Returns derived data per rally plus game results.
// Rallies are not modified; derived fields live alongside them.
export function replayMatch(match) {
  const format = { pointsToWin: 11, winBy: 2, ...match.format };
  const games = [];
  const issues = [];
  match.games.forEach((game, gi) => {
    let state = initialGameState(match, game);
    const rallies = [];
    game.rallies.forEach((rally, ri) => {
      normalizeEnding(rally); // old forced/unforced tags become 'error'
      if (state.over) {
        issues.push({ game: gi, rally: ri, severity: 'error', message: `Rally recorded after game ${gi + 1} ended` });
        return;
      }
      if (rally.wrongSides) { // this team took each other's sides before the serve, and stayed there (no point was scored)
        const p = state.pos[rally.wrongSides];
        state = { ...state, pos: { ...state.pos, [rally.wrongSides]: { right: p.left, left: p.right } } };
      }
      const snap = snapshot(state);
      if (isReplay(rally)) { // do-over: shown in the rally list, but the game state stays exactly as it was
        rallies.push({ rally, derived: { gameIndex: gi, rallyIndex: ri, ...snap, winnerSide: null, winnerTeam: null, replay: true } });
        return;
      }
      const winnerSide = winnerSideFromLastGoodShot(rally.lastGoodShot);
      const winnerTeam = winnerSide === 'servers' ? snap.servingTeam : snap.receivingTeam;
      rallies.push({ rally, derived: { gameIndex: gi, rallyIndex: ri, ...snap, winnerSide, winnerTeam } });
      state = applyRallyResult(state, winnerSide, format);
    });
    games.push({
      index: gi,
      rallies,
      finalScore: { ...state.score },
      complete: state.over,
      winnerTeam: state.winnerTeam,
    });
    if (!state.over) {
      issues.push({ game: gi, severity: 'warning', message: `Game ${gi + 1} did not reach a final score (${state.score.A}-${state.score.B})` });
    }
  });
  const wins = { A: 0, B: 0 };
  for (const g of games) if (g.winnerTeam) wins[g.winnerTeam] += 1;
  return { match, format, games, gamesWon: wins, issues };
}
