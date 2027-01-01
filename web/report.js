// Game report PDF: one Letter portrait page per game, drawn with jsPDF (vector text, so it stays sharp when printed).
// jsPDF and its table plugin load only when someone makes a report.
import { firstServingTeam, computeStats, pairKey } from './engine/index.js';

const PURPLE = [85, 37, 131];
const PURPLE_LIGHT = [238, 231, 246];
const GOLD = [253, 185, 39];
const GOLD_LIGHT = [255, 244, 214];
const GOLD_INK = [74, 53, 0];
const INK = [30, 27, 36];
const MUTED = [110, 104, 120];
const LINE = [222, 216, 230];

const ENDING_NAME = {
  winner: 'Winner', error: 'Error', serve_fault: 'Serve Fault',
  kitchen_violation: 'Kitchen Violation', two_bounce_violation: 'Two-Bounce Violation', other_violation: 'Violation',
};

let libs = null;
function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src; s.onload = resolve; s.onerror = () => reject(new Error(`Could not load ${src}`));
    document.head.appendChild(s);
  });
}
async function loadLibs() {
  if (!libs) {
    libs = (async () => {
      await loadScript(new URL('./vendor/jspdf.umd.min.js', import.meta.url).href);
      await loadScript(new URL('./vendor/jspdf.plugin.autotable.min.js', import.meta.url).href);
      return window.jspdf.jsPDF;
    })();
    libs.catch(() => { libs = null; });
  }
  return libs;
}

// Photos are stored as data URLs. Center-crop each to a square JPEG so it fills the round frame without stretching.
async function imageFor(dataUrl) {
  if (!dataUrl) return null;
  try {
    const img = new Image();
    await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = dataUrl; });
    const side = Math.min(img.naturalWidth, img.naturalHeight);
    const c = document.createElement('canvas');
    c.width = c.height = Math.min(side, 300);
    c.getContext('2d').drawImage(img, (img.naturalWidth - side) / 2, (img.naturalHeight - side) / 2, side, side, 0, 0, c.width, c.height);
    return c.toDataURL('image/jpeg', 0.9);
  } catch { return null; }
}

/** One game's longest rally, counted to the last good shot (the first one when tied). Null when the game has no rallies. */
export function longestRally(rm, gi) {
  const rallies = (rm.games[gi]?.rallies || []).filter((e) => !e.derived.replay);
  if (!rallies.length) return null;
  return rallies.reduce((a, e) => (e.rally.lastGoodShot > a.rally.lastGoodShot ? e : a));
}
/** The "longest rally" sentence for one game, on the match page and the PDF. */
export function longestRallyNote(rm, gi, first) {
  const best = longestRally(rm, gi);
  if (!best) return null;
  const { rally: r, derived: d } = best;
  const e = r.ending || {};
  const how = `${e.player ? `${first(e.player)} ` : ''}${ENDING_NAME[e.type] ?? 'finish'}`;
  const won = rm.match.teams[d.winnerTeam].map(first).join('/');
  return `Longest rally was ${r.lastGoodShot} hit${r.lastGoodShot === 1 ? '' : 's'} at ${d.scoreCall}, finished with ${/^[aeio]/i.test(how) ? 'an' : 'a'} ${how}, ${won} won.`;
}

// Rallies each team won, by last good shot (same buckets as the match page chart).
function lgsBuckets(rm, gi, team) {
  const b = {};
  for (const e of rm.games[gi].rallies) {
    if (e.derived.replay || e.derived.winnerTeam !== team) continue;
    const k = e.rally.lastGoodShot >= 7 ? '7+' : String(e.rally.lastGoodShot);
    b[k] = (b[k] || 0) + 1;
  }
  return ['0', '1', '2', '3', '4', '5', '6', '7+'].filter((k) => b[k]).map((k) => [k === '0' ? 'Opp. serve fault' : `Shot ${k}`, b[k]]);
}

/**
 * Build the PDF. opts:
 *   rm        replayed match (engine replayMatch)
 *   games     game indexes to include, one page each
 *   rows      [[label, [(stats, isTeam) => number, ...], playerLabel?], ...]  (same rows as the match page;
 *             a playerLabel splits the row in two, one for the teams and one for the players)
 *   player    pid -> { firstName, lastName, name, photo }
 *   meta      { date, time, place } display strings
 * Returns a Blob (application/pdf).
 */
export async function gameReportPdf({ rm, games, rows, player, meta }) {
  const JsPDF = await loadLibs();
  const doc = new JsPDF({ unit: 'pt', format: 'letter', orientation: 'portrait' });
  const m = rm.match;
  const W = 612; const H = 792; const M = 36;
  const first = (pid) => player(pid)?.firstName || player(pid)?.name || pid;
  const full = (pid) => player(pid)?.name || pid;
  const L = firstServingTeam(m); const R = L === 'A' ? 'B' : 'A'; // left = the team that served first, as on the match page
  const pids = [...m.teams[L], ...m.teams[R]];
  const photos = Object.fromEntries(await Promise.all(pids.map(async (q) => [q, await imageFor(player(q)?.photo)])));
  const initials = (pid) => { const p = player(pid) || {}; return ((p.firstName?.[0] ?? p.name?.[0] ?? '?') + (p.lastName?.[0] ?? '')).toUpperCase(); };

  const face = (pid, cx, cy, r, ring) => {
    doc.setFillColor(...PURPLE_LIGHT);
    doc.circle(cx, cy, r, 'F');
    if (photos[pid]) {
      doc.saveGraphicsState();
      doc.circle(cx, cy, r, null);
      doc.clip();
      doc.discardPath();
      doc.addImage(photos[pid], cx - r, cy - r, 2 * r, 2 * r, undefined, 'FAST');
      doc.restoreGraphicsState();
    } else {
      doc.setFont('helvetica', 'bold'); doc.setFontSize(r * 0.8); doc.setTextColor(...PURPLE);
      doc.text(initials(pid), cx, cy + r * 0.28, { align: 'center' });
    }
    doc.setDrawColor(...(ring || PURPLE)); doc.setLineWidth(r > 15 ? 2 : 1);
    doc.circle(cx, cy, r, 'S');
  };

  const allScores = rm.games.map((g) => `${g.finalScore[L]}–${g.finalScore[R]}`).join(', ');
  const gw = rm.gamesWon || { A: 0, B: 0 };

  games.forEach((gi, pageNo) => {
    if (pageNo > 0) doc.addPage();
    const g = rm.games[gi];
    const st = computeStats([rm], { filter: (_m, k) => k === gi });
    const teamStats = (t) => st.pairs[pairKey(...m.teams[t])]?.stats;

    // ---- header band
    doc.setFillColor(...PURPLE); doc.rect(0, 0, W, 92, 'F');
    doc.setFillColor(...GOLD); doc.rect(0, 92, W, 4, 'F');
    doc.setFont('helvetica', 'bold'); doc.setFontSize(9); doc.setTextColor(...GOLD);
    doc.text('LEVEL 5 PICKLEBALL', M, 30, { charSpace: 1.6 });
    doc.setFontSize(24); doc.setTextColor(255, 255, 255);
    doc.text(`Game ${gi + 1} Report`, M, 60);
    doc.setFont('helvetica', 'normal'); doc.setFontSize(9.5); doc.setTextColor(226, 214, 240);
    doc.text([meta.date, meta.time, meta.place, meta.weather].filter(Boolean).join('  ·  '), M, 79);
    doc.setFont('helvetica', 'bold'); doc.setFontSize(9); doc.setTextColor(...GOLD);
    doc.text(`GAME ${gi + 1} OF ${rm.games.length}`, W - M, 30, { align: 'right', charSpace: 1.2 });

    // ---- scoreboard
    const top = 116;
    const won = g.winnerTeam;
    const side = (t, x0, align) => {
      const [p1, p2] = m.teams[t];
      const r = 24;
      const xs = align === 'left' ? [x0 + r, x0 + r * 3 + 8] : [x0 - r * 3 - 8, x0 - r];
      face(p1, xs[0], top + r, r, won === t ? GOLD : PURPLE);
      face(p2, xs[1], top + r, r, won === t ? GOLD : PURPLE);
      doc.setFont('helvetica', 'bold'); doc.setFontSize(11.5); doc.setTextColor(...INK);
      const name = `${full(p1)} & ${full(p2)}`;
      doc.text(name, align === 'left' ? x0 : x0, top + 2 * r + 18, { align, maxWidth: 200 });
      if (won === t) {
        const tw = 34; const px = align === 'left' ? x0 : x0 - tw;
        doc.setFillColor(...GOLD); doc.roundedRect(px, top + 2 * r + 25, tw, 13, 6.5, 6.5, 'F');
        doc.setFontSize(7.5); doc.setTextColor(...GOLD_INK); doc.text('WON', px + tw / 2, top + 2 * r + 34, { align: 'center', charSpace: 0.8 });
      }
    };
    side(L, M, 'left');
    side(R, W - M, 'right');
    doc.setFont('helvetica', 'bold'); doc.setFontSize(44);
    const sa = String(g.finalScore[L]); const sb = String(g.finalScore[R]);
    doc.setTextColor(...(won === L ? PURPLE : MUTED)); doc.text(sa, W / 2 - 16, top + 40, { align: 'right' });
    doc.setTextColor(...MUTED); doc.text('–', W / 2, top + 38, { align: 'center' });
    doc.setTextColor(...(won === R ? PURPLE : MUTED)); doc.text(sb, W / 2 + 16, top + 40);
    doc.setFont('helvetica', 'normal'); doc.setFontSize(8.5); doc.setTextColor(...MUTED);
    const matchLine = rm.games.length > 1 ? `Match: ${gw[L]}–${gw[R]} in games (${allScores})` : g.complete ? 'Final' : 'Game not finished in the video';
    doc.text(matchLine, W / 2, top + 60, { align: 'center' });

    // ---- longest rally
    let y = top + 2 * 24 + 52;
    const note = longestRallyNote(rm, gi, first);
    if (note) {
      doc.setFillColor(...GOLD_LIGHT); doc.rect(M, y, W - 2 * M, 26, 'F');
      doc.setFillColor(...GOLD); doc.rect(M, y, 4, 26, 'F');
      doc.setFont('helvetica', 'bold'); doc.setFontSize(9.5); doc.setTextColor(...GOLD_INK);
      doc.text(note, M + 14, y + 16.5, { maxWidth: W - 2 * M - 22 });
      y += 38;
    }

    // ---- stats table: teams, then the four players
    const val = (s, fns, team) => (s ? fns.map((f) => f(s, team) ?? 0).join(' / ') : '–');
    const teamVals = (fns) => [L, R].map((t) => val(teamStats(t), fns, true));
    const playerVals = (fns) => pids.map((q) => val(st.players[q], fns, false));
    const body = rows.flatMap(([label, fns, playerLabel]) => (playerLabel
      ? [[label, ...teamVals(fns), ...pids.map(() => '–')], [playerLabel, '–', '–', ...playerVals(fns)]]
      : [[label, ...teamVals(fns), ...playerVals(fns)]]));
    const teamHead = (t) => m.teams[t].map(first).join(' & ');
    doc.autoTable({
      startY: y,
      margin: { left: M, right: M },
      theme: 'plain',
      head: [
        [{ content: '', styles: { fillColor: [255, 255, 255] } },
          { content: 'TEAMS', colSpan: 2, styles: { halign: 'center' } },
          { content: 'PLAYERS', colSpan: 4, styles: { halign: 'center' } }],
        ['', teamHead(L), teamHead(R), ...pids.map((q) => first(q))],
      ],
      body,
      styles: { font: 'helvetica', fontSize: 8.4, cellPadding: { top: 3.05, bottom: 3.05, left: 5, right: 5 }, textColor: INK, lineColor: LINE, valign: 'middle' },
      headStyles: { fontStyle: 'bold', textColor: [255, 255, 255], fillColor: PURPLE, fontSize: 7.8, halign: 'center' },
      columnStyles: { 0: { cellWidth: 150, fontStyle: 'bold' }, 1: { halign: 'center' }, 2: { halign: 'center' }, 3: { halign: 'center' }, 4: { halign: 'center' }, 5: { halign: 'center' }, 6: { halign: 'center' } },
      alternateRowStyles: { fillColor: [249, 247, 252] },
      didParseCell: (h) => {
        if (h.section === 'head' && h.row.index === 0) { h.cell.styles.fontSize = 7; h.cell.styles.cellPadding = 3; if (h.column.index > 0) h.cell.styles.fillColor = [68, 28, 108]; }
        if (h.section === 'head' && h.row.index === 1 && h.column.index >= 3) { h.cell.styles.minCellHeight = 40; h.cell.styles.valign = 'bottom'; }
        if (h.section === 'head' && h.row.index === 1 && h.column.index === 2) h.cell.styles.fillColor = [116, 72, 158];
        if (h.section === 'head' && h.row.index === 1 && h.column.index >= 5) h.cell.styles.fillColor = [116, 72, 158];
        if (h.section === 'body' && (h.column.index === 1 || h.column.index === 2)) h.cell.styles.fontStyle = 'bold';
      },
      didDrawCell: (h) => {
        if (h.section === 'head' && h.row.index === 1 && h.column.index >= 3) {
          face(pids[h.column.index - 3], h.cell.x + h.cell.width / 2, h.cell.y + 14, 10, GOLD);
        }
        if (h.section === 'body' && h.column.index === 3) { doc.setDrawColor(...PURPLE); doc.setLineWidth(1.2); doc.line(h.cell.x, h.cell.y, h.cell.x, h.cell.y + h.cell.height); }
      },
    });
    y = doc.lastAutoTable.finalY + 22;

    // ---- how rallies were won (last good shot)
    if (y > H - 170) { doc.addPage(); y = 50; }
    doc.setFont('helvetica', 'bold'); doc.setFontSize(12); doc.setTextColor(...PURPLE);
    doc.text('How Rallies Were Won', M, y);
    doc.setFont('helvetica', 'normal'); doc.setFontSize(8); doc.setTextColor(...MUTED);
    doc.text('Rallies won, by the last good shot. Shot 1 is an unreturned serve; shot 3 is the 3rd shot.', M, y + 12);
    y += 26;
    const colW = (W - 2 * M - 24) / 2;
    const all = [L, R].map((t) => lgsBuckets(rm, gi, t));
    const max = Math.max(1, ...all.flat().map(([, n]) => n));
    [L, R].forEach((t, i) => {
      const x0 = M + i * (colW + 24);
      doc.setFont('helvetica', 'bold'); doc.setFontSize(9); doc.setTextColor(...INK);
      doc.text(teamHead(t), x0, y);
      let yy = y + 8;
      if (!all[i].length) { doc.setFont('helvetica', 'normal'); doc.setTextColor(...MUTED); doc.text('No rallies won.', x0, yy + 10); }
      for (const [lab, n] of all[i]) {
        doc.setFont('helvetica', 'normal'); doc.setFontSize(8); doc.setTextColor(...MUTED);
        doc.text(lab, x0, yy + 8);
        const bx = x0 + 74; const bw = colW - 74 - 22;
        doc.setFillColor(243, 240, 247); doc.rect(bx, yy + 1.5, bw, 8, 'F');
        doc.setFillColor(...(t === L ? PURPLE : GOLD)); doc.rect(bx, yy + 1.5, Math.max(2, (n / max) * bw), 8, 'F');
        doc.setFont('helvetica', 'bold'); doc.setTextColor(...INK);
        doc.text(String(n), x0 + colW, yy + 8, { align: 'right' });
        yy += 13;
      }
    });

    // ---- footer
    doc.setDrawColor(...LINE); doc.setLineWidth(0.5); doc.line(M, H - 34, W - M, H - 34);
    doc.setFont('helvetica', 'normal'); doc.setFontSize(7); doc.setTextColor(...MUTED);
    doc.text('Shots count to the last good shot. Aces include return errors. Errors include serve faults and violations; set-up errors are not in that total. Ult W: the team went on to win the rally.', M, H - 22, { maxWidth: W - 2 * M - 150 }); // wraps to two lines, clear of the date on the right
    doc.text(`Level 5 Pickleball  ·  ${new Date().toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })}`, W - M, H - 22, { align: 'right' });
  });
  return doc.output('blob');
}
