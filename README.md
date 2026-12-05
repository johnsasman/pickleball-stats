# Pickleball Stats

This is a personal app that turns iPhone video of doubles pickleball into match stats. Videos and match data live in
the owner's Google Drive, and this repository holds only code and invented sample data.

The live app is at https://johnsasman.github.io/pickleball-stats/. Every push to `main` runs the tests and republishes
the app through GitHub Actions.

## Scoring and stats engine

This is the scoring and stats engine for the pickleball tracker. It is plain JavaScript with no dependencies, so the
same code runs in the browser dashboard and in Node for tests.

Stat definitions follow the "Pickleball Stat Definitions" doc.

## Layout

| Path | What it does |
| --- | --- |
| `engine/constants.js` | Shared vocabulary: ending types, miss locations, shot types, wings, court sides |
| `engine/scoring.js` | Doubles side-out scoring. Replays rallies to work out the server, server number, returner, score and positions |
| `engine/validate.js` | Consistency checks that feed the review screen, e.g. an error credited to the winning team or the wrong player serving |
| `engine/stats.js` | Stats per player, per pair, per match and across matches. Rates carry n and a low-sample flag (n < 20) |
| `engine/synth.js` | Generator for fake matches, used for tests and the dashboard. Its probabilities are invented |
| `test/` | Hand-checked fixture, scoring edge cases, and reconciliation checks over 60 synthetic matches |
| `tools/make-sample.js` | Writes `sample-data/`: a player database, 8 matches, and a stats preview |

Run `npm test` for the tests and `npm run sample` to regenerate the sample data (Node 20+).

## Data format

These files are what the video pipeline produces and what review edits.

**players.json** holds one entry per player:

```
{ id, name, nicknames, hand, dateAdded, active }
```

**One file per match:**

```
{ id, date, location, teams: { A: [pid, pid], B: [pid, pid] },
  format: { pointsToWin, winBy },
  video,
  games: [ { start: { servingTeam, right: { A: pid, B: pid } },
             rallies: [ Rally ] } ] }
```

**Rally:**

```
{ tStart, tEnd,
  shots: [ { n, t, hitter, type, wing, courtSide } ],
  lastGoodShot,
  ending: { type, player, missLocation },
  confidence,
  review: { flagged, edited } }
```

The shot fields take these values:

- `type`: one of `drop`, `drive` or `lob` (shot 3 only), `dink`, `speedup`, or null.
- `wing`: `forehand`, `backhand`, or null.
- `courtSide`: `left`, `right`, or null. This is the hitter's half at contact, seen from their own baseline.

The ending fields take these values:

- `ending.type`: `winner`, `forced_error`, `unforced_error`, `serve_fault`, `kitchen_violation`,
  `two_bounce_violation` or `other_violation`.
- `missLocation`: `net`, `short` (serves only), `wide_left`, `wide_right` or `long`.

**Key rule:** the rally winner comes only from `lastGoodShot`. A value of 0 means the receivers won. An odd value means
the servers won, and an even value means the receivers won. Server, score and returner are never stored: they are
re-derived by replaying the rallies, so fixing one rally in review repairs every score after it.

## Google Drive layout

When you click **Connect Google Drive**, the app signs in with Google and creates these folders in your Drive if they
are missing:

| Path | Written by | Contents |
| --- | --- | --- |
| `Pickleball/Inbox/` | You, from the Google Drive app | Match videos waiting to be processed |
| `Pickleball/Data/matches/<id>.json` | The Colab notebook | Processed matches |
| `Pickleball/App/players.json` | The web app | The player database |
| `Pickleball/App/setups.json` | The web app | Match setups waiting for their video |
| `Pickleball/App/config.json` | The web app | Which player is you |
| `Pickleball/App/corrections/<id>.json` | The web app | A match with your review fixes applied, used instead of the original |

The app asks Google for two permissions:

- `drive.file` lets it create and update only its own files.
- `drive.readonly` lets it read the notebook's match files and link to the videos.

The OAuth Client ID is in `web/config.js`.
