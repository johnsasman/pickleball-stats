# Level 5 Pickleball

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
| `Pickleball/Data/video/<id>.mp4` | The Colab notebook | 720p playback copy of the match video |
| `Pickleball/Data/logs/<id>.txt` | The Colab notebook | Processing log, plus `<id>.debug.json` with every detected pop for tuning |
| `Pickleball/Processed/` | The Colab notebook | Original videos, moved out of the Inbox once processed |
| `Pickleball/App/players.json` | The web app | The player database |
| `Pickleball/App/setups.json` | The web app | Match setups waiting for their video |
| `Pickleball/App/config.json` | The web app | Which player is you |
| `Pickleball/App/corrections/<id>.json` | The web app | A match with your review fixes applied, used instead of the original |

The app asks Google for two permissions:

- `drive.file` lets it create and update only its own files.
- `drive.readonly` lets it read the notebook's match files and link to the videos.

The OAuth Client ID is in `web/config.js`.

## Video processing (Colab notebook)

[Open the notebook in Colab](https://colab.research.google.com/github/johnsasman/pickleball-stats/blob/main/colab/Process_matches.ipynb),
then **Runtime › Run all**. It runs `python -m pipeline.run`, which processes every match set up in the app whose video
is in `Inbox/` and that has no match file yet.

| Path | What it does |
| --- | --- |
| `pipeline/audio.py` | Finds paddle pops: band-pass 1.5 to 6 kHz, short-frame energy, peaks well above the local background |
| `pipeline/rallies.py` | Groups pops into rallies (a gap over 3.2 s starts a new one) |
| `pipeline/vision.py` | YOLO pose around each pop: players by shirt color (team A is nearest the camera), hitter by wrist speed, forehand/backhand by whether the hitting wrist crossed the body, left/right from the partner's position |
| `pipeline/scoring.py` | Python copy of `engine/scoring.js` |
| `pipeline/infer.py` | Decodes the score. Who serves next tells you who won each rally, so it searches every score sequence the rules allow for the one that best fits what the video saw at each serve. It can also mark a clip as not a rally, or add a rally the audio missed. Then: last good shot from the shot count, shot types from gaps between pops, confidence and review flags |
| `pipeline/run.py` | Drive folders in and out, the playback copy, logs |
| `pipeline/tests/` | `python -m unittest discover -s pipeline/tests -t .` (uses node and ffmpeg) |

What it can and can't tell, before tuning on real video:

- The rally winner comes from the scoring, not from watching the ball. On simulated matches with deliberately noisy
  readings (serving team right 90% of the time, server 75%, positions 85%), about 92% of rally winners are right and
  fewer than 2% are wrong without being flagged for review. These numbers come from our own simulation, not real video.
- Winner vs. error is decided by which team hit last. Forced vs. unforced is not detected: every error starts as
  unforced, and miss locations start blank, until you change them in review.
- Third-shot drop/drive/lob and dinks/speed-ups come from timing between pops. The thresholds are guesses.
- Kitchen and two-bounce violations are not detected.

Teams changing ends. Vision calls the team nearest the camera "A" for the whole video. The match setup says when the
teams switch ends (`switchEnds`: after each game, and/or at the midpoint, 6/8/11, in every game or only the deciding
one). `infer.py` first finds where the switches fall from the serving team, server side and score calls, relabels the
clips after each switch so "A" is always the same team, then tells partners apart and scores as usual. The match file
gets `endSwitches` (start time of the first rally at the new ends). If they are wrong, the review page's "Teams changed
ends?" section saves `rescore: {endSwitches: [times]}` in the correction file. The next notebook run re-scores that
match from `Data/logs/<id>.debug.json` (no video, seconds) and moves the old correction file to `App/corrections-old/`.
Automatic detection from the players' looks is planned with ball tracking.

Court map. The setup screen shows a frame of the picked video and takes four taps on the court's outside corners
(near-left, near-right, far-right, far-left from the phone; saved as `court.corners`, fractions of the picture). The
corners are also saved on the court (`courts.json` `camera`) and reused for the next match there. `pipeline/court.py`
snaps them onto the painted lines of the empty court (median of 15 frames) and maps picture pixels to court feet.
Vision reads players from the full-resolution original (copied to the notebook's disk) at `imgsz` 1920, keeps only
people standing on this court (`split_teams_court`), allows a near player cut off at the bottom of the picture, and
finds the serving team from feet on the court (`serving_team_from_court`). Without corners it falls back to the four
biggest people. Each shot's `obs.shots[k].court` holds the slots' court positions (feet).

Process again. The match page's "Process again" button rebuilds the setup from the match file (`match.setup` keeps
the first-game start and court), opens it for edits (for example to add corners), and saves it to `setups.json` with
`reprocess` = when it was asked. The notebook redoes a match whose `reprocess` is newer than its `processing.at`,
taking the video from Inbox/ or Processed/, and moves that match's review corrections to `App/corrections-old/`.

## Search

The search box on the match and player pages turns plain English ("my backhand winners in game 2", "times they hit it into the net") into a filter and lists the matching plays with video. `engine/query.js` holds it all: `FIELDS` is the catalog of searchable shot fields (words, how to read the value, how trustworthy it is right now), `parseQuery` turns text into a filter, `runQuery` returns the plays. To make a new field searchable, add a `FIELDS` entry. An AI translator could later replace `parseQuery` by producing the same filter shape.
