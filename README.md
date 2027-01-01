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
| `engine/walk.js` | Review every rally: playing order, what is checked, what is next |
| `engine/validate.js` | Consistency checks that feed the review screen, e.g. an error credited to the winning team or the wrong player serving |
| `engine/stats.js` | Stats per player, per pair, per match and across matches. Rates carry n and a low-sample flag (n < 20) |
| `engine/shotmap.js` | Shot map: where each of a player's shots landed (`land`) or was hit by the opponent (`spots`), turned to face one way, and whether it came back |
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

A duplicate merged into another player (Admin › Players › Merge) stays in the file with `mergedInto: <kept id>` and is
hidden. Its id is swapped for the kept one whenever matches are read (`engine/players.js`), so match files don't change.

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

- `type`: `drive`, `drop` or `lob` from shot 3 on; `kdrive` (kitchen drive), `kdrop` (kitchen drop), `dink`, `speedup`, `counter`,
  `reset` or `smash` (shown as Overhand) from shot 4 on; or null. `pipeline/shottype.py` has the definitions.
- `wing`: `forehand`, `backhand`, or null.
- `contact`: `volley` or `bounce` (hit after the ball bounced), from shot 4 on when the ball's flight could be read. Without
  it, shots 2 and 3 count as `bounce`.
- `courtSide`: `left`, `right`, or null. This is the hitter's half at contact, seen from their own baseline.
- `spots`: where every player seen stood at the hit, `{ pid: [x, y] }` in court feet as the camera sees it (x 0 to 20 from the
  left, y 0 to 44 from the near baseline). A third entry `"cut"` means the feet were below the picture, so the real spot is a
  little further back. Missing when the court corners weren't marked.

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

## Match weather

The match setup fills in temperature, conditions, wind and gusts (`web/weather.js`) once the date, start time and court
are set, for outdoor courts. The place is the video's GPS position when the file has one, else the court's city and
state. iPhone Safari removes the position from a video picked on the phone, so those use the city. The numbers are
[Open-Meteo](https://open-meteo.com/) (free for non-commercial use) model values for the area at the hour nearest the
start, not readings from the court. Typed values are never replaced. A match file keeps `temperatureF` and
`weather: { windMph, gustMph, conditions, auto }`, where `auto` lists the values a lookup filled in.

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
- Winner vs. error is decided by which team hit last. Errors are not split into forced and unforced. When
  the loser got a paddle on a great shot and missed, it is a winner: pick Winner in review. The touch is set
  aside, and you can mark who got a paddle on it and where it went (`ending.touch`, `ending.touchMiss`).
- Miss locations come from the ball after the last hit (`pipeline/miss.py`), left and right from the hitter's point of
  view. They stay blank when the ball could not be followed. Net and short are the pair most often mixed up.
- Hit types come from the ball's speed, height and landing spot and where the players stand (`pipeline/shottype.py`).
  When the ball could not be followed they come from timing between pops. The thresholds are guesses.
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

## Video processing on Modal (optional, runs by itself)

The same pipeline as the Colab notebook, on Modal's paid GPUs instead of free Colab (code in `modal_app/`). Every 15
minutes a small check looks at the Drive folder; when a match is set up with its video in the Inbox (or Process again
or a review re-score is waiting) it starts a GPU job, which copies what it needs from Drive, runs `pipeline.run`,
and saves the results back: match file, playback video, logs, and the original moved to `Processed/`. Matches that wait
together are processed side by side, and three more GPUs help each match with the slow reading of the ball and the
players (`pipeline/share.py`; `HELPERS` in `modal_app/app.py`, 0 = one GPU per match). Each run also writes
`Data/logs/modal-<time>-<match>.txt`. Nothing on Drive is deleted. The notebook keeps working; just don't run both on
the same match at the same time.

Cost: billed per second of processing (an L4 GPU, about $0.74 an hour, or the next free type: A10G, T4 or L40S; the Starter plan includes $30 a month). The 15-minute
check is a few seconds of CPU.

One-time setup:

1. **Modal account.** Sign up at modal.com with GitHub. Settings > API Tokens > New Token gives a token id and secret.
2. **GitHub secrets.** In this repo: Settings > Secrets and variables > Actions > New repository secret, twice:
   `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.
3. **Let the job sign in to your Drive** (a saved Google sign-in, because Google doesn't let robot accounts save
   files into a personal Drive):
   - Google Cloud console > Google Auth Platform > Audience: **Publish app** (to "In production"). While the app is
     in Testing, Google expires saved sign-ins after 7 days. It stays unverified, so sign-in shows "Google hasn't
     verified this app": click Advanced > Go to ... (fine for your own use, up to 100 people).
   - Clients > the Web client: add `https://developers.google.com/oauthplayground` under Authorized redirect URIs and
     save. Copy the client ID and a client secret (Add secret if the old one isn't shown).
   - Open https://developers.google.com/oauthplayground, gear icon (top right) > Use your own OAuth credentials, paste
     the ID and secret. In Step 1 type `https://www.googleapis.com/auth/drive` in the box, Authorize APIs, sign in.
     Step 2: Exchange authorization code for tokens, then copy the **Refresh token**.
4. **Modal secret.** modal.com > Secrets > Create new secret > Custom, name `pickleball-google`, keys
   `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REFRESH_TOKEN`.
5. **Deploy.** GitHub > Actions > Modal > Run workflow (what = deploy). After that it redeploys itself whenever the
   pipeline changes. To process right away instead of waiting for the next check: Run workflow with what = process.

The `lab` function runs a command on the GPU against the `pickleball-lab` volume (test videos and answer keys; it can
copy files from Drive and writes results only under `Pickleball/Lab/`), so experiments don't need Colab: Run workflow with what = lab and a command. Tests: `python -m unittest
modal_app.tests.test_drive_sync` (the Drive copy and save-back against a fake Drive).

Before a change to the reading goes live: Run workflow on its branch with what = trial and command = `M0001 100`. That
processes the first 100 seconds of the match on one GPU and with helpers, says whether everything came out the same, and
saves nothing.

## Search

The search box on the match and player pages turns plain English ("my backhand winners in game 2", "times they hit it into the net") into a filter and lists the matching plays with video. `engine/query.js` holds it all: `FIELDS` is the catalog of searchable shot fields (words, how to read the value, how trustworthy it is right now), `parseQuery` turns text into a filter, `runQuery` returns the plays. To make a new field searchable, add a `FIELDS` entry. An AI translator could later replace `parseQuery` by producing the same filter shape.
