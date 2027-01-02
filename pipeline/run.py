"""Process every new match video in the Drive Inbox.

    python -m pipeline.run --root /content/drive/MyDrive/Pickleball [--dry-run] [--limit N] [--no-vision]

For each match set up in the web app (App/setups.json) whose video is in Inbox/ and that has no match file yet:
  1. make a 720p playback copy (also what the pose model reads)
  2. find paddle pops in the audio and split them into rallies
  3. find the players in the video around each pop
  4. work out the score, rally winners and shots
  5. write Data/matches/<id>.json, Data/video/<id>.mp4 and Data/logs/<id>.txt, then move the video to Processed/

It also re-scores matches where the review page marked where the teams changed ends (a "rescore" request in
App/corrections/<id>.json). That reuses Data/logs/<id>.debug.json, so it needs no video and takes seconds.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from . import __version__, share
from .audio import PopParams, detect_pops, extract_audio, load_wav, params_dict as audio_params
from .infer import InferParams, infer_match, params_dict as infer_params
from .rallies import ActivityParams, RallyParams, segment, segment_by_rhythm, segment_by_sight, segment_with_activity

VIDEO_EXT = (".mov", ".mp4", ".m4v", ".webm", ".mkv", ".avi", ".hevc")


def log(msg, fh=None):
    line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


def read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def tidy_deleted(root: str) -> list[str]:
    """Move files of matches deleted in the app (App/deleted.json) to Pickleball/Deleted/. Nothing is erased."""
    notes = []
    gone = read_json(os.path.join(root, "App", "deleted.json"), [])
    dest = os.path.join(root, "Deleted")
    for mid in gone:
        for sub, ext in (("matches", ".json"), ("video", ".mp4"), ("logs", ".txt"), ("logs", ".debug.json")):
            src = os.path.join(root, "Data", sub, f"{mid}{ext}")
            if os.path.exists(src):
                os.makedirs(dest, exist_ok=True)
                shutil.move(src, os.path.join(dest, f"{mid}{ext}" if sub != "video" else f"{mid}.playback.mp4"))
                notes.append(f"Moved {sub}/{mid}{ext} to Deleted/ (match deleted in the app).")
    return notes


def find_work(root: str) -> tuple[list[tuple[dict, str]], list[str]]:
    """Pair pending setups with Inbox videos. Returns (pairs, notes)."""
    notes = []
    setups = read_json(os.path.join(root, "App", "setups.json"), [])
    matches_dir = os.path.join(root, "Data", "matches")
    done = {f[:-5] for f in os.listdir(matches_dir) if f.endswith(".json")} if os.path.isdir(matches_dir) else set()
    inbox = os.path.join(root, "Inbox")
    vids = sorted(f for f in os.listdir(inbox) if f.lower().endswith(VIDEO_EXT)) if os.path.isdir(inbox) else []
    gone = set(read_json(os.path.join(root, "App", "deleted.json"), []))
    def processed_at(mid):
        return (read_json(os.path.join(matches_dir, f"{mid}.json"), {}) or {}).get("processing", {}).get("at", "")
    # "Process again" in the app saves the setup with reprocess = when it was asked; redo it if that's newer than the result
    again = {s["id"] for s in setups if s.get("id") in done and s.get("reprocess") and str(s["reprocess"]) > processed_at(s["id"])}
    todo = [s for s in setups if (s.get("id") not in done or s.get("id") in again) and s.get("id") not in gone]
    processed = os.path.join(root, "Processed")
    pvids = sorted(f for f in os.listdir(processed) if f.lower().endswith(VIDEO_EXT)) if os.path.isdir(processed) else []
    pairs, used = [], set()
    # Match names loosely: Drive and phones can change case or add " (1)" to a name.
    norm = lambda n: os.path.splitext(n)[0].lower().replace(" (1)", "").strip()
    for s in todo:
        name = (s.get("video") or {}).get("fileName")
        hit = next((v for v in vids if v not in used and name and (v == name or norm(v) == norm(name))), None)
        if hit:
            pairs.append((s, os.path.join(inbox, hit)))
            used.add(hit)
        elif s["id"] in again:  # its video was moved to Processed/ the first time
            ph = next((v for v in pvids if name and (v == name or norm(v) == norm(name))), None)
            if ph:
                pairs.append((s, os.path.join(processed, ph)))
            else:
                notes.append(f"Match {s['id']} was asked to be processed again, but its video {name!r} is in neither Inbox/ nor Processed/.")
    todo = [s for s in todo if s["id"] not in again or any(p[0] is s for p in pairs)]
    left_s = [s for s in todo if s not in [p[0] for p in pairs]]
    left_v = [v for v in vids if v not in used]
    if len(left_s) == 1 and len(left_v) == 1:
        notes.append(f"Match {left_s[0]['id']} named no video that is in the Inbox; using the only video there, {left_v[0]}.")
        pairs.append((left_s[0], os.path.join(inbox, left_v[0])))
    else:
        for s in left_s:
            notes.append(f"Match {s['id']} ({s.get('date')}): its video {(s.get('video') or {}).get('fileName')!r} is not in the Inbox yet.")
        for v in left_v:
            notes.append(f"Video {v} in the Inbox has no match set up for it. Add it under Admin > Add a match in the app (connected to Google Drive).")
        if not todo:
            notes.append("No match setups waiting in App/setups.json. Matches added while the app showed 'Sample data' are saved only in that browser: connect Google Drive in the app and add the match again.")
        notes.append("Videos the notebook can see in the Inbox: " + (", ".join(vids) or "none"))
    return pairs, notes


def make_proxy(src: str, dst: str, height: int = 720):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf", f"scale=-2:{height}", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "26", "-g", "30", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", dst],
        check=True,
    )


def video_fps(path: str) -> float | None:
    """Frame rate of the playback copy, so the app's frame-step buttons move exactly one frame."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                              "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.strip()
        a, b = out.split("/") if "/" in out else (out, "1")
        return round(float(a) / float(b), 3) if float(b) else None
    except Exception:
        return None


def check_answer_key(match: dict) -> str | None:
    key = (match.get("answerKey") or {}).get("scores")
    if not key:
        return None
    from .scoring import apply, rally_winner, start_state
    got = []
    fmt = match["format"]
    for g in match["games"]:
        s = start_state(match["teams"], g["start"]["servingTeam"], g["start"]["right"])
        for r in g["rallies"]:
            w = rally_winner(r)
            s = apply(s, w, match["teams"], fmt["pointsToWin"], fmt["winBy"]) if not s.over else s
        got.append(list(s.score))
    return ("Scores match the answer key: " if got == key else "Scores do NOT match the answer key. ") + \
        f"Processed {', '.join(f'{a}-{b}' for a, b in got)}; answer key {', '.join(f'{a}-{b}' for a, b in key)}."


def find_landings(clips: list[dict], va, video: str, root: str, logf, ball=None) -> None:
    """Where each rally's last shot ended, from the trained ball detector (Pickleball/BallTracking/ballnet.pt) run on
    the 2.5 s after the last paddle hit. Saved per team as obs["landing"]["A"|"B"] = what it means if that team hit
    last; the decoder weighs it when choosing who won the rally. Skipped (rallies decided as before) when there is no
    model, no court map, or the video isn't 1080p (the detector was trained on 1080p).
    ball: the BallReader the earlier steps used, so frames they read are not read again."""
    weights = os.path.join(root, "BallTracking", "ballnet.pt")
    H = getattr(va, "H", None)
    rejected = (getattr(va, "court_report", None) or {}).get("rejected")
    if not os.path.exists(weights) or H is None or rejected:
        log("Ball landing check skipped (" + ("no ball model at BallTracking/ballnet.pt" if not os.path.exists(weights) else "no court map")
            + "): rally winners come from the serves and sounds only.", logf)
        return
    import cv2
    cap = cv2.VideoCapture(video)
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    cap.release()
    if not 1800 <= w <= 2000:
        log(f"Ball landing check skipped: the ball detector was trained on 1080p video and this one is {int(w)} px wide.", logf)
        return
    from ballnet.landing import landing
    from .sight import top_cut
    from .court import to_court
    log(f"Looking for where the last shot of each rally landed (ball detector, {len(clips)} rallies)...", logf)
    counts = {}
    for i, c in enumerate(clips):
        if not c.get("pops"):
            continue
        t = c["pops"][-1]["t"] - 0.06  # paddle sounds lag the contact
        try:
            if ball is None:
                from ballnet.reader import BallReader
                ball = BallReader(video, weights, top_cut(H))
            frames = ball.window(t + 0.05, t + 2.6)
        except Exception as e:  # never fail a match over the extra check
            log(f"  ball detector failed ({type(e).__name__}: {e}); carrying on without it", logf)
            return
        res = {}
        for team, near in (("A", True), ("B", False)):  # team A is on the camera side (swapped later if ends change)
            r, at = landing(frames, t, near, lambda x, y: to_court(H, x, y))
            res[team] = {"result": r, **({"at": at} if at else {})}
        c["obs"] = {**(c.get("obs") or {}), "landing": res}
        key = "/".join(sorted({v["result"] for v in res.values()}))
        counts[key] = counts.get(key, 0) + 1
        if (i + 1) % 10 == 0 or i + 1 == len(clips):
            log(f"  last shots checked: {i + 1}/{len(clips)}", logf)
    log(f"  landings found (if near hit last / if far hit last): {counts}", logf)


def visual_timeline(pops: list[dict], va, video: str, ball, ball_frames: list[dict], logf, players10: list | None = None) -> list[float] | None:
    """Whole-video ball and player passes -> chance a point is on every 0.1 s; gives each sound its visual inputs
    (pop["vis"]). ball: the video's BallReader. The players' readings also go into players10. None (and nothing added) when the model is missing or the passes fail."""
    from .serve import load_serve_model
    from .timeline import BALL_STRIDE, frame_features, load_timeline_model, pose_scan, series, sound_inputs, timeline_probs
    model = load_timeline_model()
    if not model or not load_serve_model(vis=True) or getattr(va, "H", None) is None:
        return None
    try:
        import time
        t0 = time.time()
        log("Visual timeline: the ball on every 3rd frame of the whole video...", logf)
        scan = ball.every(BALL_STRIDE)
        t1 = time.time()
        log(f"  ball read in {round(t1 - t0)} s; now the players 10 times a second...", logf)
        pose = pose_scan(video, va, log=lambda m: log(m, logf))
        if players10 is not None:
            players10[:] = pose
        t2 = time.time()
        p = timeline_probs(model, frame_features(series(va.H, pose, scan), pops))
        near = [[int(round(f["t"] * 1000))] + [[int(c[0]), int(c[1]), int(c[3] * 100)] for c in f["c"][:1]] for f in ball_frames]
        sound_inputs(pops, p, near)  # the ball at each sound from the every-frame looks around the sounds
        on = sum(x > 0.5 for x in p) / 10
        log(f"  players read in {round(t2 - t1)} s; play looks on for {round(on / 60, 1)} of {round(len(p) / 600, 1)} min", logf)
        return [round(x, 3) for x in p]
    except Exception as e:  # keep going with the sound and pose checks alone
        import traceback
        log(f"  visual timeline failed ({type(e).__name__}: {e}); using the sound and pose checks alone\n{traceback.format_exc()}", logf)
        for q in pops:
            q.pop("vis", None)
        return None


class Background:
    """Runs a function in a thread; result() waits for it and raises what it raised."""

    def __init__(self, fn, *a):
        import threading
        self.error = None

        def run():
            try:
                fn(*a)
            except BaseException as e:
                self.error = e
        self.t = threading.Thread(target=run)
        self.t.start()

    def done(self):
        return not self.t.is_alive()

    def result(self):
        self.t.join()
        if self.error:
            raise self.error


def read_together(desk, va, video: str, weights: str, pops: list[dict], ready, watch, logf):
    """Read the ball and the players of the whole video together with the helpers on the desk, for the steps after it.
    ready() and watch(): something to do here in between, as soon as it is ready. Returns (ball reader, Share), or
    (None, None) when the video can't be shared: every step then reads for itself, as on one card."""
    from ballnet.reader import BallReader
    from .serve import load_serve_model, pose_frames
    from .sight import sound_windows, top_cut
    from .timeline import BALL_STRIDE, load_timeline_model, scan_marks
    say = lambda m: log(m, logf)
    try:
        ball = BallReader(video, weights, top_cut(va.H), log=say)
        frames = set(pose_frames(pops, ball.fps)) if load_serve_model() else set()
        if frames and load_timeline_model() and load_serve_model(vis=True):
            frames |= set(pose_frames(scan_marks(video), ball.fps, (0.0,)))
        shared = share.Share(desk, ball, va, say)
        say(f"Reading the ball and the players together with other graphics cards (players in {len(frames)} pictures)...")
        if shared.everything(sound_windows(pops), BALL_STRIDE if load_timeline_model() else 0, frames,
                             [p["t"] - 0.1 for p in pops], (ready, watch)):
            return ball, shared
    except Exception as e:
        say(f"  could not share the reading ({type(e).__name__}: {e})")
        desk.close()
    return None, None


def process(setup: dict, video: str, root: str, args, analyzer_factory=None) -> dict:
    mid = setup["id"]
    for d in ("Data/matches", "Data/video", "Data/logs", "Processed"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    logf = open(os.path.join(root, "Data", "logs", f"{mid}.txt"), "w", encoding="utf-8")
    t0 = time.time()
    inp = None  # the in-point chances per sound, when the pose checks run
    ball_frames = None  # the ball detector's frames, when it runs (for the tracer's paths)
    players10 = []  # the players 10 times a second, when the visual timeline runs
    vis_probs = None  # the visual timeline: chance a point is on every 0.1 s, when it runs
    log(f"Match {mid}: {os.path.basename(video)}", logf)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:  # the copy may still be running after a failure
        proxy = os.path.join(work, f"{mid}.mp4")
        desk = None if args.no_vision or analyzer_factory else share.open_desk(lambda m: log(m, logf))
        log("Making the 720p playback copy (the slowest step on long videos)...", logf)
        copying = Background(make_proxy, video, proxy)
        if desk is None:
            copying.result()
        wav = extract_audio(video, os.path.join(work, "audio.wav"))
        x, sr = load_wav(wav)
        pp, rp = PopParams(), RallyParams()
        ip = InferParams()
        from .learn import apply_settings
        learned = apply_settings(getattr(args, "model", None), pp, ip)
        if learned:
            log("Using settings learned from your corrections: " + ", ".join(learned), logf)
        # Keep quieter candidate sounds too (in the debug file) so later corrections can show where the cut-off belongs.
        cands = detect_pops(x, sr, PopParams(**{**pp.__dict__, "rise_db": pp.rise_db - 6}))
        pops = [p for p in cands if p["rise"] >= pp.rise_db]
        from .audio import loudness_split
        split = loudness_split(pops)
        if split is not None:  # bounces on the court are much quieter than paddle hits: keep the hits
            n0 = len(pops)
            pops = [p for p in pops if p["db"] >= split]
            log(f"Telling paddle hits from bounces by loudness: kept {len(pops)} of {n0} sounds louder than {split} dB", logf)
        if not pops:
            logf.close()
            raise RuntimeError("No paddle sounds found. Check that the video has sound; nothing was written and the video stays in the Inbox.")
        timeline, dropped = [], []
        shared = None  # the reading shared with other graphics cards, when there are helpers
        if not args.no_vision:
            from .vision import VideoAnalyzer
            # Players are read from the full-resolution original (from a fence behind one baseline the far players
            # are ~100 px tall at 1080p and get missed at 720p). Local disk seeks much faster than the Drive mount.
            vis_src = video
            try:
                if shutil.disk_usage(work).free > os.path.getsize(video) * 1.5 + 5e9:
                    log("Copying the original video to the notebook's own disk for the player tracking...", logf)
                    vis_src = os.path.join(work, "original" + os.path.splitext(video)[1])
                    shutil.copyfile(video, vis_src)
            except OSError:
                vis_src = video
            court = setup.get("court")
            make = analyzer_factory or (lambda: VideoAnalyzer(vis_src, court=court, activity_path=proxy))
            va = make()
            if analyzer_factory is None and vis_src != proxy and va.frame_at(1.0) is None:  # OpenCV can't decode this original
                log("  could not read frames from the original video; using the 720p copy for the players instead", logf)
                va = VideoAnalyzer(proxy, court=court, activity_path=proxy)
            if getattr(va, "court_report", None) and va.court_report.get("rejected"):
                log(f"Court corners NOT used: {va.court_report['rejected']}. Picking players by size instead (less reliable); "
                    "tap fresh corners with Process again on the match page.", logf)
            elif getattr(va, "court_report", None):
                rep = va.court_report
                log(f"Court map from the setup's corners: lines snapped {len(rep.get('linesFound', []))}/4"
                    + (f", corners moved {rep['moved']} px" if rep.get("moved") else "") + (f" ({rep['refineError']})" if rep.get("refineError") else ""), logf)
            elif not court:
                log("No court corners in the setup: picking players by size (less reliable). Tap the corners on the setup screen next time.", logf)
            from .sight import annotate, ball_ready, top_cut
            ball = None  # the ball in this video, shared by every step below: the detector reads each frame once
            weights, why = ball_ready(va, vis_src, root) if split is not None else (None, "")
            # Rally boundaries: sounds alone run rallies together (bounces, other courts), so also watch whether the
            # players are in ready stance through the whole video.
            def watch():
                if hasattr(va, "activity"):
                    copying.result()
                    log("Watching the players through the whole video to find where rallies start and end...", logf)
                    timeline[:] = va.activity(progress=lambda f: log(f"  {round(100 * f)}% watched", logf))
            if desk is not None and weights and va.video_path == vis_src:
                ball, shared = read_together(desk, va, vis_src, weights, pops, copying.done, watch, logf)
            elif desk is not None:
                desk.close()
            if not timeline:
                watch()
            if weights:  # sounds between points are as loud as hits: check each one with the ball detector and the players
                log(f"Checking each of the {len(pops)} paddle sounds on video: does a ball cross the net, are the players in serve formation?", logf)
                try:
                    from ballnet.reader import BallReader
                    from .timeline import BALL_STRIDE, load_timeline_model
                    ball = ball or BallReader(vis_src, weights, top_cut(va.H), log=lambda m: log(m, logf))
                    # the visual timeline wants every 3rd frame of the whole video: read those in the same pass
                    ball_frames = annotate(pops, va, ball, BALL_STRIDE if load_timeline_model() else 0, log=lambda m: log(m, logf))
                    clips, dropped = segment_by_sight(pops, rp=rp)
                    from .rallies import load_end_model, trim_ends
                    n_trim = trim_ends(clips, pops, load_end_model(), rp)
                    if n_trim:
                        log(f"Dropped {n_trim} sounds after the end of points (learned end check)", logf)
                    from .serve import load_serve_model, pose_at_sounds, restructure, serve_probs
                    smodel = load_serve_model()
                    if smodel and getattr(va, "H", None) is not None:
                        log(f"Reading the players' poses around each of the {len(pops)} sounds (pose serve check)...", logf)
                        try:
                            pose_at_sounds(vis_src, va, pops, log=lambda m: log(m, logf))
                            vis = visual_timeline(pops, va, vis_src, ball, ball_frames, logf, players10)
                            if vis is not None:
                                vis_probs = vis
                            vis = vis is not None
                            before = len(clips)
                            from .serve import drop_lone, extend, in_point_probs, load_in_point_model, prune, rejoin, second_look
                            sp = serve_probs(pops, (vis and load_serve_model(vis=True)) or smodel)
                            imodel = (vis and load_in_point_model(vis=True)) or load_in_point_model()
                            inp = in_point_probs(pops, imodel) if imodel else None  # not "ip": that is the scoring settings
                            if inp is not None:
                                sp, inp, looked = second_look(pops, sp, inp)
                                if looked:
                                    log("Second look: serve and in-point chances redone with each sound's neighbours", logf)
                            clips = restructure(clips, pops, sp, rp)
                            log(f"Pose serve check: {before} rallies became {len(clips)} (starts moved to the serve, merged points split)", logf)
                            if inp is not None:
                                clips, n_s, n_r = prune(clips, sp, inp, rp)
                                log(f"In-point check: dropped {n_s} sounds after points and {n_r} rallies that were only sounds between points", logf)
                                clips, n_x = extend(clips, pops, sp, inp, rp)
                                log(f"In-point check: gave {n_x} later sounds back to their rallies", logf)
                            clips, n_j = rejoin(clips, rp=rp)
                            if n_j:
                                log(f"Joined {n_j} lone serves to the rally right after them", logf)
                            if vis:
                                clips, n_l = drop_lone(clips, sp)
                                if n_l:
                                    log(f"Dropped {n_l} lone sounds that didn't look like a serve", logf)
                        except Exception as e:  # keep the rallies found so far
                            log(f"  pose serve check failed ({type(e).__name__}: {e}); keeping the rallies as found", logf)
                    try:  # follow the ball through each rally and keep the sounds where someone really hit it
                        from . import hits
                        hmodel = hits.load_model()
                        if hmodel and any(p.get("pose") for p in pops):
                            clips, n_gone, n_new = hits.clean(clips, pops, ball_frames, va.H, hmodel, rp, in_point=inp)
                            log(f"Followed the ball through each rally: dropped {n_gone} sounds that weren't hits, put back {n_new} hits", logf)
                    except Exception as e:  # keep every sound, as before
                        log(f"  ball following failed ({type(e).__name__}: {e}); keeping all the sounds", logf)
                    try:  # which sound is the serve: players set up to serve and return, and where the ball goes
                        from . import serves
                        serve_p = {}
                        cmodel = serves.load_model()
                        if cmodel and ball_frames and any(p.get("pose") for p in pops):
                            from .hits import wrists
                            sp_c = serves.chances(cmodel, serves.features(pops, ball_frames, va.H, wrists(pops)))
                            serve_p = sp_c
                            clips, n_m, n_sp = serves.choose(clips, sp_c, rp)
                            log(f"Serve check (players' set-up and the ball): moved {n_m} rally starts to the serve, split {n_sp} rallies at a serve", logf)
                            clips, n_f = serves.net_faults(clips, pops, ball_frames, va.H, rp, wrists(pops))
                            if n_f:
                                log(f"Found {n_f} serves that went into the net (one-hit rallies)", logf)
                    except Exception as e:  # keep the rallies as found
                        log(f"  serve check failed ({type(e).__name__}: {e}); keeping the rallies as found", logf)
                    try:  # rallies cut short: keep following the ball while it flies over the net and is hit back
                        import cv2
                        from . import flight, playing
                        cap = cv2.VideoCapture(vis_src)
                        cam = flight.camera(va.H, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                        cap.release()
                        if cam and ball_frames and any(p.get("pose") for p in pops):
                            try:  # lone serves (faults, lets): a clean serve flight, players set to serve, no ball just in play
                                from . import serves
                                from .hits import wrists
                                clips, n_ls = serves.lone_serves(clips, pops, ball_frames, va.H, cam, rp, wrists(pops))
                                if n_ls:
                                    log(f"Found {n_ls} lone serves (faults or lets) from the serve flight and the players' set-up", logf)
                                clips, n_mv, n_sp = serves.serves_inside(clips, pops, ball_frames, va.H, cam, rp, wrists(pops))
                                if n_mv or n_sp:
                                    log(f"Found a serve inside {n_mv + n_sp} rallies: moved {n_mv} starts to it, split {n_sp} rallies there", logf)
                                clips, n_t = serves.tidy(clips, rp)
                                clips, n_b = serves.drop_all_back(clips, pops)
                                n_t += n_b
                                if n_t:
                                    log(f"Removed {n_t} duplicate rallies (shared sounds, or a serve split from its own rally)", logf)
                            except Exception as e:
                                log(f"  serve set-up check failed ({type(e).__name__}: {e}); skipping it", logf)
                        if cam and ball_frames:
                            t_look, n_read, s_read = time.time(), ball.net_frames, ball.seconds
                            if shared:  # its first look after each rally, all at once
                                shared.windows([(c["pops"][-1]["t"], c["pops"][-1]["t"] + flight.LOOK + flight.LEAD) for c in clips])
                                shared.close()
                            clips, n_r, n_h, n_c = flight.extend(clips, pops, ball_frames, va.H, cam, rp, flight.load_model(), ball.window, playing.load_model())
                            log(f"Followed the ball after each rally's last hit: {n_r} rallies went on ({n_h} more hits), {n_c} had hits after the ball was dead; "
                                f"read {ball.net_frames - n_read} more frames in {round(ball.seconds - s_read)} s, took {round(time.time() - t_look)} s in all", logf)
                            clips, n_b = flight.between(clips, pops, ball_frames, va.H, cam, ball.window)
                            if n_b:
                                log(f"Put back {n_b} hits nobody heard between two hits of the same team", logf)
                            try:
                                clips, n_a, n_mv = flight.repair(clips, pops, ball_frames, va.H, cam, ball.window)
                                if n_a or n_mv:
                                    log(f"Checked the ball's flight between hits: put in {n_a} missed hits, moved {n_mv} to where the ball was really hit", logf)
                            except Exception as e:  # keep the hits as found
                                log(f"  checking the flights between hits failed ({type(e).__name__}: {e}); keeping the hits as found", logf)
                            try:
                                clips, n_a, n_o = flight.choose(clips, pops, ball_frames, va.H, cam, flight.load_model(), ball.window)
                                if n_a or n_o:
                                    log(f"Chose the hits of rallies that didn't add up again: {n_a} put in, {n_o} taken out", logf)
                            except Exception as e:  # keep the hits as found
                                log(f"  choosing the hits again failed ({type(e).__name__}: {e}); keeping the hits as found", logf)
                        try:  # a rally's last "hit" that is really a yell or a sound from another court
                            from . import strays
                            x44, sr44 = load_wav(extract_audio(video, os.path.join(work, "audio44.wav"), 44100))
                            every = strays.read(x44, sr44)
                            clips, gone = strays.drop_last(clips, every, rp.tail_sec)
                            del x44
                            log(f"Dropped {len(gone)} stray last sounds (a yell, or a dull sound our ball didn't react to)"
                                + (": " + ", ".join(f"{t - 0.06:.2f}" for t in gone) if gone else ""), logf)
                        except Exception as e:
                            log(f"  stray-sound check failed ({type(e).__name__}: {e}); keeping the last sounds", logf)
                            every, gone = [], []
                        try:  # the last touch of a rally, too soft for the loudness cut
                            from . import touch
                            tmodel = touch.load_model()
                            if tmodel and players10:
                                clips, twice = touch.one_hit(clips, pops, every, ball.window, va.H, players10, tmodel)
                                log(f"Took out {len(twice)} sounds that counted one hit twice" + (": " + ", ".join(f"{t - 0.06:.2f}" for t in twice) if twice else ""), logf)
                                from . import finish
                                look = finish.Look(pops, every, ball.window, va.H, cam, players10, tmodel, playing.load_model()) if cam else None
                                if look:
                                    clips, moved, put, cut = finish.before(clips, look, rp.tail_sec)
                                    for what, ts in (("Moved {} hits from a stray sound or a bounce", moved), ("Put back {} missing hits before the last", put),
                                                     ("Took out {} hits after the point was over", cut)):
                                        log(what.format(len(ts)) + (": " + ", ".join(f"{t - 0.06:.2f}" for t in ts) if ts else ""), logf)
                                clips, by = touch.flown_by(clips, pops, every, ball.window, va.H, cam, players10, tmodel, playing.load_model(), rp.tail_sec) if cam else (clips, [])
                                clips, new = touch.add_last(clips, pops, every, ball.window, va.H, players10, tmodel, playing.load_model(), rp.tail_sec, gone + by)
                                clips, by2 = touch.flown_by(clips, pops, every, ball.window, va.H, cam, players10, tmodel, playing.load_model(), rp.tail_sec, new) if cam else (clips, [])
                                new = [t for t in new if t not in by2]
                                if look:
                                    clips, new, cut2 = finish.last(clips, look, rp.tail_sec, gone + by + by2, new)
                                    by += cut2
                                log(f"Dropped {len(by)} last sounds the ball flew straight past" + (": " + ", ".join(f"{t - 0.06:.2f}" for t in by) if by else ""), logf)
                                log(f"Added {len(new)} soft last touches" + (": " + ", ".join(f"{t - 0.06:.2f}" for t in new) if new else ""), logf)
                        except Exception as e:  # keep the last hits as found
                            log(f"  looking for soft last touches failed ({type(e).__name__}: {e}); keeping the last hits as found", logf)
                        clips, n_e = serves.echo_returns(clips, rp)
                        if n_e:
                            log(f"Took out {n_e} sounds too soon after a serve to be the return", logf)
                    except Exception as e:  # keep the rallies as found
                        log(f"  following the ball after the last hit failed ({type(e).__name__}: {e}); keeping the rallies as found", logf)
                    log(f"Rally boundaries from sound plus video: {sum(bool(p.get('cross')) for p in pops)} sounds sent a ball across the net, "
                        f"{sum(bool(p.get('formation')) for p in pops)} came with players in serve formation", logf)
                except Exception as e:  # never fail a match over it: fall back to the rhythm of the sounds
                    log(f"  video check failed ({type(e).__name__}: {e}); using the rhythm of the sounds instead", logf)
                    weights = None
            if split is not None and not weights:  # only paddle hits left: their rhythm finds serves and rally ends better than stance
                if why:
                    log(f"Rally boundaries from sound only ({why}).", logf)
                clips, dropped = segment_by_rhythm(pops, rp=rp)
                log("Rally boundaries from the rhythm of the paddle hits (serve, then the return 1.1-1.65 s later)", logf)
            elif split is None:
                clips, dropped = segment_with_activity(pops, timeline, ActivityParams(), rp)
        elif split is not None:
            clips, dropped = segment_by_rhythm(pops, rp=rp)
        else:
            clips = segment(pops, rp)
        log(f"Found {len(pops)} paddle pops; {len(clips)} rally clips" + (f", {len(dropped)} noise clips set aside." if dropped else "."), logf)
        if not clips:
            logf.close()
            raise RuntimeError("No rallies found in the sounds. Nothing was written and the video stays in the Inbox.")
        if not args.no_vision:
            from .serve import receiver, swing_side
            for i, c in enumerate(clips):
                c["obs"] = va.analyze_rally(c)
                if c.get("played") and c["obs"]:
                    c["obs"]["played"] = True
                deep = receiver(c["pops"][0].get("pose")) if c["obs"] and c["pops"] else None
                if deep:
                    c["obs"]["receiver"] = deep
                if all(q.get("side") for q in c["pops"]):  # who hit each shot, from the followed ball
                    c["obs"]["hitSide"], c["obs"]["hitSideFrom"] = [q["side"] for q in c["pops"]], "ball"
                elif any(q.get("pose") for q in c["pops"]):
                    c["obs"]["hitSide"] = [swing_side(q.get("pose")) for q in c["pops"]]
                if (i + 1) % 10 == 0 or i + 1 == len(clips):
                    log(f"  video checked for {i + 1}/{len(clips)} clips", logf)
            if ball is not None:
                try:  # which partner hit each shot: the one whose hand the ball was at
                    from . import who
                    n_w = who.closest(clips, pops, ball.window, va.H, va, locals().get("cam"), players10)
                    log(f"Which partner hit it: read from the ball and both players' hands on {n_w} of {sum(len(c['pops']) for c in clips)} shots", logf)
                except Exception as e:  # keep the wrist-speed reading
                    log(f"  reading which partner hit it failed ({type(e).__name__}: {e}); using the faster wrist", logf)
                try:  # hit types: how fast, how high and how deep each ball flew
                    from . import shottype
                    from .hits import wrists
                    if locals().get("cam"):
                        n_f = shottype.read(clips, [q["t"] for q in pops], ball.window, va.H, cam, wrists(pops))
                        log(f"Hit types: read the ball's flight after {n_f} shots", logf)
                except Exception as e:  # keep the types from the rhythm of the sounds
                    log(f"  reading the ball's flights failed ({type(e).__name__}: {e}); hit types from the sounds alone", logf)
                try:  # estimated speed off the paddle, only where the flight is clear
                    from . import speed
                    from .hits import wrists
                    if locals().get("cam"):
                        n_s = speed.read(clips, [q["t"] for q in pops], ball.window, va.H, cam, wrists(pops))
                        log(f"Estimated speed: {n_s} of {sum(len(c['pops']) for c in clips)} shots", logf)
                except Exception as e:  # a match without speeds is still a match
                    log(f"  estimating shot speeds failed ({type(e).__name__}: {e}); none shown", logf)
                try:  # where each shot came down, for "Review close calls" in the app
                    from . import landing
                    from .hits import wrists
                    if locals().get("cam"):
                        n_l = landing.read(clips, [q["t"] for q in pops], ball.window, va.H, cam, wrists(pops))
                        log(f"Close calls: found where {n_l} of {sum(len(c['pops']) for c in clips)} shots landed", logf)
                except Exception as e:  # the app then has no close calls to show
                    log(f"  finding where the shots landed failed ({type(e).__name__}: {e}); no close calls for this match", logf)
                try:  # net cords: the ball turned and slowed at the net's tape
                    from . import netcord
                    from .hits import wrists
                    if locals().get("cam"):
                        n_t = netcord.read(clips, [q["t"] for q in pops], ball.window, va.H, cam, wrists(pops))
                        log(f"Net cords: {n_t} shots touched the net's tape", logf)
                except Exception as e:  # none marked
                    log(f"  looking for net cords failed ({type(e).__name__}: {e}); none marked", logf)
            find_landings(clips, va, vis_src, root, logf, ball)
            if ball is not None:
                try:  # winner or error: what the ball did after the last hit
                    from . import ending, hits
                    n_e = ending.read(clips, [q["t"] for q in pops], ball.window, va.H, hits.wrists(pops))
                    log(f"Winner or error: read from the ball after the last hit in {n_e} of {len(clips)} rallies", logf)
                except Exception as e:  # keep the endings from who hit last
                    log(f"  reading how the points ended failed ({type(e).__name__}: {e}); going by who hit last", logf)
                try:  # a last hit after the ball was already out or had bounced twice
                    from . import flight
                    from .hits import wrists
                    if locals().get("cam"):
                        n_d = flight.already_dead(clips, [q["t"] for q in pops], ball.window, va.H, cam, wrists(pops))
                        log(f"Ball already dead at the last hit: {n_d} rallies", logf)
                except Exception as e:  # none marked
                    log(f"  looking for dead balls failed ({type(e).__name__}: {e}); none marked", logf)
                try:  # and how hard the last ball was to reach
                    from . import hits, reach
                    if players10 and locals().get("cam"):
                        t_r = time.time()
                        n_r = reach.read(clips, [q["t"] for q in pops], ball.window, va.H, cam, players10, hits.wrists(pops))
                        log(f"Winner or error: how hard the last ball was to reach, read in {n_r} of {len(clips)} rallies ({round(time.time() - t_r)} s)", logf)
                except Exception as e:  # the ball after the last hit alone decides
                    log(f"  reading how hard the last balls were to reach failed ({type(e).__name__}: {e}); going by the ball after the last hit", logf)
            if ball is not None and ball.times:
                log(f"Ball detector in all: {ball.net_frames} frames read in {round(ball.seconds)} s; {ball.reused} frames reused between steps", logf)
        words = []
        if not getattr(args, "no_speech", False):
            from .speech import calls_for_clips, transcribe
            log("Listening for the score calls before each serve...", logf)
            try:
                words = transcribe(wav)
            except Exception as e:  # speech is a bonus: never fail a match over it
                import traceback
                tb = traceback.extract_tb(e.__traceback__)[-3:]
                where = "; ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in tb)
                log(f"  speech recognition unavailable ({e.__class__.__name__}: {e} at {where}); carrying on without score calls", logf)
            if words:
                ptw = int((setup.get("format") or {}).get("pointsToWin", 11))
                n_calls = calls_for_clips(words, clips, points_to_win=ptw)
                log(f"  heard a score call before {n_calls} of {len(clips)} clips", logf)
        if not args.no_vision:
            from .identity import label_looks
            log(f"Telling partners apart by appearance: {label_looks(clips)}", logf)
        match, summary = infer_match(clips, setup, ip)
        try:
            from .serves import place_missed, wrong_sides
            serve_p = locals().get("serve_p") or {}
            n_pl = place_missed(match, pops, serve_p)
            if n_pl:
                log(f"Placed {n_pl} rallies the audio missed at the likeliest serve sound before them", logf)
            off = wrong_sides(match) if serve_p else []  # without serve chances nothing says a point wasn't played
            if off:
                summary["missedRallies"] -= len(off)
                summary["rallies"] -= len(off)
                log("Served from the wrong side, no extra point counted: " + ", ".join(f"{t:.2f}" for t in off), logf)
        except Exception as e:
            log(f"  placing missed rallies failed ({type(e).__name__}: {e})", logf)
        match["video"] = {**(setup.get("video") or {}), "fileName": os.path.basename(video), "playback": f"{mid}.mp4", "fps": video_fps(proxy)}
        match["processing"] = {
            "version": __version__, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "seconds": round(time.time() - t0), "vision": not args.no_vision,
            "params": {"audio": audio_params(pp), "rallies": rp.__dict__, "infer": infer_params(ip)},
            "summary": {k: v for k, v in summary.items() if k != "ignored"},
        }
        if summary["rallies"] == 0:
            logf.close()
            raise RuntimeError(f"Found {len(clips)} clips of paddle sounds but could not score any of them as rallies "
                               f"(the video showed all four players in {sum(1 for c in clips if (c.get('obs') or {}).get('seen', 0) >= 4)} of them). "
                               "Nothing was written; the video stays in the Inbox.")
        key_msg = check_answer_key(match)
        if key_msg:
            match["processing"]["answerKeyCheck"] = key_msg
        log(f"{summary['rallies']} rallies in {summary['games']} game(s); {summary['ignoredClips']} clips ignored as not rallies; "
            f"{summary['missedRallies']} rallies the audio missed; {summary['flagged']} flagged for review.", logf)
        if key_msg:
            log(key_msg, logf)
        debug = {"timeline": vis_probs, "pops": pops, "candidates": cands, "words": words, "activity": timeline, "droppedClips": dropped, "clips": [{k: v for k, v in c.items()} for c in clips], "ignored": summary["ignored"],
                 "court": getattr(locals().get("va"), "court_report", None)}
        if args.dry_run:
            log("Dry run: nothing written to Drive except this log.", logf)
            logf.close()
            return match
        write_json(os.path.join(root, "Data", "logs", f"{mid}.debug.json"), debug)
        if ball_frames:  # the ball's path after each shot, for the tracer in the app's player
            try:
                from .sight import shot_paths
                import cv2
                cap = cv2.VideoCapture(vis_src)
                fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                paths = shot_paths(ball_frames, clips, fw, fh)
                os.makedirs(os.path.join(root, "Data", "tracks"), exist_ok=True)
                with open(os.path.join(root, "Data", "tracks", f"{mid}.json"), "w") as f:
                    json.dump({"v": 1, "shots": paths}, f, separators=(",", ":"))
                log(f"Saved the ball's path for {len(paths)} of {sum(len(c['pops']) for c in clips)} shots (the player's tracer).", logf)
            except Exception as e:  # a bonus: never fail a match over it
                log(f"  ball paths not saved ({type(e).__name__}: {e})", logf)
        shutil.copyfile(proxy, os.path.join(root, "Data", "video", f"{mid}.mp4"))
        corr = os.path.join(root, "App", "corrections", f"{mid}.json")
        if setup.get("reprocess") and os.path.exists(corr):  # review fixes were for the old rallies: keep them aside
            old_dir = os.path.join(root, "App", "corrections-old")
            os.makedirs(old_dir, exist_ok=True)
            shutil.move(corr, os.path.join(old_dir, f"{mid}.{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}.json"))
            log("Processed again: your earlier review fixes for this match were moved to App/corrections-old.", logf)
        write_json(os.path.join(root, "Data", "matches", f"{mid}.json"), match)
        dest = os.path.join(root, "Processed", os.path.basename(video))
        if not os.path.exists(dest):
            shutil.move(video, dest)
        log(f"Done in {round((time.time() - t0) / 60, 1)} min. Open the app to see it.", logf)
    logf.close()
    return match


def find_rescores(root: str) -> list[tuple[str, dict]]:
    """Matches whose review asked for a re-score with the teams' end changes at given times."""
    cdir = os.path.join(root, "App", "corrections")
    out = []
    for f in sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []:
        if f.endswith(".json"):
            corr = read_json(os.path.join(cdir, f), None)
            rq = (corr or {}).get("rescore") if isinstance(corr, dict) else None
            if rq and rq.get("requested") and isinstance(rq.get("endSwitches"), list):
                out.append((f[:-5], corr))
    return out


def rescore(root: str, mid: str, corr: dict, args) -> dict:
    """Score a processed match again from its saved readings, with the end changes the review marked."""
    from .identity import label_looks
    from .infer import _strip_looks, swap_obs
    debug = read_json(os.path.join(root, "Data", "logs", f"{mid}.debug.json"), None)
    old = read_json(os.path.join(root, "Data", "matches", f"{mid}.json"), None)
    if not debug or not old:
        raise RuntimeError("its saved readings (Data/logs/<id>.debug.json) or match file are missing; process the video again instead")
    setup = next((s for s in read_json(os.path.join(root, "App", "setups.json"), []) if s.get("id") == mid), None)
    if setup is None:  # fall back to what the match file says
        g0 = (old.get("games") or [{}])[0].get("start") or {}
        setup = {k: old[k] for k in ("id", "date", "startTime", "venue", "temperatureF", "weather", "teams", "shirts", "cameraSide", "answerKey", "format") if k in old}
        setup["firstGameStart"] = {"servingTeam": g0["servingTeam"], "right": g0["right"]} if "score" not in g0 else None
        if "score" in g0:
            setup.update(midGame=True, midGameStart={"servingTeam": g0["servingTeam"], "server": g0.get("server")})
    times = [float(t) for t in corr["rescore"]["endSwitches"]]
    setup = {k: v for k, v in setup.items() if k not in ("switchEnds", "endSwitchTimes")}
    if times:
        setup["endSwitchTimes"] = times
    clips = debug["clips"]
    for c in clips:  # the saved readings may already be relabelled for end changes: start again from the raw ones
        o = c.get("obs")
        if o:
            c["obs"] = _strip_looks(swap_obs(o) if o.get("flipped") else o)
            c["obs"].pop("flipped", None)
    if any((c.get("obs") or {}).get("look") for c in clips):
        label_looks(clips)
    ip = InferParams()
    from .learn import apply_settings
    apply_settings(getattr(args, "model", None), PopParams(), ip)
    match, summary = infer_match(clips, setup, ip)
    match["switchEnds"] = old.get("switchEnds")
    match["endSwitches"] = match.get("endSwitches") or []
    match["endSwitchesFrom"] = "review"
    match["video"] = old.get("video")
    for k in ("learn",):
        if k in corr:
            match[k] = corr[k]
    match["processing"] = {**(old.get("processing") or {}), "rescored": {
        "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "endSwitches": times,
        "summary": {k: v for k, v in summary.items() if k != "ignored"}}}
    key_msg = check_answer_key(match)
    if key_msg:
        match["processing"]["answerKeyCheck"] = key_msg
    if args.dry_run:
        return match
    write_json(os.path.join(root, "Data", "matches", f"{mid}.json"), match)
    # Earlier review fixes were made on the old scoring: keep them, but out of the way.
    old_dir = os.path.join(root, "App", "corrections-old")
    os.makedirs(old_dir, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    shutil.move(os.path.join(root, "App", "corrections", f"{mid}.json"), os.path.join(old_dir, f"{mid}.{stamp}.json"))
    return match


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/content/drive/MyDrive/Pickleball")
    ap.add_argument("--dry-run", action="store_true", help="process but don't write match files or move videos")
    ap.add_argument("--limit", type=int, default=0, help="process at most this many matches")
    ap.add_argument("--match", help="process only this match (the others are processed side by side, each in its own job)")
    ap.add_argument("--only-match", action="store_true", help="with --match: leave the shared work (deleted matches, learning, re-scores) to another job")
    ap.add_argument("--no-vision", action="store_true", help="audio only (much less accurate; for testing)")
    ap.add_argument("--no-speech", action="store_true", help="don't listen for spoken score calls")
    ap.add_argument("--no-rescore", action="store_true", help="skip re-scoring matches marked in review")
    ap.add_argument("--no-learn", action="store_true", help="ignore what was learned from review corrections")
    args = ap.parse_args(argv)
    if not os.path.isdir(args.root):
        sys.exit(f"Can't find {args.root}. Open the web app once and connect Google Drive so it creates the folders.")
    tidy = [] if args.dry_run or args.only_match else tidy_deleted(args.root)
    pairs, notes = find_work(args.root)
    waiting = {s["id"] for s, _ in pairs}
    if args.match is not None:
        pairs = [p for p in pairs if p[0]["id"] == args.match]
    notes = tidy + notes
    for n in notes:
        log(n)
    # Learn from every match reviewed so far, before processing new ones (App/model.json).
    args.model = None
    if not getattr(args, "no_learn", False):
        from . import learn
        try:
            args.model = learn.update(args.root) if not (args.dry_run or args.only_match) else (lambda ms: ms and {"settings": learn.fit(ms)[0]})(learn.labelled_matches(args.root))
            if args.model and args.model.get("report"):
                for line in learn.describe(args.model):
                    log(line)
        except Exception as e:  # learning must never stop processing
            log(f"Skipped learning from corrections: {type(e).__name__}: {e}")
            args.model = None
    failed = 0
    for mid, corr in ([] if args.no_rescore or args.only_match else find_rescores(args.root)):
        if args.match is not None and mid in waiting:  # it is being processed from its video anyway
            continue
        try:
            m = rescore(args.root, mid, corr, args)
            log(f"Re-scored match {mid} with the teams changing ends at {len(m.get('endSwitches') or [])} point(s); "
                f"{sum(len(g['rallies']) for g in m['games'])} rallies in {len(m['games'])} game(s). Earlier review fixes moved to App/corrections-old.")
        except Exception as e:
            failed += 1
            log(f"Match {mid} re-score FAILED: {type(e).__name__}: {e}")
    if not pairs:
        log("Nothing to process." if not failed else "Nothing new to process.")
        return 1 if failed else 0
    if args.limit:
        pairs = pairs[: args.limit]
    for setup, video in pairs:
        try:
            process(setup, video, args.root, args)
        except Exception as e:  # keep going with the next match
            failed += 1
            log(f"Match {setup.get('id')} FAILED: {type(e).__name__}: {e}")
    log(f"Finished: {len(pairs) - failed} processed, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
