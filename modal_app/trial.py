"""Try a branch before it goes live: process the start of a real match on one graphics card, then with helpers, and
compare every reading and result. Runs in a second copy of the app (GitHub > Actions > Modal, on the branch, what =
trial), reads from Drive and saves nothing there. Prints counts and times only: the log of a run is public."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid

SHOW = re.compile(r"pieces of the video|graphics cards|can't share|failed \(|FAILED|frames read in|Done in|rally clips")


def first_seconds(video, seconds):
    out = os.path.splitext(video)[0] + "-start.mov"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-t", str(seconds), "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", out], check=True)
    return out


def differences(a, b, path="", out=None):
    """{where: how many values differ}, list positions left out."""
    out = {} if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a.keys() | b.keys():
            differences(a.get(k), b.get(k), f"{path}.{k}" if not re.search(r"\d|:", str(k)) else f"{path}.*", out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for x, y in zip(a, b):
            differences(x, y, path + "[]", out)
    elif a != b:
        out[path] = out.get(path, 0) + 1
    return out


def compare(match, seconds, spawn, send_home):
    from modal_app.desk import Desk
    from modal_app.drive_sync import GoogleDrive, Mirror
    from pipeline.run import read_json, write_json
    base = "/tmp/trial"
    shutil.rmtree(base, ignore_errors=True)
    m = Mirror(GoogleDrive(), base + "/drive", lambda msg: None)
    m.pull(skip=("Data/logs/", "Data/video/", "App/corrections"))
    done = read_json(f"{base}/drive/Data/matches/{match}.json", None)  # setups.json forgets a match once it is processed
    if not done:
        raise RuntimeError(f"{match} has no match file; try a match that was processed before")
    setup = {k: done[k] for k in ("id", "date", "teams", "format", "switchEnds", "answerKey", "video") if done.get(k)} | (done.get("setup") or {})
    stem = lambda n: os.path.splitext(os.path.basename(n))[0].lower()
    rel = next((r for r in m.remote if r.startswith(("Inbox/", "Processed/")) and stem(r) == stem(setup["video"]["fileName"])), None)
    if not rel:
        raise RuntimeError("the match's video is in neither Inbox/ nor Processed/")
    video, weights = m.remote[rel]["id"], m.remote["BallTracking/ballnet.pt"]["id"]
    m.fetch_video(rel)
    short = first_seconds(m._path(rel), seconds)
    setup["video"]["fileName"] = os.path.basename(short)
    os.makedirs("/cache/models", exist_ok=True)
    got = {}
    for way in ("one card", "helpers"):
        root = f"{base}/{way.replace(' ', '-')}"
        for d in ("App", "Inbox", "BallTracking", "Data/matches"):
            os.makedirs(os.path.join(root, d))
        write_json(root + "/App/setups.json", [setup])
        shutil.copyfile(short, os.path.join(root, "Inbox", os.path.basename(short)))
        shutil.copyfile(base + "/drive/BallTracking/ballnet.pt", root + "/BallTracking/ballnet.pt")
        env, desk, helpers, t0 = dict(os.environ), None, [], time.time()
        try:
            if way == "helpers":
                token = uuid.uuid4().hex
                desk = Desk(token)
                helpers = spawn(token, video, os.path.splitext(rel)[1], weights, seconds)
                env.update(PBS_DESK=token, PBS_DESK_PATHS=os.pathsep.join(p for p in sys.path if p))
            r = subprocess.run([sys.executable, "-m", "pipeline.run", "--root", root, "--match", match], cwd="/cache/models",
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        finally:
            send_home(desk, helpers)
        print(f"{way}: exit code {r.returncode}, {time.time() - t0:.0f} s")
        print("\n".join("  " + x[:300] for x in r.stdout.splitlines() if SHOW.search(x)), flush=True)
        got[way] = {k: read_json(f"{root}/Data/{p}", None) for k, p in
                    (("match", f"matches/{match}.json"), ("readings", f"logs/{match}.debug.json"), ("ball paths", f"tracks/{match}.json"))}
        (got[way]["match"] or {}).pop("processing", None)
    lines = []
    for k, a in got["one card"].items():
        b = got["helpers"][k]
        d = differences(a, b)
        n = len(re.findall(r"-?\d+\.?\d*", json.dumps(a)))
        lines.append(f"{k}: {'MISSING' if a is None or b is None else 'identical' if not d else 'DIFFERENT'} ({n} numbers) {dict(sorted(d.items())[:20]) or ''}")
    shutil.rmtree(base, ignore_errors=True)
    return "\n".join(lines)
