"""Level 5 Pickleball processing on Modal (alongside the Colab notebook, which keeps working).

  process  GPU job for one match: copy what's needed from Drive, run the same pipeline as Colab (python -m
           pipeline.run), save the results back to Drive. Its log also goes to Pickleball/Data/logs/modal-<time>-<match>.txt.
           Matches that wait together are processed side by side, each in its own job.
  helper   a smaller GPU job that reads pieces of a match's video for its `process` job (pipeline/share.py).
  check    every 15 minutes on a small CPU: if a match is waiting (new video with a setup, Process again, or a review
           re-score), it starts `process` for each. A few seconds of CPU when there's nothing to do.
  lab      GPU job for Claude's experiments: runs a command against files in the "pickleball-lab" volume; reads
           from Drive only when asked (modal_app.drive_cli) and writes only under Pickleball/Lab/.

Deployed by .github/workflows/modal.yml on every push to main. Needs the Modal secret "pickleball-google" with
GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET and GOOGLE_REFRESH_TOKEN (signs in to Drive as John). See README.
Don't run Colab and Modal on the same match at the same time: both would process it.
"""
import os
import pathlib

import modal

REPO = pathlib.Path(__file__).resolve().parent.parent
# First GPU type with free capacity, in this order (on Dec 20 an L4 alone sat in Modal's queue for an hour).
GPU = os.environ.get("PBS_GPU", "L4,A10G,T4,L40S").split(",")
PY = "/usr/local/lib/python3.11/site-packages"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    # torch 2.8 brings CUDA 12 + cuDNN 9 libraries, which faster-whisper (ctranslate2 4.x) also needs on GPU
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "ultralytics", "faster-whisper", "ctranslate2>=4.5,<5",
                 "opencv-python-headless", "scipy", "numpy", "soundfile", "huggingface_hub",
                 "google-api-python-client", "google-auth")
    .env({"HF_HOME": "/cache/hf", "YOLO_CONFIG_DIR": "/cache/yolo", "PYTHONPATH": "/root/app",
          "LD_LIBRARY_PATH": f"{PY}/nvidia/cudnn/lib:{PY}/nvidia/cublas/lib"})
    .add_local_dir(REPO / "pipeline", "/root/app/pipeline", ignore=["tests/**", "**/__pycache__/**"])
    .add_local_dir(REPO / "ballnet", "/root/app/ballnet", ignore=["data/**", "**/__pycache__/**"])
    .add_local_dir(REPO / "modal_app", "/root/app/modal_app", ignore=["tests/**", "**/__pycache__/**"])
)

NAME = os.environ.get("PBS_APP", "level5-pickleball")  # a trial of a branch is deployed next to the live app (see trial.py)
app = modal.App(NAME, image=image)
cache = modal.Volume.from_name("pickleball-cache", create_if_missing=True)   # model downloads, kept between runs
HELPERS = 3  # extra graphics cards per match; 0 = everything on one card
# Modal's Starter plan runs at most 10 graphics cards at once: 4 matches + 5 helpers leaves one for the lab. Helpers only
# make a match faster, so when more are waiting than fit, the matches just get fewer of them.
lab_vol = modal.Volume.from_name("pickleball-lab", create_if_missing=True)  # Claude's test videos and results
state = modal.Dict.from_name("pickleball-state", create_if_missing=True)    # who is processing what, see _held
google = modal.Secret.from_name("pickleball-google")
ROOT = "/tmp/Pickleball"
STALE = 5 * 3600  # a "running" mark older than this is from a job that died
# Modal guarantees only 1/8 of a CPU core unless asked (more only when spare). The pipeline decodes 1080p60 video and makes the 720p copy on
# the CPU, so give the GPU jobs real cores and memory (Colab gives 2 cores + 12 GB with its T4).
BIG = dict(cpu=6.0, memory=16384)  # Dec 20 run of 2 matches: 4.9 cores on average, 8.3 GB peak
SMALL = dict(cpu=2.0, memory=8192)  # a helper only decodes the frames its card is reading
QUICK = dict(scaledown_window=2)  # don't pay for a graphics card that sits waiting for a next job


def _work_waiting(root):
    from pipeline.run import find_rescores, find_work
    pairs, notes = find_work(root)
    return pairs, find_rescores(root), notes


def _held(name):
    """The claim under this name, {"t": time claimed, "id": who}, or None if free (or left by a dead job).
    "running" = the shared work (deleted matches, learning, re-scores); "match:<id>" = processing that match.
    A claim is made when a job is queued, not when it starts: a job can wait a long time for a GPU, and the
    15-minute check must not queue a second one meanwhile (on Dec 20 two ran at once and doubled files on Drive)."""
    import time
    c = state.get(name)
    if not isinstance(c, dict) or time.time() - c.get("t", 0) > STALE:
        return None
    return c


def _claim(name, token):
    """Take a claim for the job with this token; False if another job holds it."""
    import time
    if _held(name) is not None:
        return False
    state.pop(name, None)  # left by a dead job
    return state.put(name, {"t": time.time(), "id": token, "v": 2}, skip_if_exists=True)


def _release(name, token):
    if (state.get(name) or {}).get("id") == token:
        state.pop(name, None)


def _start(pairs, rescores):
    """Queue a job for each waiting match that has none yet. The first one also does the shared work, unless a job is
    doing it already. Returns the calls started."""
    import uuid
    calls = []
    ids = [s["id"] for s, _ in pairs]
    rescores = [r for r in rescores if r[0] not in ids]
    for mid in ids + ([""] if rescores else []):
        token = uuid.uuid4().hex
        if not mid and (calls or _held("running")):  # a job that does the shared work is on its way, or running
            continue
        if mid and not _claim(f"match:{mid}", token):
            continue
        lead = _claim("running", token)
        if not mid and not lead:
            continue
        try:
            calls.append(process.spawn(token, None, mid, lead))
        except Exception:
            _release(f"match:{mid}", token)
            _release("running", token)
            raise
    return calls


@app.function(gpu=GPU, timeout=4 * 3600, secrets=[google], volumes={"/cache": cache}, max_containers=4, **BIG, **QUICK)
def process(token: str, extra_args: list[str] | None = None, match: str = "", lead: bool = True):
    """token: what holds this job's claims. match: the one to process ("" = none, only the shared work). lead: also do
    the shared work (deleted matches, learning, re-scores)."""
    import datetime
    import shutil
    import subprocess
    import sys
    import time
    from modal_app.drive_sync import GoogleDrive, Mirror
    claims = ([f"match:{match}"] if match else []) + (["running"] if lead else [])
    for c in claims:
        if (_held(c) or {"id": token})["id"] != token:
            print("Another processing job holds the claim; this one stops.")
            return None
    for c in claims:
        state[c] = {"t": time.time(), "id": token, "v": 2}  # restart the clock now that it's actually running
    lines, helpers, desk = [], [], None

    def log(msg):
        print(msg, flush=True)
        lines.append(f"[{datetime.datetime.utcnow():%H:%M:%S} UTC] {msg}")

    try:
        shutil.rmtree(ROOT, ignore_errors=True)  # a reused machine still has the last job's files
        m = Mirror(GoogleDrive(), ROOT, log)
        m.pull()
        pairs, rescores, notes = _work_waiting(ROOT)
        pairs = [p for p in pairs if p[0]["id"] == match]
        env = dict(os.environ)
        for _setup, video in pairs:
            rel = os.path.relpath(video, ROOT).replace(os.sep, "/")
            weights = m.remote.get("BallTracking/ballnet.pt")
            if HELPERS and weights:
                try:
                    from modal_app.desk import Desk
                    desk = Desk(token)
                    desk.clear()  # Modal starts a job again under the same token when it takes its machine away
                    helpers = [helper.spawn(token, m.remote[rel]["id"], os.path.splitext(rel)[1], weights["id"]) for _ in range(HELPERS)]
                    env.update(PBS_DESK=token, PBS_DESK_PATHS=os.pathsep.join(p for p in sys.path if p))
                except Exception as e:  # carry on with this card alone
                    log(f"No helpers ({type(e).__name__}: {e})")
            m.fetch_video(rel)
        if not pairs and not (lead and rescores):
            for n in notes:
                log(n)
            log("Nothing waiting: no new match videos, Process again requests or re-scores.")
        else:
            os.makedirs("/cache/models", exist_ok=True)
            # A separate process, so even a hard crash inside a library can't stop the results being saved.
            # Run from /cache/models so the player model downloads once and is reused.
            cmd = [sys.executable, "-m", "pipeline.run", "--root", ROOT, "--match", match] + ([] if lead else ["--only-match"]) + (extra_args or [])
            state_t0 = time.time()
            p = subprocess.Popen(cmd, cwd="/cache/models", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            for line in p.stdout:
                print(line, end="", flush=True)
                lines.append(line.rstrip("\n"))
            code = p.wait()
            import resource
            ru = resource.getrusage(resource.RUSAGE_CHILDREN)
            wall = time.time() - state_t0
            log(f"Pipeline finished with exit code {code} in {wall / 60:.1f} min; CPU used {(ru.ru_utime + ru.ru_stime) / wall:.1f} "
                f"cores on average, peak memory {ru.ru_maxrss / 1e6:.1f} GB (sizes the cpu/memory reservation).")
            cache.commit()
        _send_home(desk, helpers)
        desk, helpers = None, []
        os.makedirs(os.path.join(ROOT, "Data", "logs"), exist_ok=True)
        stamp = datetime.datetime.utcnow().strftime("%Y-%m-%d-%H%M") + (f"-{match}" if match else "")
        with open(os.path.join(ROOT, "Data", "logs", f"modal-{stamp}.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        return m.push()
    finally:
        _send_home(desk, helpers)
        for c in claims:
            _release(c, token)


def _send_home(desk, helpers):
    """Stop a match's helpers and clear their desk."""
    for f in ([desk.close] if desk else []) + [h.cancel for h in helpers] + ([desk.clear] if desk else []):
        try:
            f()
        except Exception as e:
            print(f"  stopping the helpers: {type(e).__name__}: {e}")


@app.function(gpu=GPU, timeout=3600, secrets=[google], volumes={"/cache": cache}, max_containers=5, **SMALL, **QUICK)
def helper(token: str, video_id: str, ext: str, weights_id: str, cut: float = 0):
    """Reads pieces of a match's video for the job with this token, from its own copy of the video.
    cut: only the video's first seconds (trials)."""
    import tempfile
    from modal_app.desk import Desk
    from modal_app.drive_sync import GoogleDrive
    from pipeline.share import help_out
    desk = Desk(token)
    if desk.closed():
        return 0
    with tempfile.TemporaryDirectory() as d:
        drive, video, weights = GoogleDrive(), os.path.join(d, "video" + ext), os.path.join(d, "ballnet.pt")
        drive.download(weights_id, weights)
        drive.download(video_id, video)
        if cut:
            from modal_app.trial import first_seconds
            video = first_seconds(video, cut)
        os.makedirs("/cache/models", exist_ok=True)
        os.chdir("/cache/models")  # where the player model is kept
        try:
            return help_out(desk, video, weights)
        finally:
            os.chdir("/")


@app.function(schedule=modal.Cron("*/15 * * * *") if NAME == "level5-pickleball" else None, secrets=[google], timeout=600, cpu=1.0, memory=2048)
def check():
    """Start a job for each match that waits. Returns the ids of the calls it started."""
    from modal_app.drive_sync import GoogleDrive, Mirror
    if (_held("running") or {"v": 2}).get("v") != 2:
        print("A processing job from before the last update is still running.")
        return []
    m = Mirror(GoogleDrive(), ROOT, print)
    m.pull(skip=("BallTracking/", "Data/logs/"))
    pairs, rescores, _ = _work_waiting(ROOT)
    calls = _start(pairs, rescores)
    print(f"{len(pairs)} matches and {len(rescores)} re-scores waiting; started {len(calls)} jobs." if pairs or rescores else "Nothing waiting.")
    return [c.object_id for c in calls]


@app.function(gpu=GPU, timeout=4 * 3600, secrets=[google], volumes={"/lab": lab_vol, "/cache": cache}, **BIG, **QUICK)
def lab(command: str):
    """Run a shell command with the repo at /root/app and test files at /lab (Claude's experiments).
    Copy files from Drive with python -m modal_app.drive_cli get/put (put only writes under Pickleball/Lab/)."""
    import subprocess
    r = subprocess.run(command, shell=True, capture_output=True, text=True, cwd="/root/app")
    lab_vol.commit()
    cache.commit()
    return {"code": r.returncode, "out": r.stdout[-400000:], "err": r.stderr[-20000:]}


@app.function(gpu=GPU, timeout=3600, secrets=[google], volumes={"/cache": cache}, max_containers=1, **BIG, **QUICK)
def trial(match: str, seconds: float):
    """The start of a match's video processed on one card and with helpers, and compared. Saves nothing."""
    from modal_app.trial import compare
    return compare(match, seconds, lambda *a: [helper.spawn(*a) for _ in range(HELPERS)], _send_home)


# Starting runs by hand: python -m modal_app.kick (calls the deployed app; `modal run` would start a second copy).
