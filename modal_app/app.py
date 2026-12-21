"""Level 5 Pickleball processing on Modal (alongside the Colab notebook, which keeps working).

  process  GPU job: copy what's needed from Drive, run the same pipeline as Colab (python -m pipeline.run), save the
           results back to Drive. Its log also goes to Pickleball/Data/logs/modal-<time>.txt.
  check    every 15 minutes on a small CPU: if a match is waiting (new video with a setup, Process again, or a review
           re-score), it starts `process`. A few seconds of CPU when there's nothing to do.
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

app = modal.App("level5-pickleball", image=image)
cache = modal.Volume.from_name("pickleball-cache", create_if_missing=True)   # model downloads, kept between runs
lab_vol = modal.Volume.from_name("pickleball-lab", create_if_missing=True)  # Claude's test videos and results
state = modal.Dict.from_name("pickleball-state", create_if_missing=True)    # "running": start time of the GPU job
google = modal.Secret.from_name("pickleball-google")
ROOT = "/tmp/Pickleball"
STALE = 5 * 3600  # a "running" mark older than this is from a job that died
# Modal guarantees only 1/8 of a CPU core unless asked (more only when spare). The pipeline decodes 1080p60 video and makes the 720p copy on
# the CPU, so give the GPU jobs real cores and memory (Colab gives 2 cores + 12 GB with its T4).
BIG = dict(cpu=8.0, memory=32768)


def _work_waiting(root):
    from pipeline.run import find_rescores, find_work
    pairs, notes = find_work(root)
    return pairs, find_rescores(root), notes


def _busy():
    import time
    t = state.get("running")
    return t is not None and time.time() - t < STALE


@app.function(gpu=GPU, timeout=4 * 3600, secrets=[google], volumes={"/cache": cache}, **BIG)
def process(extra_args: list[str] | None = None, force: bool = False):
    """force: a run started by hand ignores a "running" mark (e.g. one left by a stopped run)."""
    import datetime
    import subprocess
    import sys
    import time
    from modal_app.drive_sync import GoogleDrive, Mirror
    if _busy() and not force:
        print("Another processing job is already running; this one stops.")
        return None
    state["running"] = time.time()
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(f"[{datetime.datetime.utcnow():%H:%M:%S} UTC] {msg}")

    try:
        m = Mirror(GoogleDrive(), ROOT, log)
        m.pull()
        pairs, rescores, notes = _work_waiting(ROOT)
        for _setup, video in pairs:
            m.fetch_video(os.path.relpath(video, ROOT).replace(os.sep, "/"))
        if not pairs and not rescores:
            for n in notes:
                log(n)
            log("Nothing waiting: no new match videos, Process again requests or re-scores.")
        else:
            os.makedirs("/cache/models", exist_ok=True)
            # A separate process, so even a hard crash inside a library can't stop the results being saved.
            # Run from /cache/models so the player model downloads once and is reused.
            cmd = [sys.executable, "-m", "pipeline.run", "--root", ROOT] + (extra_args or [])
            p = subprocess.Popen(cmd, cwd="/cache/models", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                print(line, end="", flush=True)
                lines.append(line.rstrip("\n"))
            log(f"Pipeline finished with exit code {p.wait()}.")
            cache.commit()
        os.makedirs(os.path.join(ROOT, "Data", "logs"), exist_ok=True)
        stamp = datetime.datetime.utcnow().strftime("%Y-%m-%d-%H%M")
        with open(os.path.join(ROOT, "Data", "logs", f"modal-{stamp}.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        return m.push()
    finally:
        state.pop("running", None)


@app.function(schedule=modal.Cron("*/15 * * * *"), secrets=[google], timeout=600, cpu=1.0, memory=2048)
def check():
    from modal_app.drive_sync import GoogleDrive, Mirror
    if _busy():
        print("Processing job still running.")
        return
    m = Mirror(GoogleDrive(), ROOT, print)
    m.pull(skip=("BallTracking/", "Data/logs/"))
    pairs, rescores, _ = _work_waiting(ROOT)
    if pairs or rescores:
        print(f"Work waiting ({len(pairs)} matches, {len(rescores)} re-scores): starting the GPU job")
        process.spawn()
    else:
        print("Nothing waiting.")


@app.function(gpu=GPU, timeout=4 * 3600, secrets=[google], volumes={"/lab": lab_vol, "/cache": cache}, **BIG)
def lab(command: str):
    """Run a shell command with the repo at /root/app and test files at /lab (Claude's experiments).
    Copy files from Drive with python -m modal_app.drive_cli get/put (put only writes under Pickleball/Lab/)."""
    import subprocess
    r = subprocess.run(command, shell=True, capture_output=True, text=True, cwd="/root/app")
    lab_vol.commit()
    cache.commit()
    return {"code": r.returncode, "out": r.stdout[-20000:], "err": r.stderr[-20000:]}


@app.local_entrypoint()
def main(what: str = "process", command: str = ""):
    """modal run modal_app/app.py                     process now (whatever is waiting on Drive)
       modal run modal_app/app.py --what lab --command "python -m ballnet.infer ..."   """
    if what == "lab":
        r = lab.remote(command)
        print(r["out"])
        print(r["err"])
        print("exit code", r["code"])
    else:
        print(process.remote(force=True))
