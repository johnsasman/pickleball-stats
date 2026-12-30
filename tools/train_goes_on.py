"""Train the goes-on check (pipeline/models/goes_on_check.json) from John's who-hit tags.

usage: python tools/train_goes_on.py OUT.json RALLIES.json
RALLIES.json: [{"game", "a", "b": first and last second of the rally (sound times), "pops": the sounds around it with
pose, "frames": every frame of the ball detector from a - 0.7 to b + 1.6, "H", "hits": [[t, "A"|"B"], ...]}], hit times as
video times. Needs scikit-learn (training only).
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from pipeline.flight import inputs, moments  # noqa: E402
from pipeline.hits import wrists  # noqa: E402
from pipeline.track import SOUND_LAG, ball_path  # noqa: E402

TREES = 150


def table(r):
    """(heard?, rows of the check of sounds, rows of the video-only check, 0 not a hit / 1 near side / 2 far side)."""
    a, b, H = r["a"], r["b"], np.array(r["H"])
    ps = sorted(r["pops"], key=lambda q: q["t"])
    path, t0 = ball_path(r["frames"], H, [q["t"] for q in ps], a - 0.6, b + 1.5, wrists(ps))
    ms = moments([q for q in ps if a - .001 <= q["t"] <= b + .001], path, t0, H, a, b)
    S, V = inputs(ms, path, t0, H)
    y = [0] * len(ms)
    for t, side in r["hits"]:  # a sound near the hit is it, before any silent moment
        k = min(range(len(ms)), key=lambda k: (abs(ms[k]["t"] - SOUND_LAG - t) >= .15, bool(ms[k].get("silent")), abs(ms[k]["t"] - SOUND_LAG - t)))
        if abs(ms[k]["t"] - SOUND_LAG - t) < .15:
            y[k] = 1 + "AB".index(side)
    return np.array([not q.get("silent") for q in ms]), np.array(S), np.array(V), np.array(y)


def train(tables):
    from sklearn.ensemble import ExtraTreesClassifier
    from tools.train_hit_check import export
    fit = lambda X, y: export(ExtraTreesClassifier(TREES, min_samples_leaf=2, max_features=0.4, class_weight="balanced", random_state=0, n_jobs=1).fit(X, y))
    return {"sound": fit(np.concatenate([S[h] for h, S, _, _ in tables]), np.concatenate([y[h] for h, _, _, y in tables])),
            "silent": fit(np.concatenate([V for _, _, V, _ in tables]), np.concatenate([y for *_, y in tables]))}


if __name__ == "__main__":
    json.dump(train([table(r) for r in json.load(open(sys.argv[2]))]), open(sys.argv[1], "w"), separators=(",", ":"))
