"""Train the still-playing check (pipeline/models/playing_check.json) from John's marked points and followed balls.

usage: python tools/train_playing.py OUT.json GAME.json [GAME.json ...]
GAME.json: {"H", "path": [[seconds, x, y, seen], ...] of the followed ball, "points": [[serve, end], ...]}, video times.
Needs scikit-learn (training only).
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from pipeline.playing import AFTER, STEP, inputs  # noqa: E402

PAST, EDGE = 8.0, 0.3  # seconds looked at after a point; the moments this near its end teach nothing


def table(g):
    """(inputs, still playing?, weight) of the moments from each serve to PAST seconds after the point or the next serve."""
    path = {round(t * 60): (x, y, bool(s)) for t, x, y, s in g["path"]}
    X, y, w, pts = [], [], [], g["points"]
    for i, (a, b) in enumerate(pts):
        stop = min(b + PAST, pts[i + 1][0] - 0.5 if i + 1 < len(pts) else 1e9, max(path) / 60 - AFTER)
        ts = np.arange(a, stop, STEP)
        ts = ts[abs(ts - b) >= EDGE]
        if len(ts):
            X.append(inputs({k: v for k, v in path.items() if (a - 5) * 60 < k < (stop + 5) * 60}, 0.0, g["H"], ts))
            y.append(ts < b)
            w.append(np.where(ts > b - 6, 1.0, 0.4))  # what happens near the end matters most
    return np.concatenate(X), np.concatenate(y), np.concatenate(w)


def train(tables):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from tools.train_end_trim import export
    X, y, w = (np.concatenate(z) for z in zip(*tables))
    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=12, min_samples_leaf=60, l2_regularization=5,
                                         random_state=1).fit(X, y, sample_weight=w)
    return {**export(clf), "note": f"trained on {len(tables)} games, {len(y)} moments"}


if __name__ == "__main__":
    json.dump(train([table(json.load(open(f))) for f in sys.argv[2:]]), open(sys.argv[1], "w"), separators=(",", ":"))
