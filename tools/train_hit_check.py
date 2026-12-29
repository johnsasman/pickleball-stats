"""Train the hit check (pipeline/models/hit_check.json) from John's who-hit tags.

usage: python tools/train_hit_check.py OUT.json RALLIES.json
RALLIES.json: [{"game", "sounds": [pop with pose, ...], "frames": the ball detector's frames, "H", "hits": [[t, "A"|"B"], ...]}],
one per tagged rally; hit times are video times (sound time - 0.06). Prints the leave-one-game-out result first.
Needs scikit-learn (training only).
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from pipeline.hits import chances, likeliest, rows, wrists  # noqa: E402
from pipeline.track import SOUND_LAG, ball_path  # noqa: E402

TREES = 300


def fit(X, y):
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(TREES, min_samples_leaf=2, max_features=0.4, class_weight="balanced", random_state=0, n_jobs=1).fit(X, y)


def export(clf):
    trees = []
    for e in clf.estimators_:
        t = e.tree_
        v = t.value[:, 0, :] / t.value[:, 0, :].sum(1, keepdims=True)
        trees.append([[-1, 0, 0, 0, [round(float(z), 4) for z in v[i]]] if t.children_left[i] < 0 else
                      [int(t.feature[i]), float(np.float32(t.threshold[i])), int(t.children_left[i]), int(t.children_right[i]), 0] for i in range(t.node_count)])
    return {"trees": trees}


def table(r):
    """(times, inputs, labels: 0 not a hit, 1 near side, 2 far side) for one tagged rally."""
    g = sorted(r["sounds"], key=lambda q: q["t"])
    ts = [q["t"] for q in g]
    path, t0 = ball_path(r["frames"], np.array(r["H"]), r.get("near", ts), ts[0] - 0.6, ts[-1] + 1.2, wrists(g))
    y = [0] * len(g)
    for t, side in r["hits"]:
        k = min(range(len(g)), key=lambda k: abs(ts[k] - SOUND_LAG - t))
        if abs(ts[k] - SOUND_LAG - t) < 0.15:
            y[k] = 1 + "AB".index(side)
    return ts, np.array(rows(g, path, t0)), np.array(y)


def score(ts, P, hits):
    keep = likeliest(ts, P)
    right, used = 0, set()
    for t, side in hits:
        k = min(keep, key=lambda k: abs(ts[k] - SOUND_LAG - t))
        if abs(ts[k] - SOUND_LAG - t) < 0.15:
            used.add(k)
            right += keep[k] == side
    return right, len(hits), len(keep) - len(used)


if __name__ == "__main__":
    import os
    from pipeline import track
    for kv in os.environ.get("TRACK", "").split():  # try other tracker settings: TRACK="DRAG=0.1 LINGER=0.5"
        setattr(track, kv.split("=")[0], float(kv.split("=")[1]))
    out, R = sys.argv[1], json.load(open(sys.argv[2]))
    T = [table(r) for r in R]
    games = sorted({r["game"] for r in R})
    total = np.zeros(3, int)
    for g in games:
        tr = [t for r, t in zip(R, T) if r["game"] != g]
        clf = fit(np.concatenate([t[1] for t in tr]), np.concatenate([t[2] for t in tr]))
        s = sum(np.array(score(t[0], clf.predict_proba(t[1]), r["hits"])) for r, t in zip(R, T) if r["game"] == g)
        print("held out", g, "right side", s[0], "of", s[1], "extra sounds kept", s[2])
        total += s
    print("held out, all games: right side", total[0], "of", total[1], "extra sounds kept", total[2])
    X, y = np.concatenate([t[1] for t in T]), np.concatenate([t[2] for t in T])
    clf = fit(X, y)
    model = export(clf)
    gap = np.abs(chances(model, X.astype(np.float32)) - clf.predict_proba(X)).max()
    assert gap < 1e-3, gap
    model["note"] = f"hit check trained on {len(games)} games, {len(y)} sounds, {int((y > 0).sum())} hits"
    json.dump(model, open(out, "w"), separators=(",", ":"))
    print(model["note"], "saved")
