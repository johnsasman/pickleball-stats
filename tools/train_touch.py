"""Train the last-touch check (pipeline/models/touch_check.json).

usage: python tools/train_touch.py OUT.json INPUTS.json
INPUTS.json: {game: {"next": [[[inputs per moment], which moment was the next hit], ...] for the hits in the middle of
rallies, "over": [[inputs per moment], ...] for the last hits nobody touched after}}, inputs from pipeline.touch.moments.
Needs scikit-learn (training only).
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])


def fit(games, seed=1):
    from sklearn.ensemble import ExtraTreesClassifier
    X, y, w = [], [], []
    for g in games:
        for rows, k in g["next"]:
            X += rows
            y += [i == k for i in range(len(rows))]
            w += [1.0 if i == k else 0.5 for i in range(len(rows))]
        for rows in g["over"]:
            X += rows
            y += [False] * len(rows)
            w += [3.0] * len(rows)
    return ExtraTreesClassifier(100, min_samples_leaf=3, max_features=0.4, class_weight="balanced", random_state=seed, n_jobs=1).fit(
        np.array(X, float), y, sample_weight=w)


def train(games, seed=1):
    from tools.train_serve_chooser import export
    return export(fit(games, seed))


if __name__ == "__main__":
    F = json.load(open(sys.argv[2]))
    json.dump(train([F[g] for g in sorted(F)]), open(sys.argv[1], "w"), separators=(",", ":"))
    print("saved", sys.argv[1])
