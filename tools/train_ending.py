"""Train a check on the ball after the last hit (pipeline/ending.py): winner or error (models/ending_check.json; with
pipeline.reach.NAMES added to the inputs and no serve faults, models/ending_reach_check.json), or did the team that hit
last win the point (models/last_won_check.json).

usage: python tools/train_ending.py OUT.json INPUTS.json
INPUTS.json: {game: [[inputs from pipeline.ending.inputs, 1 if John marked a winner (or: the last hitter's team won) else 0], ...]}.
Prints how many are right with each game held out first. Needs scikit-learn (training only).
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])


def fit(rows):
    from sklearn.ensemble import ExtraTreesClassifier
    X, y = zip(*rows)
    return ExtraTreesClassifier(300, min_samples_leaf=8, max_features=0.3, random_state=0, n_jobs=1).fit(np.array(X, float), y)


def train(rows):
    from tools.train_serve_chooser import export
    return export(fit(rows))


if __name__ == "__main__":
    F = json.load(open(sys.argv[2]))
    for g in sorted(F):
        p = fit([r for h in F if h != g for r in F[h]]).predict(np.array([x for x, _ in F[g]], float))
        print(g, "held out:", int(sum(p == [y for _, y in F[g]])), "of", len(p), "right")
    json.dump(train([r for g in sorted(F) for r in F[g]]), open(sys.argv[1], "w"), separators=(",", ":"))
    print("saved", sys.argv[1])
