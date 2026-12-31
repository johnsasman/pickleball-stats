"""Train the miss location check (pipeline/miss.py, models/miss_check.json).

usage: python tools/train_miss.py OUT.json INPUTS.json
INPUTS.json: {game: [[inputs from pipeline.miss.inputs, place John marked, as seen on the video], ...]}.
Prints how many are right with each game held out first. Needs scikit-learn (training only).
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from pipeline.miss import PLACES, outside  # noqa: E402


def train(rows, trees=300):
    from sklearn.ensemble import ExtraTreesClassifier
    X, y = zip(*rows)
    m = ExtraTreesClassifier(trees, min_samples_leaf=2, max_features=0.4, class_weight="balanced_subsample", random_state=0, n_jobs=1)
    m.fit(np.array(X, float), [PLACES.index(v) for v in y])
    out, at = [], [int(c) for c in m.classes_]
    for e in m.estimators_:
        t, tree = e.tree_, []
        for i in range(t.node_count):
            if t.children_left[i] < 0:
                v = np.zeros(len(PLACES))
                v[at] = t.value[i, 0] / t.value[i, 0].sum()
                tree.append([-1, 0, 0, 0, [round(float(p), 3) for p in v]])
            else:
                tree.append([int(t.feature[i]), round(float(t.threshold[i]), 4), int(t.children_left[i]), int(t.children_right[i]), 0])
        out.append(tree)
    return {"trees": out}


if __name__ == "__main__":
    from pipeline.miss import place
    F = json.load(open(sys.argv[2]))
    flip = {"wide_left": "wide_right", "wide_right": "wide_left"}
    for g in sorted(F):
        m = train([r for h in F if h != g for r in F[h]])
        ok = sum(place(x[:-3], *x[-3:], m) == (flip.get(y, y) if x[0] < 0 else y) for x, y in F[g])
        print(g, "held out:", ok, "of", len(F[g]), "right")
    json.dump(train([r for g in sorted(F) for r in F[g]]), open(sys.argv[1], "w"), separators=(",", ":"))
    print("saved", sys.argv[1])
