"""Train the serve chooser (pipeline/models/serve_chooser.json).

usage: python tools/train_serve_chooser.py OUT.json FEATURES.json
FEATURES.json: {game: {sound time: [inputs from pipeline.serves.features, 1 if John marked a serve there else 0]}}.
Prints the leave-one-game-out serve chances' quality first. Needs scikit-learn (training only).
"""
import json
import sys

import numpy as np

TREES = 300


def fit(X, y):
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(TREES, min_samples_leaf=3, max_features=0.5, random_state=0, n_jobs=1).fit(X, y)


def export(clf):
    trees = []
    for e in clf.estimators_:
        t = e.tree_
        v = t.value[:, 0, :] / t.value[:, 0, :].sum(1, keepdims=True)
        trees.append([[-1, 0, 0, 0, round(float(v[i][1]), 4)] if t.children_left[i] < 0 else
                      [int(t.feature[i]), float(np.float32(t.threshold[i])), int(t.children_left[i]), int(t.children_right[i]), 0]
                      for i in range(t.node_count)])
    return {"trees": trees}


if __name__ == "__main__":
    out, src = sys.argv[1], sys.argv[2]
    F = json.load(open(src))
    games = sorted(F)
    XY = {g: (np.array([x for x, _ in F[g].values()], float), np.array([y for _, y in F[g].values()])) for g in games}
    from sklearn.metrics import roc_auc_score
    for g in games:
        X = np.vstack([XY[h][0] for h in games if h != g])
        y = np.concatenate([XY[h][1] for h in games if h != g])
        p = fit(X, y).predict_proba(XY[g][0])[:, 1]
        print(g, "held out: serves", int(XY[g][1].sum()), "AUC", round(roc_auc_score(XY[g][1], p), 3), "serves > 0.5:", int((p[XY[g][1] == 1] > 0.5).sum()))
    clf = fit(np.vstack([XY[g][0] for g in games]), np.concatenate([XY[g][1] for g in games]))
    json.dump(export(clf), open(out, "w"), separators=(",", ":"))
    print("saved", out)
