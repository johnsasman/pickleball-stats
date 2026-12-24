"""Train the rally-end trim model (pipeline/models/end_trim.json) from marked games.

usage: python tools/train_end_trim.py OUT.json POPS1.json KEY1.json [POPS2.json KEY2.json ...]
  POPS = a match's saved sounds ({"pops": [...]} from Data/logs/<id>.debug.json, after the video check)
  KEY  = John's marks from the marking page ({"marks": [{"t", "kind": "serve"|"end"}, ...]})
A sound is "in a point" when it falls between a serve mark (-0.15 s) and the end mark (+0.1 s), allowing for the
~0.06 s the sound lags the marks. Needs scikit-learn (training only; processing reads the JSON with plain numpy).
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from pipeline.rallies import sound_features  # noqa: E402


def load(pops_path, key_path):
    pops = sorted(json.load(open(pops_path))["pops"], key=lambda q: q["t"])
    marks = json.load(open(key_path))["marks"]
    S = [m["t"] for m in marks if m["kind"] == "serve"]
    E = [m["t"] for m in marks if m["kind"] == "end"]
    y = [int(any(s - 0.15 <= q["t"] - 0.06 <= e + 0.1 for s, e in zip(S, E))) for q in pops]
    return sound_features(pops), y


def export(clf):
    trees = []
    for (pred,) in clf._predictors:
        trees.append([[int(n["feature_idx"]) if not n["is_leaf"] else -1, float(n["num_threshold"]), int(n["left"]), int(n["right"]),
                       float(n["value"])] for n in pred.nodes])
    return {"base": float(np.ravel(clf._baseline_prediction)[0]), "trees": trees}


if __name__ == "__main__":
    from sklearn.ensemble import HistGradientBoostingClassifier
    out, args = sys.argv[1], sys.argv[2:]
    X, y = [], []
    for a, b in zip(args[::2], args[1::2]):
        f, l = load(a, b)
        X += f
        y += l
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10, random_state=0).fit(np.array(X), np.array(y))
    model = export(clf)
    from pipeline.rallies import tree_model_proba
    gap = np.max(np.abs(np.array(tree_model_proba(model, X[:300])) - clf.predict_proba(np.array(X[:300]))[:, 1]))
    assert gap < 1e-6, gap
    model["note"] = f"trained on {len(args) // 2} games, {len(y)} sounds"
    json.dump(model, open(out, "w"), separators=(",", ":"))
    print(model["note"], "saved to", out)
