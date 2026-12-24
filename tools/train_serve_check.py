"""Train the pose serve check (pipeline/models/serve_check.json) from marked games.

usage: python tools/train_serve_check.py OUT.json POPS1.json KEY1.json [POPS2.json KEY2.json ...]
  POPS = a match's saved sounds with their pose readings ({"pops": [...]} from Data/logs/<id>.debug.json)
  KEY  = John's marks from the marking page ({"marks": [{"t", "kind": "serve"|"end"}, ...]})
A sound is a serve when it is within 0.25 s of a serve mark (allowing for the ~0.06 s the sound lags the mark).
Needs scikit-learn (training only; processing reads the JSON with plain Python).
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from pipeline.rallies import sound_features  # noqa: E402
from pipeline.serve import pose_features  # noqa: E402
from tools.train_end_trim import export  # noqa: E402


def load(pops_path, key_path):
    pops = sorted(json.load(open(pops_path))["pops"], key=lambda q: q["t"])
    S = [m["t"] for m in json.load(open(key_path))["marks"] if m["kind"] == "serve"]
    X = [a + pose_features(q.get("pose")) for a, q in zip(sound_features(pops), pops)]
    return X, [int(any(abs(q["t"] - 0.06 - s) < 0.25 for s in S)) for q in pops]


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
    model["note"] = f"trained on {len(args) // 2} games, {len(y)} sounds, {sum(y)} serves"
    json.dump(model, open(out, "w"), separators=(",", ":"))
    print(model["note"], "saved to", out)
