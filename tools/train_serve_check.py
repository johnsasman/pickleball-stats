"""Train the pose serve check (pipeline/models/serve_check.json) from marked games.

usage: python tools/train_serve_check.py [--in-point] OUT.json POPS1.json KEY1.json [POPS2.json KEY2.json ...]
  --in-point trains models/in_point.json instead: is the sound part of a point (serve mark -0.15 s to end mark +0.1 s)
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


def load(pops_path, key_path, in_point=False):
    pops = sorted(json.load(open(pops_path))["pops"], key=lambda q: q["t"])
    marks = json.load(open(key_path))["marks"]
    S = [m["t"] for m in marks if m["kind"] == "serve"]
    E = [m["t"] for m in marks if m["kind"] == "end"]
    X = [a + pose_features(q.get("pose")) for a, q in zip(sound_features(pops), pops)]
    if in_point:
        return X, [int(any(s - 0.15 <= q["t"] - 0.06 <= e + 0.1 for s, e in zip(S, E))) for q in pops]
    return X, [int(any(abs(q["t"] - 0.06 - s) < 0.25 for s in S)) for q in pops]


if __name__ == "__main__":
    from sklearn.ensemble import HistGradientBoostingClassifier
    in_point = "--in-point" in sys.argv
    argv = [a for a in sys.argv[1:] if a != "--in-point"]
    out, args = argv[0], argv[1:]
    X, y = [], []
    for a, b in zip(args[::2], args[1::2]):
        f, l = load(a, b, in_point)
        X += f
        y += l
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10, random_state=0).fit(np.array(X), np.array(y))
    model = export(clf)
    from pipeline.rallies import tree_model_proba
    gap = np.max(np.abs(np.array(tree_model_proba(model, X[:300])) - clf.predict_proba(np.array(X[:300]))[:, 1]))
    assert gap < 1e-6, gap
    model["note"] = f"trained on {len(args) // 2} games, {len(y)} sounds, {sum(y)} {'in a point' if in_point else 'serves'}"
    json.dump(model, open(out, "w"), separators=(",", ":"))
    print(model["note"], "saved to", out)
