"""Train the second look (pipeline/models/serve_ctx.json and in_point_ctx.json) from marked games.

usage: python tools/train_second_look.py OUTDIR POPS1.json KEY1.json [POPS2.json KEY2.json ...]
Same inputs as tools/train_serve_check.py. The second look reads each sound's neighbours' first-look chances, so for
training those chances must come from first-look models that did not see that game: for each game, the first-look
models are trained on the other games (leave one game out), then the second-look models are trained on all games.
Needs scikit-learn (training only).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from pipeline.serve import context_features  # noqa: E402
from tools.train_end_trim import export  # noqa: E402
from tools.train_serve_check import load  # noqa: E402

PARAMS = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10, random_state=0)


def fit(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(**PARAMS).fit(np.array(X), np.array(y))


def stage2_rows(games, g, fit=fit):
    """Second-look inputs for game g, with first-look chances from models trained on the other games."""
    others = [h for h in games if h != g]
    X1, YS1, YI1 = [], [], []
    for h in others:
        X1 += games[h]["X"]; YS1 += games[h]["ys"]; YI1 += games[h]["yi"]
    s = fit(X1, YS1).predict_proba(np.array(games[g]["X"]))[:, 1]
    i = fit(X1, YI1).predict_proba(np.array(games[g]["X"]))[:, 1]
    ts = games[g]["t"]
    ctx = context_features([{"t": t} for t in ts], dict(zip(ts, s)), dict(zip(ts, i)))
    return [a + c for a, c in zip(games[g]["X"], ctx)]


def load_games(pairs):
    games = {}
    for a, b in pairs:
        X, ys = load(a, b)
        _, yi = load(a, b, in_point=True)
        ts = [q["t"] for q in sorted(json.load(open(a))["pops"], key=lambda q: q["t"])]
        games[a] = {"X": X, "ys": ys, "yi": yi, "t": ts}
    return games


if __name__ == "__main__":
    out, args = sys.argv[1], sys.argv[2:]
    games = load_games(list(zip(args[::2], args[1::2])))
    Z, YS, YI = [], [], []
    for g in games:
        Z += stage2_rows(games, g)
        YS += games[g]["ys"]; YI += games[g]["yi"]
    from pipeline.rallies import tree_model_proba
    for name, y in (("serve_ctx.json", YS), ("in_point_ctx.json", YI)):
        clf = fit(Z, y)
        model = export(clf)
        gap = np.max(np.abs(np.array(tree_model_proba(model, Z[:300])) - clf.predict_proba(np.array(Z[:300]))[:, 1]))
        assert gap < 1e-6, gap
        model["note"] = f"second look trained on {len(games)} games, {len(y)} sounds, {sum(y)} {'serves' if 'serve' in name else 'in a point'}"
        json.dump(model, open(os.path.join(out, name), "w"), separators=(",", ":"))
        print(model["note"], "saved")
