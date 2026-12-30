"""Train the visual timeline and the serve / in-point checks that read it (Dec 26 2026).

usage: python tools/train_timeline.py OUTDIR VIS1.json.gz POPS1.json KEY1.json [VIS2.json.gz POPS2.json KEY2.json ...]
  VIS  = a game's whole-video readings: {"H": court map, "pose": [per 0.1 s, as timeline.pose_scan],
         "ball": [[ms, [x, y, score x100]], ...] on every frame, as the lab's full scans} (the timeline uses every 3rd
         frame, as BallReader.every(3) reads it; the readings at each sound use every frame, as sight.annotate reads them)
  POPS, KEY = as tools/train_serve_check.py (a match's saved sounds with their poses; John's serve/end marks)
Writes models/timeline.json (is a point on, per 0.1 s; marked from 0.1 s before each serve mark to its end mark),
serve_vis.json, in_point_vis.json (first look with the visual inputs) and serve_ctx_vis.json, in_point_ctx_vis.json
(second look). Every game's visual inputs come from a timeline model that did not see that game, so the checks
learn how far to trust it on a new game. Needs scikit-learn (training only).
"""
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from pipeline import timeline as TL  # noqa: E402
from pipeline.rallies import sound_features, tree_model_proba  # noqa: E402
from pipeline.serve import pose_features  # noqa: E402
from tools.train_end_trim import export  # noqa: E402
from tools.train_second_look import fit, stage2_rows  # noqa: E402

TL_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=0)


def tl_fit(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(**TL_PARAMS).fit(X, y)


def game(vis_path, pops_path, key_path):
    d = json.load(gzip.open(vis_path, "rt") if vis_path.endswith(".gz") else open(vis_path))
    ball = d["ball"][::TL.BALL_STRIDE]
    pops = sorted(json.load(open(pops_path))["pops"], key=lambda q: q["t"])
    marks = json.load(open(key_path))["marks"]
    S = [m["t"] for m in marks if m["kind"] == "serve"]
    E = [m["t"] for m in marks if m["kind"] == "end"]
    XF = TL.frame_features(TL.series(d["H"], d["pose"], ball), pops)
    t = np.arange(len(XF)) * TL.DT
    y = np.zeros(len(XF), int)
    for s, e in zip(S, E):
        y[(t >= s - 0.1) & (t <= e)] = 1
    keep = (t >= S[0] - 20) & (t <= E[-1] + 5)  # only the stretch John marked
    X1 = [a + pose_features(q.get("pose")) for a, q in zip(sound_features(pops), pops)]
    ys = [int(any(abs(q["t"] - 0.06 - s) < 0.25 for s in S)) for q in pops]
    yi = [int(any(s - 0.15 <= q["t"] - 0.06 <= e + 0.1 for s, e in zip(S, E))) for q in pops]
    return {"XF": XF, "yF": y, "keep": keep, "ball": d["ball"], "pops": pops, "X1": X1, "ys": ys, "yi": yi, "t": [q["t"] for q in pops]}


def check(model, clf, X):
    gap = np.max(np.abs(np.array(tree_model_proba(model, X[:300])) - clf.predict_proba(np.array(X[:300]))[:, 1]))
    assert gap < 1e-6, gap


if __name__ == "__main__":
    out, args = sys.argv[1], sys.argv[2:]
    G = [game(*args[i:i + 3]) for i in range(0, len(args), 3)]
    rows = lambda gs: (np.vstack([g["XF"][g["keep"]] for g in gs]), np.concatenate([g["yF"][g["keep"]] for g in gs]))  # noqa: E731
    X, y = rows(G)
    clf = tl_fit(X, y)
    model = export(clf)
    check(model, clf, X.tolist())
    model["note"] = f"visual timeline trained on {len(G)} games, {len(y)} steps of 0.1 s, {int(y.sum())} in a point"
    json.dump(model, open(os.path.join(out, "timeline.json"), "w"), separators=(",", ":"))
    print(model["note"], flush=True)
    games = {}
    for k, g in enumerate(G):  # visual inputs from a timeline that never saw this game
        c = tl_fit(*rows([h for j, h in enumerate(G) if j != k]))
        p = c.predict_proba(g["XF"])[:, 1]
        TL.sound_inputs(g["pops"], p, g["ball"])  # every frame near the sounds
        games[k] = {"X": [a + q["vis"] for a, q in zip(g["X1"], g["pops"])], "ys": g["ys"], "yi": g["yi"], "t": g["t"]}
        print("game", k + 1, "visual inputs done", flush=True)
    Xa = sum((games[k]["X"] for k in games), [])
    for name, key in (("serve_vis.json", "ys"), ("in_point_vis.json", "yi")):
        ya = sum((games[k][key] for k in games), [])
        c = fit(Xa, ya)
        m = export(c)
        check(m, c, Xa)
        m["vis"] = True
        m["note"] = f"first look with the visual timeline, {len(games)} games, {len(ya)} sounds, {sum(ya)} {'serves' if key == 'ys' else 'in a point'}"
        json.dump(m, open(os.path.join(out, name), "w"), separators=(",", ":"))
        print(m["note"], flush=True)
    Z, YS, YI = [], [], []
    for k in games:
        Z += stage2_rows(games, k)
        YS += games[k]["ys"]
        YI += games[k]["yi"]
    for name, ya in (("serve_ctx_vis.json", YS), ("in_point_ctx_vis.json", YI)):
        c = fit(Z, ya)
        m = export(c)
        check(m, c, Z)
        m["vis"] = True
        m["note"] = f"second look with the visual timeline, {len(games)} games, {len(ya)} sounds"
        json.dump(m, open(os.path.join(out, name), "w"), separators=(",", ":"))
        print(m["note"], flush=True)
