"""Fine-tune the ball net on hand labels from the Tap the Ball page (label-ball.html) and measure it honestly.

Labels: {"video", "labels": [{t, x, y} | {t, none: true} | {t, skip: true}]} in full-resolution pixels; t is the frame's
presentation time. A frame is the middle of a 3-frame stack, as in training and inference.

python -m ballnet.finetune --base ballnet.pt --out new.pt --game IMG_4789.MOV:labels4789.json --game ...
Each game is held out once (train on the others, score on it), then a final model trains on all of them.
"""
import argparse, bisect, json, random, time
import cv2, numpy as np, torch, torch.nn.functional as F
from ballnet.model import BallNet, loss_fn
from ballnet.dataset import ball_px

S = 96


def load_labels(path):
    d = json.load(open(path))
    return {round(l["t"], 3): (l["x"], l["y"]) if "x" in l else None for l in d["labels"] if not l.get("skip")}


def heat(stack_hw, nets, dev):
    """Candidates [(x, y, score)] per net for one full 3-frame stack (H, W, 9 uint8)."""
    x = torch.from_numpy(stack_hw).to(dev).permute(2, 0, 1)[None].float()
    out = {}
    for name, net in nets.items():
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
            hm = torch.sigmoid(net(x).float())[:, None]
        mx = F.max_pool2d(hm, 9, 1, 4)
        pk = ((hm == mx) & (hm > 0.1))[0, 0].nonzero()
        vals = hm[0, 0][pk[:, 0], pk[:, 1]] if len(pk) else torch.zeros(0, device=dev)
        o = torch.argsort(-vals)[:6]
        out[name] = [(float(p[1]), float(p[0]), float(v)) for p, v in zip(pk[o].cpu().numpy(), vals[o].cpu().numpy())]
    return out


def scan(video, labels, nets, dev, collect=False, seed=0):
    """Decode the video once; at each labeled frame run the nets on the full stack. Returns per-label candidates and,
    with collect, training crops (positives jittered, hard negatives at the base net's wrong candidates, random)."""
    rnd = random.Random(seed)
    lt = sorted(labels)
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, lt[0] - 0.2) * 1000)
    buf, res, X, Y = [], [], [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > lt[-1] + 0.2:
            break
        buf = (buf + [(t, f)])[-3:]
        if len(buf) < 3:
            continue
        tm = buf[1][0]
        j = bisect.bisect_left(lt, tm - 0.0085)
        if not (j < len(lt) and abs(lt[j] - tm) <= 0.0085):
            continue
        lab = labels[lt[j]]
        stack = np.concatenate([b[1] for b in buf], axis=2)
        c = heat(stack, nets, dev)
        res.append({"t": lt[j], "lab": lab, "c": c})
        if collect:
            H, W = stack.shape[:2]
            jobs = []
            if lab:
                jobs += [(lab[0] + rnd.uniform(-36, 36), lab[1] + rnd.uniform(-36, 36)) for _ in range(6)]
            base = next(iter(c.values()))
            jobs += [(x + rnd.uniform(-12, 12), y + rnd.uniform(-12, 12)) for x, y, s in base
                     if not lab or np.hypot(x - lab[0], y - lab[1]) > 25][:4]
            jobs += [(rnd.uniform(48, W - 48), rnd.uniform(48, H - 48)) for _ in range(3)]
            for cx, cy in jobs:
                x0 = int(min(max(0, round(cx - S / 2)), W - S)); y0 = int(min(max(0, round(cy - S / 2)), H - S))
                hm = np.zeros((S, S), np.float32)
                if lab and 0 <= lab[0] - x0 < S and 0 <= lab[1] - y0 < S:
                    sg = max(1.5, ball_px(lab[1]) / 4); yy, xx = np.mgrid[0:S, 0:S]
                    hm = np.exp(-((xx - (lab[0] - x0)) ** 2 + (yy - (lab[1] - y0)) ** 2) / (2 * sg * sg)).astype(np.float32)
                X.append(stack[y0:y0 + S, x0:x0 + S].transpose(2, 0, 1).copy()); Y.append((hm * 255).astype(np.uint8))
    return res, X, Y


def score(res, name, y_min=0):
    """Ball frames: top candidate on the ball / ball among the top 4; empty frames: top candidate above 0.5."""
    out = {"ball": 0, "top1": 0, "top4": 0, "far": 0, "far_top1": 0, "empty": 0, "false": 0}
    for r in res:
        c = [k for k in r["c"][name] if k[1] >= y_min and k[2] > 0.3]
        if r["lab"]:
            bx, by = r["lab"]
            rad = max(10.0, ball_px(by) * 1.2)
            hit = [np.hypot(x - bx, y - by) <= rad for x, y, s in c[:4]]
            out["ball"] += 1; out["top1"] += bool(hit[:1] and hit[0]); out["top4"] += any(hit)
            if by < 400:
                out["far"] += 1; out["far_top1"] += bool(hit[:1] and hit[0])
        else:
            out["empty"] += 1; out["false"] += bool(c and c[0][2] > 0.5)
    return out


def train(X, Y, base, dev, epochs=12, bs=48, lr=6e-4, seed=0):
    random.seed(seed); torch.manual_seed(seed)
    X = torch.from_numpy(np.stack(X)); Y = torch.from_numpy(np.stack(Y)).float() / 255
    net = BallNet().to(dev); net.load_state_dict(torch.load(base, map_location=dev)); net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n = len(X); steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for ep in range(epochs):
        idx = torch.randperm(n); tot = 0.0
        for i in range(0, n, bs):
            b = idx[i:i + bs]; x = X[b].float().to(dev); y = Y[b].to(dev)
            if random.random() < 0.5:
                x = x.flip(-1); y = y.flip(-1)
            x = (x * torch.empty(len(b), 1, 1, 1, device=dev).uniform_(0.75, 1.25)).clamp(0, 255)
            l = loss_fn(net(x), y); opt.zero_grad(); l.backward(); opt.step(); sched.step(); tot += l.item() * len(b)
        print(f"  epoch {ep + 1}: loss {tot / n:.3f}", flush=True)
    net.eval()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--game", action="append", required=True, help="video:labels.json")
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base = BallNet().to(dev); base.load_state_dict(torch.load(a.base, map_location=dev)); base.eval()
    games = [g.rsplit(":", 1) for g in a.game]
    data = {}
    T = time.time()
    for v, lp in games:
        labels = load_labels(lp)
        res, X, Y = scan(v, labels, {"old": base}, dev, collect=True)
        data[v] = (labels, X, Y)
        print(v.split("/")[-1], "labeled frames found", len(res), "of", len(labels), "crops", len(X),
              "| old, whole picture:", score(res, "old"), "| old, as run now (top 180 px cut):", score(res, "old", 180),
              f"({time.time() - T:.0f}s)", flush=True)
    summary = {}
    if len(games) > 1:
        for v, _ in games:
            Xs = [x for w, (_, X, _) in data.items() if w != v for x in X]
            Ys = [y for w, (_, _, Y) in data.items() if w != v for y in Y]
            print("train without", v.split("/")[-1], len(Xs), "crops", flush=True)
            net = train(Xs, Ys, a.base, dev, a.epochs)
            res, _, _ = scan(v, data[v][0], {"old": base, "new": net}, dev)
            summary[v.split("/")[-1]] = {"old": score(res, "old"), "new": score(res, "new")}
            print("HELD OUT", v.split("/")[-1], summary[v.split("/")[-1]], f"({time.time() - T:.0f}s)", flush=True)
    net = train([x for _, X, _ in data.values() for x in X], [y for _, _, Y in data.values() for y in Y], a.base, dev, a.epochs)
    torch.save(net.state_dict(), a.out)
    print("SUMMARY", json.dumps(summary), "saved", a.out, f"({time.time() - T:.0f}s)")


if __name__ == "__main__":
    main()
