"""Run the trained ball net over a stretch of video; write candidates in the cand2 format ({'t','c':[[x,y,area,score]]})."""
import cv2, json, sys, numpy as np, torch, torch.nn.functional as F, time
from ballnet.model import BallNet
def run(video, t0, t1, weights, out, thr=0.3, y0=180, step=1, topk=4):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = BallNet().to(dev); net.load_state_dict(torch.load(weights, map_location=dev)); net.eval()
    cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    buf, res, fi, T = [], [], 0, time.time()
    with torch.no_grad():
        while True:
            ok, f = cap.read()
            if not ok: break
            t = round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 4)
            if t > t1: break
            buf = (buf + [(t, f[y0:])])[-3:]
            fi += 1
            if len(buf) < 3 or fi % step: continue
            x = torch.from_numpy(np.concatenate([b[1] for b in buf], 2).transpose(2, 0, 1)[None].copy()).float().to(dev)
            hm = torch.sigmoid(net(x))[None]
            mx = F.max_pool2d(hm, 9, 1, 4)
            pk = ((hm == mx) & (hm > thr))[0, 0].nonzero().cpu().numpy()
            vals = hm[0, 0][pk[:, 0], pk[:, 1]].cpu().numpy() if len(pk) else []
            order = np.argsort(-np.asarray(vals))[:topk]
            res.append({'t': buf[1][0], 'c': [[float(pk[i, 1]), float(pk[i, 0] + y0), 6, round(float(vals[i]), 3)] for i in order]})
            if len(res) % 500 == 0: print(len(res), 'frames', round(time.time() - T), 's', flush=True)
    import gzip
    with (gzip.open(out, 'wt') if out.endswith('.gz') else open(out, 'w')) as f:
        json.dump(res, f)
if __name__ == '__main__':
    v, a, b, w, o = sys.argv[1:6]
    run(v, float(a), float(b), w, o, step=int(sys.argv[6]) if len(sys.argv) > 6 else 1)
