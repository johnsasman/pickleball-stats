"""Run the trained ball net over a stretch of video; write candidates in the cand2 format ({'t','c':[[x,y,area,score]]}).

Speed: frames are decoded in a background thread, each frame goes to the GPU once (the 3-frame stacks are built
there), stacks run in batches, and on a GPU the net runs in half precision.
The match pipeline asks ballnet.reader for the ball instead, which runs the net at most once on any frame.
"""
import gzip, json, queue, sys, threading, time
import cv2
import numpy as np, torch, torch.nn.functional as F
from ballnet.model import BallNet


class Detector:
    """The net plus the reading of its heatmaps. spots(stacks) -> per stack (candidates, best): the topk candidates
    [[x, y, 6, score], ...], strongest first, and the strongest one as (x, y, score) unrounded (None if no spot)."""

    def __init__(self, weights, y0, thr=0.3, topk=4, batch=None):
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.batch = batch or (2 if self.dev == 'cuda' else 1)  # full frames are big: ~1 GB of activations per frame in half precision
        self.y0, self.thr, self.topk = y0, thr, topk
        self.net = BallNet().to(self.dev)
        self.net.load_state_dict(torch.load(weights, map_location=self.dev))
        self.net.eval()

    def upload(self, f):
        return torch.from_numpy(f).to(self.dev).permute(2, 0, 1)  # uint8 CHW

    def spots(self, stacks):
        x = torch.stack([torch.cat(s, 0).float() for s in stacks])
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.dev == 'cuda'):
            hm = torch.sigmoid(self.net(x).float())[:, None]
        mx = F.max_pool2d(hm, 9, 1, 4)
        keep = (hm == mx) & (hm > self.thr)
        out = []
        for i in range(len(stacks)):
            pk = keep[i, 0].nonzero()
            if not len(pk):
                out.append(([], None))
                continue
            vals = hm[i, 0][pk[:, 0], pk[:, 1]]
            j = int(torch.argmax(vals))
            best = (int(pk[j, 1]), int(pk[j, 0]) + self.y0, float(vals[j]))
            order = torch.argsort(-vals)[:self.topk]
            pk, vals = pk[order].cpu().numpy(), vals[order].cpu().numpy()
            out.append(([[float(p[1]), float(p[0] + self.y0), 6, round(float(v), 3)] for p, v in zip(pk, vals)], best))
        return out


def frames(video, y0, t0=None, stop=None):
    """(time in seconds, picture below row y0) for each frame from t0 (default: the start), decoded in a background
    thread, until stop(time, how many came before) says so or the video ends."""
    q, quit_ = queue.Queue(maxsize=64), threading.Event()

    def put(item):
        while not quit_.is_set():
            try:
                q.put(item, timeout=0.5)
                return True
            except queue.Full:
                pass
        return False

    def reader():
        end = None
        try:
            cap = cv2.VideoCapture(video)
            if t0 is not None:
                cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
            n = 0
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                t = round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 4)
                if (stop and stop(t, n)) or not put((t, np.ascontiguousarray(f[y0:]))):
                    break
                n += 1
            cap.release()
        except Exception as e:  # hand it to the caller instead of leaving it waiting
            end = e
        put(end)

    threading.Thread(target=reader, daemon=True).start()
    try:
        while True:
            item = q.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        quit_.set()


def run(video, t0, t1, weights, out, thr=0.3, y0=180, topk=4, batch=None):
    det = Detector(weights, y0, thr, topk, batch)
    last, stacks, times, res = [], [], [], []
    T = time.time()

    def flush():
        res.extend({'t': t, 'c': c} for t, (c, _) in zip(times, det.spots(stacks) if stacks else []))
        stacks.clear(); times.clear()
        if out and len(res) % 1000 < det.batch:
            print(len(res), 'frames', round(time.time() - T), 's', flush=True)

    for t, f in frames(video, y0, t0, lambda t, n: t > t1):
        last = (last + [(t, det.upload(f))])[-3:]
        if len(last) < 3:
            continue
        stacks.append([x for _, x in last])
        times.append(last[1][0])
        if len(stacks) == det.batch:
            flush()
    flush()
    if out:
        with (gzip.open(out, 'wt') if out.endswith('.gz') else open(out, 'w')) as fo:
            json.dump(res, fo)
        print('done', len(res), 'frames in', round(time.time() - T), 's')
    return res


if __name__ == '__main__':
    v, a, b, w, o = sys.argv[1:6]
    run(v, float(a), float(b), w, o)
