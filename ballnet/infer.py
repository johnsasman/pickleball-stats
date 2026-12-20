"""Run the trained ball net over a stretch of video; write candidates in the cand2 format ({'t','c':[[x,y,area,score]]}).

Speed: frames are decoded in a background thread, each frame goes to the GPU once (the 3-frame stacks are built
there), stacks run in batches, and on a GPU the net runs in half precision.
"""
import cv2, gzip, json, queue, sys, threading, time
import numpy as np, torch, torch.nn.functional as F
from ballnet.model import BallNet


def _reader(video, t0, t1, y0, q):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 4)
        if t > t1:
            break
        q.put((t, np.ascontiguousarray(f[y0:])))
    q.put(None)


def run(video, t0, t1, weights, out, thr=0.3, y0=180, topk=4, batch=None):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    batch = batch or (2 if dev == 'cuda' else 1)  # full frames are big: ~1 GB of activations per frame in half precision
    net = BallNet().to(dev)
    net.load_state_dict(torch.load(weights, map_location=dev))
    net.eval()
    q = queue.Queue(maxsize=64)
    threading.Thread(target=_reader, args=(video, t0, t1, y0, q), daemon=True).start()
    frames, times, stacks, stimes, res = [], [], [], [], []
    T = time.time()

    def flush():
        if not stacks:
            return
        x = torch.stack(stacks)
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dev == 'cuda'):
            hm = torch.sigmoid(net(x).float())[:, None]
        mx = F.max_pool2d(hm, 9, 1, 4)
        keep = (hm == mx) & (hm > thr)
        for i in range(len(stacks)):
            pk = keep[i, 0].nonzero()
            vals = hm[i, 0][pk[:, 0], pk[:, 1]] if len(pk) else torch.zeros(0, device=hm.device)
            order = torch.argsort(-vals)[:topk]
            pk, vals = pk[order].cpu().numpy(), vals[order].cpu().numpy()
            res.append({'t': stimes[i], 'c': [[float(p[1]), float(p[0] + y0), 6, round(float(v), 3)] for p, v in zip(pk, vals)]})
        stacks.clear(); stimes.clear()
        if out and len(res) % 1000 < batch:
            print(len(res), 'frames', round(time.time() - T), 's', flush=True)

    while True:
        item = q.get()
        if item is None:
            break
        t, f = item
        frames = (frames + [torch.from_numpy(f).to(dev).permute(2, 0, 1)])[-3:]  # uint8 CHW, uploaded once
        times = (times + [t])[-3:]
        if len(frames) < 3:
            continue
        stacks.append(torch.cat(frames, 0).float())
        stimes.append(times[1])
        if len(stacks) == batch:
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
