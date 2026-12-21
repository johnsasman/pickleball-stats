"""Find the four players in the video and work out who hit each shot, with which wing, from which side.

Uses a pose model (YOLO pose from the ultralytics package) on a few frames around each paddle pop.
Players are placed in court slots (team A is nearest the camera; left/right from each team's own view).
The scoring turns slots into names, since the rules say who stands where at every serve.

The geometry helpers below take plain keypoint arrays, so they can be tested without a model or a video.
Keypoints follow the COCO order: 5/6 shoulders, 9/10 wrists, 11/12 hips, 15/16 ankles (left/right of the person).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .colors import assign_players, rgb_to_lab

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP, L_ANK, R_ANK = 5, 6, 9, 10, 11, 12, 15, 16
KP_MIN = 0.3  # keypoint confidence below this is treated as missing


@dataclass
class VisionParams:
    model: str = "yolo11m-pose.pt"
    imgsz: int = 1920            # full 1080p width: from a fence behind the baseline the far players are ~100 px tall
    det_conf: float = 0.25
    before_sec: float = 0.15     # frames used to measure the swing: pop-0.15 s and pop+0.08 s
    after_sec: float = 0.08
    serve_look_sec: float = 0.4  # positions for the serve are read this long before the serve pop
    min_height_frac: float = 0.04  # ignore people shorter than this fraction of the frame height
    activity_fps: float = 4.0      # frames per second sampled for the rally-activity timeline
    activity_imgsz: int = 960
    court_samples: int = 15        # frames whose median makes the empty-court picture for snapping the corners


# ---------- geometry (pure functions) ----------

L_KNEE, R_KNEE = 13, 14


def _angle(a, b, c) -> float:
    v1, v2 = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1))))


def ready_stance(kp) -> bool:
    """Knees bent and feet wide: how players stand while the ball is in play (not walking or waiting)."""
    bends = [_angle(kp[h, :2], kp[k, :2], kp[a, :2]) for h, k, a in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK))
             if min(kp[h, 2], kp[k, 2], kp[a, 2]) > 0.4]
    if not bends or min(kp[L_ANK, 2], kp[R_ANK, 2], kp[L_HIP, 2], kp[R_HIP, 2]) <= 0.4:
        return False
    width = abs(kp[L_ANK, 0] - kp[R_ANK, 0]) / (abs(kp[L_HIP, 0] - kp[R_HIP, 0]) + 1e-6)
    return float(np.mean(bends)) < 160 and width > 1.6


def ready_count(people: list[dict], frame_h: float, min_frac: float = 0.06) -> int:
    """How many of the four biggest people are in a ready stance."""
    top = sorted(people, key=lambda q: -q["height"])[:4]
    return sum(1 for q in top if q["height"] >= min_frac * frame_h and ready_stance(q["kp"]))


def _pt(kp, i):
    return None if kp[i, 2] < KP_MIN else kp[i, :2]


def foot_point(kp, box) -> tuple[float, float]:
    ank = [kp[i, :2] for i in (L_ANK, R_ANK) if kp[i, 2] >= KP_MIN]
    if ank:
        a = np.mean(ank, axis=0)
        return float(a[0]), float(a[1])
    return float((box[0] + box[2]) / 2), float(box[3])


def wing_of(kp, wrist: int) -> str | None:
    """Forehand if the hitting wrist is on its own shoulder's side of the body's midline, backhand if it crossed.

    This does not need handedness or which way the player faces, only the pose model's left/right labels.
    """
    sh_l, sh_r, w = _pt(kp, L_SH), _pt(kp, R_SH), _pt(kp, wrist)
    if sh_l is None or sh_r is None or w is None:
        return None
    mid = (sh_l[0] + sh_r[0]) / 2
    own = sh_l if wrist == L_WR else sh_r
    width = abs(sh_l[0] - sh_r[0])
    if width < 2:  # side-on to the camera: can't tell
        return None
    return "forehand" if (w[0] - mid) * (own[0] - mid) > 0 else "backhand"


def court_side(team: str, x_self: float, x_partner: float | None, near_team: str = "A") -> str | None:
    """Left/right half from the player's own view facing the net.

    The near team has its back to the camera, so its right is image-right. The far team faces the camera,
    so its right is image-left. We compare with the partner's position, which is robust to camera framing.
    """
    if x_partner is None or abs(x_self - x_partner) < 1:
        return None
    image_right = x_self > x_partner
    return ("right" if image_right else "left") if team == near_team else ("left" if image_right else "right")


def wrist_motion(kp0, kp1, height: float) -> tuple[float, int | None]:
    """Fastest wrist movement between two frames, in body heights. Returns (speed, wrist index)."""
    best, which = 0.0, None
    for w in (L_WR, R_WR):
        if kp0[w, 2] >= KP_MIN and kp1[w, 2] >= KP_MIN:
            d = float(np.linalg.norm(kp1[w, :2] - kp0[w, :2])) / max(height, 1.0)
            if d > best:
                best, which = d, w
    return best, which


def serving_team_from_depth(players: dict, teams: dict, near_team: str = "A") -> tuple[str | None, float]:
    """At the serve, both servers stand back while the receiving partner stands at the kitchen line.

    So the receiving team has the bigger front-to-back gap between its two players. Gaps are divided by
    body height so the far side (smaller in the image) is comparable.
    """
    gaps = {}
    for t, pids in teams.items():
        ps = [players.get(p) for p in pids]
        if any(p is None for p in ps):
            continue
        h = np.mean([p["height"] for p in ps])
        gaps[t] = abs(ps[0]["foot"][1] - ps[1]["foot"][1]) / max(h, 1.0)
    if len(gaps) < 2:
        return None, 0.0
    a, b = gaps["A"], gaps["B"]
    receiving = "A" if a > b else "B"
    diff = abs(a - b)
    conf = float(np.clip(0.5 + diff, 0.5, 0.97))
    return ("B" if receiving == "A" else "A"), round(conf, 2)


def legs_lab(frame_rgb: np.ndarray, kp) -> np.ndarray | None:
    """Median color between the hips and knees (shorts, skirt or leggings)."""
    pts = [_pt(kp, i) for i in (L_HIP, R_HIP, 13, 14)]
    if any(p is None for p in pts):
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys))
    crop = frame_rgb[max(0, y0):max(0, y1), max(0, x0):max(0, x1 + 1)]
    if crop.size < 12:
        return None
    return rgb_to_lab(np.median(crop.reshape(-1, 3), axis=0))


def serving_team_from_slots(slots: dict) -> tuple[str | None, float]:
    if len(slots) < 4:
        return None, 0.0
    return serving_team_from_depth(slots, {"A": ["A:right", "A:left"], "B": ["B:right", "B:left"]})


def torso_lab(frame_rgb: np.ndarray, kp) -> np.ndarray | None:
    pts = [_pt(kp, i) for i in (L_SH, R_SH, L_HIP, R_HIP)]
    if any(p is None for p in pts):
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1 = int(min(xs)), int(max(xs))
    y0, y1 = int(min(ys)), int(max(ys))
    # inner part of the torso box, away from arms and background
    dx, dy = (x1 - x0) // 5, (y1 - y0) // 6
    crop = frame_rgb[max(0, y0 + dy):max(0, y1 - dy), max(0, x0 + dx):max(0, x1 - dx)]
    if crop.size < 12:
        return None
    return rgb_to_lab(np.median(crop.reshape(-1, 3), axis=0))


def identify(people: list[dict], shirts: dict, teams: dict, near_team: str = "A") -> dict:
    """{player_id: person} for the people that match a shirt. Each person gets 'idConf'."""
    cands = [p for p in people if p.get("lab") is not None]
    match = assign_players([p["lab"] for p in cands], shirts)
    out = {}
    for i, (pid, conf) in match.items():
        person = dict(cands[i])
        person["idConf"] = conf
        out[pid] = person
    # Sanity check: the near team's feet should be lower in the image than the far team's.
    far = "B" if near_team == "A" else "A"
    ny = [out[p]["foot"][1] for p in teams[near_team] if p in out]
    fy = [out[p]["foot"][1] for p in teams[far] if p in out]
    if ny and fy and min(ny) < max(fy):
        for p in out.values():
            p["idConf"] = round(p["idConf"] * 0.5, 2)
    return out


def split_teams(people: list[dict], near_team: str = "A") -> dict:
    """Assign the four players to court slots without knowing who is who.

    Takes the four biggest people (the players are usually the largest figures in a fixed baseline view),
    puts the two lowest in the image on the near team, and splits each team into left/right by image x.
    Returns {"A:right": person, "A:left": ..., "B:right": ..., "B:left": ...}. The scoring later turns
    slots into names, because the rules say who stands on which side at every serve.
    """
    big = sorted(people, key=lambda p: -p["height"])[:4]
    if len(big) < 4:
        return {}
    by_y = sorted(big, key=lambda p: -p["foot"][1])
    far = "B" if near_team == "A" else "A"
    out = {}
    for team, pair in ((near_team, by_y[:2]), (far, by_y[2:])):
        a, b = pair
        sa = court_side(team, a["foot"][0], b["foot"][0], near_team)
        if sa is None:
            continue
        out[f"{team}:{sa}"] = a
        out[f"{team}:{'left' if sa == 'right' else 'right'}"] = b
    return out


def split_teams_court(people: list[dict], near_team: str = "A") -> dict:
    """Court slots from where people stand on the mapped court (people carry 'court' from court.place).

    Only people on our court count (neighbouring courts and spectators drop out), and a team with one player
    out of the picture still gets its other player. With two players on a team, left/right comes from who is
    left of whom; with one, from which half of the court they stand in.
    """
    from .court import NET_Y, WIDTH, on_court
    far = "B" if near_team == "A" else "A"
    teams = {near_team: [], far: []}
    for p in people:
        pos = p.get("court")
        if pos and on_court(pos):
            teams[near_team if pos["y"] < NET_Y else far].append(p)
    out = {}
    for team, ps in teams.items():
        # more than two: keep the two nearest the middle of the court, by size as a tie-break
        ps = sorted(ps, key=lambda q: (abs(q["court"]["x"] - WIDTH / 2) > WIDTH / 2 + 1, -q["height"]))[:2]
        if len(ps) == 2:
            a, b = ps
            ra = a["court"]["x"] > b["court"]["x"]  # a is further toward the near-right sideline
            right_a = ra if team == near_team else not ra  # the far team faces the camera
            out[f"{team}:{'right' if right_a else 'left'}"] = a
            out[f"{team}:{'left' if right_a else 'right'}"] = b
        elif len(ps) == 1:
            a = ps[0]
            ra = a["court"]["x"] > WIDTH / 2
            out[f"{team}:{'right' if (ra if team == near_team else not ra) else 'left'}"] = a
    return out


def serving_team_from_court(slots: dict, near_team: str = "A") -> tuple[str | None, float]:
    """At the serve the serving pair both stand back; the receiving pair has one player up at the kitchen.

    Uses feet on the court, so it works with a near player out of the picture (they're behind the baseline,
    which is where the cut-off happens).
    """
    from .court import LENGTH
    far = "B" if near_team == "A" else "A"
    gaps = {}
    for team in (near_team, far):
        ps = [slots.get(f"{team}:right"), slots.get(f"{team}:left")]
        known = [p for p in ps if p is not None]
        depth = lambda p: p["court"]["y"] if team == near_team else LENGTH - p["court"]["y"]  # feet in front of own baseline
        if len(known) == 2 and not any(p["court"]["cut"] for p in known):
            gaps[team] = abs(depth(known[0]) - depth(known[1]))
        elif team == near_team and len(known) >= 1:
            up = [p for p in known if not p["court"]["cut"]]
            if up:  # the missing or cut-off partner is behind the baseline
                gaps[team] = max(depth(p) for p in up)
    if len(gaps) == 2:
        a, b = gaps[near_team], gaps[far]
        receiving = near_team if a > b else far
        conf = float(np.clip(0.5 + abs(a - b) / 15.0, 0.5, 0.95))
    elif len(gaps) == 1:
        (team, g), = gaps.items()
        if g >= 8:
            receiving, conf = team, 0.7
        elif g <= 4:
            receiving, conf = (far if team == near_team else near_team), 0.65
        else:
            return None, 0.0
    else:
        return None, 0.0
    return (far if receiving == near_team else near_team), round(conf, 2)


# ---------- video + model ----------

class VideoAnalyzer:
    def __init__(self, video_path: str, shirts: dict | None = None, teams: dict | None = None, params: VisionParams | None = None, model=None,
                 court: dict | None = None, activity_path: str | None = None):
        import cv2  # imported here so the pure helpers work without OpenCV
        self.cv2 = cv2
        self.p = params or VisionParams()
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video {video_path}")
        self.shirts, self.teams = shirts, teams
        if model is None:
            from ultralytics import YOLO
            model = YOLO(self.p.model)
        self.model = model
        self._cache: dict[float, dict] = {}
        self.activity_path = activity_path or video_path
        self.court, self.H, self.court_report = court, None, None
        if court:
            self._init_court()

    def _init_court(self):
        """Court map from the setup's tapped corners, snapped onto the painted lines of the empty court."""
        from .court import corners_px, homography, refine
        cv2 = self.cv2
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        c = corners_px(self.court, w, h)
        if not c:
            return
        report = {"tapped": {k: [round(v[0], 1), round(v[1], 1)] for k, v in c.items()}}
        try:
            dur = n / fps if n else 0
            frames = [self.frame_at(dur * (i + 0.5) / self.p.court_samples) for i in range(self.p.court_samples)] if dur else []
            frames = [f for f in frames if f is not None]
            if len(frames) >= 5:
                bg = np.median(np.stack(frames), axis=0).astype(np.uint8)
                c, rep = refine(bg, c)
                report.update(rep)
        except Exception as e:  # snapping is a refinement: the taps alone still work
            report["refineError"] = f"{e.__class__.__name__}: {e}"
        self.court_report = report
        # Corners that don't sit on painted lines (a different court, a moved phone, corners reused from another
        # match) would pick the wrong people: better to fall back to picking by size.
        if report.get("linesFound") is not None and (len(report.get("moved") or {}) < 4 or report.get("innerLines", 0) < 0.75):
            report["rejected"] = "the corners don't line up with the court lines in this video"
            return
        if "linesFound" not in report and (self.court or {}).get("from") == "previous":
            report["rejected"] = "corners reused from another match could not be checked against this video"
            return
        report["used"] = {k: [round(v[0], 1), round(v[1], 1)] for k, v in c.items()}
        self.H = homography(c)

    def frame_at(self, t: float):
        self.cap.set(self.cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
        ok, frame = self.cap.read()
        return frame if ok else None

    def people(self, frame) -> list[dict]:
        res = self.model(frame, imgsz=self.p.imgsz, conf=self.p.det_conf, verbose=False)[0]
        if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
            return []
        boxes = res.boxes.xyxy.cpu().numpy()
        kxy = res.keypoints.xy.cpu().numpy()
        kc = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(kxy.shape[:2])
        rgb = frame[:, :, ::-1]
        H = frame.shape[0]
        out = []
        for b, xy, c in zip(boxes, kxy, kc):
            h = float(b[3] - b[1])
            if h < self.p.min_height_frac * H:
                continue
            kp = np.concatenate([xy, c[:, None]], axis=1)
            torso, legs = torso_lab(rgb, kp), legs_lab(rgb, kp)
            look = None if torso is None or legs is None else [round(float(v), 1) for v in (*torso, *legs)]
            person = {"box": b.tolist(), "kp": kp, "height": h, "foot": foot_point(kp, b), "lab": torso, "look": look}
            if self.H is not None:
                from .court import place
                person["court"] = place(self.H, b, H)
            out.append(person)
        return out

    def activity(self, progress=None) -> list[list[float]]:
        """[[t, ready players]] sampled through the whole video, for telling rallies from the time between them."""
        cap = self.cv2.VideoCapture(self.activity_path)
        fps = cap.get(self.cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(self.cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, round(fps / self.p.activity_fps))
        out, i = [], 0
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    res = self.model(frame, imgsz=self.p.activity_imgsz, conf=self.p.det_conf, verbose=False)[0]
                    people = []
                    if res.keypoints is not None and res.boxes is not None and len(res.boxes):
                        kc = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else None
                        for b, xy, c in zip(res.boxes.xyxy.cpu().numpy(), res.keypoints.xy.cpu().numpy(), kc if kc is not None else [None] * len(res.boxes)):
                            c = np.ones(len(xy)) if c is None else c
                            people.append({"height": float(b[3] - b[1]), "kp": np.concatenate([xy, c[:, None]], axis=1)})
                    out.append([round(i / fps, 2), ready_count(people, frame.shape[0])])
                if progress and n and (i // step) % 600 == 0:
                    progress(i / n)
            i += 1
        cap.release()
        return out

    def slots_at(self, t: float) -> dict:
        key = round(t, 2)
        if key not in self._cache:
            frame = self.frame_at(t)
            split = split_teams_court if self.H is not None else split_teams
            self._cache[key] = {} if frame is None else split(self.people(frame))
            if frame is not None:
                self._h = frame.shape[0]
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def analyze_pop(self, t: float) -> dict:
        s0, s1 = self.slots_at(t - self.p.before_sec), self.slots_at(t + self.p.after_sec)
        speeds, wings = {}, {}
        for slot in set(s0) & set(s1):
            h = (s0[slot]["height"] + s1[slot]["height"]) / 2
            v, w = wrist_motion(s0[slot]["kp"], s1[slot]["kp"], h)
            speeds[slot] = round(v, 3)
            if w is not None:
                wings[slot] = wing_of(s1[slot]["kp"], w) or wing_of(s0[slot]["kp"], w)
        looks = {slot: p["look"] for slot, p in (s1 or s0).items() if p.get("look")}
        h = getattr(self, "_h", None) or 1
        # how far down the picture each player stands (not for a player cut off at the bottom: their feet aren't seen)
        feet = {slot: round(p["foot"][1] / h, 4) for slot, p in (s1 or s0).items() if not (p.get("court") or {}).get("cut")}
        out = {"t": t, "speeds": speeds, "wings": wings, "seen": len(s1 or s0), "looks": looks, "feet": feet}
        if self.H is not None:
            out["court"] = {slot: [p["court"]["x"], p["court"]["y"]] + (["cut"] if p["court"]["cut"] else []) for slot, p in (s1 or s0).items()}
        return out

    def analyze_rally(self, rally: dict) -> dict:
        pops = rally["pops"]
        before = self.slots_at(pops[0]["t"] - self.p.serve_look_sec)
        team, tconf = serving_team_from_court(before) if self.H is not None else serving_team_from_slots(before)
        shots = [self.analyze_pop(p["t"]) for p in pops]
        server_side = None
        if team:
            sp = {k: v for k, v in shots[0]["speeds"].items() if k.startswith(team + ":")}
            if sp:
                server_side = max(sp, key=sp.get).split(":")[1]
        look = {slot: p["look"] for slot, p in before.items() if p.get("look")}
        # From behind the near baseline one near player is often cut off at the bottom when the serve is set up, so a
        # team's two looks are missing at serve time. Take them from the serve, return or third shot instead (both
        # partners usually in view by then). Slightly less sure: a stacking team may have switched sides already.
        look_from = {}
        for tm in "AB":
            if f"{tm}:right" in look and f"{tm}:left" in look:
                continue
            for k, sh in enumerate(shots[:3]):
                ls = sh.get("looks") or {}
                if f"{tm}:right" in ls and f"{tm}:left" in ls:
                    look[f"{tm}:right"], look[f"{tm}:left"] = ls[f"{tm}:right"], ls[f"{tm}:left"]
                    look_from[tm] = k + 1
                    break
        out = {"servingTeam": team, "servingTeamConf": tconf, "serverSide": server_side, "shots": shots, "seen": len(before), "look": look}
        if look_from:
            out["lookFrom"] = look_from  # team -> shot number the looks came from (absent = before the serve)
        return out


def params_dict(p: VisionParams) -> dict:
    return asdict(p)
