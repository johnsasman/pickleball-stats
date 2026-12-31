"""Stray last sounds: a rally's last "hit" that is really a yell or a sound from another court.

A stray sound at the end of a rally makes the wrong team look like it hit last, so the point goes the wrong way. Two
signs, from the sound itself and from the ball (John's notes, Dec 30):
  - a yell fades slowly: its level drops less than DECAY_DB in the 26 ms after its peak (paddle hits drop 8 dB or more);
  - a sound from another court is dull (little sound at 10-16 kHz for its loudness) AND our ball does not react to it
    (the ball's next change of direction comes more than LAG s later).
Only a rally's last sound is checked, and only in rallies of 3 or more sounds, so a serve and its return are never touched.

The readings need the full-rate sound (10-16 kHz), so they are read from a 44.1 kHz copy of the audio, not the 22 kHz
copy the rest of the pipeline uses. Settings were chosen on the 8 marked games: any decay cut from 3 to 5 dB and any
dullness cut from -18 to -26 dB drop the same sounds; a ball lag cut of 0.3 s sits between 0.2 (one more) and 0.4 (one less).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import stft

DECAY_DB = 5.0   # a yell: level drops less than this in the 26 ms after its peak
DULL_DB = -22.0  # 10-16 kHz band level minus loudness below this = dull
LAG = 0.3        # s from the sound to the ball's next turn; longer = the ball did not react
MIN_SOUNDS = 3   # check only rallies with at least this many sounds
MATCH = 0.02     # s, a reading belongs to a sound this close
EDGES = [0, 300, 600, 1000, 1500, 2200, 3000, 4000, 5500, 7500, 10000, 16000]


def read(x: np.ndarray, sr: int) -> list[list[float]]:
    """Every sound (quiet ones too) with [t, loudness, decay, 10-16 kHz band level], from audio at 44.1 kHz."""
    from .audio import PopParams, detect_pops
    pp = PopParams()
    rows = []
    for p in detect_pops(x, sr, PopParams(**{**pp.__dict__, "rise_db": 6.0, "floor_db": -75.0})):
        i = int((p["t"] - 0.012) * sr)
        seg = x[max(0, i):i + int(0.08 * sr)].astype(float)
        if len(seg) < int(0.08 * sr):
            continue
        f, _, Z = stft(seg, sr, nperseg=512, noverlap=384)
        P = np.abs(Z) ** 2 + 1e-12
        env = 10 * np.log10(P[(f >= 1500) & (f < 6000)].sum(0))
        k = int(np.argmax(env))
        decay = float(env[k] - env[min(len(env) - 1, k + 3)])
        top = float(10 * np.log10(P[(f >= EDGES[-2]) & (f < EDGES[-1])].sum()))
        rows.append([p["t"], p["db"], round(decay, 1), round(top, 1)])
    return rows


def is_stray(q: dict, rows: list[list[float]]) -> bool:
    """True when the sound q (a pop with its ball 'lag') reads as a yell, or as a dull sound the ball ignored."""
    if not rows:
        return False
    r = min(rows, key=lambda r: abs(r[0] - q["t"]))
    if abs(r[0] - q["t"]) >= MATCH:
        return False  # a hit put back from the ball alone: no sound to judge
    _, db, decay, top = r
    lag = q.get("lag") or 0
    return decay < DECAY_DB or (top - db < DULL_DB and lag > LAG)


def drop_last(clips: list[dict], rows: list[list[float]], tail_sec: float) -> tuple[list[dict], list[float]]:
    """Drop each rally's last sound when it is stray. Returns (clips, times dropped)."""
    out, gone = [], []
    for c in clips:
        g = c["pops"]
        if len(g) >= MIN_SOUNDS and is_stray(g[-1], rows):
            gone.append(g[-1]["t"])
            c = {**c, "pops": g[:-1], "tEnd": round(g[-2]["t"] + tail_sec, 2)}
        out.append(c)
    return out, gone
