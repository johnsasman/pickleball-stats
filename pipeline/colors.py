"""Shirt colors: the named colors from the match setup screen, converted to Lab, and matching people to players."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

# Rough sRGB values for the color names the setup screen offers.
SHIRT_RGB = {
    "white": (235, 235, 235), "black": (30, 30, 30), "gray": (128, 128, 128), "red": (200, 35, 40),
    "orange": (240, 120, 30), "yellow": (240, 220, 50), "green": (40, 150, 60), "blue": (40, 100, 210),
    "navy": (25, 35, 80), "purple": (110, 50, 150), "pink": (240, 130, 180), "teal": (20, 150, 150),
}


def rgb_to_lab(rgb) -> np.ndarray:
    """sRGB (0-255, shape (..., 3)) to CIE Lab (D65)."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


SHIRT_LAB = {k: rgb_to_lab(v) for k, v in SHIRT_RGB.items()}


def color_distance(lab1, lab2) -> float:
    """Lab distance with lightness down-weighted: sun and shade change lightness far more than hue."""
    d = np.asarray(lab1, float) - np.asarray(lab2, float)
    return float(np.sqrt((0.5 * d[0]) ** 2 + d[1] ** 2 + d[2] ** 2))


def assign_players(person_labs: list, player_shirts: dict[str, str | None], max_cost: float = 60.0) -> dict[int, tuple[str, float]]:
    """Match detected people (by torso Lab color) to players (by shirt color name).

    Returns {person_index: (player_id, confidence)}. People with no good match are left out.
    Confidence compares the chosen match with the runner-up, so two similar shirts give a low number.
    """
    pids = [p for p, c in player_shirts.items() if c in SHIRT_LAB]
    if not pids or not person_labs:
        return {}
    cost = np.array([[color_distance(lab, SHIRT_LAB[player_shirts[p]]) for p in pids] for lab in person_labs])
    rows, cols = linear_sum_assignment(cost)
    out = {}
    for r, c in zip(rows, cols):
        if cost[r, c] > max_cost:
            continue
        others = np.delete(cost[r], c)
        margin = (others.min() - cost[r, c]) if len(others) else max_cost
        conf = float(np.clip(0.5 + margin / 40.0, 0.0, 0.99))
        out[int(r)] = (pids[c], round(conf, 2))
    return out
