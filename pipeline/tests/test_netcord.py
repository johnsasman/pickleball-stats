"""Shots that clip the net's tape (pipeline/netcord.py), on made-up balls seen through a real court map's camera."""
import numpy as np
import pytest

from pipeline import flight, netcord
from pipeline.infer import InferParams, build_rally
from pipeline.tests.test_flight import court_map

CAM = flight.camera(court_map(), 1920, 1080)
FAR = (10.0, 38.0)


def seen(points):
    q = np.asarray(points) @ np.asarray(CAM["R"]).T + np.asarray(CAM["tv"])
    uv = np.c_[CAM["f"] * q[:, 0] / q[:, 2] + CAM["cx"], CAM["f"] * q[:, 1] / q[:, 2] + CAM["cy"]]
    return {i: (float(x), float(y), True) for i, (x, y) in enumerate(uv)}


def ball(keep, up):
    """A shot from the far side that gets to the net 2.9 feet up; there it keeps this share of its speed and leaves at up ft/s."""
    p, v, t, out, hit = np.array([10.0, 37.0, 3.0]), None, 0.5, [], False
    v = np.array([0.0, -30.0, (2.9 - 3.0) / t + 16.1 * t])
    for _ in range(75):
        out.append(p.copy())
        if not hit and p[1] <= 22:
            hit, v = True, np.array([v[0], v[1] * keep, up if up is not None else v[2]])
        if p[2] < 0.1 and v[2] < 0:
            v = np.array([v[0] * .65, v[1] * .65, -v[2] * .65])
        p, v = p + v / 60, v - np.array([0, 0, 32.2 / 60])
    return seen(out)


def test_a_clipped_ball_is_found_and_a_clean_one_is_not():
    assert netcord.clips_tape(ball(.4, 6.0), 0, 74, True, (*FAR, 2.5, 2.0), CAM)
    assert not netcord.clips_tape(ball(1.0, None), 0, 74, True, (*FAR, 2.5, 2.0), CAM)


def test_the_net_plane():
    q = netcord.in_net_plane(CAM, *seen([[7.0, 22.0, 3.0]])[0][:2])
    assert np.allclose(q, [7, 22, 3], atol=1e-6)


@pytest.mark.parametrize("winner, hits, tape, marked", [
    ("servers", 3, 1, True),     # played on
    ("servers", 3, 3, True),     # won the point
    ("receivers", 3, 3, False),  # the miss, and where it went isn't known: it may never have made it over
    ("replay", 3, 1, False)])
def test_only_balls_that_made_it_over_are_marked(winner, hits, tape, marked):
    snap = {"servingTeam": "A", "receivingTeam": "B", "server": "a1", "returner": "b1", "serverSide": "right",
            "right": {"A": "a1", "B": "b1"}}
    clip = {"tStart": 0, "tEnd": 9, "pops": [{"t": 1.0 + i} for i in range(hits)],
            "obs": {"hitSide": list("ABA"), "shots": [{"tape": True} if i + 1 == tape else {} for i in range(hits)]}}
    r = build_rally(clip, snap, winner, {"A": ["a1", "a2"], "B": ["b1", "b2"]}, InferParams(), 0.9)
    assert [s["n"] for s in r["shots"] if s.get("netCord")] == ([tape] if marked else [])
