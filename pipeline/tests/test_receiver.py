"""The server's side, read from who of the receivers is deep (serve.receiver, infer.emission)."""
from pipeline.infer import InferParams, emission, swap_obs
from pipeline.serve import receiver


def pose(**feet):
    return [0, 0, 0, {k.replace("_", ":"): [10.0, y, 200.0] for k, y in feet.items()}]


def test_the_deep_player_receives():
    at_serve = pose(A_left=12.6, A_right=-1.7, B_left=43.3, B_right=45.1)  # A's left player is up at the kitchen
    assert receiver(at_serve) == {"A": "right"}  # B's players are both back: they serve


def test_unsure_without_both_players():
    assert receiver(pose(A_left=12.6)) == receiver(None) == receiver([0, 0]) == {}


def test_the_reading_pulls_the_server_to_that_side():
    teams, p = {"A": ["a", "b"], "B": ["c", "d"]}, InferParams()
    snap = {"servingTeam": "B", "receivingTeam": "A", "serverSide": "right"}
    fit = lambda obs, side: emission(obs, {**snap, "serverSide": side}, teams, p)
    obs = {"receiver": {"A": "right", "B": "left"}}
    assert fit(obs, "right") > 0 > fit(obs, "left")
    assert fit({"receiver": {"B": "left"}}, "right") == 0  # only the receiving team's reading counts
    assert swap_obs(obs)["receiver"] == {"B": "right", "A": "left"}
