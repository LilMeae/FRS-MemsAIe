import math

import pytest
import torch

from frs_ai import live
from frs_ai.browser import Window
from frs_ai.driver import Driver
from frs_ai.model import Policy
from frs_ai.robots import ALL, BANNED, POOL, pick
from frs_ai.train import mirror, reward

BOT = POOL[0]


def view(n_blue=1, n_red=0, flip=False):
    g = torch.Generator().manual_seed(1)
    robots = []
    for i in range(n_blue + n_red):
        x, z, y = -5.0 + i, -2.0 + i * 0.7, 0.3 * i
        robots.append(dict(id=i, alliance="blue" if i < n_blue else "red", local=i == 0, hopperFuel=8, hopperCapacity=47,
                           pos=[x, 0, z], vel=[1, 0, .5], quat=[0, math.sin(y / 2), 0, math.cos(y / 2)]))
    fuel = [[float(a), .075, float(b)] for a, b in (torch.rand(504, 2, generator=g) - .5) * torch.tensor([15., 7.])]
    v = dict(phase="shift2", clock=12.0, robots=robots, hubs=dict(blue=dict(active=True), red=dict(active=False)),
             score=dict(blue=dict(total=9), red=dict(total=4)), fuel=dict(count=504, where=[0] * 504, pos=sum(fuel, [])))
    if flip:  # the same match with the alliances swapped and the field rotated 180 degrees
        for r in robots:
            r["pos"], r["vel"] = [-r["pos"][0], 0, -r["pos"][2]], [-r["vel"][0], 0, -r["vel"][2]]
            y = live.yaw_of(r["quat"]) + math.pi
            r["quat"], r["alliance"] = [0, math.sin(y / 2), 0, math.cos(y / 2)], {"blue": "red", "red": "blue"}[r["alliance"]]
        v["fuel"]["pos"] = [-p if i % 3 != 1 else p for i, p in enumerate(v["fuel"]["pos"])]
        v["hubs"], v["score"] = ({"blue": d["red"], "red": d["blue"]} for d in (v["hubs"], v["score"]))
    return v


def rows(o):
    return o[0][o[0, :, 4].argsort()]


def test_red_and_blue_look_the_same():
    a, b = live.view_to_obs(view(3, 3), 0, BOT), live.view_to_obs(view(3, 3, flip=True), 0, BOT)
    assert torch.allclose(a[0], b[0], atol=1e-4) and torch.allclose(rows(a[1]), rows(b[1]), atol=1e-4)  # order is ignored
    assert (a[2].int() - b[2].int()).abs().float().mean() < 0.3


@pytest.mark.parametrize("teams", [(1, 0), (1, 1), (2, 1), (3, 3)])
def test_any_team_size(teams):
    out = live.decide(Policy(), view(*teams), 0, BOT, "singleplayer")
    assert set(out) >= {"x", "y", "turn", "intake", "score", "climb"}


def test_turn_sign_matches_the_live_check():
    assert live.action_to_input([0, 0, 1, 0, 0, 0, 0, 0])["turn"] == -1    # +turn in the game is a left turn


def test_ranked_is_refused_everywhere():
    import asyncio
    for bad in ("ranked", "", "anything"):
        with pytest.raises(live.RankedRefused):
            live.check_mode(bad)
    with pytest.raises(PermissionError):
        asyncio.run(Window(None).click("RANKED"))


def test_driver_outputs_are_valid():
    for f in (False, True):
        v = view(1, 1, f)
        a = Driver().act(v, v["robots"][0])
        assert len(a) == 8 and all(-1 <= x <= 1 for x in a)


def test_random_robots_never_include_the_excluded_one():
    assert len(ALL) == 35 and len(POOL) == 34 and "7415 B" in BANNED
    seen = {pick()["label"] for _ in range(3000)}
    assert "7415 B" not in seen and len(seen) == 34


def bot(som):
    return dict(BOT, shoot_on_move=som)


def test_moving_while_shooting_costs_more_for_weak_movers():
    still, fast = (0, 0, 10, 0.0), (0, 0, 10, BOT["speed"])
    cost = [reward(still, still, bot(x), True) - reward(still, fast, bot(x), True) for x in (0.0, 0.5, 1.0)]
    assert cost[0] > cost[1] > cost[2] == 0
    assert reward(still, fast, bot(0.0), False) == reward(still, still, bot(0.0), False)   # driving is free otherwise


def test_opponent_points_cost_half_what_ours_earn():
    z = (0, 0, 0, 0)
    assert reward(z, (5, 0, 0, 0), BOT, False) == -reward(z, (0, 10, 0, 0), BOT, False) > 0
    assert reward(z, (5, 10, 0, 0), BOT, False) == 0


def test_intake_end_faces_the_fuel():
    # robot at the origin side with fuel only ahead of its intake (-x end): no turning needed
    v = view()
    v["robots"][0]["quat"], v["robots"][0]["hopperFuel"] = [0, 0, 0, 1], 0
    v["fuel"]["pos"] = [-6.5, .075, -2.0] * 504
    v["hubs"]["blue"]["active"] = False
    a = Driver().act(v, v["robots"][0])
    assert a[0] < -0.9 and abs(a[2]) < 0.05


def test_room_matches_are_mirrors():
    drawn = [mirror(n) for n in (2, 3, 4, 6) for _ in range(50)]
    assert all(len({b["label"] for b in m}) == 1 for m in drawn)
    assert len({m[0]["label"] for m in drawn}) > 10      # still a random robot each match


def test_special_is_a_toggle_and_reaches_the_game():
    assert live.action_to_input([0] * 7 + [1])["block"] and not live.action_to_input([0] * 8)["block"]
    s = live.Special()
    seen = []
    for down in (1, 1, 0, 0, 1, 0):        # holding counts once
        s.press(bool(down))
        seen.append(s.read({}))
    assert seen == [True, True, True, True, False, False]
    s = live.Special()                     # 1323: trust the blocker itself
    assert not s.read({"blocker": [0.0] * 7}) and s.read({"blocker": [0.7] + [0.0] * 6})
    assert not s.read({"blocker": [0.0] * 7})
    on, off = (live.view_to_obs(view(), 0, BOT, x)[0] for x in (True, False))
    assert (on != off).sum() == 1


def test_ranked_and_account_buttons_are_never_clicked():
    from frs_ai.browser import FORBIDDEN
    assert all(FORBIDDEN.search(t) for t in ("RANKED", "Play ranked", "Sign in", "SAVE REPLAY", "Winter Pass"))
    assert not any(FORBIDDEN.search(t) for t in ("SINGLEPLAYER", "MULTIPLAYER", "START MATCH", "READY UP", "CREATE ROOM"))


def test_software_drawing_is_noticed():
    from frs_ai.browser import SOFTWARE
    assert SOFTWARE.search("ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device), SwiftShader driver)") and SOFTWARE.search("no WebGL")
    assert not SOFTWARE.search("ANGLE (NVIDIA, NVIDIA GeForce RTX 4060 Laptop GPU Direct3D11 vs_5_0 ps_5_0, D3D11)")
