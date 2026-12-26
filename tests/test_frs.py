import math

import pytest
import torch

from frs_ai import live
from frs_ai.browser import Window
from frs_ai.driver import Driver
from frs_ai.model import EGO, KIND, OTHER, Policy
from frs_ai.robots import ALL, BANNED, BENCHED, POOL, pick
from frs_ai.train import mirror, reward, shaped

BOT = POOL[0]


def view(n_blue=1, n_red=0, flip=False):
    g = torch.Generator().manual_seed(1)
    robots = []
    for i in range(n_blue + n_red):
        x, z, y = -5.0 + i, -2.0 + i * 0.7, 0.3 * i
        robots.append(dict(id=i, team=2910, state="INTAKING", firing=False, rpm=0, alliance="blue" if i < n_blue else "red", local=i == 0, hopperFuel=8, hopperCapacity=47,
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


def test_random_robots_never_include_the_excluded_ones():
    assert len(ALL) == 42 and len(POOL) == 36 and BANNED == {"7415 B", "2056 V1", "341", "2910 V1"} and BENCHED == {"5460", "67 V1"}
    seen = {pick()["label"] for _ in range(3000)}
    assert not seen & (BANNED | BENCHED) and len(seen) == 36


def bot(som):
    return dict(BOT, shoot_on_move=som)


def test_moving_while_shooting_costs_more_for_weak_movers():
    at = lambda *v: (0, 0, 10, v)
    top = BOT["speed"]
    cost = lambda som, before, after: -10 * reward(at(*before), at(*after), bot(som), True)
    full = [cost(x, (top, 0), (top, 0)) for x in (0.0, 0.5, 1.0)]
    assert abs(full[0] - 1) < 1e-6 and full[0] > full[1] > full[2] > 0      # even the best pay a little
    assert abs(cost(0, (top / 2, 0), (top / 2, 0)) - 0.5) < 1e-6             # half the speed, half the cost
    assert cost(0, (0, 0), (0, 0)) == 0
    assert reward(at(0, 0), at(top, 0), bot(0.0), False) == 0                # driving is free otherwise


def test_rough_movement_costs_but_braking_does_not():
    from frs_ai.train import rough
    assert rough((2, 0), (2, 0)) == rough((2, 0), (0, 0)) == rough((2, 2), (1, 1)) == 0
    assert abs(rough((1, 0), (2, 0)) - 1) < 1e-9 and abs(rough((1, 0), (-1, 0)) - 2) < 1e-9
    assert rough((1, 0), (.99, .1)) < 0.15 < rough((1, 0), (.7, .7))         # a gentle curve against a swerve
    at = lambda *v: (0, 0, 10, v)
    total = lambda path: sum(reward(at(*p), at(*q), bot(0.0), True) for p, q in zip(path, path[1:]))
    assert total([(1, 0)] * 9) > total([(1, 0), (0, 1)] * 4 + [(1, 0)])      # the same speed, but swerving


def test_pulling_the_intake_in():
    from frs_ai import field as S
    press = lambda *on: live.action_to_input([float(i in on) for i in range(S.ACT_DIM)])
    assert press(S.STOW)["stow"] and not press(3)["stow"]
    x = live.Intake()
    assert x.apply(press(3))["intake"] and not x.inside
    sent = [x.apply(press(3, S.STOW))] + [x.apply(press(3)) for _ in range(12)]          # intake held all along
    assert [s["stow"] for s in sent] == [True] * 10 + [False] * 3
    assert [s["intake"] for s in sent] == [False] * 10 + [True] * 3 and x.presses == 1 and not x.inside
    x.see(True, True)
    assert x.inside                                          # in wins, and it stays in until Intake is pressed
    x.see(False, False)
    assert x.inside
    x.see(False, True)
    assert not x.inside
    a, b = (live.view_to_obs(view(), 0, BOT, stowed=s)[0] for s in (False, True))
    assert (a != b).sum() == 1 and b[0, -4 - live.S.ACT_DIM] == 1 and a.shape[1] == EGO


def test_scoring_is_zero_sum():
    z = (0, 0, 0, 0)
    assert reward(z, (5, 0, 0, 0), BOT, False) == -reward(z, (0, 5, 0, 0), BOT, False) > 0
    assert reward(z, (5, 5, 0, 0), BOT, False) == 0
    ours, theirs = reward(z, (7, 3, 0, 0), BOT, False), reward(z, (3, 7, 0, 0), BOT, False)
    assert ours == -theirs                               # what one alliance gains, the other loses


def match(own, zone=None, mates=None, end=False, **more):
    """A made-up recording: fuel in our robot, on our zone's floor, and in a teammate, at each decision."""
    n = len(own)
    ego, oth, grid = torch.zeros(n, EGO), torch.zeros(n, 5, OTHER), torch.zeros(n, 2, 16, 32, dtype=torch.uint8)
    ego[:, 7] = torch.tensor(own) / 50
    ego[:, 20 + live.S.PHASE_ID["endgame"]], ego[:, 16] = 1, 0.01 if end else 0.9
    if mates:
        oth[:, 0, :2], oth[:, 0, 18] = 1, torch.tensor(mates) / 50
    grid[:, 0, 5, 3] = 16 * torch.tensor(zone or [0] * n)
    grid[:, 0, 5, 20] = 160                                  # fuel elsewhere on the field is worth nothing
    return {"ego": ego, "oth": oth, "grid": grid, "rew": torch.zeros(n), "points_only": torch.tensor(True), **more}


def test_moving_fuel_home_pays_and_a_pass_costs_little():
    pay = lambda tr: 10 * float(shaped(tr)[0])               # in points
    pickup, plow = pay(match([0, 10])), pay(match([0, 0], [0, 10]))
    passed, lost = pay(match([10, 0], [0, 10])), pay(match([10, 0]))
    assert 1.4 < pickup < 1.5 and 0.9 < plow < 1.0
    assert lost < -1.4 and -0.6 < passed < -0.4
    assert pay(match([0, 0], [10, 0], [0, 10])) > 0.4        # a teammate picking up our pass is not a loss


def test_pay_for_fuel_cannot_be_farmed():
    from frs_ai.train import GAMMA
    still = match([5] * 60, [3] * 60, end=True)
    busy = match([5] + [0, 10, 3] * 19 + [0, 20], [3] + [10, 0, 7] * 19 + [2, 12], end=True)
    a, b = (sum(GAMMA ** t * float(r) for t, r in enumerate(shaped(m))) for m in (still, busy))
    assert abs(a - b) < 1e-4                                 # the same in total, whatever was done with the fuel


def test_older_recordings_are_not_paid_twice():
    new, own = match([0, 10, 4]), torch.tensor([0, 10.0, 4])
    old = {k: v for k, v in new.items() if k != "points_only"}
    old["rew"] = torch.cat([0.1 * 0.15 * own.diff(), torch.zeros(1)])
    assert torch.allclose(shaped(old), shaped(new), atol=1e-6)


def test_the_zone_on_the_map_is_our_own_for_both_alliances():
    from frs_ai.train import worth
    for flip in (False, True):
        v = view(1, 0, flip=flip)
        s = 1 if flip else -1                                # blue's wall is at -x
        v["fuel"].update(pos=[s * 6.0, .075, 1.0, s * 4.4, .075, 0, s * 3.9, .075, 2.0, -s * 6.0, .075, 0], where=[0] * 4, count=4)
        o = live.view_to_obs(v, 0, BOT)
        assert abs(float(worth(dict(zip(("ego", "oth", "grid"), o)))) - (.15 * 8 + .10 * 2)) < 1e-4


def test_win_bonus_is_zero_sum_and_the_same_for_every_robot():
    from frs_ai.train import WIN_BONUS, outcome, rescale
    usual = {"weak": [50, 40.0], "strong": [50, 400.0]}
    raw = torch.zeros(5)
    for label in usual:
        end = [rescale({**match([0] * 5), "rew": raw, "win": torch.tensor(outcome(*s))}, usual, label)["rew"] for s in ((90, 50), (50, 90), (70, 70))]
        assert [float(e[-1]) for e in end] == [WIN_BONUS, -WIN_BONUS, 0] and not any(e[:-1].any() for e in end)
    assert not raw.any() and not rescale({**match([0] * 5), "rew": raw}, usual, "weak")["rew"].any()      # solo and older recordings: none


@pytest.mark.parametrize("n_red, ends, win", [(1, True, 1.0), (0, True, 0.0), (1, False, 0.0)])
def test_only_finished_matches_with_opponents_have_a_winner(n_red, ends, win):
    import asyncio
    from frs_ai.train import play

    class Win:
        ticks = 0
        async def wait_match(self): pass
        async def send(self, *a): pass
        async def release(self): pass
        async def state(self):
            self.ticks += 1
            return dict(view(1, n_red), phase="over" if ends and self.ticks > 3 else "endgame")
    tr, _ = asyncio.run(play(Win(), Policy(), BOT, 0.6, mode="private_room"))
    assert float(tr["win"]) == win                       # blue leads 9 to 4 in this view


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
        seen.append(s.see({"robots": []}, 0) or s.on)
    assert seen == [True, True, True, True, False, False]
    s = live.Special()                     # 1323: trust the blocker itself
    look = lambda *b: s.see({"robots": [{"id": 0, "team": 1323, "blocker": [*b] + [0.0] * (7 - len(b))}]}, 0)
    assert not look(0.0) and look(0.7) and not look(0.0)
    on, off = (live.view_to_obs(view(), 0, BOT, x)[0] for x in (True, False))
    assert (on != off).sum() == 1


def test_ranked_and_account_buttons_are_never_clicked():
    from frs_ai.browser import FORBIDDEN
    assert all(FORBIDDEN.search(t) for t in ("RANKED", "Play ranked", "Sign in", "SAVE REPLAY", "Winter Pass"))
    assert not any(FORBIDDEN.search(t) for t in ("SINGLEPLAYER", "MULTIPLAYER", "START MATCH", "READY UP", "CREATE ROOM"))


def test_bot_windows_draw_fewer_frames():
    import subprocess
    from playwright._impl._driver import compute_driver_executable
    from frs_ai.browser import FEWER_FRAMES, FPS
    js = """let next = [], n = 0, other = 0;
      global.window = {requestAnimationFrame: f => next.push(f), cancelAnimationFrame: () => {}};
      %s;
      const loop = () => { n++; window.requestAnimationFrame(loop); };
      window.requestAnimationFrame(loop);
      window.cancelAnimationFrame(window.requestAnimationFrame(() => other++));
      for (let t = 0; t < 10000; t += 1000 / 144) { const now = next; next = []; now.forEach(f => f(t)); }
      console.log(n / 10, other);""" % FEWER_FRAMES
    node = compute_driver_executable()
    out = subprocess.run([node[0] if isinstance(node, tuple) else node, "-e", js], capture_output=True, text=True, timeout=30)
    rate, other = map(float, out.stdout.split())
    assert 0.8 * FPS <= rate <= 1.05 * FPS and other == 0, out.stderr


def test_software_drawing_is_noticed():
    from frs_ai.browser import SOFTWARE
    assert SOFTWARE.search("ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device), SwiftShader driver)") and SOFTWARE.search("no WebGL")
    assert not SOFTWARE.search("ANGLE (NVIDIA, NVIDIA GeForce RTX 4060 Laptop GPU Direct3D11 vs_5_0 ps_5_0, D3D11)")


def test_types_tell_robots_apart():
    from frs_ai.robots import features
    assert {r["type"] for r in POOL} == {"turret", "dumper"}
    assert all((r["type"] == "turret") == r["turret"] for r in POOL)
    assert len({tuple(features(r)) for r in POOL}) == len(POOL)


@pytest.mark.parametrize("version", ["before types", "before status"])
def test_older_models_play_the_same_after_the_upgrade(version):
    from frs_ai import model as M
    from frs_ai.robots import features
    n, robot = M.OLD_STATS if version == "before types" else M.STATS, POOL[5]
    net, cut = M.Policy().eval(), M.STATE + n
    old = {k: v.clone() for k, v in net.state_dict().items()}
    del old["follows"]
    w = old["ego.0.weight"]
    old["ego.0.weight"] = torch.cat([w[:, :cut], w[:, M.STATE + M.STATS:M.STATE + M.STATS + 1]], 1)
    old["other.0.weight"] = old["other.0.weight"][:, :11]
    ego, oth = torch.randn(4, cut + 1), torch.randn(4, 5, 11)
    ego[:, M.STATE:cut] = torch.tensor(features(robot)[:n])
    now, others = M.upgrade_ego(ego), M.widen_to(oth, M.OTHER)
    assert now.shape == (4, M.EGO) and torch.equal(now[:, M.STATE + M.STATS], ego[:, -1])
    assert torch.allclose(now[0, M.STATE:M.STATE + M.STATS], torch.tensor(features(robot)))
    want = [torch.nn.functional.linear(x, old[k + ".0.weight"], old[k + ".0.bias"]) for x, k in ((ego, "ego"), (oth, "other"))]
    up = M.upgrade_net(old)
    net.load_state_dict(up)
    assert torch.allclose(net.ego[0](now), want[0], atol=1e-5) and torch.allclose(net.other[0](others), want[1], atol=1e-5)
    assert M.upgrade_ego(now) is now and M.upgrade_net(up) is up and not up["follows"]


def test_weak_and_strong_robots_teach_equally():
    from frs_ai.train import remember, rescale, scale
    usual = {}
    for _ in range(40):
        remember(usual, "weak", 40.0)
        remember(usual, "strong", 400.0)
    a, b = (rescale({**match([0]), "rew": torch.tensor([s / 10])}, usual, k)["rew"].item() for k, s in (("weak", 40.0), ("strong", 400.0)))
    assert 0.7 < a / b < 1.3                             # each had one usual match
    assert scale({}, "new") == 1.0 and 1.5 < scale(usual, "new") < 3


def test_recordings_know_their_robot_and_score():
    from frs_ai.model import EGO, STATE, STATS
    from frs_ai.robots import features
    from frs_ai.train import recorded
    ego = torch.zeros(5, EGO)
    ego[:, STATE:STATE + STATS] = torch.tensor(features(POOL[7]))
    ego[:, 15] = torch.tensor([0, .4, .1, .7, 0])        # we score 40, they 30, we 60, they 70
    tr = {"ego": ego, "rew": torch.zeros(5)}
    label, score = recorded(tr)
    assert label == POOL[7]["label"] and abs(score - 100) < 0.01
    assert recorded({**tr, "score": torch.tensor(123.0)})[1] == 123
    assert abs(recorded({"ego": ego * 0 + ego[:1], "rew": torch.full((5,), 10.0)})[1] - 500) < 0.01


def test_every_robot_is_fully_visible():
    """Friend and opponent: place, motion, load, what it is doing, what it has scored, and what kind it is."""
    from frs_ai.model import OTHER, PLACE
    from frs_ai.robots import features
    from frs_ai.stats import ACTIONS, STATUS
    v = view(2, 2)
    v["drivers"] = [{"robot": i, "fuel": 20 * i, "fed": 10 * i} for i in range(4)]
    for r, state in zip(v["robots"], ("INTAKING", "IDLE", "SHOOTING", "OUTTAKE")):
        r["state"] = state
    v["robots"][2].update(firing=True, rpm=3000, hopperFuel=47, team=1690)
    oth = live.view_to_obs(v, 0, BOT)[1][0]
    seen = {round(float(o[PLACE + len(ACTIONS) + 2]) * 200): o for o in oth if o[0]}        # keyed by balls scored
    assert oth.shape[1] == OTHER and set(seen) == {20, 40, 60}
    assert [bool(seen[k][1]) for k in (20, 40, 60)] == [True, False, False]                   # one mate, two opponents
    foe = seen[40]
    did = lambda o: ACTIONS[int(o[PLACE:PLACE + len(ACTIONS)].argmax())]
    assert (did(seen[20]), did(foe), did(seen[60])) == ("idle", "shooting", "passing")
    assert foe[PLACE + len(ACTIONS)] == 1 and abs(foe[PLACE + len(ACTIONS) + 1] - .75) < 1e-6 and abs(foe[PLACE + len(ACTIONS) + 3] - .1) < 1e-6
    assert foe[9] == 1 and foe[19] == 1 and abs(foe[18] - .94) < 1e-6                         # full hopper, 47 fuel
    assert torch.allclose(foe[PLACE + STATUS:-4], torch.tensor(features(next(r for r in ALL if r["team"] == 1690))))
    x, z = v["robots"][2]["pos"][::2]
    assert abs(foe[11] * 8.270494 - x) < 1e-4 and abs(foe[12] * 4.034663 - z) < 1e-4


def test_state_names_of_different_robots():
    from frs_ai.stats import doing
    want = {"SCORING_ON_THE_MOVE": "shooting", "SHOOTING": "shooting", "AIMING": "aiming", "INTAKING": "intaking",
            "OUTTAKE": "passing", "DISABLED": "disabled", "DEFAULT_STATE": "idle", "IDLE": "idle", None: "idle"}
    assert {k: doing(k) for k in want} == want


def test_tracker_follows_balls_points_and_fouls():
    from frs_ai.stats import Tracker
    v = view(1, 1)
    blue, red = v["robots"]
    blue["pos"], red["pos"] = [-6, 0, 0], [0, 0, 0]                       # blue in its zone, red in the middle
    v["fuel"]["pos"][0:12] = [-6, .5, 0] * 3 + [0, .5, 0]
    where, t = v["fuel"]["where"], Tracker()

    def step(changes, **kw):
        for ball, w in changes.items():
            where[ball] = w
        for k, x in kw.items():
            v["score"][k].update(x)
        t.update(v)
    step({0: 2, 1: 2, 2: 2, 3: 2})
    step({0: 1, 1: 1, 2: 3, 3: 1})                                        # blue shoots three; red passes one
    step({0: 3, 1: 0, 3: 0}, blue={"total": 11})                          # two in, one missed
    v["phase"], v["drivers"] = "gap", [{"robot": 0, "fuel": 2, "fed": 0}]
    step({}, blue={"total": 12})                                          # lands late: still counts for shift 2
    v["phase"] = "shift3"
    step({}, red={"total": 9, "foulPoints": 5})                           # blue fouls: red gets the points
    b, r = t.result(0, "blue"), t.result(1, "red")
    assert (b["shots"], b["made"], b["accuracy"], b["scored"]) == (3, 2, 0.667, 2)
    assert (r["shots"], r["passes"], r["accuracy"]) == (0, 1, None)
    assert b["phases"]["shift2"] == 12 and b["opp_phases"]["shift3"] == 5
    assert (b["fouls"], b["foul_points"], b["fouls_drawn"]) == (1, 5, 0) and (r["fouls"], r["foul_points_drawn"]) == (0, 5)


def test_state_survives_the_trip_as_text():
    import asyncio
    import json

    class Page:
        reply = json.dumps(view(1, 1))
        async def evaluate(self, js):
            assert "JSON.stringify" in js                    # copying the object itself is about 8 times slower
            return self.reply
    w = Window(None)
    w.page = Page()
    assert asyncio.run(w.state()) == view(1, 1)
    w.page.reply = None                                      # no match on screen
    assert asyncio.run(w.state()) is None


def test_pace_holds_the_rate_and_never_rushes_to_catch_up():
    import asyncio
    import time
    from frs_ai.train import Pace

    async def run(slow):
        pace, at = Pace(20), []
        for i in range(20):
            if slow and i == 3:
                await asyncio.sleep(0.4)                     # one very slow decision
            await pace.wait()
            at.append(time.perf_counter())
        return at
    at = asyncio.run(run(False))
    assert 18 < 19 / (at[-1] - at[0]) < 22
    at = asyncio.run(run(True))
    assert at[-1] - at[3] > 0.7                              # the 16 after it still take their usual 0.05 s each


def test_still_button_lets_go_of_the_sticks():
    from frs_ai import field as S
    go = live.action_to_input([1, .5, -1, 1, 1, 0, 0, 0, 0])
    stay = live.action_to_input([1, .5, -1, 1, 1, 0, 0, 0, 1])
    assert (go["x"], go["y"], go["turn"]) == (.5, 1, 1)
    assert stay["x"] == stay["y"] == stay["turn"] == 0 and stay["score"] and stay["intake"]
    assert len(S.BUTTONS) + 3 == S.ACT_DIM


def test_recordings_say_when_the_robot_stood_still():
    from frs_ai.train import with_still
    act = torch.tensor([[.05, 0, 0, 1, 1, 0, 0], [.5, 0, 0, 1, 1, 0, 0], [0, 0, .5, 1, 1, 0, 0]])
    now = with_still(act)
    assert now[:, 8].tolist() == [1, 0, 0] and now.shape == (3, 10) and with_still(now) is now
    assert torch.equal(with_still(torch.cat([act, torch.ones(3, 1)], 1))[:, 7], torch.ones(3))     # the special is kept


def drive(x, active, fuel, hop=5, ticks=1, driver=None, robot="254", clock=20.0, cap=50):
    """What the simple driver does as blue: its last (forward, right, turn, intake, score, ...)."""
    v = view()
    v["robots"][0].update(pos=[x, 0, 0.0], vel=[0, 0, 0], hopperFuel=hop, hopperCapacity=cap)
    v["hubs"]["blue"]["active"], v["clock"] = active, clock
    v["fuel"].update(pos=[c for a, b in fuel for c in (a, .075, b)], where=[0] * len(fuel), count=len(fuel))
    d = driver or Driver(next(r for r in ALL if r["label"] == robot))
    for _ in range(ticks):
        out = d.act(v, v["robots"][0])
    return out


def spread(n, x0, x1, z0=-3.0, z1=3.0):
    g = torch.Generator().manual_seed(n)
    return [(x0 + (x1 - x0) * float(a), z0 + (z1 - z0) * float(b)) for a, b in torch.rand(n, 2, generator=g)]


FEW, MANY = spread(36, -7.2, -4.5), spread(90, -7.2, -4.5)     # loose balls at home
PILE = spread(150, -1.5, 1.5, -1.5, 1.5)                       # a dense pile mid-field


def test_driver_weighs_its_zone_against_a_dense_pile_by_robot():
    collects = lambda robot, fuel, **k: (lambda d: (drive(-5.5, True, fuel, driver=d, **k), d.clearing)[1])(Driver(next(r for r in ALL if r["label"] == robot)))
    assert collects("1690", FEW + PILE) and not collects("254", FEW + PILE)      # few and scattered: only for the turret
    assert collects("254", MANY + PILE)                                          # plenty at home: for the dumper as well
    assert collects("254", FEW + PILE, clock=5.0)                               # no time left for a trip
    assert not collects("1690", PILE) and collects("254", FEW)                   # no choice


def test_a_bigger_hopper_favours_the_pile():
    from frs_ai.driver import rate
    dumper = next(r for r in ALL if r["label"] == "254")
    gain = [rate(dumper, 0, cap, 150, 12, 5, 6, False) / rate(dumper, 0, cap, 25, 1.5, 1, 1, True) for cap in (15, 40, 100)]
    assert gain[0] < gain[1] < gain[2]


def test_robots_shoot_while_collecting_as_fast_as_their_rating_allows():
    good, fair, poor = (drive(-5.5, True, MANY, hop=20, robot=r) for r in ("1690", "1360", "254"))
    assert good[4] and fair[4] and not poor[4]               # 95% and 50% on the move; at 7% it collects first
    speed = lambda out: math.hypot(*out[:2])
    assert speed(good) > 1.5 * speed(fair) > 0.3
    assert not drive(-5.5, True, MANY, hop=20, robot="6328")[4]      # 49%, but it has no turret: stopping is quicker


def test_driver_leaves_the_stock_while_its_hub_is_inactive():
    d = Driver()
    assert drive(-5.5, False, MANY + PILE, driver=d)[4] == 0 and not d.clearing


def test_driver_gives_up_on_a_ball_it_cannot_reach():
    from frs_ai import driver as D
    d, stuck, other = Driver(), [(-6.0, 0.5)], [(-5.0, 2.5)]
    drive(-5.5, True, stuck + other, ticks=D.PATIENCE + 2, driver=d)
    drive(-5.5, True, stuck + other, driver=d)
    assert d.skip and d.goal == (-5.0, 2.5)                  # now after the other one
    drive(-5.5, True, other, ticks=D.PAUSE, driver=d)
    assert (-6.0, 0.5) not in [s[:2] for s in d.skip]        # and tries again later


def test_driver_leaves_the_last_balls_that_will_not_come_out():
    from frs_ai import driver as D
    d = Driver()
    assert drive(-5.94, True, PILE, hop=45, driver=d)[4]
    assert drive(-5.94, True, PILE, hop=2, driver=d)[4]
    out = drive(-5.94, True, PILE, hop=2, ticks=D.JAMMED + 2, driver=d)
    assert not out[4] and math.hypot(*out[:2]) > 0.5         # off to fetch more


def test_driver_collects_along_the_wall_but_not_inside_the_tower():
    wall, tower = [(-8.0, 2.5 + .05 * i) for i in range(20)], [(-7.4, .1 + .02 * i) for i in range(20)]
    assert math.hypot(*drive(-7.5, True, wall)[:2]) > 0.5
    d = Driver()
    drive(-5.5, True, tower + PILE, driver=d)
    assert not d.clearing


def test_driver_passes_fuel_home_while_its_hub_is_inactive():
    for robot in ("254", "1690"):
        out = drive(-1.0, False, PILE, hop=45, robot=robot)
        assert out[4]                                        # Score outside the zone passes the fuel back
        assert (math.hypot(*out[:2]) > 0.3) == (robot == "1690")             # only the turret keeps moving
    assert not drive(-1.0, False, PILE, hop=10)[4]           # fill up first
    assert not drive(-1.0, False, PILE, hop=45, clock=4.0)[4]                # the last load is for the hub
    assert not drive(-1.0, True, PILE, hop=45)[4]


def test_driver_plays_red_as_it_plays_blue():
    for x, active, fuel, hop in ((-5.5, True, MANY + PILE, 20), (-1.0, False, PILE, 45), (-1.0, True, FEW + PILE, 10)):
        blue = drive(x, active, fuel, hop=hop, robot="1690")
        v = view()
        me = v["robots"][0]
        me.update(pos=[-x, 0, 0.0], vel=[0, 0, 0], hopperFuel=hop, hopperCapacity=50, alliance="red")
        qx, qy, qz, qw = me["quat"]
        me["quat"] = [qz, qw, -qx, -qy]                      # half a turn about the vertical
        v["hubs"]["red"]["active"], v["clock"] = active, 20.0
        v["fuel"].update(pos=[c for a, b in fuel for c in (-a, .075, -b)], where=[0] * len(fuel), count=len(fuel))
        red = Driver(next(r for r in ALL if r["label"] == "1690")).act(v, me)
        assert red == pytest.approx(blue, abs=1e-3)


def test_driver_shoots_what_it_has_before_the_hub_closes():
    assert not drive(-5.94, True, MANY, hop=20, clock=20.0)[4]
    assert drive(-5.94, True, MANY, hop=20, clock=2.5)[4]


def test_a_short_shift_still_allows_a_smaller_load():
    from frs_ai.driver import rate
    big = next(r for r in ALL if r["label"] == "2481")
    trip = lambda left: rate(big, 2, 101, 150, 5.0, 5, 6, False, left)
    assert trip(99) > trip(13) > trip(3) > 0
    d = Driver(big)
    drive(-5.5, True, [(-7.0, 2.0)] + PILE, clock=5.0, driver=d)
    assert not d.clearing                                    # one ball is not worth the rest of the shift


def full(places, phase="shift1", active=True, clock=20.0, label="254"):
    """A view with a full robot of one alliance at each of these places."""
    bot = robot(label)
    rs = [{"id": i, "team": bot["team"], "alliance": "blue", "pos": [x, 0, z], "quat": [0, 0, 0, 1], "hopperFuel": 60, "hopperCapacity": 60, "special": True}
          for i, (x, z) in enumerate(places)]
    return {"hubs": {"blue": {"active": active}}, "clock": clock, "phase": phase, "fuel": {"pos": [], "where": []}, "robots": rs}


@pytest.mark.parametrize("start", [(3.0, 0.1), (0.0, -3.0), (-3.6, 1.55), (-4.6, -3.5), (-5.2, 2.0), (-7.8, 3.0), (-7.7, -3.0), (-5.9, 0.0)])
def test_driver_stops_and_shoots_from_the_side_it_comes_from(start):
    from frs_ai import field as S
    d, (x, z), shots = Driver(robot("254")), start, 0
    for _ in range(150):                                     # 15 seconds, at up to 4 m/s
        v = full([(x, z)])
        a = d.act(v, v["robots"][0])
        shots = shots + 1 if a[4] else 0
        x, z = x + 0.4 * a[0], z + 0.4 * a[1]
    away = math.hypot(x + S.HUB_X, z)
    assert shots > 40 and x < S.ZONE_DEPTH - S.HALF_X - 0.4 and 1.9 < away < 3.3
    if abs(start[1]) > 1:                                    # not round to the front first
        assert z * start[1] > 0 and abs(z) > 1


def test_teammates_shoot_from_different_spots():
    d, at = [Driver(robot("254")) for _ in range(3)], [(-2.0, 1.5), (-1.2, 1.5), (-0.4, 1.6)]
    for _ in range(150):
        v = full(at)
        moves = [d[i].act(v, v["robots"][i]) for i in range(3)]
        at = [(x + 0.4 * a[0], z + 0.4 * a[1]) for (x, z), a in zip(at, moves)]
    assert all(a[4] for a in moves) and min(math.dist(at[i], at[j]) for i, j in ((0, 1), (0, 2), (1, 2))) > 0.8


def test_driver_starts_shooting_just_before_its_hub_opens():
    shoots = lambda **k: Driver(robot("254")).act(v := full([(-5.9, 0.0)], **k), v["robots"][0])[4]
    assert shoots(active=False, clock=1.9) and shoots(phase="shift4", active=False, clock=0.5)
    assert not shoots(active=False, clock=2.5) and not shoots(phase="gap", active=False, clock=1.0)


def raid(n, spread=1.0, clock=22.0, active=False, against=True, mates=(), at=(0.0, 1.5)):
    """Does a 254 set out for the opponents' zone, with n balls there within `spread` metres and plenty in mid-field?"""
    v = with_robots("254", *["254"] * (len(mates) + 1), pos=[at[0], 0, at[1]], hopperFuel=5)
    for r, (x, hop) in zip(v["robots"][1:], [*mates, (6.0, 0)]):
        r.update(alliance="blue", pos=[x, 0, 0.5], hopperFuel=hop)
    v["robots"][-1]["alliance"] = "red" if against else "blue"
    v["hubs"]["blue"]["active"], v["phase"], v["clock"] = active, "shift2", clock
    side = math.ceil(n ** 0.5)
    pile = [(6.3 + spread * (i % side / side - 0.5), 2.3 + spread * (i // side / side - 0.5)) for i in range(n)]
    balls = pile + [(-1.0 + i % 10 / 5, -2.0 + i // 10 / 5) for i in range(100)]
    v["fuel"].update(pos=[c for a, b in balls for c in (a, .075, b)], where=[0] * len(balls), count=len(balls))
    d = Driver(robot("254"))
    out = d.act(v, v["robots"][0])
    assert not d.raiding or out[0] > 0
    return d.raiding


def test_driver_raids_a_tight_pile_in_the_opponents_zone():
    assert raid(80) and not raid(75)
    assert not raid(90, spread=6.0)                          # as many, but spread out
    assert not raid(90, clock=10.0) and not raid(90, active=True) and not raid(90, against=False)


def test_one_robot_raids_for_every_80_balls():
    assert not raid(100, mates=[(2.0, 0)]) and raid(170, mates=[(2.0, 0)])
    assert raid(100, mates=[(2.0, 70)]) and raid(100, mates=[(-5.0, 0)])       # one with no room, one farther off


def test_our_active_time_goes_on_after_the_transition_when_theirs_closes_first():
    def shoots(first):
        v = full([(-0.5, 2.5)], phase="transition", clock=5.0)
        v["robots"][0]["hopperFuel"], v["firstInactive"] = 25, first
        v["fuel"].update(pos=[0.5, .075, 2.5] * 60, where=[0] * 60)
        d = Driver(robot("254"))
        d.act(v, v["robots"][0])
        return d.firing
    assert shoots("blue") and shoots(None) and not shoots("red")


def test_driver_gets_out_from_beside_the_tower():
    v = view()
    v["robots"][0].update(pos=[-7.7, 0, 1.0], vel=[0, 0, 0], hopperFuel=34, hopperCapacity=38)
    v["fuel"].update(pos=[c for a, b in PILE for c in (a, .075, b)], where=[0] * len(PILE), count=len(PILE))
    d = Driver(next(r for r in ALL if r["label"] == "1360"))
    out = d.act(v, v["robots"][0])
    assert out[1] > 0.9 and abs(out[0]) < 0.1                # sideways, away from the tower
    longest = 0
    for _ in range(150):
        d.act(v, v["robots"][0])
        longest = max(longest, d.escape[0])
    assert longest >= 24                                     # and harder when that does not help


def robot(label):
    return next(r for r in ALL if r["label"] == label)


def with_robots(*labels, **more):
    """A match with these robots, each with its real team number and listed hopper size."""
    v = view(1, len(labels) - 1)
    for r, l in zip(v["robots"], labels):
        r.update(team=robot(l)["team"], hopperCapacity=robot(l)["capacity"])
    v["robots"][0].update(more)
    return v


def test_an_extendable_hopper_counts_as_small_until_the_special_extends_it():
    s, me = live.Special(), robot("1678")
    v = with_robots("1678", "498", "254", hopperFuel=55)
    v["robots"][1]["hopperFuel"] = 60                        # an opponent holding this much must have extended his
    ego, oth, _ = live.view_to_obs(v, 0, me, s.see(v, 0))
    assert [r["hopperCapacity"] for r in v["robots"]] == [55, 75, 72] and [r["special"] for r in v["robots"]] == [False, True, False]
    assert ego[0, 6] == 1 and ego[0, 8] == 1 and ego[0, KIND:KIND + 3].tolist() == [1, 0, 0]
    assert sorted(o[-4:].tolist() for o in oth[0] if o[0]) == [[0, 0, 0, 0], [1, 1, 0, 0]]
    s.press(True)
    v = with_robots("1678", hopperFuel=55)
    ego = live.view_to_obs(v, 0, me, s.see(v, 0))[0]
    assert v["robots"][0]["hopperCapacity"] == 85 and ego[0, 8] == 0
    v = with_robots("1678", hopperFuel=77)                   # the live game lets it hold no more
    ego = live.view_to_obs(v, 0, me, s.see(v, 0))[0]
    assert ego[0, 6] == pytest.approx(77 / 85) and ego[0, 8] == 1


@pytest.mark.parametrize("label, most", [("1678", 77), ("498", 67), ("5460", 69)])
def test_driver_takes_home_what_the_live_game_lets_it_hold(label, most):
    for held, home in ((most, True), (most - 15, False)):
        v = with_robots(label, pos=[0.0, 0, 0.0], hopperFuel=held)
        v["hubs"]["blue"]["active"], v["phase"], v["clock"] = False, "gap", 2.0
        v["fuel"].update(pos=[1.5, .075, 0.0] * 30, where=[0] * 30, count=30)
        s = live.Special()
        s.on = True
        s.see(v, 0)
        assert (Driver(robot(label)).act(v, v["robots"][0])[0] < 0) == home


def test_exploring_is_quieter_while_the_driver_shoots():
    from frs_ai import model as M
    net, ego = M.Policy(), torch.zeros(2, M.EGO)
    ego[1, M.EGO - 10 + 4] = 1                               # the driver's Score button
    std = net.dist(torch.zeros(2, 10), ego)[0].stddev
    assert torch.allclose(std[1], std[0] * M.QUIET)
    net.follows.fill_(0)                                     # older models were trained without this
    assert torch.equal(*net.dist(torch.zeros(2, 10), ego)[0].stddev)


def test_two_sided_robots_collect_where_their_intake_is_out():
    s = live.Special()
    v = with_robots("5000", "2910 V1", arms=[1.0, 0.0])
    v["robots"][1]["arms"] = [0.0, 0.6]
    s.see(v, 0)
    left, right = v["robots"]
    turned = lambda r: (live.facing(r) - live.heading(r["quat"])) / math.pi
    assert turned(left) == pytest.approx(0.5) and turned(right) == pytest.approx(-0.5)
    s.press(True)                                            # the arms need a moment to follow
    assert s.see(v, 0) and turned(v["robots"][0]) == pytest.approx(-0.5)
    for _ in range(s.LAG):
        s.see(v, 0)
    assert not s.on                                          # they never moved: the press did not count
    assert live.facing(with_robots("254")["robots"][0]) == live.heading(view()["robots"][0]["quat"])


def test_driver_uses_the_specials():
    ball = lambda dx, dz: dict(pos=[-6 + dx, .075, dz], where=[0], count=1)
    v = with_robots("1678", pos=[-6.0, 0, 2.0])
    d = Driver(robot("1678"))
    v["robots"][0]["special"] = False
    assert d.act(v, v["robots"][0])[7] == 1 and d.act(v, v["robots"][0])[7] == 0        # pressed once, not held
    v["robots"][0]["special"] = True
    assert not any(d.act(v, v["robots"][0])[7] for _ in range(30))
    v = with_robots("5000", pos=[-6.0, 0, 2.5], quat=[0, 0, 0, 1])           # chassis faces -x: left is +z, right is -z
    v["hubs"]["blue"]["active"] = True
    for special in (False, True):
        v["robots"][0]["special"] = special
        way = live.facing(v["robots"][0])
        ahead, behind = ((-6 + s * math.cos(way), 2.5 - s * math.sin(way)) for s in (1.0, -1.0))
        for (x, z), press in ((ahead, 0), (behind, 1)):
            v["fuel"].update(pos=[x, .075, z], where=[0], count=1)
            assert Driver(robot("5000")).act(v, v["robots"][0])[7] == press


def test_raising_the_blocker_lets_go_of_the_intake():
    i, inp = live.Intake(), live.action_to_input([0, 0, 0, 1, 0, 0, 0, 1, 0, 0])
    assert not i.apply(inp, raising=True)["intake"]
    assert [i.apply(inp)["intake"] for _ in range(i.RAISED)] == [False] * (i.RAISED - 1) + [True]


def test_older_recordings_get_the_real_hopper_size():
    from frs_ai import model as M
    from frs_ai.robots import features
    ego, act = torch.zeros(6, M.KIND), torch.zeros(6, 10)
    ego[:, M.STATE:M.SPECIAL] = torch.tensor(features(robot("498")))
    ego[:, 7] = torch.tensor([0, 10, 21, 42, 42, 30.]) / 50
    now = M.real_hopper(M.upgrade_ego(ego), act)
    assert torch.allclose(now[:, 6] * 42, ego[:, 7] * 50) and now[3, 8] == 1 and now[0, M.KIND:M.KIND + 3].tolist() == [1, 0, 0]
    ego[4, 7] = 60 / 50                                      # more than fits when folded: it was extended
    now = M.real_hopper(M.upgrade_ego(ego), act)
    assert now[:, M.SPECIAL].all() and now[4, 6] == pytest.approx(60 / 75) and torch.equal(M.real_hopper(now, act), now)


def test_missed_presses_are_corrected_by_the_load():
    from frs_ai import model as M
    from frs_ai.robots import features
    ego, act = torch.zeros(6, M.EGO), torch.zeros(6, 10)
    ego[:, M.STATE:M.SPECIAL] = torch.tensor(features(robot("1678")))
    ego[:, 7] = torch.tensor([0, 10, 70, 70, 50, 50.]) / 50
    act[3:5, 7] = 1                                          # folded on purpose; the first press, before 70, was missed
    now = M.real_hopper(ego, act)
    assert now[:, M.SPECIAL].tolist() == [0, 0, 1, 1, 0, 0] and torch.equal(M.real_hopper(now, act), now)


def test_a_new_model_plays_exactly_like_the_driver():
    """On both alliances, at any point of its warm-up; exploring stays close to it."""
    from frs_ai.robots import POOL
    from frs_ai.train import DEV, LR, ppo
    torch.manual_seed(0)
    net, seen = Policy(), []
    for i, v in enumerate((view(), view(), with_robots("1678", pos=[-6.0, 0, 2.0]))):
        me = v["robots"][0]
        v["robots"][0]["special"] = False
        r = next(r for r in ALL if r["team"] == me["team"])
        says = Driver(r).advise(v, me)
        obs = live.view_to_obs(v, 0, r, advice=says)
        a = net.act(*obs, greedy=True)[0][0]
        assert torch.allclose(a[:3], torch.tensor(says[:3]).clamp(-.97, .97), atol=1e-4) and a[3:].tolist() == says[3:]
        assert sum(torch.allclose(net.act(*obs)[0][0, 3:], a[3:]) for _ in range(100)) > 85
        seen.append(obs)
    x = [torch.cat([o[k] for o in seen] * 100) for k in range(3)]
    with torch.no_grad():
        a, lp, val = net.act(*x)
    tr = {"ego": x[0], "oth": x[1], "grid": x[2], "act": a, "logp": lp, "val": val, "rew": torch.rand(300)}
    net.to(DEV)
    here = [o.to(DEV) for o in x]
    before = net(*here)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    ppo(net, opt, [tr], critic_only=True)
    after = net(*here)
    assert torch.equal(before[0], after[0]) and not torch.allclose(before[1], after[1])
    ppo(net, opt, [tr])
    assert not torch.equal(net(*here)[0], after[0])


def test_driver_leaves_the_walls_beside_the_hub():
    """Between the lanes it backs straight out; in the narrow lane at the wall it drives along it."""
    from frs_ai.driver import Driver
    from frs_ai.robots import POOL

    def way(x, z, goal, noting=False, times=1):
        d = Driver()
        d.robot, d.noting = POOL[0], noting
        me = {"team": POOL[0]["team"], "alliance": "blue", "pos": [x, 0, z], "quat": [0, 0, 0, 1], "hopperFuel": 0, "hopperCapacity": 40}
        fuel = [c for i in range(20) for c in (goal + 0.1 * (i % 5), 0.05, 0.1 * (i // 5))]
        view = {"hubs": {"blue": {"active": False}}, "clock": 20, "phase": "auto", "fuel": {"pos": fuel, "where": [0] * 20}}
        return [[round(v, 1) for v in d.act(view, me)[:2]] for _ in range(times)]
    assert way(-3.6, 3.5, 0) == [[1.0, -0.1]] and way(-3.6, 3.5, -6) == [[-1.0, -0.1]]
    assert way(-4.4, -0.9, 0) == [[-1.0, 0.0]] and way(-3.0, 2.5, -6) == [[1.0, 0.0]]
    # While it only takes notes it never adds the random moves that get it unstuck.
    assert len({tuple(a) for a in way(-6.0, 1.55, 0, noting=True, times=40)}) == 1
    assert len({tuple(a) for a in way(-6.0, 1.55, 0, times=40)}) > 1
