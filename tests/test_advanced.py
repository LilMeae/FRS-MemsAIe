"""The advanced hand-written driver, on a small simulated field."""
import math
import random
import re

import numpy as np
import pytest

from frs_ai import advanced as A, cli
from frs_ai import field as S
from frs_ai import live
from frs_ai.advanced import CLOGS, LANES, OPEN_TOP, STAND, AdvancedDriver, fits, known, limit, loops, taken, tempo
from frs_ai.driver import EDGE, Driver
from frs_ai.paths import ROOT
from frs_ai.robots import ALL, FOLDED, POOL

from test_frs import robot, spread


def bot(i, label, x, z, alliance="blue", hop=0, yaw=0.0, vel=(0, 0), state="IDLE", special=False):
    r = robot(label)
    return dict(id=i, team=r["team"], alliance=alliance, local=i == 0, pos=[x, 0, z], vel=[vel[0], 0, vel[1]], state=state, firing=False, rpm=0,
                quat=[0, math.sin(yaw / 2), 0, math.cos(yaw / 2)], hopperFuel=hop, hopperCapacity=r["capacity"], special=special)


def match(robots, fuel=(), active=False, clock=20.0, phase="shift2"):
    return dict(phase=phase, clock=clock, robots=robots, hubs=dict(blue=dict(active=active), red=dict(active=not active)),
                score=dict(blue=dict(total=0), red=dict(total=0)), fuel=dict(count=len(fuel), where=[0] * len(fuel), pos=[c for a, b in fuel for c in (a, .075, b)]))


def solid(x, z, low=True):
    """Is a robot's centre here inside the hub, a trench's base, a bar that is too low, or a wall?"""
    off = min(abs(x - S.HUB_X), abs(x + S.HUB_X))
    if abs(x) > S.HALF_X - 0.4 or abs(z) > S.HALF_Z - 0.35:
        return True
    return (off < 1.0 and abs(z) < 0.95) or (off < 0.6 and 2.2 < abs(z) < 3.05) or (off < 0.6 and abs(z) > 2.2 and not low)


def moved(me, a):
    """Where a robot is a decision later. With momentum, as measured: 0.5 m/s less when coasting, twice that against the stick."""
    (x, _, z), (vx, _, vz) = me["pos"], me["vel"]
    top = 1.4 if a[4] and x < EDGE else 4.0                  # the game slows a robot that shoots
    wx, wz = top * a[0] - vx, top * a[1] - vz
    most = min(1.0, (0.5 if push(a) < 0.1 else 1.0) / max(1e-6, math.hypot(wx, wz)))
    return x + 0.1 * (vx + most * wx), z + 0.1 * (vz + most * wz)


def run(d, v, ticks, seen=None, before=None, high=None):
    """Drive robot 0 for this many decisions. It collects, shoots and passes fuel, and pushes what it does not collect."""
    me, outs, r, load = v["robots"][0], [], d.robot, float(v["robots"][0]["hopperFuel"])
    hood = 0                                                 # up while it shoots or passes, and half a second longer
    for i in range(ticks):
        low = len(fits(r, me["special"], me["hopperFuel"], hood > 0)) == 4        # as it is now: hoppers fold, and nets empty
        if before:
            before(i, v)
        a = d.advise(v, me)
        outs.append(a)
        hood = 5 if a[4] else max(0, hood - 1)
        me["special"] = me["special"] != (a[7] > 0.5)
        x, _, z = me["pos"]
        nx, nz = moved(me, a)
        nx, nz = (nx, nz) if not solid(nx, nz, low) else (nx, z) if not solid(nx, z, low) else (x, nz) if not solid(x, nz, low) else (x, z)
        me["vel"] = [(nx - x) * 10, 0, (nz - z) * 10]
        me["pos"] = [nx, 0, nz]
        if a[4]:
            load = max(0.0, load - r["fire"] / 10)
        balls, floor = v["fuel"]["pos"], []
        for k in range(0, len(balls), 3):
            bx, bz = balls[k], balls[k + 2]
            gap = math.dist((bx, bz), (nx, nz))
            if gap < 0.45:
                if a[3] and load + 1 <= me["hopperCapacity"]:
                    load += 1
                    continue
                step = math.dist((nx, nz), (x, z))
                if step > 0.01:
                    bx, bz = nx + 0.5 * (nx - x) / step, bz + (nz - z)
            floor += [bx, .075, bz]
        v["fuel"].update(pos=floor, where=[0] * (len(floor) // 3), count=len(floor) // 3)
        me["hopperFuel"] = int(load)
        if seen is not None:
            seen.append((nx, nz))
        if high is not None and not low:
            high.append((nx, nz))
    return outs


push = lambda a: math.hypot(*a[:2])
PILE = spread(150, -1.5, 1.5, -1.5, 1.5)


def test_training_never_sees_it():
    for name in ("driver", "train", "human", "model", "live", "play", "replay"):
        assert "advanced" not in (ROOT / "frs_ai" / f"{name}.py").read_text(encoding="utf8"), name


# 1
def test_intake_goes_in_while_shooting_unless_it_still_collects():
    for label in ("254", "1690"):
        a = run(AdvancedDriver(robot(label)), match([bot(0, label, -5.9, 0.0, hop=40)], active=True), 5)[-1]
        assert a[4] and a[9] and not a[3]
    a = run(AdvancedDriver(robot("1690")), match([bot(0, "1690", -5.9, 0.0, hop=20)], spread(90, -7.2, -4.5), active=True), 3)[-1]
    assert a[4] and a[3] and not a[9]                        # collecting and shooting at once
    a = run(AdvancedDriver(robot("254")), match([bot(0, "254", 0.0, 0.0, hop=5)], PILE, active=True), 1)[-1]
    assert a[3] and not a[9]


def test_3006_shoots_with_its_intake_out():
    outs = run(AdvancedDriver(robot("3006")), match([bot(0, "3006", -5.9, 0.0, hop=40)], active=True), 12)
    assert all(a[4] and a[3] and not a[9] for a in outs[4:])   # pulled in, it is in the way of the shots


def test_an_extended_hopper_folds_once_the_load_fits():
    first = lambda hop: next((i for i, a in enumerate(run(AdvancedDriver(robot("5460")), match([bot(0, "5460", -5.2, 1.5, hop=hop, special=True, state="SHOOTING")], active=True), 15)) if a[7]), None)
    assert first(48) == 0 and first(69) > 8                  # 21 balls too many, at 18 a second


# 2
@pytest.mark.parametrize("label", ["254", "1690", "6328", "2910 V2"])
def test_full_speed_while_passing(label):
    r = robot(label)
    a = AdvancedDriver(r).act(v := match([bot(0, label, 0.0, 0.0, hop=r["capacity"] * 0.8)], [(-1.8, 1.0)] * 9), v["robots"][0])
    assert a[4] and push(a) > 0.95


# 3
def test_shoots_on_the_way_to_the_nearest_exit():
    d, v = AdvancedDriver(robot("1690")), match([bot(0, "1690", -7.4, 2.6, hop=45)], active=True)
    outs = run(d, v, 28)
    x, _, z = v["robots"][0]["pos"]
    assert all(a[4] for a in outs) and x < EDGE and abs(x + S.HUB_X + 1.5) < 0.4 and min(abs(z - n) for n in (1.55, 3.4)) < 0.3
    assert push(outs[8]) > 0.3
    d, v = AdvancedDriver(robot("1690")), match([bot(0, "1690", -7.0, 2.6, hop=40)], spread(90, -7.5, -5.5, -3, -1), active=True)
    run(d, v, 25)
    assert v["robots"][0]["pos"][2] < 2.0                     # fuel in our zone comes first
    a = run(AdvancedDriver(robot("254")), match([bot(0, "254", -5.9, 0.0, hop=70)], active=True), 10)[-1]
    assert a[4] and 0.2 < push(a) <= 0.4                     # as measured


# 4
@pytest.mark.parametrize("lane", [3.4, -3.4])
def test_plows_a_strip_of_fuel_home(lane):
    """It stops outside: the fuel it pushes rolls on through the trench. So a robot that does not fit through can do it too."""
    row = [(-1.5 + 0.12 * i, lane + 0.1 * (i % 3 - 1)) for i in range(30)]
    for label in ("2910 V2", "604"):
        d, seen, outs = AdvancedDriver(robot(label)), [], []
        v = match([bot(0, label, 0.0, 0.0, hop=40)], row)
        while not d.halting and len(seen) < 80:
            outs += run(d, v, 1, seen=seen)
        assert d.halting and max(x for x, _ in seen) > 1.7   # got behind it first
        assert all(abs(z - lane) < 0.45 for x, z in seen[-6:]) and seen[-6][0] - seen[-1][0] > 1.0
        assert not any(a[9] for a in outs)                   # with the intake out, as everywhere in mid-field
        run(d, v, 12, seen=seen)
        assert min(x for x, _ in seen) > -S.HUB_X + 1.0 and d.plowing is None


def test_brings_fuel_out_of_the_opponents_zone():
    row = [(4.8 + 0.1 * i, 3.4) for i in range(20)]
    d, seen = AdvancedDriver(robot("1690")), []
    run(d, match([bot(0, "1690", 6.9, 3.0, hop=46)], row, active=True), 60, seen=seen)
    assert all(abs(z - 3.4) < 0.3 for x, z in seen if 3.0 < x < 4.3) and min(x for x, _ in seen) < 0


# 5
@pytest.mark.parametrize("label", ["5460", "1678", "498", "1114", "2481", "9999", "6328"])
def test_robots_that_do_not_fit_stay_out_of_the_trench(label):
    r, seen = robot(label), []
    row = [(-1.5 + 0.12 * i, 3.4) for i in range(40)]
    for x, z, active, hop in ((0.0, 3.4, True, 70), (0.0, 3.2, False, 70), (-6.0, 3.4, True, 0), (-5.6, -3.4, True, 3)):
        v, mine = match([bot(0, label, x, z, hop=min(hop, r["capacity"] - 5), special=True)], row, active=active), []
        run(AdvancedDriver(r), v, 60, seen=mine, high=seen)
        assert not active or any((a < -S.HUB_X) == (x > -S.HUB_X) for a, _ in mine)     # and it still gets to the other side
    assert not [p for p in seen if abs(abs(p[0]) - S.HUB_X) < 0.8 and abs(p[1]) > 2.2]


def test_folded_hoppers_fit():
    assert len(fits(robot("1678"), False)) == 4 and len(fits(robot("1678"), True)) == 2 and len(fits(robot("1114"), False)) == 2


# 6
def test_never_climbs():
    import asyncio
    from frs_ai import hardcoded
    for r in POOL:
        for phase in ("auto", "shift1", "shift4", "endgame"):
            for x in (-7.6, -5.0, 0.0, 6.0):
                v = match([bot(0, r["label"], x, 0.3, hop=20)], PILE, active=True, clock=10, phase=phase)
                assert not any(a[6] for a in run(AdvancedDriver(r), v, 3))

    class Climber(Driver):
        def advise(self, view, me): return [0.0] * 6 + [1.0, 0.0, 0.0, 0.0]

    class Win:
        n, sent = 0, []
        async def start_solo(self, r): pass
        async def release(self): pass
        async def send(self, inp, mode): self.sent.append(inp)
        async def state(self):
            self.n += 1
            return dict(match([bot(0, "254", 0, 0)]), phase="shift1" if self.n < 4 else "over", localId=0)
    hardcoded.DRIVERS["climber"] = Climber
    try:
        asyncio.run(hardcoded.drive(Win(), robot("254"), 5, name="climber"))
    finally:
        del hardcoded.DRIVERS["climber"]
    assert len(Win.sent) == 3 and not any(i["climb"] for i in Win.sent)


# 7
def test_sticks_ease_in_while_shooting_by_rating():
    step = lambda label: limit(robot(label), [0, 0, 0], [1, 0, 1])
    good, poor = step("1690"), step("2481")
    assert good[0] > 2 * poor[0] > 0 and good[2] > 2 * poor[2] > 0 and good[0] < 0.2
    assert limit(robot("254"), [1, 0, 1], [0, 0, 0]) == [0, 0, 0]                      # braking is free
    turned = limit(robot("1690"), [0.5, 0, 0], [0, 0.5, 0])
    assert 0.3 < turned[0] < 0.5 and 0 < turned[1] < 0.2
    outs = run(AdvancedDriver(robot("1690")), match([bot(0, "1690", -7.4, -2.6, hop=45)], active=True), 25)
    for a, b in zip(outs, outs[1:]):
        assert math.dist(a[:2], b[:2]) < 0.17 or push(b) < push(a)


# 8
def foe(x, z, **k):
    return bot(1, "1690", x, z, alliance="red", **k)


def clumsy(x, z, **k):
    """One that shoots badly on the move: only those are worth hitting."""
    return bot(1, "2481", x, z, alliance="red", **k)


def dumper(x, z, **k):
    return bot(1, "7558", x, z, alliance="red", **k)


def test_blocks_the_way_from_the_zone_the_opponent_wants_to_reach():
    for (ox, oz, vx), start, side in (((5.2, 1.6, -1.0), 2.0, -1), ((2.2, 1.6, 1.0), 1.0, 1), ((2.2, -3.3, 0.5), 1.0, 1)):
        v = match([bot(0, "254", start, 0.0, hop=60), foe(ox, oz, hop=5 if ox > 4 else 30, vel=(vx, 0))], clock=24.0)
        d = AdvancedDriver(robot("254"))
        run(d, v, 60)
        x, _, z = v["robots"][0]["pos"]
        lane = min((1.55, -1.55, 3.4, -3.4), key=lambda n: abs(n - oz))
        assert d.target == 1 and abs(x - S.HUB_X - side * STAND) < 0.45 and abs(z - lane) < 0.7, (x, z)


def test_defends_only_with_a_load_and_only_while_its_hub_is_inactive():
    def target(hop=60, active=False, clock=20.0, mates=()):
        v = match([bot(0, "254", 0.0, 0.0, hop=hop), foe(2.0, 1.5, hop=30), *(bot(2 + i, "254", x, 0, hop=60) for i, x in enumerate(mates))], PILE, active, clock)
        d = AdvancedDriver(robot("254"))
        d.act(v, v["robots"][0])
        return d.target
    assert target() == 1
    assert target(hop=10) is None and target(active=True) is None and target(clock=3.0) is None
    assert target(mates=[1.5]) is None                       # a teammate is nearer


def test_builds_its_stock_while_the_opponent_shoots_its_own():
    """No use guarding the exit of a zone full of fuel."""
    v = match([bot(0, "254", 1.5, 1.0, hop=60), foe(6.0, -1.5, hop=5, state="SHOOTING")], [(6.5, -2.0)] * 60 + PILE, clock=22.0)
    d = AdvancedDriver(robot("254"))
    d.act(v, v["robots"][0])
    assert d.target is None and d.passing


def test_goes_home_for_good_once_it_is_time():
    v, d = match([bot(0, "254", 2.4, 1.5, hop=60), foe(1.5, 1.5, hop=30)], clock=7.0), AdvancedDriver(robot("254"))
    targets = []
    for i in range(60):
        run(d, v, 1)
        v["clock"] -= 0.1
        v["robots"][0]["hopperFuel"] = 60
        targets.append(d.target)
    assert targets[0] == 1 and sum(a != b for a, b in zip(targets, targets[1:])) <= 1        # once it goes, it does not come back


def test_does_not_push_against_a_wall_for_fuel_out_of_reach():
    r, wall = robot("1690"), [(-8.15, -3.4 + 0.05 * i) for i in range(6)]
    v, d, seen = match([bot(0, "1690", -6.0, -3.3, hop=20)], wall, active=True), AdvancedDriver(robot("1690")), []
    run(d, v, 60, seen=seen)
    assert seen[-1][0] > -7.0


def test_bumps_a_shooter_unless_it_is_propped_up():
    def goes(x, z):
        v = match([bot(0, "254", 5.2, -1.6, hop=60), clumsy(x, z, hop=70, state="SHOOTING")], clock=24.0)
        a = AdvancedDriver(robot("254")).act(v, v["robots"][0])
        return a[0] * (x - 5.2) + a[1] * (z + 1.6) > 0.5 * math.dist((x, z), (5.2, -1.6))
    assert goes(6.2, -2.4) and not goes(7.0, 0.0) and not goes(4.4, -3.3)


@pytest.mark.parametrize("label, bumps", [("1690", False), ("4414", False), ("254", False), ("7558", False), ("2481", True), ("2910 V2", True)])
def test_does_not_bump_a_turret_to_spoil_its_shots(label, bumps):
    """A turret goes on aiming while it is pushed around, and so does whoever shoots well on the move: only the others are worth it."""
    v = match([bot(0, "9496", 5.2, -1.6, hop=60), bot(1, label, 6.2, -2.4, alliance="red", hop=70, state="SHOOTING")], clock=24.0)
    d = AdvancedDriver(robot("9496"))
    for _ in range(5):
        d.act(v, v["robots"][0])
    assert d.ramming == bumps


LOOP_FUEL = np.array(spread(260, -1.2, 1.2, -3.0, 3.0))


@pytest.mark.parametrize("x, z", [(-2.4, 1.5), (-1.8, 3.4), (-2.2, -1.5)])
def test_a_trip_is_one_loop_that_leads_into_a_lane(x, z):
    """As people drive it: through the fuel without a stop, and at the end already in line with a lane, facing home."""
    from frs_ai.advanced import LANES, loops
    rate, path, n, lane = loops(LOOP_FUEL, x, z, 0.0, 59, 3.6, 1.6, (3.3, 0.0), 0, 22.0, lambda n: list(LANES), 34.0)
    ways = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(path, path[1:])]
    assert n >= 50 and min(p[2] for p in path) > 1.0                                      # nowhere near a stop
    assert abs(path[-1][1] - lane) < 0.25 and abs(math.sin(ways[-1])) < 0.35 and math.cos(ways[-1]) < 0
    assert max(abs((q - p + math.pi) % (2 * math.pi) - math.pi) for p, q in zip(ways, ways[1:])) < 0.9
    assert all(math.dist(a[:2], b[:2]) < 0.3 for a, b in zip(path, path[1:]))


def test_where_a_loop_crosses_itself_it_goes_on_and_does_not_start_again():
    """It drove in circles with a full hopper: the nearest point was one it had passed long ago."""
    d = AdvancedDriver(robot("254"))
    path = [(math.cos(0.2 * i), math.sin(0.2 * i), 3.0) for i in range(32)] + [(1.0 - 0.2 * i, 0.0, 3.0) for i in range(8)]
    leg = {"path": path, "i": 0}
    for i, (x, z, _) in enumerate(path):
        assert abs(d.reached(leg, x, z) - i) <= 1


def test_shoots_on_its_way_to_the_exit_it_will_use_and_not_always_at_the_bump():
    """254 does not fit under a trench with a full net. It shot at the bump, and drove over to the trench when it was empty."""
    lies = [(-3.4 + 0.15 * i, 3.5) for i in range(20)] + spread(200, -1.0, 1.5, 0.5, 3.6)
    v = match([bot(0, "254", -4.9, 1.6, hop=70)], lies, active=True, clock=22.0)
    d, me, exits, last = AdvancedDriver(robot("254")), v["robots"][0], [], None
    for _ in range(60):
        run(d, v, 1)
        if me["pos"][0] > -S.HUB_X:
            break
        exits.append(d.exit)
        if me["hopperFuel"] > 0:
            last = me["pos"][2]
    assert abs(last - me["pos"][2]) < 0.8                      # it leaves where it was when the last ball was out
    assert sum(a != b for a, b in zip(exits, exits[1:])) <= 2


def test_leaves_a_partner_with_a_load_its_way_home():
    """One stood in front of its lane with a full hopper for 4 seconds while the other picked up what lay around there."""
    scraps = spread(12, -3.0, -1.8, -2.0, -1.0) + spread(80, 0.0, 1.5, 0.5, 3.0)
    v = match([bot(0, "254", -1.4, 0.2, hop=15), bot(2, "1114", -1.6, -1.5, hop=75)], scraps, active=True, clock=20.0, phase="endgame")
    d, seen = AdvancedDriver(robot("254")), []
    run(d, v, 20, seen=seen)
    assert not [q for q in seen if q[0] < -1.6 and abs(q[1] + 1.5) < 0.9]


def test_lets_go_before_it_is_a_pin():
    v = match([bot(0, "254", 5.0, 1.5, hop=60), foe(6.0, 1.5, hop=30, state="SHOOTING")], clock=24.0)
    d, gaps = AdvancedDriver(robot("254")), []
    for _ in range(40):
        a = d.act(v, v["robots"][0])
        me = v["robots"][0]["pos"]
        me[0] += 0.4 * a[0]; me[2] += 0.4 * a[1]
        gap = math.dist(me[::2], (6.0, 1.5))
        if gap < 0.9:
            me[0], me[2] = 6.0 + (me[0] - 6.0) * 0.9 / gap, 1.5 + (me[2] - 1.5) * 0.9 / gap
        gaps.append(math.dist(me[::2], (6.0, 1.5)))
    assert max(gaps[20:]) > 1.8
    held = longest = 0
    for g in gaps:
        held = held + 1 if g < 1.1 else 0
        longest = max(longest, held)
    assert longest < 30


def test_goes_round_an_opponent_who_blocks():
    for start in ((0.0, 1.5), (-1.5, 1.55)):
        v = match([bot(0, "254", *start, hop=70), foe(-S.HUB_X - STAND, 1.55)], active=True)

        def mirror(i, v):                                    # it follows us, but only so fast
            x, _, z = v["robots"][0]["pos"]
            o = v["robots"][1]["pos"]
            o[2] += max(-0.1, min(0.1, z - o[2]))
        run(AdvancedDriver(robot("254")), v, 90, before=mirror)
        assert v["robots"][0]["pos"][0] < EDGE


# all of it
def test_red_plays_like_blue():
    for r in ("254", "1690", "1678"):
        for active, x, hop in ((True, -5.5, 30), (False, 0.0, 60), (False, 2.0, 45), (True, 1.0, 45)):
            v = match([bot(0, r, x, 1.0, hop=min(hop, robot(r)["capacity"])), foe(2.5, 1.0, hop=20)], PILE, active)
            w = match([bot(0, r, -x, -1.0, "red", min(hop, robot(r)["capacity"]), math.pi), bot(1, "1690", -2.5, -1.0, "blue", 20)],
                      [(-a, -b) for a, b in PILE], not active)
            assert AdvancedDriver(robot(r)).advise(v, v["robots"][0]) == pytest.approx(AdvancedDriver(robot(r)).advise(w, w["robots"][0]), abs=1e-3)


@pytest.mark.parametrize("label", ["254", "1690", "1678", "2481"])
@pytest.mark.parametrize("active", [True, False])
def test_never_gets_stuck_between_the_zones(label, active):
    for x, z in ((-7.6, 3.0), (-3.9, -1.5), (-3.2, 3.4), (0.0, 0.0), (3.6, -1.5), (6.5, -2.5)):
        for hop in (0, 60 if label != "1690" else 45):
            if solid(x, z, len(fits(robot(label), True, hop)) == 4):
                continue
            v, seen = match([bot(0, label, x, z, hop=hop, special=label == "1678")], [(-1.0, 2.0), (1.0, -2.0), (0.5, 3.0)] * 9, active, clock=24.0), []
            run(AdvancedDriver(robot(label)), v, 60, seen)
            for i, b in enumerate(seen[25:]):                  # a whole trip in between is no standing still
                assert min(abs(abs(b[0]) - S.HUB_X), 9) > 0.8 or max(math.dist(a, b) for a in seen[i:i + 25]) > 0.3, (x, z, hop, b)


def test_overfull_nets_stay_out_of_the_trench():
    from frs_ai.advanced import NETS
    assert len(NETS) == 19 and set(NETS) <= {r["label"] for r in ALL}
    for label in ("254", "2056", "4414"):
        r = robot(label)
        assert len(fits(r, False, r["capacity"])) == 2 and len(fits(r, False, 0)) == 4
        v, high = match([bot(0, label, 0.0, 3.3, hop=r["capacity"])], [(-2.0, 3.4)] * 20, active=True), []
        run(AdvancedDriver(r), v, 25, high=high)
        assert high and not [p for p in high if abs(abs(p[0]) - S.HUB_X) < 0.8 and abs(p[1]) > 2.2]


def test_keeps_a_part_over_the_line_in_auto_with_an_opponent_near():
    """Beyond the line altogether, touching an opponent is a foul: its middle stays within half a robot of it."""
    for fz in (-1.0, 1.0):
        v, seen = match([bot(0, "254", -3.8, 3.4), foe(1.6, fz)], spread(200, -1.5, 3.0, -2, 2), active=True, phase="auto"), []
        run(AdvancedDriver(robot("254")), v, 80, seen=seen)
        assert -0.6 < max(x for x, _ in seen) < 0.35          # and room to be pushed


def test_crosses_the_line_in_auto_while_nobody_is_near_and_comes_back():
    v, d, seen = match([bot(0, "254", -1.5, 0.0), foe(7.0, 3.0)], spread(120, 0.9, 2.6, -2, 2), active=True, phase="auto"), AdvancedDriver(robot("254")), []
    run(d, v, 12, seen=seen)
    assert max(x for x, _ in seen) > 0.6
    me, other = v["robots"]
    me["hopperFuel"] = 10
    for _ in range(12):                                      # comes up close
        other["pos"][0], other["pos"][2] = me["pos"][0] + 1.8, me["pos"][2]
        run(d, v, 1)
    assert v["robots"][0]["pos"][0] < 0.46


@pytest.mark.parametrize("hop, clock", [(46, 14.0), (20, 13.0), (0, 12.0), (0, 2.0)])
def test_goes_back_out_after_the_first_load_of_auto(hop, clock):
    """As in a live match of 254: 24 balls in the depot and 20 missed ones, and mid-field half full. It went to the depot."""
    home = spread(24, -8.1, -7.5, -2.6, -1.6) + spread(20, -7.8, -5.0, 1.0, 3.6)
    v = match([bot(0, "254", -5.2, 1.55, hop=hop, state="SHOOTING" if hop else "IDLE")], home + spread(220, -2.0, 2.0, -3.0, 3.0), active=True, clock=clock, phase="auto")
    d = AdvancedDriver(robot("254"))
    d.firing = hop > 0
    run(d, v, 1)
    assert not d.clearing


def test_a_blocker_does_not_dither_between_lanes():
    v, d, posts = match([bot(0, "254", 2.4, -1.5, hop=60), foe(5.4, -2.45)], clock=24.0), AdvancedDriver(robot("254")), set()
    for i in range(20):
        v["robots"][1]["pos"][2] = -2.45 + (0.1 if i % 2 else -0.1)
        d.act(v, v["robots"][0])
        if i > 3:                                            # it makes sure first
            posts.add(d.post)
    assert len(posts) == 1


def test_collects_without_swaying():
    """Through a wide cloud it turns less than the basic driver, and still collects as much, or more."""
    def play(cls, seed):
        v = match([bot(0, "254", -2.4, -2.0)], spread(300 + seed, -2.2, 2.2, -2.6, 2.6), active=True)
        d, seen, turned, bent, held = cls(robot("254")), [], 0.0, 0, 0
        me = v["robots"][0]
        yaw = math.pi                                        # the intake is on the -x end: facing +x
        for _ in range(28):
            me["quat"] = [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]
            a = run(d, v, 1, seen=seen)[-1]
            yaw -= 0.45 * a[2]
            turned += 0.45 * abs(a[2])
            held = max(held, me["hopperFuel"])               # the most on board: the advanced one is shooting by the end of this
        ways = [math.atan2(q[1] - p[1], q[0] - p[0]) for p, q in zip(seen, seen[1:]) if math.dist(p, q) > 0.05]
        bent = sum(abs((q - p + math.pi) % (2 * math.pi) - math.pi) > 0.35 for p, q in zip(ways, ways[1:]))
        for late in range(28, 70):                             # and then home with it
            if me["pos"][0] < EDGE - 0.5:
                break
            me["quat"] = [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]
            yaw -= 0.45 * run(d, v, 1)[0][2]
        return turned, bent, held, late
    new, old = ([sum(x) / 8 for x in zip(*(play(c, s) for s in range(8)))] for c in (AdvancedDriver, Driver))
    print("turned, bends, fuel, home at:", new, old)
    # 1.4 and not 1.35: with a load it keeps the lane it chose (KEEPS_LANE), which costs 0.15 s here
    assert new[0] < 0.85 * old[0] and new[2] > 0.8 * old[2] and new[3] < 1.4 * old[3]


def heading(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def turned(d, v, ticks):
    """Like run(), and the robot turns as it is told. Gives its heading (that of the intake) after every decision."""
    me, faces = v["robots"][0], []
    side = me["alliance"] == "blue"
    for _ in range(ticks):
        yaw = live.facing(me) - 0.45 * run(d, v, 1)[-1][2] - math.pi
        me["quat"] = [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]
        faces.append(live.facing(me))
    assert side
    return faces


@pytest.mark.parametrize("label, back", [("254", math.pi), ("9496", 0.0)])
def test_dumpers_turn_to_the_hub_before_they_get_home(label, back):
    v, d = match([bot(0, label, 1.5, 1.5, hop=robot(label)["capacity"], yaw=0.5)], active=True), AdvancedDriver(robot(label))
    me = v["robots"][0]
    while me["pos"][0] > EDGE:
        face = turned(d, v, 1)[-1]
    hub = math.atan2(1.8, 2.3)                               # from about (-5.9, 1.8)
    assert heading(face, hub + back) < 0.35


def test_the_intake_leads_into_the_fuel():
    """Whatever way it faces at first, also at the depot by the wall: it never drives a pass with another side in front."""
    for seed, (x, z, yaw) in enumerate(((-5.5, 0.0, 0.0), (-6.5, -2.0, 1.5), (-5.2, 3.0, 3.0), (-5.5, -3.3, -1.5))):
        v = match([bot(0, "254", x, z, yaw=yaw)], spread(40, -8.0, -7.2, -3.6, -1.6) + spread(20, -7.8, -5.0, 1.5, 3.6), active=True, phase="endgame", clock=7.0)
        d, me = AdvancedDriver(robot("254")), v["robots"][0]
        behind = 0
        for _ in range(60):
            face = turned(d, v, 1)[-1]
            dx, dz = d.last[:2]
            brakes = dx * me["vel"][0] + dz * me["vel"][2] < 0
            if d.leg and d.leg["on"] and math.hypot(dx, dz) > 0.3 and math.hypot(me["vel"][0], me["vel"][2]) > 0.5 and not brakes:
                behind += heading(face, math.atan2(-dz, dx)) > 1.2
        assert behind <= 3, seed                             # still turning as it sets out
        assert v["fuel"]["count"] <= 26                      # of 60; with real acceleration as fast as in straight passes (18 against 18 left)


def test_holds_the_exit_and_does_not_mirror():
    v, d, at = match([bot(0, "254", 2.4, 2.4, hop=60), foe(6.6, 2.0, vel=(-1, 0))], clock=24.0), AdvancedDriver(robot("254")), []
    for i in range(40):
        v["robots"][1]["pos"][2] = 2.0 + math.sin(i / 3)     # it wanders about in there
        run(d, v, 1, seen=at)
    assert d.target == 1 and max(z for _, z in at[10:]) - min(z for _, z in at[10:]) < 0.3
    v["robots"][1].update(pos=[4.9, 0, 3.4], vel=[-1, 0, 0])
    run(d, v, 12, seen=at)
    assert abs(at[-1][1] - 3.4) < 0.3


def test_a_turret_takes_the_stock_away_from_a_turret():
    stock = spread(76, 5.2, 7.0, 0.5, 2.8)
    def play(label, other, mid=PILE[:20]):
        v = match([bot(0, label, 5.0, 1.5, hop=20), bot(1, other, 7.0, -2.5, "red", hop=10, state="INTAKING")], stock + mid, clock=22.0)
        d, raids, outs = AdvancedDriver(robot(label)), [], []
        for _ in range(20):
            outs += run(d, v, 1)
            raids.append(d.raiding)
        return raids, outs, v["fuel"]["count"]
    raids, outs, left = play("1690", "2056")
    # until too little is left there to be worth it
    assert all(raids[:12]) and sum(a[4] for a in outs) > 8 and all(a[3] for a in outs[:12]) and left < 76 + 20 - 25
    # Its stock also with plenty in mid-field, whoever's it is
    assert any(play("1690", "2056", spread(120, -2.0, 2.0, -3.0, 3.0))[0])
    assert any(play("1690", "254", spread(200, -2.0, 2.0, -3.0, 3.0))[0])


def test_a_trip_out_beats_scattered_fuel_at_home():
    """Ten balls spread over the zone, and plenty in mid-field: shoot the load and go out."""
    scraps = [(-7.3 + 0.9 * (i % 4), -3.2 + 1.5 * (i // 2)) for i in range(10)]
    for label in ("254", "1690"):
        v, d = match([bot(0, label, -5.8, 1.5)], scraps + PILE, active=True), AdvancedDriver(robot(label))
        seen = []
        run(d, v, 45, seen=seen)
        assert max(x for x, _ in seen) > -1.5 and v["robots"][0]["hopperFuel"] > 25, label
    # a real pile at home still comes first
    v, d = match([bot(0, "254", -5.8, 1.5)], spread(100, -7.0, -5.2, 1.6, 3.3) + PILE, active=True), AdvancedDriver(robot("254"))
    run(d, v, 15)
    assert v["robots"][0]["pos"][0] < EDGE and v["robots"][0]["hopperFuel"] > 10


def test_does_not_go_home_early_to_wait():
    """Full with time to spare: pass on what can be replaced. And be home, full, when the hub opens."""
    v, d, home = match([bot(0, "254", 0.0, 0.5, hop=72)], spread(300, -2.5, 2.5, -3.0, 3.0), clock=13.0), AdvancedDriver(robot("254")), None
    fed = 0
    while v["clock"] > 2.0:
        fed += run(d, v, 1)[0][4]
        v["clock"] -= 0.1
        if v["robots"][0]["pos"][0] > EDGE:
            home = v["clock"]                                # when it was last outside
    assert fed > 5 and home < 5 and v["robots"][0]["hopperFuel"] > 40, (fed, home, v["robots"][0]["hopperFuel"])


def test_goes_on_shooting_just_after_the_hub_closes():
    fire = lambda clock: run(AdvancedDriver(robot("254")), match([bot(0, "254", -5.8, 1.5, hop=40)], clock=clock), 3)[-1][4]
    assert fire(24.5) and fire(23.4) and not fire(22.5)


@pytest.mark.parametrize("label, side", [("254", -1), ("9496", 1)])
def test_dumpers_creep_into_a_pile_while_they_shoot(label, side):
    """One that shoots backwards has its intake away from the hub, so a pile behind it; the other way round for 9496."""
    x, z = -5.8, 1.5
    ux, uz = (-S.HUB_X - x) / math.hypot(-S.HUB_X - x, z), -z / math.hypot(-S.HUB_X - x, z)      # towards the hub
    if side > 0:
        x, z = x - 1.0 * ux, z - 1.0 * uz                    # it has to be able to go forward
    pile = [(x + side * (0.5 + 0.1 * i) * ux, z + side * (0.5 + 0.1 * i) * uz) for i in range(14)] + [(x + side * (0.6 + 0.12 * i) * ux + 0.12 * j * uz, z + side * (0.6 + 0.12 * i) * uz - 0.12 * j * ux) for i in range(12) for j in range(-4, 5)]
    yaw = math.atan2(-side * uz, side * ux)
    v, d = match([bot(0, label, x, z, hop=60, yaw=yaw)], pile, active=True), AdvancedDriver(robot(label))
    outs = run(d, v, 8)
    both = [a for a in outs if a[4] and a[3] and 0.05 < push(a) <= tempo(robot(label)) + 0.01]
    assert len(both) >= 4 and not any(a[9] for a in both)
    # without a pile it stands still with the intake in
    outs = run(AdvancedDriver(robot(label)), match([bot(0, label, -5.9, 1.4, hop=60, yaw=yaw)], active=True), 8)
    assert all(a[9] for a in outs[-3:])


def test_shooters_on_the_move_leave_as_they_shoot():
    for r in map(known, ALL):
        if tempo(r) < 0.17 or not r["fire"] or r["capacity"] < 5:
            continue
        v, d = match([bot(0, r["label"], -7.2, 2.6, hop=r["capacity"])], active=True), AdvancedDriver(r)
        while v["robots"][0]["hopperFuel"] and v["robots"][0]["pos"][0] < -5.4:
            v["clock"] -= 0.1
            assert v["clock"] > 5, r["label"]
            a = run(d, v, 1)[0]
        assert v["robots"][0]["pos"][0] > -7.0, r["label"]


@pytest.mark.parametrize("label", [r["label"] for r in POOL])
def test_the_hood_is_down_in_the_trench(label):
    """Shooting or passing raises it, and only a few robots fit under the bar like that."""
    assert len(fits(robot(label), False, 0, hood=True)) == (4 if label in A.FLAT else 2)
    for z in (3.4, -3.4):
        for clock in (22.0, 9.0):
            row = [(-2.5 + 0.15 * i, z) for i in range(30)]
            v, d = match([bot(0, label, 2.0, z, hop=robot(label)["capacity"] // 2)], row + PILE, clock=clock), AdvancedDriver(robot(label))
            for _ in range(90):
                a, (x, _, zz) = run(d, v, 1)[0], v["robots"][0]["pos"]
                v["clock"] = max(3.0, v["clock"] - 0.1)
                if label not in A.FLAT and abs(zz) > 2.4 and abs(abs(x) - S.HUB_X) < 0.9:
                    assert not a[4], (z, x, clock)


def sweep(label, x, z, yaw, balls, ticks):
    """Drive at home on a field where only the front of a robot, its intake, takes balls in. The rest pushes them."""
    r, v = robot(label), match([bot(0, label, x, z, yaw=yaw)], [], active=True)
    d, me, left = AdvancedDriver(r), v["robots"][0], [list(b) for b in balls]
    for _ in range(ticks):
        v["fuel"] = dict(count=len(left), where=[0] * len(left), pos=[c for bx, bz in left for c in (bx, .075, bz)])
        a, (x, _, z), yaw = d.advise(v, me), me["pos"], live.facing(me)
        box = 0.45 * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
        nx, nz = moved(me, a)
        nx, nz = max(-S.HALF_X + box, nx), max(-S.HALF_Z + box, min(S.HALF_Z - box, nz))
        yaw -= 0.4 * a[2]
        ux, uz, keep = math.cos(yaw), -math.sin(yaw), []
        for bx, bz in left:
            along, across = (bx - nx) * ux + (bz - nz) * uz, (bz - nz) * ux - (bx - nx) * uz
            if a[3] and 0.2 < along < 0.75 and abs(across) < 0.42 and me["hopperFuel"] < me["hopperCapacity"]:
                me["hopperFuel"] += 1
                continue
            if abs(along) < 0.45 and abs(across) < 0.45:     # pushed, but never through a wall
                bx, bz = max(-8.19, bx + nx - x), max(-3.95, min(3.95, bz + nz - z))
            keep.append([bx, bz])
        left = keep
        me.update(pos=[nx, 0, nz], vel=[(nx - x) * 10, 0, (nz - z) * 10], quat=[0, math.sin((yaw - math.pi) / 2), 0, math.cos((yaw - math.pi) / 2)])
        if a[4]:
            me["hopperFuel"] = max(0, me["hopperFuel"] - int(r["fire"] / 10))
    return len(left)


@pytest.mark.parametrize("label", ["254", "9496", "1690"])
def test_collects_fuel_that_lies_against_walls_and_in_corners(label):
    wall = [(-8.19 + 0.15 * (i % 3), 1.6 + 0.05 * i) for i in range(47)]
    side = [(-7.6 + 0.06 * i, 3.95 - 0.15 * (i % 3)) for i in range(40)]
    corner = [(-8.19 + 0.15 * (i % 5), -3.95 + 0.15 * (i // 5)) for i in range(25)]
    for balls in (wall, side, corner, wall + corner):
        for x, z, yaw in ((-5.8, 1.5, 0.0), (-5.5, -2.5, 2.0)):
            assert sweep(label, x, z, yaw, balls, 130) <= 0.25 * len(balls), (balls[0], x, z)


def test_no_robot_drives_faster_than_it_can_aim():
    """Dumpers shoot at the measured stick at most, once they have slowed down."""
    for r in map(known, ALL):
        if r["turret"] or not r["fire"] or r["capacity"] < 5:
            continue
        for fuel in ([], spread(60, -7.8, -5.0, 0.5, 3.5)):
            v = match([bot(0, r["label"], -6.6, 2.6, hop=r["capacity"])], fuel, active=True)
            d, me = AdvancedDriver(r), v["robots"][0]
            for _ in range(15):
                (vx, _, vz), a = me["vel"], run(d, v, 1)[0]
                braking = vx * a[0] + vz * a[1] < 0
                assert not a[4] or braking or push(a) <= max(0.03, tempo(r)) + 0.01, r["label"]


def test_1678_keeps_its_intake_out_while_the_hopper_is_extended():
    """No ball leaves it otherwise, neither to score nor to pass. Folded it may pull the intake in."""
    r = robot("1678")
    for x, z, active in ((-5.8, 1.5, True), (0.0, 0.0, False)):
        v = match([bot(0, "1678", x, z, hop=r["capacity"], special=True)], active=active)
        d, me = AdvancedDriver(r), v["robots"][0]
        for _ in range(60):
            extended = me["special"]
            a = run(d, v, 1)[0]
            assert not (a[4] and extended and (a[9] or not a[3]))
    a = run(AdvancedDriver(r), match([bot(0, "1678", -5.8, 1.5, hop=50)], active=True), 5)[-1]
    assert a[4] and a[9]


@pytest.mark.parametrize("label, reach", [("971", 90), ("118", 115), ("5460", 18)])
def test_shooters_that_do_not_turn_all_the_way_keep_the_hub_in_reach(label, reach):
    for fuel in ([], spread(60, -7.8, -5.0, -3.5, -1.5)):
        for yaw in (0.0, 1.5, 3.0, 4.5):
            v = match([bot(0, label, -5.8, 1.5, hop=robot(label)["capacity"], yaw=yaw)], fuel, active=True)
            d, me = AdvancedDriver(robot(label)), v["robots"][0]
            for i in range(40):
                face = turned(d, v, 1)[-1]
                x, _, z = me["pos"]
                if i > 25 and d.firing and me["hopperFuel"]:      # it turns gently while it shoots
                    assert heading(face + math.pi, math.atan2(z, -S.HUB_X - x)) < math.radians(reach), (yaw, i)


@pytest.mark.parametrize("label", [r["label"] for r in POOL if not r["turret"] and r["capacity"] >= 50])
def test_dumpers_leave_the_depot_for_a_full_load(label):
    """Its 24 balls would not half fill them, and stopping to shoot those takes as long as for a full hopper."""
    depot = spread(24, -8.1, -7.5, -2.6, -1.6)
    v = match([bot(0, label, -3.85, -1.55 if robot(label)["tall"] else -3.4)], depot + spread(190, -2.2, -0.2, -3.0, 3.0), active=True, clock=20.0, phase="auto")
    d, me = AdvancedDriver(robot(label)), v["robots"][0]
    for _ in range(36):
        run(d, v, 1)
        v["clock"] -= 0.1
        if d.shot:                                           # it is shooting them already
            break
        assert me["pos"][0] > EDGE - 0.3 or me["hopperFuel"] >= 0.7 * me["hopperCapacity"], me["pos"]
    assert me["hopperFuel"] > 24 or me["pos"][0] < EDGE


def test_dumpers_fill_up_from_a_wall_before_they_shoot():
    """Fuel along a wall is as dense as anywhere: half of the area around it is not field."""
    wall = [(-8.19 + 0.12 * (i % 4), -3.9 + 0.05 * i) for i in range(110)]
    v = match([bot(0, "254", -6.5, -2.5, hop=30, yaw=math.pi)], wall + PILE, active=True)
    d = AdvancedDriver(robot("254"))
    d.clearing = True
    run(d, v, 1)
    assert d.clearing and not d.firing


def test_does_not_wait_for_an_opponent_who_is_still_shooting():
    play = lambda **k: (d := AdvancedDriver(robot("254")), run(d, match([bot(0, "254", 2.4, 1.5, hop=70), rival(5.2, 1.5, **{"hop": 30, **k})], PILE, clock=20.0), 3))[0]
    assert play(state="SHOOTING").target is None and play(state="INTAKING", hop=12, vel=(-1.5, 0)).target == 1


def test_leaves_the_last_few_balls_that_do_not_come_out():
    v, d = match([bot(0, "254", -5.2, 1.55, hop=6)], PILE, active=True), AdvancedDriver(robot("254"))
    d.firing = True
    for i in range(20):
        d.advise(v, v["robots"][0])                          # nothing leaves the hopper
    assert not d.firing
    v["robots"][0]["hopperFuel"], d = 60, AdvancedDriver(robot("254"))
    for i in range(12):                                      # a full one gets the time to aim
        d.advise(v, v["robots"][0])
    assert d.firing


def test_puts_the_intake_out_before_a_trench():
    v, d, seen = match([bot(0, "9785", -7.0, -3.3)], spread(50, -3.6, -2.7, -3.6, -3.2) + spread(60, -2.4, -0.5, -3.05, -2.0), clock=20.0), AdvancedDriver(robot("9785")), 0
    for _ in range(30):
        x = v["robots"][0]["pos"][0]
        a = run(d, v, 1)[0]
        if d.lane == -3.4 and -5.8 < x < -3.0:
            assert a[3] and not a[9], x
            seen += 1
    assert seen > 3 and v["robots"][0]["pos"][0] > -3


def test_backs_out_of_a_trench_it_is_stuck_in():
    v, d = match([bot(0, "9785", -3.9, -3.4)], PILE, clock=20.0), AdvancedDriver(robot("9785"))
    me = v["robots"][0]
    for i in range(60):
        run(d, v, 1)
        if me["pos"][2] < -2.4:                              # this bar lets nothing through
            me["pos"][0] = min(-3.9, me["pos"][0])
    assert me["pos"][0] > -3.0


@pytest.mark.parametrize("label", ["254", "9785", "9496"])
def test_two_small_piles_far_apart_are_not_one_big_one(label):
    """After the first load in auto: the depot and some missed shots, against a full mid-field."""
    home = spread(24, -8.1, -7.5, -2.6, -1.6) + spread(24, -7.8, -5.0, 1.0, 3.6)
    v = match([bot(0, label, -5.2, 1.55)], home + spread(190, -2.4, -0.2, -3.0, 3.0), active=True, clock=12.0, phase="auto")
    d = AdvancedDriver(robot(label))
    run(d, v, 1)
    assert not d.clearing


@pytest.mark.parametrize("label", ["254", "9785", "2910 V2", "1690"])
def test_brakes_when_it_comes_home_to_shoot(label):
    """Over the bump at full speed: stopped, or slow enough to shoot, within a metre, and not past the place."""
    r = robot(label)
    v, d = match([bot(0, label, -2.5, 1.55, hop=r["capacity"], vel=(-4, 0))], active=True), AdvancedDriver(r)
    seen, me = [], v["robots"][0]
    for i in range(25):
        run(d, v, 1, seen=seen)
        if me["pos"][0] < EDGE - 1.2:
            assert math.hypot(*me["vel"][::2]) < 2.0, me["pos"]
    speed = math.hypot(*me["vel"][::2])
    assert min(x for x, _ in seen) > -6.6 and speed < 1.5


@pytest.mark.parametrize("label", ["254", "1690", "9496"])
def test_passes_from_the_opponents_zone_while_it_collects_there(label):
    stock = spread(120, 5.0, 7.0, -2.8, 0.5)
    yaw = 0.0 if label == "9496" else math.pi                # the game turns a dumper's shooter towards home
    v = match([bot(0, label, 4.9, -1.0, hop=robot(label)["capacity"] * 0.7, yaw=yaw), foe(7.4, 3.3, hop=5)], stock, clock=22.0)
    d, me, passed = AdvancedDriver(robot(label)), v["robots"][0], 0
    for _ in range(40):
        turned(d, v, 1)
        passed += d.passing and me["pos"][0] > (0 if label == "9496" else -EDGE)      # its reach ends at their hub
    assert passed > 3 and v["fuel"]["count"] < 112           # it took fuel in there, and passed it out from there


def test_does_not_turn_aside_for_a_handful():
    """Five balls right beside the way, and a real pile farther on."""
    few, many = [(-2.2 + 0.1 * i, -0.9) for i in range(5)], spread(120, -0.6, 1.5, 0.8, 3.0)
    v, d = match([bot(0, "254", -2.6, 1.55)], few + many, active=True), AdvancedDriver(robot("254"))
    run(d, v, 1)
    assert d.leg and d.leg["to"][1] > 0.3 and d.leg["count"] > 5
    # and none at home after a cycle
    v, d = match([bot(0, "254", -5.2, 1.55)], [(-6.5 + 0.1 * i, 2.5) for i in range(6)] + many, active=True), AdvancedDriver(robot("254"))
    run(d, v, 1)
    assert not d.clearing


@pytest.mark.parametrize("wall", [-1, 1])
@pytest.mark.parametrize("label", ["254", "9785", "1690", "1678"])
def test_collects_the_piles_along_the_side_walls_of_mid_field(label, wall):
    """Balls within 40 cm of the wall, as they were left lying in a live match, and a few in the middle."""
    piles = [(-1.8 + 0.1 * (i % 36), wall * (3.7 + 0.12 * (i // 36))) for i in range(108)]
    v = match([bot(0, label, -1.5, 0.5 * wall)], piles + spread(10, -1.0, 1.0, -1.0, 1.0), active=True, clock=20.0)
    d, most = AdvancedDriver(robot(label)), 0
    for _ in range(45):
        turned(d, v, 1)
        most = max(most, v["robots"][0]["hopperFuel"])         # by the end it may be shooting them already
    assert most >= 25


def test_the_pause_after_auto_is_not_being_stuck():
    """The robots are switched off for 3 seconds; it then began transition with a random move of 1.6 seconds."""
    for seed in range(5):
        random.seed(seed)
        v, d = match([bot(0, "254", -7.2, -1.9, hop=3, state="DISABLED")], PILE, active=False, clock=3.0, phase="gap"), AdvancedDriver(robot("254"))
        me = v["robots"][0]
        for _ in range(30):
            d.act(v, me)                                     # it does not move
        assert d.escape[0] == 0
        v["phase"], v["clock"], me["state"] = "transition", 10.0, "IDLE"
        v["hubs"]["blue"]["active"] = True
        d.act(v, me)
        assert d.escape[0] == 0


@pytest.mark.parametrize("first", ["blue", "red"])
@pytest.mark.parametrize("hop", [0, 5])
def test_goes_out_at_the_start_of_transition(first, hop):
    """As in two live matches of 254: some fuel at home, and mid-field nearly full."""
    home = spread(9, -8.1, -7.5, -2.6, -1.6) + spread(35, -7.8, -4.9, -3.0, 3.6)
    v = match([bot(0, "254", -7.2, -1.9, hop=hop)], home + spread(340, -2.0, 2.0, -3.5, 3.5), active=True, clock=9.9, phase="transition")
    v["firstInactive"], d = first, AdvancedDriver(robot("254"))
    run(d, v, 1)
    assert not d.clearing
    run(d, v, 25)
    assert v["robots"][0]["pos"][0] > EDGE


@pytest.mark.parametrize("vz", [4.3, -4.3])
def test_does_not_slide_past_a_lane(vz):
    v, d = match([bot(0, "254", -5.7, -1.55 - 0.28 * vz, hop=10, vel=(1.0, vz))], PILE, active=True, clock=15.0), AdvancedDriver(robot("254"))
    d.lane, seen, me = -1.55, [], v["robots"][0]
    run(d, v, 20, seen=seen)
    assert max((q + 1.55) * math.copysign(1, vz) for p, q in seen if p < -S.HUB_X) < 0.5 and me["pos"][0] > -S.HUB_X


def test_does_not_go_home_with_a_few_balls_as_the_hub_closes():
    for phase, home in (("transition", False), ("endgame", True)):
        v = match([bot(0, "254", -1.8, -1.4, hop=16)], PILE, active=True, clock=4.0, phase=phase)
        v["firstInactive"], d = "blue", AdvancedDriver(robot("254"))
        run(d, v, 15)
        assert (v["robots"][0]["pos"][0] < -3.5) == home, phase


@pytest.mark.parametrize("label", ["9785", "254", "1690", "5460"])
def test_a_pass_along_our_wall_ends_before_the_tower(label):
    """9785 coasted into it at 3.6 m/s in a live match, turned between the uprights, and was stuck for 45 seconds."""
    wall = [(-8.2 + 0.1 * (i % 3), 3.9 - 0.08 * (i // 3)) for i in range(120)]
    v, d, seen = match([bot(0, label, -7.7, 3.3, yaw=math.pi / 2)], wall, active=True, clock=20.0), AdvancedDriver(robot(label)), []
    run(d, v, 30, seen=seen)
    assert min(z for x, z in seen if x < -6.9) > 1.1


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("yaw", [0.0, 1.3, 1.57, 2.4, 4.4, 5.95])
def test_gets_out_of_the_tower(yaw, side):
    """It fits between the uprights only while it is in line with the wall: out of line it can turn, but not drive."""
    v, d = match([bot(0, "9785", side * -7.7, side * 1.6, hop=20)], PILE, active=True, clock=20.0), AdvancedDriver(robot("9785"))
    me = v["robots"][0]
    d.act(v, me)                                             # it came in from this side
    me["pos"][2], me["vel"] = side * 0.4, [0, 0, 0]
    me["quat"] = [0, math.sin((yaw - math.pi) / 2), 0, math.cos((yaw - math.pi) / 2)]
    assert abs((live.facing(me) - yaw + math.pi) % (2 * math.pi) - math.pi) < 0.01
    for _ in range(25):
        x, z = me["pos"][0], me["pos"][2]
        turned(d, v, 1)
        if abs(math.cos(live.facing(me))) > 0.35:
            me["pos"][0], me["pos"][2], me["vel"] = x, z, [0, 0, 0]
        if side * me["pos"][2] > 1.2:
            break
    assert side * me["pos"][2] > 1.2


def test_moves_its_intake_when_the_last_balls_do_not_come_out():
    """5460 stood in front of the hub with 22 balls for 20 seconds in a live match: with its intake in, none came out."""
    v, d = match([bot(0, "5460", -5.15, -1.55, hop=22, yaw=2.3, state="SHOOTING")], active=True, clock=25.0, phase="endgame"), AdvancedDriver(robot("5460"))
    me = v["robots"][0]
    d.firing, out = True, 0
    for _ in range(40):
        a = d.advise(v, me)
        if a[4] and a[3] and not a[9]:
            me["hopperFuel"] = max(0, me["hopperFuel"] - 1)
            out += 1
    assert out >= 20


@pytest.mark.parametrize("label", ["5460", "254", "9785"])
def test_does_not_rock_to_and_fro_in_front_of_the_hub(label):
    v, d = match([bot(0, label, -4.6, -1.5, hop=60, yaw=2.4, vel=(-3.5, 0.0), state="AIMING")], active=True, clock=25.0, phase="endgame"), AdvancedDriver(robot(label))
    d.firing, me, turns, last = True, v["robots"][0], 0, 0.0
    for i in range(40):
        me["hopperFuel"] = 60 - i
        run(d, v, 1)
        vx = me["vel"][0]
        if abs(vx) > 0.5:
            turns += vx * last < 0
            last = vx
    assert turns <= 1 and math.hypot(*me["vel"][::2]) < 0.6


def test_gives_up_a_defence_that_holds_nobody():
    """The opponent is through and shoots; 9785 went on chasing it for 12 seconds."""
    v, d = match([bot(0, "9785", 5.2, 2.8, hop=36), foe(5.6, 1.4, hop=60, state="SHOOTING")], PILE, clock=22.0), AdvancedDriver(robot("9785"))
    held = 0
    for i in range(100):
        v["robots"][1]["pos"] = [5.6, 0, 2.4 * math.sin(i / 5)]      # too fast to hit
        me = v["robots"][0]
        run(d, v, 1)
        if math.dist(me["pos"][::2], v["robots"][1]["pos"][::2]) < 2.2:
            me["pos"] = [7.0, 0, -v["robots"][1]["pos"][2]]
        held += d.target is not None
    assert held <= 60


def test_goes_on_bumping_a_shooter_while_it_hits_it():
    """Bumping counted as defending in vain: after 5 seconds it stood by for the rest of the shift."""
    v, d = match([bot(0, "7558", 5.2, 1.0, hop=12), clumsy(6.0, 1.4, hop=50, state="SHOOTING")], PILE, clock=24.0), AdvancedDriver(robot("7558"))
    aims = 0
    for _ in range(90):
        run(d, v, 1)
        aims += d.target == 1
    assert aims >= 85


def test_defence_comes_before_stealing():
    stock = spread(90, 5.4, 7.4, -3.0, -1.0)
    v = match([bot(0, "7558", 5.0, -1.2, hop=8), clumsy(5.6, 1.0, hop=50, state="SHOOTING")], stock, clock=22.0)
    d = AdvancedDriver(robot("7558"))
    d.raiding = True
    for _ in range(5):
        a = d.act(v, v["robots"][0])
    assert d.ramming and not d.raiding and a[1] > 0
    v["robots"][1].update(pos=[7.0, 0, 3.0], state="INTAKING", hopperFuel=5)       # nothing to defend: on with it
    d.act(v, v["robots"][0])
    assert d.raiding


def test_resets_beside_the_hub_after_a_blocked_lane():
    """Not left standing at a lane the other has given up: from beside the hub every lane is near."""
    v, d, me, o = held()
    d.act(v, me)
    assert abs(d.post - 1.55) < 0.35
    o.update(pos=[6.6, 0, 0.6], vel=[0, 0, 0])
    a = d.act(v, me)
    assert d.hold and abs(d.post) < 1.4 and me["pos"][0] < S.HUB_X


@pytest.mark.parametrize("label, z", [("5460", -1.5), ("5460", 1.5), ("254", 1.5), ("1690", 1.5)])
def test_frees_stuck_balls_with_its_intake(label, z):
    """Out and in again, for over a second each: the parts take that long. Driving to and fro costs accuracy, so that comes last."""
    v, d, seen, outs = match([bot(0, label, -5.1, z, hop=22, yaw=2.3, state="SHOOTING")], active=True, clock=25.0, phase="endgame"), AdvancedDriver(robot(label)), [], []
    me, d.firing = v["robots"][0], True
    run(d, v, 5)
    for _ in range(32):
        me["hopperFuel"] = 22
        outs += run(d, v, 1, seen=seen)
    ins = "".join("o" if a[3] else "i" for a in outs)
    assert "o" * 11 in ins and "i" * 11 in ins[ins.index("o"):] and max(math.dist(p, seen[-1]) for p in seen[8:]) < 0.3
    for _ in range(25):
        me["hopperFuel"] = 22
        run(d, v, 1, seen=seen)
    assert max(math.dist(p, seen[30]) for p in seen) > 0.3 or not d.firing     # nothing helped: drive, or leave with them


# --- from matches against a person
def rival(x, z, **k):
    return bot(1, "254", x, z, alliance="red", **k)


@pytest.mark.parametrize("start, tail", [((-5.2, 1.5), 1), ((-2.0, 1.55), -1), ((-3.8, 1.45), 1)])
def test_gives_up_a_blocked_bump_within_a_second(start, tail):
    """It went on pushing against a robot on the bump for 10 seconds: up there it had forgotten its lane."""
    hop = 0 if tail > 0 else 70
    v = match([bot(0, "254", *start, hop=hop), rival(-S.HUB_X + tail * 0.9, 1.5)], [(0.5, z / 4) for z in range(-12, 13)] * 3, active=True)
    d, held = AdvancedDriver(robot("254")), []

    def wall(i, v):                                          # it does not budge
        me, o = v["robots"][0]["pos"], v["robots"][1]["pos"]
        o[2] += max(-0.12, min(0.12, me[2] - o[2]))
        if math.dist(me[::2], o[::2]) < 1.0:
            me[0] = o[0] - tail * math.sqrt(max(0.0, 1.0 - (me[2] - o[2]) ** 2))
            held.append(i)
    run(d, v, 14, before=wall)
    seen = []
    run(d, v, 90, seen=seen, before=wall)
    assert max(z for _, z in seen) - min(z for _, z in seen) > 1.5
    streak = longest = 0
    for a, b in zip(held, held[1:]):
        streak = streak + 1 if b == a + 1 else 0
        longest = max(longest, streak)
    assert longest < 18                                      # with backing off again


def test_uses_its_own_stock_when_it_is_kept_in():
    """A load lay at home while it tried to get out. For a few balls it goes on trying."""
    d = AdvancedDriver(robot("254"))
    fuel = [(-6.8 + 0.08 * (i % 9), 2.0 + 0.08 * (i // 9)) for i in range(80)] + [(0.1 * i, 0.1 * j) for i in range(12) for j in range(12)]
    v = match([bot(0, "254", -5.0, 0.5), rival(-2.6, 1.5)], fuel, active=True, clock=20.0)
    d.delay = 8.0
    d.act(v, v["robots"][0])
    assert d.clearing


@pytest.mark.parametrize("hop, x, vx, state, holds", [(40, 1.5, 1.0, "INTAKING", True), (3, 5.0, -2.0, "INTAKING", True), (5, 0.5, 0.0, "INTAKING", False), (40, 5.4, 0.0, "SHOOTING", False), (40, 7.5, 0.0, "SHOOTING", False)])
def test_defends_a_fast_scorer_even_with_an_empty_hopper(hop, x, vx, state, holds):
    v = match([bot(0, "254", 0.0, 0.0), rival(x, -2.0, hop=hop, vel=(vx, 0), state=state)], PILE, clock=22.0)
    d = AdvancedDriver(robot("254"))
    for _ in range(3):
        d.act(v, v["robots"][0])
    assert (d.target == 1) == holds


def test_fetches_a_load_before_its_own_shift_all_the_same():
    v = match([bot(0, "254", 0.0, 0.0), rival(1.5, -2.0, hop=40)], PILE, clock=8.0)
    d = AdvancedDriver(robot("254"))
    d.act(v, v["robots"][0])
    assert d.target is None


@pytest.mark.parametrize("label", ["254", "498", "1690", "604"])
def test_never_plows_over_a_bump(label):
    row = [(-1.5 + 0.12 * i, 1.55 + 0.1 * (i % 3 - 1)) for i in range(30)]
    v, d = match([bot(0, label, 0.0, 0.5, hop=robot(label)["capacity"])], row), AdvancedDriver(robot(label))
    for _ in range(60):
        run(d, v, 1)
        assert d.plowing is None or abs(d.plowing) == 3.4


@pytest.mark.parametrize("label", ["254", "1690", "2481"])
def test_shoots_from_its_stock_when_a_thief_comes(label):
    pile = [(-6.9 + 0.08 * (i % 9), 2.5 + 0.08 * (i // 9)) for i in range(120)]
    v = match([bot(0, label, -5.4, 1.3, hop=robot(label)["capacity"]), rival(-1.0, 1.5, vel=(-4.0, 0))], pile, active=True)
    d = AdvancedDriver(robot(label))
    d.act(v, v["robots"][0])
    assert d.nest and math.dist(d.nest, (-6.6, 2.9)) < 1.6 and math.dist(d.nest, (-S.HUB_X, 0)) < 5.1
    w = match([bot(0, label, -5.4, 1.3, hop=robot(label)["capacity"]), rival(6.0, 1.5)], pile, active=True)
    d = AdvancedDriver(robot(label))
    d.act(w, w["robots"][0])
    assert d.nest is None


def test_does_not_run_down_the_wall_away_from_home():
    """It went out through its trench and 4 m along the wall, and needed seconds to get back: a full 254 does not fit under the bar."""
    wall = [(-2.6 + 0.09 * i, 3.75 - 0.12 * (i % 3)) for i in range(50)]
    near = [(-2.2 + 0.1 * (i % 7), 0.6 + 0.1 * (i // 7)) for i in range(56)]
    v = match([bot(0, "254", -5.2, 1.6), rival(5.0, -2.0)], wall + near, active=True)
    d = AdvancedDriver(robot("254"))
    d.act(v, v["robots"][0])
    assert d.leg["to"][0] < -0.5 and abs(d.leg["to"][1]) < 2.6


@pytest.mark.parametrize("label", ["254", "9785", "5460"])
def test_stands_still_while_it_spins_up_and_shoots(label):
    """It took the second before the first shot for a jam, and drove to and fro until it was empty."""
    v, d = match([bot(0, label, -5.1, 1.5, hop=60, yaw=0.8, state="AIMING")], active=True, clock=24.0), AdvancedDriver(robot(label))
    me, seen = v["robots"][0], []
    for i in range(40):
        run(d, v, 1, seen=seen)
        me["hopperFuel"] = 60 - max(0, i - 14)
    assert math.dist(seen[12], seen[-1]) < 0.3 and max(x for x, _ in seen[12:]) - min(x for x, _ in seen[12:]) < 0.3


# --- from the round of all robots
@pytest.mark.parametrize("label", ["604", "4946"])
def test_these_do_not_fit_under_the_bar_either(label):
    assert fits(robot(label), False) == fits(robot(label), True) == (1.55, -1.55)


def test_does_not_lean_on_an_opponent_that_is_in_the_way_of_fuel():
    """2481 and 2046 pushed against one that stood passing for 4 seconds, and that is a pin."""
    v = match([bot(0, "2481", 1.0, 0.4, hop=30), rival(2.4, 2.9, hop=60, state="PASSING")], [(2.0 + 0.1 * (i % 6), 2.6 + 0.1 * (i // 6)) for i in range(60)] + spread(60, -1.5, 0.0, -2.0, 0.0), active=True)
    d, near = AdvancedDriver(robot("2481")), []

    def wall(i, v):
        me, o = v["robots"][0]["pos"], v["robots"][1]["pos"]
        gap = math.dist(me[::2], o[::2])
        if gap < 1.0:
            me[0], me[2] = o[0] + (me[0] - o[0]) / gap, o[2] + (me[2] - o[2]) / gap
        near.append(gap < 1.25)
    run(d, v, 60, before=wall)
    longest = max(len(q) for q in "".join("x" if n else " " for n in near).split(" "))
    assert longest < 25


def test_waits_for_its_shift_without_fidgeting():
    v, d, seen = match([bot(0, "971", -5.0, 1.6, hop=55)], PILE, clock=3.5), AdvancedDriver(robot("971")), []
    run(d, v, 20, seen=seen)
    assert max(math.dist(p, q) for p in seen[10:] for q in seen[10:]) < 0.2


def test_raids_only_for_a_big_pile():
    def raids(label, n):
        v = match([bot(0, label, 1.0, 0.0), foe(7.0, 0.0)], [(6.0 + 0.1 * (i % 10), 1.0 + 0.1 * (i // 10)) for i in range(n)], clock=22.0)
        d = AdvancedDriver(robot(label))
        d.act(v, v["robots"][0])
        return d.raiding
    assert raids("1690", 100) and not raids("1690", 25)
    # 604 passes 8.8 m: from in there that comes down in mid-field, where at least they do not have it. The user: pass from anywhere
    v = match([bot(0, "604", 5.5, 1.5, hop=30), foe(7.0, -2.0)], [(6.0 + 0.1 * (i % 10), 1.0 + 0.1 * (i // 10)) for i in range(100)], clock=22.0)
    d = AdvancedDriver(robot("604"))
    d.act(v, v["robots"][0])
    assert d.passing


@pytest.mark.parametrize("label", ["2056", "1323", "254", "5460", "2481", "604"])
@pytest.mark.parametrize("x, z", [(-4.8, 3.37), (-4.65, -1.56), (-4.7, 1.78), (-4.57, 1.42), (-4.83, 1.35)])
def test_never_stops_short_of_where_it_can_shoot(label, x, z):
    """2056 stood at (-4.8, 3.37) with 31 balls for the whole endgame, 4 cm short of where it may shoot."""
    v, d = match([bot(0, label, x, z, hop=31)], active=True, clock=28.0, phase="endgame"), AdvancedDriver(robot(label))
    d.firing = True
    run(d, v, 45)
    assert v["robots"][0]["hopperFuel"] < 12


# --- from the user's notes on defence, paths and turrets
def test_blocks_broadside_and_stands_still():
    v, d = match([bot(0, "254", 2.6, -1.6, hop=60), rival(5.4, -2.45, hop=5, vel=(-1.0, 0))], clock=24.0), AdvancedDriver(robot("254"))
    me, seen, yaw, turned = v["robots"][0], [], 0.3, 0.0
    for i in range(45):
        me["quat"] = [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]
        a = run(d, v, 1, seen=seen)[0]
        yaw -= 0.4 * a[2]
        turned += abs(a[2]) if i > 25 else 0
    assert d.target == 1 and abs(math.sin(yaw)) > 0.95 and a[3]                 # its long side towards them, with the intake out
    assert turned < 0.1 and max(math.dist(p, seen[-1]) for p in seen[25:]) < 0.15


def test_hits_a_shooter_on_a_corner():
    def aim(hop, label="2481"):
        v = match([bot(0, "254", 5.0, -2.0, hop=hop), bot(1, label, 6.2, -2.4, "red", hop=40, state="SHOOTING")], clock=24.0)
        d = AdvancedDriver(robot("254"))
        return d, d.act(v, v["robots"][0])
    d, a = aim(60)
    centre = math.atan2(-0.4, 1.2)
    assert d.ramming and abs(math.atan2(a[1], a[0]) - centre) > 0.1 and abs(a[2]) == 1.0
    d, a = aim(60, "2910 V2")
    assert d.ramming and abs(math.atan2(a[1], a[0]) - centre) < 0.02
    assert aim(10)[0].ramming                                # in their zone already: also with a light hopper, instead of doing nothing there
    v = match([bot(0, "254", 1.0, -2.0, hop=10), clumsy(6.2, -2.4, hop=40, state="SHOOTING")], PILE, clock=24.0)
    d = AdvancedDriver(robot("254"))
    d.act(v, v["robots"][0])
    assert d.target is None                                  # but it does not go there for that


def test_a_turret_stands_still_while_it_shoots_and_turns_only_gently():
    v, d = match([bot(0, "1690", -5.6, 1.5, hop=45, state="SHOOTING")], active=True, clock=24.0), AdvancedDriver(robot("1690"))
    outs = run(d, v, 25)
    assert all(a[4] for a in outs) and all(abs(a[2]) <= 0.61 for a in outs) and max(push(a) for a in outs) < 0.35


def test_4946_keeps_away_from_falling_fuel():
    pile = [(-2.4 + 0.1 * (i % 12), -0.5 + 0.1 * (i // 12)) for i in range(120)]
    def path(label):
        v, seen = match([bot(0, label, -2.0, 2.4), rival(6.0, 2.0), bot(2, "254", -5.5, 1.5, hop=60, state="SHOOTING")], pile + spread(60, -1.0, 1.0, -3.2, -2.0), active=True), []
        run(AdvancedDriver(robot(label)), v, 40, seen=seen)
        return sum(0.4 < S.HUB_X - abs(x) < 2.4 and abs(z) < 1.0 for x, z in seen)
    assert path("4946") == 0 and path("254") > 0


def test_pulls_in_to_slip_past_a_defender():
    def intake(hop, z):
        v = match([bot(0, "254", -4.8, 1.5, hop=hop), rival(-2.9, z)], PILE, active=True)
        return AdvancedDriver(robot("254")).act(v, v["robots"][0])[3]
    assert not intake(0, 1.4) and intake(0, -3.4)
    v = match([bot(0, "5460", -4.8, 1.5, special=True), rival(-2.9, 1.4)], PILE, active=True)
    d = AdvancedDriver(robot("5460"))
    d.since = 99
    assert d.act(v, v["robots"][0])[7]


@pytest.mark.parametrize("label", ["1678", "498", "5460"])
def test_shoots_then_lowers_the_hopper_then_pulls_the_intake_in(label):
    v, d = match([bot(0, label, -5.2, 1.5, hop=40, special=True, state="IDLE")], active=True, clock=24.0), AdvancedDriver(robot(label))
    me, d.since, order = v["robots"][0], 99, {}
    for i in range(40):
        me["state"] = "SHOOTING" if i > 6 else "AIMING" if i else "IDLE"
        me["hopperFuel"] = 45 if i < 8 else max(0, 45 - 2 * (i - 8))
        a = run(d, v, 1)[0]
        for k, on in (("shoot", a[4]), ("lower", a[7]), ("intake in", not a[3])):
            if on:
                order.setdefault(k, i)
    assert order["shoot"] < 6 < order["lower"] <= order["intake in"] - 6


def test_does_not_flutter_its_intake_while_it_aims_again():
    v, d = match([bot(0, "254", -5.1, 1.5, hop=40, yaw=2.4, state="SHOOTING")], active=True, clock=24.0), AdvancedDriver(robot("254"))
    me, d.firing, outs = v["robots"][0], True, []
    for i in range(30):
        me["hopperFuel"], me["state"] = 40, "SHOOTING" if i < 9 else "AIMING"
        outs.append(d.advise(v, me)[3])
    assert sum(a != b for a, b in zip(outs, outs[1:])) <= 2


@pytest.mark.parametrize("ox, side", [(4.0, 1), (3.3, -1)])          # it wants out of its zone, or in
@pytest.mark.parametrize("vz", [-1.5, 0.0, 1.5])
@pytest.mark.parametrize("beside", [-0.4, 0.0, 0.4])
def test_a_defender_pushes_against_the_way_the_robot_wants_to_go(ox, side, vz, beside):
    v = match([bot(0, "254", ox - side * 0.95, 1.55 + beside, hop=60, yaw=math.pi / 2), rival(ox, 1.55, hop=5 if side > 0 else 40, vel=(-0.3 * side, vz))], clock=24.0)
    d = AdvancedDriver(robot("254"))
    for _ in range(6):
        a = d.act(v, v["robots"][0])
    assert d.pushing and push(a) > 0.99
    assert a[0] * side > 0.4                                 # back where it came from
    if not beside:
        assert a[1] * vz <= 0 and (not vz or abs(a[1]) > 0.1)              # and against its move to the side


def test_a_defender_is_not_pushed_around():
    """Two robots that push equally hard: an attacker that comes straight at the bump, and one that slides to the side."""
    for slide in (0.0, 0.5, -0.5):
        v = match([bot(0, "254", 2.6, 1.55, hop=60, yaw=math.pi / 2), rival(4.6, 1.55, hop=5, vel=(-1.0, 0))], clock=24.0)
        d, me, o = AdvancedDriver(robot("254")), *v["robots"]
        for i in range(20):
            a = d.act(v, me)
            gap = max(0.01, math.dist(me["pos"][::2], o["pos"][::2]))
            touching = gap < 1.0
            mine, its = (3 * a[0], 3 * a[1]), (-3.0, 3 * slide)
            both = ((mine[0] + its[0]) / 2, (mine[1] + its[1]) / 2)
            for q, w in ((me, both if touching else mine), (o, both if touching else its)):
                q["vel"] = [w[0], 0, w[1]]
                q["pos"] = [q["pos"][0] + 0.1 * w[0], 0, q["pos"][2] + 0.1 * w[1]]
        assert o["pos"][0] > 2.9, slide


def test_a_defender_steps_across_when_the_robot_gets_past():
    for beside in (-0.8, 0.8):
        v = match([bot(0, "254", 3.4, 1.55 + beside, hop=60, yaw=math.pi / 2), rival(4.0, 1.55, hop=5, vel=(-0.5, 0))], clock=24.0)
        a = AdvancedDriver(robot("254")).act(v, v["robots"][0])
        assert a[1] * beside < -0.3


# --- from the user's notes on easy chances
def test_does_not_hit_a_shooter_that_is_nearly_empty_but_gets_to_its_exit_first():
    def play(hop):
        v = match([bot(0, "254", 4.9, -1.9, hop=60), bot(1, "2481", 6.2, -2.4, "red", hop=hop, state="SHOOTING")], clock=22.0)
        d, seen = AdvancedDriver(robot("254")), []
        d.act(v, v["robots"][0])
        hits = d.ramming
        run(d, v, 25, seen=seen)
        return hits, seen[-1], d
    hits, _, _ = play(60)
    assert hits
    hits, end, d = play(8)
    assert not hits and d.target == 1 and end[0] < S.HUB_X - 0.8          # it still shoots, and the way out is already shut


def test_broadside_its_whole_length_is_in_the_way():
    from frs_ai.advanced import ENDS
    for yaw in (1.4, -1.4):
        v, d = match([bot(0, "254", 2.6, 1.0, hop=60, yaw=yaw), rival(5.0, 1.6, hop=5, vel=(-1.0, 0))], clock=24.0), AdvancedDriver(robot("254"))
        me, seen = v["robots"][0], []
        run(d, v, 25, seen=seen)
        front = -math.sin(live.facing(me))                   # which way its intake points
        middle = seen[-1][1] + front * (ENDS[0] - ENDS[1]) / 2
        assert abs(middle - d.post) < 0.17


@pytest.mark.parametrize("label", ["254", "1678", "1114", "7558"])
def test_the_intake_stays_in_after_a_slow_spin_up(label):
    """A second or more before the first ball is not a jam: the intake used to stay out for the whole load then."""
    v, d = match([bot(0, label, -5.2, 1.5, hop=50, yaw=math.atan2(1.5, -S.HUB_X + 5.2) + (0 if robot(label)["shoots"] == "front" else math.pi))], active=True, clock=24.0), AdvancedDriver(robot(label))
    me, outs = v["robots"][0], []
    for i in range(40):
        me["state"] = "INTAKING" if i < 14 else "SHOOTING"
        me["hopperFuel"] = 50 if i < 16 else max(0, 50 - (i - 15))
        outs.append(d.advise(v, me))
    assert all(a[4] and a[9] for a in outs[16:])


@pytest.mark.parametrize("label", ["2910 V2", "254", "4414"])
def test_shoots_right_where_it_comes_out_of_a_trench(label):
    yaw = math.pi
    v, d, seen = match([bot(0, label, -4.6, 3.4, hop=40, yaw=yaw, vel=(-2.0, 0))], active=True, clock=20.0), AdvancedDriver(robot(label)), []
    outs = run(d, v, 20, seen=seen)
    first = next(i for i, a in enumerate(outs) if a[4])
    assert first < 8 and all(z > 2.7 for (_, z), a in zip(seen, outs) if a[4])


def test_leaves_by_the_trench_with_a_pile_outside():
    def gate(fuel):
        v, d, seen = match([bot(0, "4414", -5.6, 2.3, hop=60, state="SHOOTING")], fuel, active=True, clock=20.0), AdvancedDriver(robot("4414")), []
        run(d, v, 18, seen=seen)
        return seen[-1][1]
    pile = [(-2.6 + 0.12 * (i % 10), 3.1 + 0.12 * (i // 10)) for i in range(50)]
    assert gate(pile) > 2.6 and gate([(a, b - 1.6) for a, b in pile]) < 2.2


@pytest.mark.parametrize("label", ["254", "4414", "2910 V2"])
@pytest.mark.parametrize("hop", [0, 200])
def test_has_no_business_at_home_in_the_others_shift(label, hop):
    """With an empty field, or a full hopper: out there until it is time to line up, and back when its shift begins."""
    v = match([bot(0, label, -1.0, 0.5, hop=min(hop, robot(label)["capacity"]))], clock=12.0)
    d, inside = AdvancedDriver(robot(label)), []
    for i in range(115):
        v["clock"] = 12.0 - i / 10
        run(d, v, 1)
        if v["robots"][0]["pos"][0] < EDGE:
            inside.append(v["clock"])
    assert not inside or max(inside) < 5.0
    assert not hop or inside and 2.0 < max(inside)


def test_goes_out_again_when_its_shift_is_over():
    v, d = match([bot(0, "254", -5.4, 1.5, hop=0)], clock=22.0), AdvancedDriver(robot("254"))
    run(d, v, 20)
    assert v["robots"][0]["pos"][0] > EDGE


def tower_run(label, fuel, ticks=60, z=2.6):
    v, d, seen = match([bot(0, label, -7.4, z, yaw=math.pi / 2)], fuel, active=True, clock=24.0, phase="endgame"), AdvancedDriver(robot(label)), []
    outs, me, yaw = [], v["robots"][0], math.pi / 2
    for _ in range(ticks):
        me["quat"] = [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]
        outs += run(d, v, 1, seen=seen)
        yaw -= 0.4 * outs[-1][2]
    return v, seen, outs


BACK_WALL = [(-8.1 + 0.1 * (i % 3), -2.6 + 0.065 * i) for i in range(80)]


@pytest.mark.parametrize("label", ["254", "1690", "9785"])
@pytest.mark.parametrize("z", [2.6, -2.6])
def test_sweeps_under_the_tower_along_the_back_wall(label, z):
    v, seen, outs = tower_run(label, BACK_WALL, z=z)
    under = [i for i, (x, q) in enumerate(seen) if x < -6.9 and -0.8 < q < 1.15]
    assert under and under[-1] - under[0] < 12               # straight through at speed
    assert (min(q for _, q in seen) < -1.2) and (max(q for _, q in seen) > 1.6)
    assert all(seen[i][0] < -7.55 for i in under)            # in line with the wall
    assert not any(outs[i + 1][4] for i in under[:-1])       # no shots from in there


@pytest.mark.parametrize("label", ["2481"])
def test_these_do_not_fit_under_the_tower(label):
    _, seen, _ = tower_run(label, BACK_WALL)
    assert not any(x < -6.9 and -0.8 < z < 1.15 for x, z in seen)


@pytest.mark.parametrize("label", ["4414", "4946"])
def test_the_wide_ones_go_under_the_tower_slowly(label):
    v, seen, outs = tower_run(label, BACK_WALL, ticks=80)
    under = [i for i, (x, z) in enumerate(seen) if x < -6.9 and -0.8 < z < 1.15]
    assert under and min(z for _, z in seen) < -1.2 and all(push(outs[i]) < 0.7 for i in under)


@pytest.mark.parametrize("z", [2.6, -2.6])
def test_presses_its_intake_into_the_wall_before_a_tower(z):
    """A ball between robot and wall holds it 0.13 m off, and then it catches an upright."""
    way = -math.copysign(1, z)
    d, v = AdvancedDriver(robot("254")), match([bot(0, "254", -7.65, z, yaw=way * -math.pi / 2)], BACK_WALL, active=True, clock=24.0, phase="endgame")
    me, a = v["robots"][0], None
    turn = -way * math.pi / 2 - math.pi
    me["quat"] = [0, math.sin(turn / 2), 0, math.cos(turn / 2)]
    d.act(v, me)
    d.leg = {**d.leg, "from": (-7.8, -way * 3.3), "to": (-7.8, way * 3.3), "on": True, "under": True, "face": -way * math.pi / 2}
    a = d.act(v, me)
    assert a[0] < -0.15 and 0 < a[1] * way < 0.6             # to the wall first
    me["pos"][0] = -7.8
    a = d.act(v, me)
    assert a[1] * way > 0.8 and a[0] < 0


def test_does_not_turn_back_from_a_trip_for_little():
    """6328 left its zone with 83 balls at home, and came back five seconds later with ten."""
    v = match([bot(0, "6328", -1.0, 1.5, hop=3)], spread(60, -1.5, 1.5, -1.0, 1.0) + spread(50, -7.9, -5.0, -3.3, 3.3), active=True, clock=20.0)
    d = AdvancedDriver(robot("6328"))
    d.advise(v, v["robots"][0])
    assert not d.clearing


def held(label="254", hop=60, foe=None, clock=22.0, x=2.6):
    """Our robot at its post, holding one in its zone that wants out."""
    v, d = match([bot(0, label, x, 1.5, hop=hop), foe or rival(4.4, 1.55, hop=4, vel=(-1.0, 0))], PILE + (spread(160, -8.0, -5.0, -3.4, 3.4) if robot(label)["turret"] else []), clock=clock), AdvancedDriver(robot(label))      # a turret defends once there is enough at home
    for _ in range(12):
        d.act(v, v["robots"][0])
    assert d.target == 1 and d.hold
    return v, d, v["robots"][0], v["robots"][1]


@pytest.mark.parametrize("label", ["254", "1690"])
@pytest.mark.parametrize("x, hop, state", [(6.2, 4, "INTAKING"), (7.4, 4, "INTAKING"), (6.4, 45, "SHOOTING"), (5.5, 45, "INTAKING"), (6.0, 20, "AIMING")])
def test_stays_in_the_way_while_the_other_is_still_kept_in(label, x, hop, state):
    """It used to leave as soon as the robot it held backed off two metres or aimed, mostly to pass."""
    v, d, me, o = held(label)
    o["pos"], o["vel"], o["hopperFuel"], o["state"] = [x, 0, 1.6], [0, 0, 0], hop, state
    for i in range(70):
        v["clock"] = 21.0 - i / 10
        a = run(d, v, 1)[0]
        assert d.target == 1 and not a[4] and d.plowing is None and not d.raiding, i
    assert 1.8 < me["pos"][0] < S.HUB_X + (3 if "ING" in state and state != "INTAKING" else 0.3)


def test_lets_go_of_its_post_once_it_is_passed_or_has_to_go_home():
    v, d, me, o = held()
    o["pos"] = [1.0, 0, 1.6]                                 # it got through
    d.act(v, me)
    assert d.hold is None
    v, d, me, o = held()
    for clock in (8.0, 5.0, 2.0, 0.1):                       # not early: the shift has to have changed
        v["clock"] = clock
        d.act(v, me)
        assert d.target == 1 and d.hold, clock
    v["clock"], v["phase"], v["hubs"] = 24.9, "shift2", {"blue": {"active": True}, "red": {"active": False}}
    d.act(v, me)
    assert d.target is None and d.hold is None


def test_keeps_one_out_of_its_own_zone_as_well():
    v, d, me, o = held(foe=rival(2.6, 1.55, hop=50, vel=(1.0, 0)), x=4.8)
    o["pos"], o["vel"] = [0.2, 0, -0.5], [0, 0, 0]
    for i in range(40):
        run(d, v, 1)
        assert d.target == 1, i
    assert me["pos"][0] > S.HUB_X + 0.5


def test_keeps_its_speed_from_one_pile_into_the_next():
    """It speeds up four times as slowly as it brakes: a pile a little to the side of its way is taken in a bend."""
    pile = [(1.2 + 0.12 * i, 0.10 * (i / 6) ** 2 + 0.1 * (i % 3 - 1)) for i in range(20)]
    v, d = match([bot(0, "254", 0.0, 0.0, yaw=0.0, vel=(3.5, 0))], [(a - 1.2, b) for a, b in pile], active=True), AdvancedDriver(robot("254"))
    me = v["robots"][0]
    me["quat"] = [0, math.sin(-math.pi / 4), 0, math.cos(-math.pi / 4)]
    me["pos"] = [-1.4, 0, 0]
    slowest = 9
    for _ in range(8):
        turned(d, v, 1)
        slowest = min(slowest, math.hypot(me["vel"][0], me["vel"][2]))
    assert slowest > 2.8 and me["hopperFuel"] >= 12


@pytest.mark.parametrize("z", [0.6, 2.4])
def test_curves_into_a_lane(z):
    v, d, seen = match([bot(0, "4946", 0.5, z, hop=68, vel=(-3.5, 0))], active=True), AdvancedDriver(robot("4946")), []
    slowest = 9
    for _ in range(14):
        run(d, v, 1, seen=seen)
        if seen[-1][0] > -S.HUB_X:
            slowest = min(slowest, math.hypot(v["robots"][0]["vel"][0], v["robots"][0]["vel"][2]))
    assert slowest > 2.8 and min(abs(q - 1.55) for p, q in seen if p < -S.HUB_X + 0.5) < 0.35


@pytest.mark.parametrize("side", [True, False])
def test_holds_one_until_it_is_off_the_bump(side):
    """On the bump, past the hub line, it is not through yet."""
    v, d, me, o = held() if side else held(foe=rival(2.6, 1.55, hop=50, vel=(1.0, 0)), x=4.8)
    way = -1 if side else 1
    for past, on in ((-0.3, True), (0.4, True), (1.0, True), (1.4, False)):
        o["pos"] = [S.HUB_X + way * past, 0, 1.6]
        me["pos"] = [S.HUB_X + way * (past + 1.0), 0, 1.6]
        a = d.act(v, me)
        assert bool(d.hold) == on, past
        if on:
            assert a[0] * way < 0, past                      # and pushes against it all the while


def test_a_steal_does_not_break_a_hold():
    v, d, me, o = held()
    me["hopperFuel"] = 5
    v["fuel"]["pos"], v["fuel"]["where"] = match([], spread(150, 5.0, 7.5, -3.0, 3.0))["fuel"]["pos"], match([], spread(150, 5.0, 7.5, -3.0, 3.0))["fuel"]["where"]
    for _ in range(20):
        d.act(v, me)
        assert d.target == 1 and not d.raiding


SMALL = spread(45, -6.8, -5.4, 1.8, 3.4)


@pytest.mark.parametrize("label, clock, pile, takes", [
    ("254", 20.0, SMALL, False), ("1114", 20.0, SMALL, False), ("1690", 20.0, spread(20, -7.2, -5.2, -3.4, 3.4), False),
    ("254", 20.0, spread(110, -6.8, -5.2, 1.6, 3.4), True), ("1114", 20.0, spread(110, -6.8, -5.2, 1.6, 3.4), True),
    ("254", 6.5, SMALL, True), ("1114", 6.5, SMALL, True)])
def test_dumpers_leave_small_piles_at_home(label, clock, pile, takes):
    v = match([bot(0, label, -5.6, 1.0, hop=0)], pile + PILE, active=True, clock=clock, phase="endgame")
    d = AdvancedDriver(robot(label))
    f = np.array(pile, float)
    d.act(v, v["robots"][0])
    assert d.heaps(f, -5.6, 1.0, v["robots"][0]["hopperCapacity"], clock).any() == takes
    assert takes or not d.clearing


def test_the_back_wall_counts_with_most_of_a_load():
    d, wall = AdvancedDriver(robot("254")), lambda n: np.array(spread(n, -8.1, -7.6, -3.6, 3.6), float)
    assert d.heaps(wall(60), -5.5, 0.0, 80, 20.0).all() and not d.heaps(wall(40), -5.5, 0.0, 80, 20.0).any()


@pytest.mark.parametrize("label", ["254", "1114", "118", "1690"])
def test_does_not_turn_round_before_it_has_fuel(label):
    """1114 drove to the depot while it shot, and left again as soon as it was empty."""
    v = match([bot(0, label, -5.3, -1.6, hop=30)], spread(130, -7.9, -6.4, -3.5, -1.2) + PILE, active=True, clock=19.0)
    d, me, began, got = AdvancedDriver(robot(label)), v["robots"][0], False, 0
    for i in range(80):
        had, was = me["hopperFuel"], d.clearing
        run(d, v, 1)
        got += max(0, me["hopperFuel"] - had)
        if was and not d.clearing and began:
            assert got >= 6, i
        began = d.clearing


def test_goes_on_to_nothing_else_after_a_pile():
    """It used to chase leftovers all over the zone once it had begun."""
    d, cap = AdvancedDriver(robot("254")), 80
    pile, rest = spread(110, -7.0, -5.4, 1.6, 3.4), spread(40, -6.8, -5.4, -3.4, -1.9)
    f = np.array(pile + rest, float)
    first = d.heaps(f, -5.5, 1.0, cap, 20.0)
    assert first[:110].all() and not first[110:].any()
    d.clearing = True
    left = np.array(pile[:30] + rest, float)                 # most of it is in
    then = d.heaps(left, -5.5, 1.0, cap, 20.0)
    assert then[:30].all() and not then[30:].any()


def test_begins_a_sweep_along_the_wall_where_the_fuel_is():
    """1678 went into the empty corner first, for one ball."""
    v = match([bot(0, "1678", -5.4, 0.5, hop=0)], [(-7.9, -3.7)] + spread(70, -8.05, -7.6, -0.8, 3.4), active=True, clock=20.0)
    d = AdvancedDriver(robot("1678"))
    for _ in range(4):
        run(d, v, 1)
    assert d.clearing and d.leg and min(d.leg["from"][1], d.leg["to"][1]) > -2.3


def test_bumps_one_that_shoots_from_just_past_the_bump():
    """A person shoots from 0.6 m past the hub line. Until it was wholly across it only got blocked there, not hit."""
    v, d, me, o = held(foe=clumsy(2.6, 1.55, hop=50, vel=(1.0, 0)), x=4.8)
    o.update(pos=[S.HUB_X + 0.9, 0, 1.6], vel=[0, 0, 0], state="SHOOTING")
    me["pos"], me["hopperFuel"] = [S.HUB_X + 2.2, 0, 1.6], 60
    for _ in range(3):
        a = d.act(v, me)
    assert d.ramming and a[0] < 0


def test_does_not_guard_one_with_a_stockpile_at_home():
    for n, on in ((60, False), (0, True)):
        v, d, me, o = held()
        o["pos"] = [6.2, 0, 1.6]
        fuel = match([], spread(n, 5.4, 7.0, -2.0, 0.0))["fuel"]
        v["fuel"].update(fuel)
        for _ in range(12):
            d.act(v, me)
        assert (d.hold is not None) == on, n


@pytest.mark.parametrize("label", ["254", "7558", "125"])
def test_gets_home_past_one_that_moves_along(label):
    """It stays between us and the lanes, a little late, and cannot be pushed away."""
    times = []
    for seed in range(4):
        z = (-2.0, -0.7, 0.9, 2.1)[seed]
        v = match([bot(0, label, -0.3, z, hop=robot(label)["capacity"], yaw=math.pi), rival(-2.1, z / 2, hop=60)], PILE, active=True)
        d, old = AdvancedDriver(robot(label)), []

        def shadow(i, v):
            me, o = v["robots"][0]["pos"], v["robots"][1]["pos"]
            old.append(me[2])
            o[2] += max(-0.38, min(0.38, old[max(0, len(old) - 4)] - o[2]))
            gap = math.dist(me[::2], o[::2])
            if gap < 0.95 and me[0] > o[0] - 0.3:
                me[0] += (me[0] - o[0]) / max(gap, 0.01) * (0.95 - gap)
        for n in range(100):
            random.seed(100 * seed + n)
            run(d, v, 1, before=lambda i, v: shadow(n, v))
            if v["robots"][0]["pos"][0] < -S.HUB_X - 0.65:
                break
        times.append(n / 10)
    assert sorted(times)[1] < 4 and max(times) < 8, times


def test_shoots_from_just_past_the_bump():
    """Every metre farther in is one more both ways."""
    v = match([bot(0, "254", -2.5, 1.55, hop=70, vel=(-3.0, 0), yaw=math.pi)], active=True)
    d, seen = AdvancedDriver(robot("254")), []
    outs = run(d, v, 25, seen=seen)
    first = next(i for i, a in enumerate(outs) if a[4])
    assert -S.HUB_X - 1.5 < seen[first][0] < -S.HUB_X - 0.75


def test_goes_home_when_its_hopper_stops_filling():
    """1678 stopped at 56 balls in a live match, a few short of what it waited for, and drove to and fro for 45 seconds."""
    for label in ("1678", "254"):
        v, d = match([bot(0, label, 0.0, 0.0, special=True)], active=True, clock=24.0), AdvancedDriver(robot(label))
        most = int(0.7 * robot(label)["capacity"])
        for _ in range(110):
            v["fuel"] = match([], spread(200, -2.4, 2.4, -3.0, 3.0))["fuel"]
            run(d, v, 1)
            me = v["robots"][0]
            me["hopperFuel"] = min(most, me["hopperFuel"])
            if d.firing:
                break
        assert d.firing, label


def test_an_opponent_it_leaned_on_may_move_away():
    """In a match against a person this crashed: it still looked for the robot that had stood in its way."""
    v, d = match([bot(0, "254", 0.0, 0.0), foe(7.0, 3.0)], PILE, active=True), AdvancedDriver(robot("254"))
    run(d, v, 3)
    d.leaning = 99
    run(d, v, 3)


YARD = spread(110, -7.8, -5.2, -3.4, 3.4)


def test_stays_home_while_one_waits_at_its_exits():
    """In a match against a person it left home with 71 balls lying there, and then was kept out for the rest of the shift."""
    for x, stays in ((-2.6, True), (6.0, False)):
        v, d, seen = match([bot(0, "7558", -5.4, 1.8, hop=2), rival(x, 1.6, hop=30)], (YARD if stays else YARD[::5]) + PILE, active=True, phase="shift1"), AdvancedDriver(robot("7558")), []
        d.shutters = 20 * stays                              # it has been standing there
        run(d, v, 30, seen=seen)
        assert (max(p for p, _ in seen) < EDGE + 0.3) == stays, x
        assert not stays or v["robots"][0]["hopperFuel"] > 20 or d.firing


def test_kept_out_with_a_load_it_keeps_it():
    """A full 7558 fits only over the bumps, and one opponent can watch both. It passed its load over that one, and when the
    defender left at the end of the shift it came in with next to nothing."""
    v, d = match([bot(0, "7558", -1.8, 1.0, hop=59, yaw=math.pi), rival(-4.8, 1.0, hop=30)], PILE, active=True, phase="shift1", clock=22.0), AdvancedDriver(robot("7558"))

    def guard(i, v):
        me, o = v["robots"][0]["pos"], v["robots"][1]["pos"]
        o[2] += max(-0.45, min(0.45, me[2] - o[2]))
        if math.dist(me[::2], o[::2]) < 0.95:
            me[0] = o[0] + 0.95
    outs = run(d, v, 90, before=guard)
    assert d.siege and not any(a[4] > 0.5 for a in outs) and v["robots"][0]["hopperFuel"] >= 59
    # and from then on it takes no more than fits under a trench with some to spare, which gives it four ways in
    me = v["robots"][0]
    me["pos"], me["hopperFuel"] = [0.0, 0, 0.0], 37
    d.over, d.fetch = False, False
    d.act(v, me)
    assert len(d.open) == 4 and d.firing


def test_steals_before_it_passes():
    """The user's order for a shift that is not ours: with a stockpile in their zone, that comes before what lies in mid-field."""
    for many, raids in ((90, True), (20, False)):
        v = match([bot(0, "1690", 0.0, 1.0, hop=5), dumper(7.4, 3.2, hop=40, state="SHOOTING")], spread(120, 5.4, 7.4, -1.5, 1.5)[:many] + spread(150, -2.0, 2.0, -3.0, 3.0), clock=22.0)
        d = AdvancedDriver(robot("1690"))
        d.act(v, v["robots"][0])
        assert d.raiding == raids, many


def test_bumps_one_that_shoots_along_its_wall_with_a_stockpile():
    """It let such a robot be: as braced against the wall, or as nearly empty."""
    def rams(speed, hop, stock):
        v = match([bot(0, "7558", 6.2, -1.5, hop=30), clumsy(7.6, -2.4, hop=hop, vel=(0, speed), state="SHOOTING")], spread(stock, 6.0, 7.6, -3.4, 0.0), clock=22.0)
        d = AdvancedDriver(robot("7558"))
        d.act(v, v["robots"][0])
        return d.ramming and d.target == 1
    assert rams(0.9, 40, 80) and rams(0.9, 8, 80)
    assert not rams(0.0, 40, 80) and not rams(0.9, 8, 0)


def test_goes_to_bump_only_if_it_arrives_in_time():
    """It drove a full load to and fro for 20 seconds, and arrived each time when the shooting was over."""
    def target(hop):
        v = match([bot(0, "7558", 2.4, 1.6, hop=45), clumsy(5.8, -0.6, hop=hop, state="SHOOTING")], PILE, clock=20.0)
        d = AdvancedDriver(robot("7558"))
        for _ in range(3):
            d.act(v, v["robots"][0])
        return d.target
    assert target(35) is None and target(72) == 1


def test_uses_what_lies_at_home_only_while_it_is_shut_in():
    """498 was held up once, and from then on picked up scattered balls at home, 1 to 20 at a time, for 35 seconds."""
    for x, speed, clears in ((-2.6, 0.0, True), (-2.6, 3.0, False), (4.2, 0.0, False)):
        v, d = match([bot(0, "7558", -5.2, 1.6, hop=0), rival(x, 1.6, vel=(0, speed))], YARD[:50] + PILE, active=True, phase="shift3", clock=23.0), AdvancedDriver(robot("7558"))
        d.siege = True
        for _ in range(8):
            d.act(v, v["robots"][0])
        assert bool(d.clearing) == clears, (x, speed)


def test_goes_into_a_lane_on_a_curve_without_stopping():
    """A person: straight lines before an attempt make it stop and start again, which gives the defender the time to react."""
    d = AdvancedDriver(robot("7558"))
    x, z, vx, vz, slowest = 2.6, -1.4, 0.0, 3.5, 9.0
    while x > 0:
        wx, wz = d.sweep_in(x, z, 1.55)
        assert wx <= 0
        ax, az = wx - vx, wz - vz
        k = min(1.0, 0.45 / max(1e-6, math.hypot(ax, az)))
        vx, vz = vx + k * ax, vz + k * az
        x, z = x + 0.1 * vx, z + 0.1 * vz
        slowest = min(slowest, math.hypot(vx, vz))
        assert abs(x) > 0.9 or abs(z - 1.55) < 0.5             # in line with it before it gets to the hub
    assert slowest > 2.8


def test_no_backing_off_from_the_hub_in_the_middle_of_a_dodge():
    d = AdvancedDriver(robot("7558"))
    d.act(match([bot(0, "7558", -2.4, -1.0, hop=50), rival(-5.0, -1.2)], PILE, active=True), bot(0, "7558", -2.4, -1.0, hop=50))
    d.dodging, d.saw, d.flow, d.retreat, d.avoid, d.plowing = (1, 1.55, 6), (-5.0, -1.2), None, None, {}, None
    d.at_hub = -S.HUB_X
    d.route(-2.4, 0.3, -5.0, 1.0, [(-5.0, -1.2)])
    assert d.lane == 1.55 and d.flow and d.flow[0] <= 0 < d.flow[1]


# --- from the user's notes after seven matches between two 7558
@pytest.mark.parametrize("ox, ovx", [(3.4, -2.0), (2.6, -1.0), (2.2, 0.0)])
def test_goes_back_to_its_post_when_the_other_gives_up_on_a_lane(ox, ovx):
    """It went on pushing one that backed off, over the bump, and left the other lanes open."""
    v, d = match([bot(0, "7558", 4.8, 1.55, hop=59, yaw=math.pi / 2), rival(3.4, 1.55, hop=59)], clock=16.0), AdvancedDriver(robot("7558"))
    run(d, v, 3)
    assert d.hold
    me, o = v["robots"]
    me["pos"], o["pos"], o["vel"] = [ox + 1.0, 0, 1.4], [ox, 0, 0.9], [ovx, 0, -2.5]
    a = d.act(v, me)
    assert not d.pushing and (a[0] > 0.3 or me["pos"][0] > 4.3)


def test_goes_into_a_trench_square():
    """Diagonal it is wider than the trench: it caught on the wall with a corner, and lost most of its speed."""
    for yaw in (0.8, 2.2, -0.9, -2.3):
        v, d = match([bot(0, "7558", -0.4, 3.2, hop=40, yaw=yaw), rival(-3.0, -1.0, hop=0)], active=True, phase="shift1", clock=20.0), AdvancedDriver(robot("7558"))
        d.open, d.lane, crossed = LANES, 3.4, []
        me = v["robots"][0]
        for _ in range(40):
            v["robots"][1]["pos"] = [-4.8, 0, -1.5]
            a = run(d, v, 1)[0]
            y = 2 * math.atan2(me["quat"][1], me["quat"][3]) - 0.4 * a[2]
            me["quat"] = [0, math.sin(y / 2), 0, math.cos(y / 2)]
            if abs(me["pos"][0] + S.HUB_X) < 1.1 and abs(me["pos"][2]) > 2.4:
                crossed.append(abs((y + math.pi / 2) % math.pi - math.pi / 2))
        assert not crossed or max(crossed) < 0.45, (yaw, crossed)


def test_keeps_its_intake_out_whenever_it_does_not_shoot():
    for x, z, phase, foes in ((0.0, 0.0, "shift2", [rival(6.5, 2.0, hop=0)]), (4.8, 0.5, "shift2", [rival(3.0, 0.3, hop=59)]), (-6.0, 2.0, "shift2", [rival(6.5, 2.0, hop=0)])):
        v, d = match([bot(0, "7558", x, z, hop=20), *foes], PILE, phase=phase, clock=16.0), AdvancedDriver(robot("7558"))
        assert all(a[3] == 1.0 for a in run(d, v, 5)), x


def test_the_first_sweep_in_auto_goes_to_the_line_and_a_dumper_leaves_the_depot():
    v, seen = match([bot(0, "7558", -3.8, 3.4), foe(6.0, 0)], spread(240, -2.3, 2.3, -2.5, 2.5) + spread(24, -7.9, -7.3, -2.6, -1.2), active=True, phase="auto"), []
    d = AdvancedDriver(robot("7558"))
    run(d, v, 30, seen=seen)
    assert max(x for x, _ in seen) > -0.8
    run(d, v, 150, seen=seen)
    assert d.swept and min(x for x, _ in seen) > -6.6


def test_a_dumper_defends_a_shooter_instead_of_passing():
    v, d = match([bot(0, "7558", 0.0, 0.0, hop=59), bot(1, "2481", 5.2, 1.5, alliance="red", hop=59, state="SHOOTING")], PILE + YARD, clock=18.0), AdvancedDriver(robot("7558"))
    run(d, v, 3)
    assert d.target == 1 and not d.passing
    # but a load at home comes first
    v, d = match([bot(0, "7558", 0.0, 0.0, hop=59), bot(1, "2481", 5.2, 1.5, alliance="red", hop=59, state="SHOOTING")], PILE, clock=18.0), AdvancedDriver(robot("7558"))
    run(d, v, 3)
    assert d.target is None and d.passing


def test_shoots_the_stock_at_home_at_the_very_end():
    """With less time than a trip takes. Before that it goes out once more, which brings in more than what lies scattered at home."""
    v, d, seen = match([bot(0, "7558", -5.4, 1.8, hop=0), rival(6.0, 1.6, hop=30)], YARD + PILE, active=True, phase="endgame", clock=7.0), AdvancedDriver(robot("7558")), []
    run(d, v, 30, seen=seen)
    assert max(x for x, _ in seen) < EDGE + 0.3


def test_backs_out_of_a_trench_it_is_too_full_for_also_after_a_touch():
    """With 46 balls and an opponent behind it, it "retreated" into the bar, and stayed there for eleven seconds."""
    v, d = match([bot(0, "7558", -2.9, -3.4, hop=46, yaw=math.pi), rival(-1.85, -3.1, hop=30)], active=True, phase="shift3", clock=15.0), AdvancedDriver(robot("7558"))
    for _ in range(12):                                      # held between the two
        a = d.act(v, v["robots"][0])
    v["robots"][1]["pos"] = [2.0, 0, 1.0]
    ways = [d.act(v, v["robots"][0])[0] for _ in range(4)]
    assert min(ways) > 0.5, ways


def test_stays_out_of_a_trench_with_more_fuel_in_it_than_still_fits():
    lying = [(-2.6 + 0.05 * i, -3.4) for i in range(12)]
    for fuel, fits_ in (([], True), (lying, False)):
        v, d = match([bot(0, "7558", -1.0, -3.0, hop=36, yaw=math.pi), rival(6.0, 0)], fuel, active=True, phase="shift3"), AdvancedDriver(robot("7558"))
        d.act(v, v["robots"][0])
        assert (-3.4 in d.open) == fits_


# --- smooth ways, a hoard to steal, and blockades
def mate(i, x, z, **k):
    return bot(i, "254", x, z, **k)


def test_collects_on_bends_without_stopping():
    from frs_ai.advanced import curves
    g = np.array([(-1.0 + 0.1 * i, 1.5 - 0.02 * i * i) for i in range(22)])
    worth, path, n = curves(g, -2.0, 1.5, 0.0, 50, 4.0, 0, 9.0, (3.0, 0.0), None, False)
    assert n >= 6                                            # it takes in a bit more than half of what it drives over
    ways = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(path, path[1:])]
    assert max(abs(q - p) for p, q in zip(ways, ways[1:])) < 0.5 and min(p[2] for p in path) > 1.5


def test_steals_a_hoard_also_with_fuel_in_mid_field():
    for many, steals in ((190, True), (20, False)):
        v, d = match([bot(0, "7558", 1.8, 0.0, hop=0), rival(7.0, 2.0, hop=30, state="SHOOTING")], spread(many, 5.0, 7.5, -3.0, 1.0) + spread(90, -2, 2, -3, 3), clock=20.0), AdvancedDriver(robot("7558"))
        run(d, v, 3)
        assert d.raiding == steals, many


@pytest.mark.parametrize("hub", [S.HUB_X])
@pytest.mark.parametrize("lane", LANES)
def test_no_blockade_with_a_partner(hub, lane):
    """Both bumps, or both trenches, of one side with an opponent near cost 30 points. A bump and a trench are fine, and so is the other side."""
    from frs_ai.advanced import blockaded
    partner = dict(id=1, x=hub + 1.0, z=lane, vx=0.0, vz=0.0)
    foes_ = [dict(x=hub - 1.5, z=lane)]
    assert blockaded(0.0, 0.0, 0, [partner], foes_) == [(hub, -lane)]
    assert blockaded(0.0, 0.0, 0, [partner], [dict(x=-hub, z=0.0)]) == []           # nobody near
    assert blockaded(hub + 0.2, -lane, 0, [partner], foes_) in ([], [(hub, -lane)])


def test_a_defender_takes_the_other_kind_of_lane_when_its_partner_has_a_bump():
    v, d = match([bot(0, "254", 4.8, -0.3, hop=60, yaw=math.pi / 2), mate(2, 4.8, 1.55, hop=60), rival(2.6, 1.4, hop=60), bot(3, "254", 1.9, -1.55, alliance="red", hop=60)], clock=18.0), AdvancedDriver(robot("254"))
    seen = []
    run(d, v, 25, seen=seen)
    assert (S.HUB_X, -1.55) in d.banned
    assert not [p for p in seen if abs(p[0] - S.HUB_X) < 1.6 and abs(p[1] + 1.55) < 0.6]


def test_raises_its_hood_when_squeezed_against_a_trench():
    """The one behind it then pins it: a foul. One beyond the bar does not, so then it goes on trying to get through."""
    for ox, raises in ((-5.3, True), (-3.4, False)):
        v, d = match([bot(0, "7558", -4.45, 3.4), rival(ox, 3.4, hop=59)], PILE, active=False, clock=20.0), AdvancedDriver(robot("7558"))
        outs = [d.act(v, v["robots"][0]) for _ in range(6)]
        assert d.hood == raises, ox
        assert not raises or outs[-1][0] > 0.9


def test_keeps_its_hood_up_until_the_other_one_lets_go():
    """7407 came home through the trench and was pushed back against the bar. Its hood went up for one decision at a time, and that is no pin."""
    v, d = match([bot(0, "7407", -4.1, 3.4, hop=35), rival(-4.95, 3.42, hop=20)], PILE, active=True, clock=16.0), AdvancedDriver(robot("7407"))
    d.act(v, v["robots"][0])
    d.hood, d.snag = True, 3                                  # it was backing out; now it is on its way home again
    for _ in range(40):
        d.act(v, v["robots"][0])
        assert d.hood
    v["robots"][1]["pos"][0] = 3.0                            # it leaves
    for _ in range(3):
        d.act(v, v["robots"][0])
    assert not d.hood


def test_takes_no_more_than_fits_under_a_trench_when_one_waits_at_its_exits():
    for ox, most in ((-4.9, 44), (3.0, 59)):
        v, d = match([bot(0, "7558", -0.5, 0.0, hop=30), rival(ox, 0.5, hop=50)], spread(150, -2.5, 2.5, -3, 3), active=True, clock=18.0), AdvancedDriver(robot("7558"))
        got = 0
        for _ in range(30):
            run(d, v, 1)
            got = v["robots"][0]["hopperFuel"]
            if d.firing:                                     # it goes home; its intake stays out, so on the way a few more come in
                break
        assert got <= 44 if ox < 0 else got > 44, (ox, got)


def test_keeps_part_of_itself_on_the_line_when_an_opponent_comes_fast():
    v, d = match([bot(0, "254", -1.6, -2.9, vel=(2.5, 2.4), hop=5), rival(3.4, 0.6, vel=(-3.0, -1.0))], spread(200, -0.6, 1.6, -2.5, 2.5), phase="auto", clock=18.6), AdvancedDriver(robot("254"))
    farthest = -9
    for _ in range(14):
        o = v["robots"][1]
        o["pos"][0] = max(0.3, o["pos"][0] - 0.3)
        run(d, v, 1)
        farthest = max(farthest, v["robots"][0]["pos"][0])
    assert farthest < 0.45


def test_backs_out_when_one_waits_beyond_the_bar():
    """The hood is only for being squeezed at home: beyond the bar it would only hold itself up."""
    v, d = match([bot(0, "7558", -3.14, -3.48, hop=0), rival(-2.19, -3.4, hop=59)], PILE, active=True, clock=20.0), AdvancedDriver(robot("7558"))
    for _ in range(20):
        d.act(v, v["robots"][0])
        assert not d.hood


@pytest.mark.parametrize("label", ["118", "971", "1690"])
def test_does_not_wait_in_front_of_a_trench_for_a_turn_it_never_makes(label):
    """118 stood there for a whole shift: its turret has to face the hub on the way home, and in a trench it has to be square."""
    v, d = match([bot(0, label, 4.94, 3.29, yaw=4.35, hop=robot(label)["capacity"] - 2), rival(-1.2, -1.2, hop=33)], PILE, active=True, clock=21.0), AdvancedDriver(robot(label))
    me = v["robots"][0]
    for _ in range(40):
        turned(d, v, 1)
    assert me["pos"][0] < 3.0


def test_makes_sure_before_it_goes_to_defend():
    """One reading is not enough: a quarter of all its moves to defend were given up within half a second."""
    v, d = match([bot(0, "254", 0.0, 0.0, hop=60), rival(4.0, -2.0, hop=5, vel=(-1.5, 0), state="IDLE")], PILE, clock=22.0), AdvancedDriver(robot("254"))
    aims = [(d.act(v, v["robots"][0]), d.target)[1] for _ in range(3)]
    assert aims[0] is None and aims[2] == 1


def test_does_not_turn_back_at_full_speed_for_a_few_more():
    g = [(1.0 + 0.1 * i, 0.0) for i in range(12)] + [(-1.0 - 0.1 * i, 0.0) for i in range(16)]
    from frs_ai.advanced import plan
    pts = np.array(g)
    near = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    found = plan(pts, near, 0.0, 0.0, 0.0, 50, 4.0, vel=(4.0, 0.0))
    assert found[1][0] > 0.5


def test_forgets_a_lane_it_dodged_to_when_it_does_not_fit_there():
    """9785 went to and fro in front of a trench for 55 seconds with 60 balls: it had run to that lane at its own hub before."""
    v, d = match([bot(0, "9785", 5.1, -3.3, hop=60, yaw=2.9), rival(1.7, 1.5, hop=40)], PILE, active=True, clock=20.0), AdvancedDriver(robot("9785"))
    d.dodging = (-1, -3.4, 3)
    run(d, v, 30)
    assert v["robots"][0]["pos"][0] < 3.0


def test_waits_at_the_exit_of_an_opponent_that_is_still_in_its_zone():
    """5000 stood by its own wall for 8 seconds with a full load, while the other one was shooting at home."""
    v, d = match([bot(0, "5000", -1.9, -3.3, hop=robot("5000")["capacity"]), rival(6.0, 1.5, hop=30, state="SHOOTING")], [], active=False, clock=20.0), AdvancedDriver(robot("5000"))
    seen = []
    run(d, v, 15, seen=seen)
    assert max(p[0] for p in seen) > 1.0
    v["clock"] = 5.0                                         # time to line up at home
    run(d, v, 15)
    assert v["robots"][0]["pos"][0] < 0.5


def test_goes_home_when_its_hopper_stops_filling_though_balls_hop_in_and_out():
    """498 drove about for 13 seconds of the endgame with 39 to 43 balls."""
    for label in ("498", "254"):
        v, d = match([bot(0, label, 0.0, 0.0, special=False)], active=True, clock=24.0), AdvancedDriver(robot(label))
        most = 41 if label == "498" else 50
        for i in range(110):
            v["fuel"] = match([], spread(200, -2.4, 2.4, -3.0, 3.0))["fuel"]
            run(d, v, 1)
            me = v["robots"][0]
            me["hopperFuel"] = min(most + (0, -2, 1, -1)[i % 4], me["hopperFuel"])
            if d.firing:
                break
        assert d.firing, label


def test_does_not_press_the_special_while_switched_off_and_notices_a_lost_press():
    v, d = match([bot(0, "498", -2.0, 1.5, special=False, state="DISABLED")], PILE, phase="gap", clock=2.0), AdvancedDriver(robot("498"))
    assert not any(d.act(v, v["robots"][0])[7] for _ in range(30))
    # believed to be extended, but it takes no more than it does folded
    v, d = match([bot(0, "498", 0.0, 0.0, special=True)], active=True, clock=24.0), AdvancedDriver(robot("498"))
    pressed = 0
    for i in range(70):
        v["fuel"] = match([], spread(200, -2.4, 2.4, -3.0, 3.0))["fuel"]
        pressed += run(d, v, 1)[0][7] > 0.5
        v["robots"][0]["hopperFuel"] = min(41 + i % 2, v["robots"][0]["hopperFuel"])
        if pressed:
            break
    assert pressed == 1


def test_a_full_robot_in_front_of_its_own_trench_moves_out_until_it_can_pass():
    """1690 and 1323 stood there with a full hopper for up to 14 seconds of the other's shift."""
    for label, hop in (("1690", 46), ("1323", 80)):
        for z in (-3.31, 3.3):
            v, d = match([bot(0, label, -1.9, z, hop=hop)], PILE, active=False, clock=14.0), AdvancedDriver(robot(label))
            assert any(a[4] > 0.5 for a in run(d, v, 30)), (label, z)


def test_backs_off_when_the_corner_keeps_it_from_turning():
    """With its intake in the corner it could not turn, and pushed there for up to 4 seconds (2910, 1678, 9785)."""
    row = [(-7.95, -3.3 + 0.1 * i) for i in range(67)]
    for label in ("1678", "9785", "2910 V2", "254", "6329"):
        for side in (1, -1):
            d, spot = AdvancedDriver(robot(label)), (-7.53, -3.2 * side)
            v = match([bot(0, label, *spot, yaw=3.0 * side)], row, active=True, clock=22.0, phase="shift4")
            d.act(v, v["robots"][0])
            floor = np.array(row)
            d.leg = {"from": (-7.81, -3.57 * side), "to": (-7.81, 3.31 * side), "face": math.pi / 2 * -side, "count": 60, "had": 0, "job": "x", "on": False,
                     "age": 0, "still": 0, "at": spot, "way": 0.5, "under": True, "path": None}
            aims = [d.collect(floor, floor, *spot, 3.0 * side, 0, 60, "x", under=True)[0] for _ in range(6)]
            assert aims[0] < spot[0] and max(aims) > spot[0], (label, side, aims)              # first into the corner, then off the wall


def test_two_defenders_near_the_middle_of_the_hub_are_a_blockade_too():
    """The two 30 point fouls of the first 2v2: at 0.4 to 0.7 m from the middle, 1.3 to 1.6 m in front of the hub line."""
    from frs_ai.advanced import blockaded
    for (ax, az), (bx, bz), (ox, oz) in (((1.55, -0.68), (1.31, 0.52), (-1.5, 0.05)), ((1.27, -0.4), (1.54, 0.59), (-1.98, -0.05))):
        for hub in (S.HUB_X,):
            side = math.copysign(1.0, -hub)
            two = [dict(id=i, x=hub + side * x, z=z, vx=0.0, vz=0.0) for i, (x, z) in enumerate(((ax, az), (bx, bz)))]
            foe = [dict(x=hub + side * ox, z=oz)]
            gives_way = [bool(blockaded(m["x"], m["z"], m["id"], [o for o in two if o is not m], foe)) for m in two]
            assert gives_way.count(True) == 1, (hub, gives_way)


def test_the_one_that_gives_way_drives_out_of_the_blockade():
    for z, other in ((0.52, -0.68), (0.4, -0.59), (-1.4, 1.5), (3.2, -3.35)):
        bots = [bot(5, "254", S.HUB_X - 1.31, z), bot(1, "254", S.HUB_X - 1.3, other), bot(2, "1678", S.HUB_X + 1.5, 0.05, alliance="red", hop=40)]
        bots[0]["local"] = True
        v, d = match(bots, active=False, clock=12.0), AdvancedDriver(robot("254"))
        for _ in range(4):
            a = d.act(v, bots[0])
        assert a[0] < -0.3 or a[1] * math.copysign(1.0, z) < -0.3, (z, a[:3])          # back, or to the middle


def test_two_partners_that_defend_together_do_not_stay_in_a_blockade():
    """Both driven by the driver, from the places of the two real fouls: the game gives the foul after a moment, so it must be over soon."""
    from frs_ai.advanced import off_floor
    for (ax, az), (bx, bz) in (((1.55, -0.68), (1.31, 0.52)), ((1.27, -0.4), (1.54, 0.59)), ((1.2, -1.5), (1.3, 1.5))):
        A = match([bot(0, "254", S.HUB_X - ax, az), bot(1, "7558", S.HUB_X - bx, bz), bot(2, "1678", S.HUB_X + 1.6, 0.05, alliance="red", hop=40)], active=False, clock=16.0)
        B = dict(A, robots=[dict(A["robots"][1], local=True), dict(A["robots"][0], local=False), A["robots"][2]])
        da, db, both = AdvancedDriver(robot("254")), AdvancedDriver(robot("7558")), 0
        for i in range(40):
            run(da, A, 1), run(db, B, 1)
            for one, other in ((A, B), (B, A)):                                 # each sees where the other went
                one["robots"][1].update(pos=list(other["robots"][0]["pos"]), vel=list(other["robots"][0]["vel"]))
            p, q = A["robots"][0]["pos"], B["robots"][0]["pos"]
            both += i > 8 and any(abs(r[0] - S.HUB_X) < 1.65 and True for r in (p,)) and abs(q[0] - S.HUB_X) < 1.65 and any(
                off_floor(p[2], n) < 0.05 and off_floor(q[2], -n) < 0.05 for n in LANES)
        assert both <= 3, ((ax, az), both)


def test_two_partners_do_not_hold_the_same_opponent():
    """In the 2v2 matches both were on the same one for up to 35% of the other's shift, and its partner was free."""
    v = match([bot(0, "254", S.HUB_X - 1.3, 1.5, hop=30), rival(S.HUB_X + 1.0, 1.5, hop=2)], active=False, clock=16.0)
    d = AdvancedDriver(robot("254"))
    run(d, v, 8)
    assert d.hold, "it holds it at first"
    v["robots"] += [mate(2, S.HUB_X - 0.4, 1.4, hop=40)]
    v["robots"][0]["pos"] = [S.HUB_X - 2.2, 0, 0.0]
    d.act(v, v["robots"][0])
    assert not d.hold


def test_takes_another_lane_than_its_partner():
    """In auto 4414 came to a stop behind its partner, that was shooting in front of the same bump."""
    d = AdvancedDriver(robot("4414"))
    d.open = LANES
    for z in (-1.55, 1.55):
        d.partners = []
        assert d.choose(-1.0, 0.1 * z, -5.2, 0.5 * z, -S.HUB_X, []) == z
        d.partners = [(-5.4, z)]
        assert d.choose(-1.0, 0.1 * z, -5.2, 0.5 * z, -S.HUB_X, []) != z
        assert d.choose(-2.0, 2 * z, -5.2, 2 * z, -S.HUB_X, []) != -z             # not if that is much farther


def test_brakes_earlier_before_the_line_with_an_opponent_beside_it():
    """A 30 point foul in a 2v2: 2.2 m/s towards the line, and the opponent right behind it."""
    sticks = []
    for foe in ((0.62, 1.0), (7.0, -3.0)):
        v = match([bot(0, "254", -0.42, 1.9, yaw=0.9, vel=(2.2, -2.0)), rival(*foe)], spread(60, -0.3, 0.6, -1.0, 1.6), active=True, clock=17.8, phase="auto")
        d = AdvancedDriver(robot("254"))
        sticks.append([d.act(v, v["robots"][0])[0] for _ in range(2)][-1])
    assert sticks[0] < 0 and sticks[0] < sticks[1], sticks


def test_stays_back_from_the_line_when_an_opponent_is_about_to_run_into_it():
    """9785 braked at full stick, but was pushed a metre over the line: 30 points."""
    v = match([bot(0, "9785", -0.17, -1.47, yaw=5.5, vel=(0.3, 1.7), hop=30), rival(0.35, 0.91, vel=(-0.7, -2.6))], spread(60, -0.3, 0.6, -1.0, 1.6), active=True, clock=17.9, phase="auto")
    d = AdvancedDriver(robot("9785"))
    a = [d.act(v, v["robots"][0]) for _ in range(2)][-1]
    assert d.limit < -0.2 and a[0] < 0.1, (d.limit, a[:2])


def test_goes_for_the_load_at_home_when_mid_field_gives_next_to_nothing():
    """2481 took in 43 balls in 20 seconds of the endgame while 186 lay in its zone, 86 of them along the wall."""
    home = [(-7.9 + 0.1 * (i % 5), -3.0 + 0.07 * i) for i in range(86)]
    for pile, goes in ((home, True), (home[:12], False)):
        v, d = match([bot(0, "2481", 0.0, 0.0, hop=20)], pile + spread(140, -2.4, 2.4, -3.0, 3.0), active=True, clock=26.0, phase="endgame"), AdvancedDriver(robot("2481"))
        me = v["robots"][0]
        fetched = False
        for i in range(60):                                                             # an opponent is always there first
            d.act(v, me)
            me["pos"], me["hopperFuel"] = [1.5 * math.sin(i / 8), 0, 2.0 * math.cos(i / 8)], 20 + i // 12
            fetched = fetched or d.fetch
        assert bool(fetched) == goes, len(pile)


def turning(rate=6.0):
    """run() leaves the heading as it is. With this it follows the turn stick, as in the game."""
    def turn(i, v):
        me = v["robots"][0]
        if "stick" in turn.__dict__:
            yaw = 2 * math.atan2(me["quat"][1], me["quat"][3]) - turn.stick * rate / 10
            me["quat"] = [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]
    return turn


@pytest.mark.parametrize("label,x,z,ahead", [("254", -5.5, 0.7, -1), ("254", -5.3, 1.6, -0.8), ("7558", -5.5, -1.2, -1), ("1678", -5.2, -1.6, -1), ("2910 V2", -5.5, 0.8, -1), ("254", -5.2, 1.9, 1)])
def test_leaves_through_the_trench_with_the_intake_ahead(label, x, z, ahead):
    """Fuel gathers under a trench: with nobody there it goes that way, and takes it in. Not what lies along the wall behind it.

    These are places it left from with its back first in live matches: lining up it steered slightly backwards, and took that
    for the way home."""
    side = math.copysign(1, z)
    v = match([bot(0, label, x, z, hop=0)], [(-4.7 + 0.12 * i, 3.5 * side) for i in range(16)] + spread(120, -1.5, 2.5, -3.0, 3.0), active=True, clock=20.0)
    me, d, turn, ways = v["robots"][0], AdvancedDriver(robot(label)), turning(), []
    for way in (0.0, math.pi):                                # whichever of the two is this heading
        me["quat"] = [0, math.sin(way / 2), 0, math.cos(way / 2)]
        if math.cos(live.facing(me)) * ahead > 0:
            break
    for _ in range(40):
        before = me["pos"][0]
        turn.stick = run(d, v, 1, before=turn)[0][2]
        if (before + S.HUB_X) * (me["pos"][0] + S.HUB_X) < 0:
            ways.append((me["pos"][2], math.cos(live.facing(me))))
    assert ways and abs(ways[0][0]) > 2.6 and ways[0][1] > 0.7, ways


def test_a_hopper_goes_out_only_once_it_is_nearly_full():
    for hop, goes in ((0, False), (30, False), (45, True)):
        v, d = match([bot(0, "1678", 0.0, 0.0, hop=hop)], spread(100, -2, 2, -3, 3), active=True), AdvancedDriver(robot("1678"))
        d.since = 99
        assert bool(d.act(v, v["robots"][0])[7]) == goes, hop


def test_shoots_at_the_exit_it_is_at():
    """It started to shoot beside a bump, and then drove off to another exit, though its next trip began just as well right here."""
    pile = [(-1.6 + 0.12 * (i % 10), 0.4 + 0.2 * (i // 10)) for i in range(50)]
    for label in ("7558", "4414"):
        v, d, seen = match([bot(0, label, -4.9, 1.5, hop=60, state="SHOOTING")], pile, active=True, clock=20.0), AdvancedDriver(robot(label)), []
        run(d, v, 15, seen=seen)
        assert all(p[1] > 1.2 and p[0] < -4.4 for p in seen), label          # over to the trench beside it at most, while it shoots anyway


def test_leaves_fuel_to_whoever_gets_there_first():
    line = np.array([(0.0, 0.2 * i) for i in range(12)])
    other = {"x": 0.0, "z": -0.6, "vx": 0.0, "vz": 3.0, "speed": 3.0, "hop": 0, "cap": 60, "doing": "intaking"}
    assert taken(line, -3.0, 1.0, 2.6, [other], 0.2).sum() > 5                             # we come from farther away
    assert not taken(line, 0.0, 2.4, 2.6, [other], 0.2)[8:].any()                          # we are there first
    for no in ({"hop": 60}, {"speed": 0.1}, {"doing": "shooting"}, {"vz": -3.0}):
        assert not taken(line, -3.0, 1.0, 2.6, [{**other, **no}], 0.2)[2:].any(), no


def test_shoots_what_it_has_before_it_collects_more_at_home():
    """7558 went to and fro between the two with 30 to 45 balls on board, for 8 seconds of an active shift."""
    v, d, seen = match([bot(0, "7558", -5.2, 1.6, hop=40)], YARD + PILE, active=True, clock=20.0), AdvancedDriver(robot("7558")), []
    for i in range(25):
        shoots = run(d, v, 1)[0][4] > 0.5
        if v["robots"][0]["hopperFuel"] <= 2:
            break                                            # all of it is out: now it may
        assert shoots or i < 2, i


def test_gets_clear_of_the_tower_before_it_aims():
    """Right beside it a robot cannot turn, and 7558 stood there aiming for 4 seconds."""
    v, d, seen = match([bot(0, "7558", -7.7, -1.25, hop=40, yaw=-math.pi / 2)], [], active=True, clock=20.0), AdvancedDriver(robot("7558")), []
    shots = 0
    for _ in range(25):
        x, _, z = v["robots"][0]["pos"]
        a = run(d, v, 1, seen=seen)[0]
        assert not a[4] or x > -6.5 or not -1.5 < z < 1.9
        shots += a[4] > 0.5
    assert shots > 5


@pytest.mark.parametrize("x,z", [(-7.54, -1.38), (-7.7, -1.2), (-7.6, 1.6)])
def test_one_that_shoots_standing_still_gets_clear_of_the_tower_too(x, z):
    """The spot 2910 V2 was to shoot from lay beside the tower itself: it stood there for 3.5 seconds with 45 balls."""
    v, d = match([bot(0, "2910 V2", x, z, hop=45)], [], active=True, clock=18.0), AdvancedDriver(robot("2910 V2"))
    outs = run(d, v, 20)
    assert next(i for i, a in enumerate(outs) if a[4] > 0.5) < 12


def test_one_that_shoots_standing_still_does_not_cross_its_zone_to_its_stock_first():
    """2910 V2 came in through the left trench with 52 balls, and drove to its stock on the right before the first shot."""
    v = match([bot(0, "2910 V2", -4.3, 3.36, hop=52, vel=(-3.4, 0)), rival(0.5, -1.5, vel=(-2, 0))], [(-6.9 + 0.09 * (i % 10), -2.7 + 0.09 * (i // 10)) for i in range(110)], active=True, clock=18.0)
    d, seen = AdvancedDriver(robot("2910 V2")), []
    outs = run(d, v, 15, seen=seen)
    assert min(z for _, z in seen) > 1.5 and sum(a[4] > 0.5 for a in outs) > 5


def test_backs_out_at_full_stick_when_an_opponent_comes_near_over_the_line():
    """1678 was 0.7 m over it and went back at 0.6 stick: the opponent reached it, and pushed it further over. 30 points."""
    v = match([bot(0, "1678", 0.74, -1.28, hop=48, vel=(-0.5, 1.1)), rival(0.19, 1.28, vel=(0.3, -2.1))], spread(100, -1.0, 1.0, -2.0, 2.0), active=True, clock=17.0, phase="auto")
    d = AdvancedDriver(robot("1678"))
    a = [d.act(v, v["robots"][0]) for _ in range(2)][-1]
    assert a[0] < -0.95, a[:2]


OUR_HEAP = [(-8.05 + 0.1 * (i % 3), 2.1 + 0.12 * (i // 3)) for i in range(42)]


def test_a_turret_does_not_give_up_on_fuel_at_home_before_it_is_there():
    """118 drove towards 40 balls at the wall while it shot, so slowly that it took its zone for barren on the way, and left."""
    v = match([bot(0, "118", -6.25, -1.4, hop=26)], OUR_HEAP + spread(20, -1.5, 1.5, -2.5, 2.5), active=True, clock=20.0)
    d, seen = AdvancedDriver(robot("118")), []
    d.clearing = d.sweeping = d.firing = True
    before = v["fuel"]["count"]
    run(d, v, 30, seen=seen)
    assert max(x for x, _ in seen) < EDGE and before - v["fuel"]["count"] > 12, (max(x for x, _ in seen), before - v["fuel"]["count"])


@pytest.mark.parametrize("label,hop,thin,under", [("1323", 35, True, False), ("5000", 20, True, False), ("5000", 2, True, True), ("5000", 20, False, True)])
def test_a_turret_goes_behind_the_tower_only_if_that_pays(label, hop, thin, under):
    """5000 went there nine times in a match with 9 to 24 balls on board, mostly for nothing: it cannot shoot from in there."""
    fuel = [(-8.0 + 0.1 * (i % 3), -2.6 + 0.1 * (i // 3)) for i in range(135)]
    fuel = [q for i, q in enumerate(fuel) if not (thin and -1.2 < q[1] < 1.6 and i % 6)]
    v = match([bot(0, label, -7.7, 1.8, hop=hop)], fuel, active=True, clock=20.0)
    d, seen = AdvancedDriver(robot(label)), []
    d.clearing = d.sweeping = d.firing = True
    run(d, v, 24, seen=seen)
    assert any(x < -6.6 and -0.9 < z < 1.3 for x, z in seen) == under, seen


def test_a_turret_saves_its_last_balls_on_the_way_to_the_next_fuel():
    """Shooting it may do 1.4 m/s, otherwise 4: with 6 balls left it crawled for a second and more."""
    for hop, shoots in ((5, False), (30, True)):
        v = match([bot(0, "118", -6.0, -1.0, hop=hop)], BACK_WALL, active=True, clock=20.0)
        d = AdvancedDriver(robot("118"))
        d.clearing = d.sweeping = d.firing = True
        a = run(d, v, 3)[-1]
        assert (a[4] > 0.5) == shoots, hop


def test_goes_home_when_the_next_balls_take_longer_than_the_trip_is_worth():
    """2481 had 61 balls, and spent 6 more seconds on 17 of the last 25 in mid-field. With plenty there it still fills up."""
    thin = [(1.8 * math.cos(i), 2.8 * math.sin(2.3 * i)) for i in range(18)]
    for fuel, leaves in ((thin, True), (spread(200, -1.5, 1.5, -2.5, 2.5), False)):
        v, d = match([bot(0, "2481", 0.4, 0.8, hop=62)], fuel, active=True, clock=18.0), AdvancedDriver(robot("2481"))
        d.outside = 70
        for i in range(30):
            run(d, v, 1)
            if d.firing:
                break
        assert (d.firing and v["robots"][0]["hopperFuel"] < 0.75 * 103) == leaves, (len(fuel), v["robots"][0]["hopperFuel"])


def test_two_partners_agree_on_who_gives_way_although_each_sees_the_other_late():
    """Four 2v2 matches had six blockades: each robot saw the other where it was a moment ago, and both kept their lane."""
    from frs_ai.advanced import blockaded
    foe = [dict(x=S.HUB_X + 1.8, z=-1.4)]
    now, before = {0: (2.05, -0.74), 4: (1.8, 1.6)}, {0: (1.46, -0.26), 4: (1.5, 1.2)}
    gives_way = [bool(blockaded(*now[i], i, [dict(id=j, x=before[j][0], z=before[j][1], vx=0.6, vz=0.5 if j else -0.5)], foe)) for i, j in ((0, 4), (4, 0))]
    assert gives_way.count(True) >= 1, gives_way


def test_does_not_drive_through_the_other_lane_while_its_partner_holds_one():
    """1323 crossed in front of their hub from one side wall to the other, while 7558 stood at the bump: 30 points."""
    v = match([bot(0, "1323", 2.0, -3.3, hop=20, vel=(0.5, 1.5)), mate(2, 2.0, 2.0, hop=38), rival(5.9, 2.2, hop=5)], [(2.2 + 0.05 * (i % 8), 2.9 + 0.05 * (i // 8)) for i in range(90)], active=False, clock=20.0)
    d, seen = AdvancedDriver(robot("1323")), []
    run(d, v, 25, seen=seen)
    assert sum(abs(x - S.HUB_X) < 1.7 and -2.5 < z < -0.5 for x, z in seen) <= 3, seen


@pytest.mark.parametrize("shakes", [0.0, 0.7])
def test_a_robot_that_shakes_in_its_place_is_pinned_too(shakes):
    """7769 held one in a trench for 3 seconds. The game gave that one a speed of up to 0.9 m/s all the time, but it went nowhere: a foul."""
    v = match([bot(0, "7769", 4.35, 3.4, hop=51), bot(1, "7769", 3.48, 3.4, alliance="red", hop=55)], active=False, clock=14.0)
    d, held, longest = AdvancedDriver(robot("7769")), 0, 0
    me, it = v["robots"]
    for i in range(45):
        it["vel"] = [shakes, 0.0, shakes * (-1) ** i / 2]
        a = d.act(v, me)
        me["pos"][0] = max(4.35, me["pos"][0] + 0.3 * a[0])
        me["pos"][2] = max(-3.4, min(3.4, me["pos"][2] + 0.3 * a[1]))
        held = held + 1 if math.dist(me["pos"][::2], (3.48, 3.4)) < 1.1 else 0
        longest = max(longest, held)
    assert 10 < longest < 29, longest


# --- from the matches against a person on 25 December


def test_a_turret_passes_while_it_collects_and_not_only_when_it_is_full():
    """4946 against 4946: the person passed from 40 balls on and had 303 at home for its shift; the driver waited for 75 and had 54."""
    v, d = match([bot(0, "4946", -0.5, 0.0, hop=0)], spread(260, -2.5, 2.5, -3.2, 3.2), active=False, clock=24.0), AdvancedDriver(robot("4946"))
    lots = []
    for _ in range(60):
        run(d, v, 1)
        if d.passing:
            lots.append(v["robots"][0]["hopperFuel"])
    assert lots and lots[0] < 40, lots[:3]


def test_a_turret_leaves_its_zone_when_only_scraps_are_left():
    """In that match the driver combed its own zone for a whole shift, and found 29 balls."""
    scraps = [(-7.6 + 0.9 * (i % 4), -3.4 + 1.1 * (i // 4)) for i in range(26)]
    v, d = match([bot(0, "4946", -5.6, 0.9, hop=29)], scraps + spread(230, -2.0, 2.0, -3.0, 3.0), active=True, clock=24.0), AdvancedDriver(robot("4946"))
    d.clearing, seen = True, []
    run(d, v, 130, seen=seen)
    assert max(x for x, _ in seen) > -4.0, max(x for x, _ in seen)


@pytest.mark.parametrize("label", ["4946", "125", "1690"])
def test_a_turret_goes_for_the_middle_first_in_auto(label):
    depot = [(-7.6 + 0.12 * (i % 4), -1.9 + 0.12 * (i // 4)) for i in range(24)]
    v, d = match([bot(0, label, -4.7, -1.5, hop=8)], depot + spread(300, -1.0, 1.0, -2.5, 2.5), active=True, clock=20.0, phase="auto"), AdvancedDriver(robot(label))
    seen = []
    run(d, v, 14, seen=seen)
    assert seen[-1][0] > -3.0 and min(x for x, _ in seen) > -5.4, seen


# --- from six matches against a person with the same robots
def test_never_pulls_its_intake_in_outside_its_own_zone():
    for label in ("254", "7558", "1690"):
        for x, foes, active in ((0.0, [rival(-2.9, 1.5)], True), (1.0, [rival(2.6, 1.5, hop=50)], False), (-1.8, [rival(-2.6, 0.5)], True)):
            for hop in (0, 45, 58):
                v, d = match([bot(0, label, x, 1.0, hop=min(hop, 47 if label == "1690" else hop)), *foes], PILE, active=active, clock=18.0), AdvancedDriver(robot(label))
                d.siege = True
                assert all(a[3] == 1.0 for a in run(d, v, 25, before=lambda i, v: v["robots"][0]["pos"].__setitem__(0, max(-3.0, v["robots"][0]["pos"][0]))))


def test_a_last_trip_takes_about_eight_seconds():
    for label in ("254", "7558", "1690", "125"):
        assert 7 < AdvancedDriver(robot(label)).last_trip(-5.0, robot(label)["capacity"]) < 9.5


def test_a_turret_cleans_up_at_home_only_with_two_loads_there():
    def clears(n, clock=24.0):
        v = match([bot(0, "125", -5.0, 0.5), rival(6.0, 2.0)], spread(n, -7.0, -5.0, -3.0, 3.0) + spread(150, -2, 2, -3, 3), active=True, clock=clock, phase="endgame")
        d = AdvancedDriver(robot("125"))
        d.act(v, v["robots"][0])
        return d.clearing
    assert not clears(100)
    assert clears(60, clock=6.0)                             # no time left for a trip


def test_leaves_when_only_a_few_balls_come_out():
    v, d = match([bot(0, "125", -5.2, 1.55, hop=10, state="SHOOTING")], PILE, active=True, clock=20.0), AdvancedDriver(robot("125"))
    d.firing, me = True, v["robots"][0]
    for i in range(14):
        me["hopperFuel"] = 10 - i // 5                       # two a second, where it shoots 12
        d.advise(v, me)
        if not d.firing:
            break
    assert not d.firing and me["hopperFuel"] >= 7


def test_steals_from_a_turret_with_plenty_in_mid_field():
    def raids(them):
        v = match([bot(0, "7558", 1.8, 0.0), them], spread(80, 5.0, 7.5, -3.0, 1.0) + spread(160, -2, 2, -3, 3), clock=20.0)
        d = AdvancedDriver(robot("7558"))
        d.act(v, v["robots"][0])
        return d.raiding
    assert raids(bot(1, "1690", 7.0, 2.0, alliance="red", hop=30, state="SHOOTING"))


@pytest.mark.parametrize("label", ["7769", "254", "1690"])
def test_keeps_off_the_hub_while_it_drives_to_another_exit(label):
    """7769 stood 1.2 m in front of the hub for 14 seconds of auto, on its way from one side to the other, and could not shoot."""
    from frs_ai.advanced import round_hub
    for z, goal in ((1.4, (-4.74, -3.4)), (-1.5, (-4.74, 1.55)), (0.2, (-4.74, -3.4))):
        x = -5.0 if abs(z) > 1 else -4.84
        for i in range(80):
            tx, tz = round_hub(x, z, *goal)
            size = max(0.1, math.dist((x, z), (tx, tz)))
            x, z = x + 0.1 * (tx - x) / size, z + 0.1 * (tz - z) / size
            assert i < 8 or math.hypot(x + S.HUB_X, z) > 1.6, (i, x, z)
        assert math.dist((x, z), goal) < 0.3


def test_a_turret_with_a_stock_at_home_passes_until_it_has_to_go():
    def passes(home, clock):
        v = match([bot(0, "1690", -1.0, 1.0, hop=30)], spread(home, -7.5, -5.0, -3.0, 3.0) + spread(150, -2, 2, -3, 3), clock=clock)
        d = AdvancedDriver(robot("1690"))
        d.passing = True
        d.act(v, v["robots"][0])
        return d.passing
    assert passes(120, 7.0) and not passes(120, 2.5) and not passes(10, 5.0)


def test_pushes_fuel_together_at_the_wall_before_it_drives_home_full():
    v = match([bot(0, "7558", -0.6, 0.5, hop=59)], spread(200, -2.0, 2.2, -2.4, 2.4), clock=5.6)
    d, seen, jobs = AdvancedDriver(robot("7558")), [], []
    d.pause = 99                                             # no time left to pass and fill up again
    for _ in range(40):
        run(d, v, 1, seen=seen)
        v["robots"][0]["hopperFuel"] = 59
        jobs.append(d.note["job"])
    assert "gather" in jobs and max(abs(z) for _, z in seen) > 2.6


@pytest.mark.parametrize("label", ["1690", "2056", "971", "118", "604"])
@pytest.mark.parametrize("yaw", [3.1, 1.6, -1.6, 2.4])
def test_a_turret_turns_its_intake_to_the_exit_while_it_shoots(label, yaw):
    from frs_ai.advanced import ARC, LONG_WAY, UNWIND, outwards, to_hub
    for x, z in ((-4.74, 1.55), (-4.74, -1.55), (-5.5, 1.5), (-5.0, -3.0)):
        hub, a = to_hub(x, z), yaw
        off = lambda q: abs((q + math.pi) % (2 * math.pi) - math.pi)
        began = off(a - hub)
        for _ in range(60):
            a += max(-0.1, min(0.1, outwards(a, hub, ARC.get(label))))
            assert began < 2 * math.pi - LONG_WAY or off(a - hub) >= min(began, UNWIND) - 0.11       # not through the hub
        assert off(a - hub - math.pi) <= ARC.get(label, math.pi) + 0.01
        if label not in ARC and off(hub) > UNWIND:
            assert off(a) < 0.05


@pytest.mark.parametrize("label", ["254", "1690", "7558"])
@pytest.mark.parametrize("where", ["bumps", "hub", "trench"])
def test_collects_what_lies_against_the_opponents_hub_and_bumps(label, where):
    """On average 104 balls lay there, and robots spent under 1% of their time there: it left out everything beyond 2.3 m."""
    fuel = dict(bumps=spread(45, 2.6, 2.95, 0.8, 2.3), hub=spread(30, 2.6, 2.95, -0.7, 0.7), trench=spread(40, 2.4, 3.4, 3.0, 3.8))[where]
    v, d, seen = match([bot(0, label, 0.5, 0.5, hop=0)], fuel, active=True, clock=20.0), AdvancedDriver(robot(label)), []
    got = 0
    for _ in range(70):
        run(d, v, 1, seen=seen)
        got = max(got, v["robots"][0]["hopperFuel"])
    assert got >= 10 and max(x for x, _ in seen) < 3.7, (got, max(x for x, _ in seen))


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("label, hop", [("498", 20), ("604", 0), ("2481", 10)])
def test_takes_fuel_in_front_of_a_trench_it_does_not_fit_under(label, hop, side):
    """The corner between the bump and the wall is open floor. It left everything there as soon as its net was too full for the bar."""
    from frs_ai.advanced import FACE, HALF
    fuel = spread(40, side * 2.6 - 0.35, side * 2.6 + 0.35, 2.5, 3.8)
    v, d, seen = match([bot(0, label, side * 1.0, 1.5, hop=hop, special=label in ("498", "2481"))], fuel, active=True, clock=20.0), AdvancedDriver(robot(label)), []
    d.open, got = None, hop
    for _ in range(50):
        run(d, v, 1, seen=seen)
        got = max(got, v["robots"][0]["hopperFuel"])
        if d.firing:
            break
    assert got >= hop + 5, got
    assert all(abs(x) < FACE - HALF + 0.35 for x, z in seen if abs(z) > 2.9 and len(d.open) < 4), seen[-5:]


# --- the notes of 25 December --------------------------------------------------------------------------------------
MIDDLE = [(-0.8 + 0.1 * (i % 17), -2.45 + 0.21 * (i // 17)) for i in range(392)]


@pytest.mark.parametrize("label, z", [("254", -3.4), ("254", 3.4), ("125", 3.4)])
def test_the_first_sweep_of_auto_goes_round_behind_the_fuel_and_home_through_it(label, z):
    """In every match the person turned just beyond the line and pushed fuel home; the driver pushed it to them: 215 balls against 54."""
    d = AdvancedDriver(robot(label))
    v = match([bot(0, label, -0.85, z, vel=(3.0, 0.0)), rival(3.6, -z, vel=(-1.0, 0.0))], MIDDLE, active=True, clock=18.5, phase="auto")
    d.raced = True                                            # it has been to the line
    d.act(v, v["robots"][0])
    path = [q[:2] for q in d.leg["path"]]
    far = max(range(len(path)), key=lambda i: path[i][0])
    assert 0.0 < path[far][0] <= 1.3, path[far]           # its turn: beyond the line
    assert path[-1][0] < -1.4
    assert d.corral > 0
    d.swept = True
    d.act(v, v["robots"][0])
    assert d.corral == 0
    d.swept = False                                           # and not with a partner, where four robots crowd the middle
    v["robots"].append(bot(2, "125", -2.6, -z))
    d.act(v, v["robots"][0])
    assert d.corral == 0


def test_a_ball_counts_more_if_it_is_pushed_home():
    way = lambda c: loops(np.array(MIDDLE), -2.4, -3.4, 0.0, 60, 3.6, 0.4, (3.0, 0.0), 0, 22.0, lambda n: list(LANES), 30.0, corral=c)[1]
    out = lambda path: sum(1 for (a, b, _), (c, _, _) in zip(path, path[1:]) if c > a and abs(b) < 2.3 and abs(a) < 0.8)       # outwards through the pile
    assert out(way(0.3)) < out(way(0.0))


def test_leaves_for_mid_field_before_the_bell():
    """At the end of auto the person stood in front of our fuel, and the driver at home with its last six balls."""
    for clock, goes in ((2.0, True), (8.0, False)):
        v, d = match([bot(0, "254", -5.0, 1.55, hop=6, state="SHOOTING")], MIDDLE, active=True, clock=clock, phase="auto"), AdvancedDriver(robot("254"))
        d.firing, d.swept, d.had = True, True, 6
        run(d, v, 2)
        assert (d.note["job"] == "collect") == goes, (clock, d.note["job"])


@pytest.mark.parametrize("label, thin", [("2481", True), ("6329", True), ("1833", True), ("3006", True), ("254", False)])
def test_goes_past_a_defender_over_the_bump_with_its_thin_side_first(label, thin):
    v = match([bot(0, label, -1.8, 1.55, yaw=math.pi, hop=40, vel=(-2.5, 0.0)), rival(-4.2, 1.6)], [(-6.0, 1.0)], active=True, clock=15.0)
    d = AdvancedDriver(robot(label))
    d.firing, d.lane = True, 1.55
    for _ in range(3):
        a = d.advise(v, v["robots"][0])
    if d.lane is not None and abs(d.lane) < 2:
        assert bool(d.thin) == thin and bool(a[9]) == thin
        assert not thin or abs(math.cos(d.note["face"])) < 0.01


def test_leaves_their_zone_in_time_to_stop_one_with_a_load():
    """At 1:08 it was in the far corner of their zone, stealing, when the person drove home past it with 76 balls."""
    stock = spread(120, 6.5, 8.0, -3.0, 3.0)
    for hop, stops in ((50, True), (5, True)):               # an empty one as well: it would shoot what lies there
        v = match([bot(0, "2481", 6.4, 2.7, hop=49), bot(1, "2481", 1.3, 1.4, alliance="red", hop=hop, vel=(0.5, -1.0))], stock + spread(60, -1.0, 1.0, -2.0, 2.0), active=False, clock=16.0, phase="shift2")
        d = AdvancedDriver(robot("2481"))
        d.raiding = True
        run(d, v, 7)
        assert (d.note["job"] == "defend") == stops, (hop, d.note["job"], d.note.get("foes"))


def test_the_new_robots():
    by = {r["label"]: r for r in ALL}
    assert {"5940", "9470", "7407", "3006", "67 V1", "2231", "955"} <= set(by)
    assert "3006" in OPEN_TOP and "5940" in FOLDED and "5940" in CLOGS
    assert fits(by["955"], False, 34) == LANES and fits(by["2231"], False, 45) == LANES[:2]


def test_67_shoots_with_its_side_intake_square_to_the_hub():
    v = match([bot(0, "67 V1", -5.4, 1.55, hop=30)], [], active=True, clock=15.0)
    me, d = v["robots"][0], AdvancedDriver(robot("67 V1"))
    run(d, v, 2)
    hub = math.atan2(-me["pos"][2] * -1, -S.HUB_X - me["pos"][0])
    assert abs((d.note["face"] - hub + math.pi / 2 + math.pi) % (2 * math.pi) - math.pi) < 0.8, (d.note["face"], hub)


def test_a_stuck_robot_does_not_free_itself_through_a_blockade():
    """In a 2v2 one that stood wedged beside its partner drove "a random way", right through the other bump: 30 points."""
    ways = []
    for seed in range(12):
        random.seed(seed)
        d = AdvancedDriver(robot("1678"))
        v = match([bot(0, "1678", 4.74, 0.76, hop=45, vel=(0.0, 0.0)), mate(2, 5.4, 1.45, hop=55), rival(3.0, 1.6)], spread(60, -2, 2, -2, 2), active=True, clock=25.0)
        for _ in range(40):                                    # it does not move, whatever it does
            d.advise(v, v["robots"][0])
            if d.escape[0]:
                assert (S.HUB_X, -1.55) in d.banned
                ways.append(d.escape[1:3])
                break
    assert ways and not [1 for a, b in ways if any(abs(4.74 + q * a - S.HUB_X) < 1.7 and -2.9 < 0.76 + q * b < -0.4 for q in (0.6, 1.2, 1.8, 2.4))], ways


@pytest.mark.parametrize("label", ["6328", "7769", "1690"])
def test_gets_rid_of_a_stolen_load_before_it_goes_back_in(label):
    """6328 began its pass five times at the edge of its reach, went for more fuel each time, and had the same 40 balls for 11 seconds."""
    cap = robot(label)["capacity"]
    v = match([bot(0, label, 6.5, 0.5, hop=int(0.9 * cap), yaw=math.pi), foe(7.4, 3.3, hop=30, state="SHOOTING")], spread(140, 5.6, 7.8, -3.4, 2.0), clock=22.0)
    d, me = AdvancedDriver(robot(label)), v["robots"][0]
    d.raiding, out = True, 0
    for _ in range(80):
        a = turned(d, v, 1)
        if d.passing:
            me["hopperFuel"] = max(0, me["hopperFuel"] - 2)
        if me["hopperFuel"] <= 5:
            break
        assert d.carry or d.robot["turret"] and d.passing and me["pos"][0] > 0 or me["pos"][0] > 6.4      # a turret does so on the way, wherever it is but beside their tower
    assert me["hopperFuel"] <= 5


def test_steals_the_densest_pile_first():
    thin, dense = spread(40, 4.8, 6.2, 1.0, 3.4), [(6.8 + 0.12 * (i % 8), -2.9 + 0.12 * (i // 8)) for i in range(60)]
    v = match([bot(0, "1690", 5.0, 1.2, hop=2), foe(7.6, 3.5, hop=30, state="SHOOTING")], thin + dense, clock=22.0)
    d = AdvancedDriver(robot("1690"))
    run(d, v, 1)
    assert d.raiding and d.mound[1] < -1.5 and d.mound[2] >= 50
    run(d, v, 14)
    assert v["robots"][0]["pos"][2] < -1.0                    # not to the balls beside it


@pytest.mark.parametrize("label, job", [("254", "defend"), ("1690", "collect")])
def test_without_a_turret_it_defends_first_and_with_one_it_steals_first(label, job):
    v = match([bot(0, label, 5.0, -0.4, hop=int(0.6 * robot(label)["capacity"])), rival(1.2, -1.4, hop=50, vel=(1.0, 0.0))], spread(120, 6.0, 8.0, -3.0, 3.0), active=False, clock=18.0)
    d = AdvancedDriver(robot(label))
    run(d, v, 5)
    assert d.note["job"] == job, d.note.get("foes")


@pytest.mark.parametrize("label, z", [("2481", -2.2), ("2481", 2.4), ("254", 1.2)])
def test_drives_clear_of_one_that_pushes_it_while_it_aims(label, z, monkeypatch):
    """2481 aimed for 5 seconds while it was pushed along to the trench, and shot 57 balls past the hub from there. This is what a robot does
    that cannot lean on a trench's bar instead."""
    monkeypatch.setattr(A, "PROPS", set())
    v = match([bot(0, label, -5.1, z, hop=58, yaw=math.atan2(z, 1.5) + (math.pi if label == "254" else 0)), rival(-5.0, z - math.copysign(1.0, z), hop=20)], PILE, active=True, clock=18.0)
    d, me, o, dash = AdvancedDriver(robot(label)), v["robots"][0], v["robots"][1], []
    d.firing = True
    for i in range(60):
        me["state"] = "AIMING" if me["hopperFuel"] and not dash else "SHOOTING"
        turned(d, v, 1)
        if d.clear and d.clear[2] >= 0:
            dash.append(math.hypot(me["vel"][0], me["vel"][2]))
        if not dash:                                          # it stays at its side, and no ball comes out
            o["pos"], me["hopperFuel"] = [me["pos"][0] + 0.1, 0, me["pos"][2] - math.copysign(1.0, z)], 58
        if me["hopperFuel"] < 10:
            break
    assert 3 <= len(dash) <= 10 and max(dash) > 2.0           # at full speed, not at the pace of one that shoots
    assert me["hopperFuel"] < 10                              # and it shot from where it got to


def test_one_in_its_way_at_home_does_not_mean_there_is_nothing_to_get():
    """It stood against an opponent in front of the tower for 3 seconds, and left for mid-field with 170 balls at home."""
    v = match([bot(0, "2481", -6.4, -1.1, hop=0, yaw=math.pi), rival(-6.4, 0.0, hop=20)], spread(170, -8.0, -5.2, -3.4, 3.4), active=True, clock=20.0)
    d, me = AdvancedDriver(robot("2481")), v["robots"][0]
    for _ in range(45):
        d.act(v, me)                                           # it does not get anywhere
        assert not d.barren
    assert not d.front


# --- the user's notes on 1706, 5M59
def test_leaves_a_pile_alone_whose_owner_shoots_from_it():
    guarded, free = [(6.9 + 0.1 * (i % 8), 2.0 + 0.1 * (i // 8)) for i in range(64)], [(6.6 + 0.12 * (i % 7), -2.6 + 0.12 * (i // 7)) for i in range(42)]
    for state, first in (("SHOOTING", -1), ("IDLE", 1)):
        v = match([bot(0, "1690", 5.0, 0.0, hop=2), foe(7.4, 1.5, hop=30, state=state)], guarded + free, clock=22.0)
        d = AdvancedDriver(robot("1690"))
        run(d, v, 2)
        assert d.raiding and d.mound[1] * first > 0, state
    v = match([bot(0, "1690", 1.0, 0.0, hop=2), foe(7.4, 1.5, hop=30, state="SHOOTING")], guarded + spread(60, -1.0, 1.0, -2.0, 2.0), clock=22.0)
    d = AdvancedDriver(robot("1690"))
    run(d, v, 2)
    assert not d.raiding                                      # nothing else there


def test_stops_stealing_scattered_balls_while_a_pile_lies_in_mid_field():
    """At 2:00 it went after 10 balls here and 8 there, with a massive pile in the middle."""
    for middle, stays in ((spread(150, -1.0, 1.0, -2.0, 2.0), False), ([], True)):
        v = match([bot(0, "1690", 6.0, 0.0, hop=2), rival(-1.0, 3.0, hop=10)], spread(40, 5.0, 8.0, -3.5, 3.5) + middle, clock=20.0)
        d = AdvancedDriver(robot("1690"))
        d.raiding = True
        run(d, v, 2)
        assert d.raiding == stays


def test_passes_from_the_far_end_of_their_zone():
    v = match([bot(0, "1706", 7.4, 1.5, hop=30), foe(5.0, -3.0, hop=10)], spread(140, 5.6, 7.8, -3.4, 3.0), clock=20.0)
    d = AdvancedDriver(robot("1706"))
    d.raiding = True
    assert run(d, v, 2)[-1][4] > 0.5


def test_one_that_only_drives_past_does_not_call_it_back_to_scattered_fuel():
    """Whenever an opponent came over the line it turned round for a few balls at the wall, three times in a match."""
    v = match([bot(0, "1706", -5.1, -2.6, hop=9), rival(-1.6, -0.6, hop=39, vel=(1.5, 2.0))], spread(28, -8.0, -5.0, -3.6, 3.6) + spread(80, -1.0, 1.0, -2.5, 2.5), active=True, phase="shift1", clock=20.0)
    d = AdvancedDriver(robot("1706"))
    d.siege = True
    for i in range(8):
        d.act(v, v["robots"][0])
        assert not d.fetch


def test_nearly_empty_it_drives_at_full_speed_to_the_next_fuel():
    """At 2:29 it crossed the zone at 1.5 m/s with 4 balls on board."""
    v = match([bot(0, "1706", -5.0, 2.6, hop=4, vel=(-1.0, 0))], [(-6.6 + 0.12 * (i % 8), -2.8 + 0.12 * (i // 8)) for i in range(72)], active=True, phase="endgame", clock=20.0)
    d, me = AdvancedDriver(robot("1706")), v["robots"][0]
    d.clearing = d.sweeping = d.firing = True
    speeds = [math.hypot(a[0], a[1]) for a in run(d, v, 5)]
    assert d.saves and max(speeds) > 0.9


def test_no_trip_along_the_wall_that_ends_after_the_hub_has_closed():
    """At 1:48 it set out along the wall with 2 seconds left, and began to steal 3 seconds late."""
    for clock, goes in ((0.2, False), (15.0, True)):
        v = match([bot(0, "1706", -6.4, 1.2, hop=3)], [(-7.9 + 0.12 * (i % 4), 2.2 + 0.12 * (i // 4)) for i in range(48)] + spread(90, -7.8, -5.0, 0.5, 3.6), active=True, phase="shift3", clock=clock)
        d = AdvancedDriver(robot("1706"))
        d.clearing = d.sweeping = True
        run(d, v, 3)
        assert d.clearing == goes, clock


def test_in_auto_it_comes_home_the_second_time_over_the_bump_it_is_nearest_to():
    v = match([bot(0, "1706", -0.7, -2.5, hop=36, vel=(-2.8, 0.2), yaw=math.pi), foe(5.0, -3.0, hop=35, state="SHOOTING")], spread(60, -3.4, -0.6, -2.6, 2.6) + spread(24, -7.9, -7.3, -2.6, -1.2), active=True, phase="auto", clock=6.5)
    d, seen = AdvancedDriver(robot("1706")), []
    d.swept, d.outings, d.outside_, d.gone_out = True, 2, True, True
    run(d, v, 50, seen=seen)
    crossed = next(z for x, z in seen if x < -S.HUB_X)
    assert crossed < -0.8


def test_a_hit_that_has_begun_is_seen_through():
    """2481 began to hit one that drifted beside a trench 15 times in a shift, and let go of it each time."""
    v = match([bot(0, "2481", 4.9, -2.2, hop=30), dumper(5.0, -3.0, hop=50, state="SHOOTING")], PILE, clock=20.0)
    d, (me, o), jobs = AdvancedDriver(robot("2481")), v["robots"], []
    for i in range(40):
        o["pos"] = [S.HUB_X + (0.9 if i % 8 < 5 else 0.7), 0, -3.0]      # 0.8 from the hub line: propped up by the trench or not
        d.act(v, me)
        jobs.append(d.ramming)
    assert sum(a != b for a, b in zip(jobs, jobs[1:])) <= 2


def test_a_robot_that_carries_its_load_out_goes_on_stealing_while_it_passes():
    """Passing from in there cancelled the decision to steal, which stopped the passing: 604 went back and forth 57 times in a match."""
    v = match([bot(0, "604", 6.0, 0.0, hop=50), foe(7.4, -3.0, hop=0)], spread(150, 5.0, 7.9, -3.5, 3.5), clock=20.0)
    d, was = AdvancedDriver(robot("604")), []
    d.raiding = True
    for _ in range(12):
        run(d, v, 1)
        was.append(d.raiding)
    assert sum(a != b for a, b in zip(was, was[1:])) <= 1 and was[5]


# --- notes on two 2v2 matches against people
def test_in_auto_it_drives_straight_to_the_line_and_only_then_into_the_fuel():
    v, d, seen = match([bot(0, "7769", -3.8, 3.4), rival(3.8, 3.4)], MIDDLE, active=True, clock=20.0, phase="auto"), AdvancedDriver(robot("7769")), []
    d.act(v, v["robots"][0])
    assert d.note["job"] == "race to the line" and d.last[0] > 0.95
    run(d, v, 14, seen=seen)
    on_way = [q for q in seen if q[0] < -1.0]
    assert on_way and all(abs(z - 3.4) < 0.1 for x, z in on_way if x < -2.7)         # straight out of the trench
    assert all(1.9 < z < 3.45 for _, z in on_way) and d.raced                           # then on a flat slant, not into the pile
    pace_ = [math.dist(a, b) for a, b in zip(seen[3:], seen[4:]) if abs(b[1]) > 1.2]
    assert min(pace_) > 0.2                                                              # and round along the line without slowing down
    assert max(x for x, _ in seen) < 0.4


def test_a_bend_is_driven_as_fast_as_it_allows_and_not_as_slowly_as_it_expects_to_be():
    """It steered for the speed it expected to have by then, so its stick was at 60 % while it could still speed up."""
    from frs_ai.advanced import LANES, loops
    path = loops(LOOP_FUEL, -1.8, 3.0, 0.0, 59, 3.6, 1.6, (1.2, 0.0), 0, 22.0, lambda n: list(LANES), 34.0)[1]
    assert path[1][2] > 3.0


def test_at_speed_it_turns_gently():
    """At 3.5 m/s a hard turn costs 2.4 m/s in a second."""
    v = match([bot(0, "1690", 0.0, 2.6, vel=(3.6, 0.0), yaw=2.0)], spread(60, 1.8, 2.6, -2.5, -1.5), active=False, clock=20.0)
    a = AdvancedDriver(robot("1690")).act(v, v["robots"][0])
    assert abs(a[2]) <= 0.45


def test_only_one_of_us_goes_into_their_zone():
    """Two were in there at once, and got stuck on each other while the opponents drove out behind them."""
    stock = spread(120, 5.4, 7.6, -3.2, 3.2)
    def there(mine, other):
        v = match([bot(0, "1690", mine, 0.5, hop=10), bot(2, "2481", other, 1.5), foe(1.0, -2.0, hop=5)], stock + PILE, clock=22.0)
        d = AdvancedDriver(robot("1690"))
        d.raiding = mine > S.HUB_X
        run(d, v, 12)
        return d
    d = there(1.0, 6.0)
    assert d.second and not d.raiding and not d.hoard
    d = there(1.0, 0.0)
    assert not d.second


def test_two_in_their_zone_at_once_agree_on_who_stays():
    a, b = AdvancedDriver(robot("1690")), AdvancedDriver(robot("2481"))
    a.id, b.id, a.b, b.b = 0, 2, 1, 1
    for i in range(8):
        one, two = a.too_many(3.0 + 0.3 * i, 2.0, [dict(id=2, x=3.0 + 0.3 * i, vx=2.0)]), b.too_many(3.0 + 0.3 * i, 2.0, [dict(id=0, x=3.0 + 0.3 * i, vx=2.0)])
        assert not one and two
    assert not b.too_many(1.0, 0.0, [dict(id=0, x=2.0, vx=-2.0)])           # the other one has left


def test_a_defender_lets_a_partner_through_its_lane():
    d = AdvancedDriver(robot("2481"))
    m = dict(id=2, x=S.HUB_X + 0.4, z=-1.5, vx=0.0, vz=0.0, speed=0.0)
    x, z = d.lets_through(S.HUB_X + 1.3, -1.5, [m])
    assert x > S.HUB_X + 1.3 and abs(z) < 0.3
    assert d.lets_through(S.HUB_X + 1.3, 1.5, [m]) is None and d.lets_through(S.HUB_X - 1.3, -1.5, [dict(m, vx=1.0)]) is None


def test_does_not_stay_home_for_a_handful_when_a_quick_trip_is_still_possible():
    """5460 picked up 12 balls at home in the last 8 seconds, and its partner drove out and came back with 50."""
    few = spread(18, -7.9, -5.2, -3.4, 3.4)
    def stays(left):
        v = match([bot(0, "5460", -5.9, 2.3, hop=2), rival(3.0, 0.0)], PILE + few, active=True, phase="endgame", clock=left)
        d = AdvancedDriver(robot("5460"))
        run(d, v, 3)
        return d.clearing
    assert not stays(7.5) and stays(3.0)


def test_at_our_own_hub_both_lanes_may_be_used_at_once():
    """29 blockade fouls were all at the others' hub. 604 stayed at home for ten seconds because its partner was blocked at the other bump."""
    from frs_ai.advanced import blockaded
    for lane in LANES:
        assert blockaded(-5.5, -lane, 0, [dict(id=1, x=-3.0, z=lane, vx=0.0, vz=0.0)], [dict(x=-4.8, z=lane)]) == []
    v = match([bot(0, "604", -5.8, 0.6, hop=3), bot(2, "5460", -3.0, 1.55, hop=60), rival(-4.4, 1.5)], MIDDLE, active=True, phase="shift3", clock=15.0)
    d, seen = AdvancedDriver(robot("604")), []
    run(d, v, 45, seen=seen)                                    # a moment beside the defender, so that it cannot follow the partner; then out
    assert not d.banned and seen[-1][0] > -S.HUB_X and all(z < 0.8 for x, z in seen if x < -S.HUB_X)


# --- notes on the 2v2 of 5460 and 604 against people
@pytest.mark.parametrize("label, x, z", [("5460", -4.0, 3.4), ("7769", -3.8, -3.4), ("604", -4.64, -1.52), ("6328", -4.6, 1.55)])
def test_swings_out_to_the_line_before_it_turns_along_it(label, x, z):
    """It turned in half a metre short of the line and pushed the outer half of the pile away. From a bump it did not swing out at all."""
    v, d, seen = match([bot(0, label, x, z), rival(3.8, 3.4)], MIDDLE, active=True, clock=20.0, phase="auto"), AdvancedDriver(robot(label)), []
    run(d, v, 32, seen=seen)
    s = math.copysign(1.0, z)
    in_ = next(q for q in seen if q[0] > -0.75)                 # where it gets to the pile
    assert in_[1] * s > 1.75, in_
    assert all(q[1] * s > -0.3 for q in seen[:22]) and seen[-1][0] < -1.0          # round, and home in the same sweep


def test_a_bump_starter_leaves_the_outside_to_a_partner_there():
    v = match([bot(0, "604", -4.64, 1.52), bot(2, "7769", -3.8, 3.4), rival(3.8, 3.4)], MIDDLE, active=True, clock=20.0, phase="auto")
    d = AdvancedDriver(robot("604"))
    d.act(v, v["robots"][0])
    assert not d.rounds


def test_in_line_with_a_bump_a_defender_beside_it_does_not_stop_it():
    """5460 stood between the bump and the defender, took the bump for defended, and went round to the other one."""
    v = match([bot(0, "5460", -2.2, -1.45, hop=69), rival(-2.4, -0.2, hop=30)], [], active=True, phase="endgame", clock=29.0)
    d, seen = AdvancedDriver(robot("5460")), []
    d.siege, d.avoid = True, {-1.55: 20}
    run(d, v, 14, seen=seen)
    assert seen[-1][0] < -S.HUB_X - 0.5 and all(abs(z + 1.55) < 0.5 for _, z in seen)


def _whom(*foes_, label="7558", x=4.9, z=0.0, target=None):
    v = match([bot(0, label, x, z, hop=60)] + [bot(2 + i, *f[:3], alliance="red", hop=f[3]) for i, f in enumerate(foes_)], [], clock=18.0)
    d = AdvancedDriver(robot(label))
    for _ in range(6):
        d.act(v, v["robots"][0])
    return d.target


def test_defends_the_one_with_the_most_fuel_and_then_the_fastest_shooter():
    near_little, far_lots = ("254", 2.2, 1.5, 30), ("254", 1.2, -2.0, 70)
    assert _whom(near_little, far_lots) == 3 and _whom(far_lots, near_little) == 2
    assert _whom(("604", 2.0, 1.5, 60), ("254", 1.6, -1.5, 56)) == 3                  # about as many: 26 balls a second before 10


def _screener(label, hop, at=(-5.0, 0.9), mate_hop=60, foe=(-4.9, 1.5), active=True):
    v = match([bot(0, label, *at, hop=hop, state="SHOOTING"), bot(2, "254", -2.4, 0.4, hop=mate_hop), bot(3, "5460", *foe, alliance="red", hop=60)], [], active=active, phase="shift3", clock=15.0)
    d = AdvancedDriver(robot(label))
    a = d.act(v, v["robots"][0])
    return d, a


def test_a_turret_keeps_a_defender_from_the_other_bump_while_it_shoots():
    d, a = _screener("604", 50)
    assert d.note["job"] == "screen" and d.firing
    assert d.screen[1] < 1.5 - 0.9 and abs(d.screen[1]) < 0.6                         # between the defender and the free bump, and not in that
    d, _ = _screener("604", 50, foe=(-4.9, -1.5))
    assert d.screen[1] > -0.6 + 0.0
    assert _screener("604", 50, mate_hop=3)[0].screen is None                         # nobody to help
    assert _screener("254", 50)[0].screen is None                                     # it has to turn to shoot
    assert _screener("254", 0)[0].screen is not None


def test_a_screen_is_no_pin():
    d = AdvancedDriver(robot("604"))
    mates = [dict(id=2, x=-2.4, z=0.4, hop=60, cap=72, turret=False)]
    foe = dict(id=3, x=-4.9, z=1.5, speed=0.0)
    d.b, d.id, held = 1, 0, []
    for _ in range(60):
        px, pz = d.screens(-4.9, 0.6, 40, 71, mates, [foe])
        held.append(pz < 0.6 and abs(px + 4.9) < 0.05 and d.leant >= 0)
    longest = max(len(r) for r in "".join("x" if h else " " for h in held).split())
    assert longest <= 28 and held.count(False) >= 9


def test_gets_in_the_way_of_a_loaded_opponent_in_mid_field_and_two_make_a_wall():
    d = AdvancedDriver(robot("254"))
    foe = dict(id=5, x=-1.0, z=0.0, vx=3.0, vz=0.0, speed=3.0, lanes=LANES, hop=60, cap=72)
    px, pz = d.cuts_off(foe, 1.5, 0.5, 4.0, [])
    assert px > 0.6 and abs(pz) < 0.1                                                 # ahead of it, on its way
    assert d.cuts_off(foe, -3.0, 0.5, 4.0, []) is None                                # behind it: no use running after it
    d.id = 4
    q = d.cuts_off(foe, px, 0.9, 4.0, [dict(id=1, x=px, z=0.0)])
    assert abs(q[1] - 0.0) > 0.95 and q[1] > 0                                        # beside the partner


def test_slows_an_opponent_down_when_a_partner_has_the_exit():
    bots = [bot(0, "254", 1.2, 0.3, hop=60), bot(1, "7558", S.HUB_X + 1.25, 0.8, hop=60), bot(3, "2481", -1.4, 0.0, alliance="red", hop=80, vel=(3.0, 0.0))]
    v, d = match(bots, [], clock=18.0), AdvancedDriver(robot("254"))
    for _ in range(6):
        d.act(v, v["robots"][0])
    assert d.note["job"] == "defend" and d.note["guard"] == "slow"


# --- notes on five 2v2s against people
def test_does_not_dodge_one_that_collects_or_stands_far_to_the_side():
    """9999 and 971 ran to and fro along the hub because of an opponent that was only taking fuel nearby."""
    for ox, oz, fills in ((-5.5, 1.4, True), (-1.4, 3.6, False)):
        v = match([bot(0, "971", -5.9, -0.9, hop=0), rival(ox, oz, hop=5)], MIDDLE, active=True, clock=20.0)
        d, xs = AdvancedDriver(robot("971")), []
        for i in range(14):
            v["robots"][1]["hopperFuel"] = 5 + 2 * i * fills
            run(d, v, 1, seen=xs)
            assert not (d.dodging and d.dodging[1] is None), (ox, i)
        assert xs[-1][0] > xs[0][0]


def test_shoots_from_no_small_pile_in_a_corner():
    pile = [(-6.9 + 0.12 * (i % 6), 2.6 + 0.12 * (i // 6)) for i in range(20)]
    v = match([bot(0, "971", -5.0, 1.0, hop=40), rival(-1.0, 1.5, vel=(-4.0, 0))], pile, active=True)
    d = AdvancedDriver(robot("971"))
    d.act(v, v["robots"][0])
    assert d.nest is None


def test_the_bell_after_auto_is_no_last_call():
    """581 set out for home with 22 balls, and turned on the spot."""
    v = match([bot(0, "581", 0.0, 1.0, hop=22)], MIDDLE, active=True, phase="gap", clock=1.0)
    d = AdvancedDriver(robot("581"))
    d.firing = True
    d.act(v, v["robots"][0])
    assert not d.firing


def test_one_that_starts_askew_leaves_with_its_intake_ahead():
    v = match([bot(0, "1833", -3.9, 3.4, hop=8), rival(3.9, 3.4)], MIDDLE, active=True, phase="auto", clock=19.9)
    v["robots"][0]["yaw"] = -1.7
    d = AdvancedDriver(robot("1833"))
    d.act(v, v["robots"][0])
    assert d.note["job"] == "race to the line" and d.note["face"] == 0.0


@pytest.mark.parametrize("label", ["6328", "1690"])
def test_keeps_a_thief_from_getting_home(label):
    """An opponent drove in with one ball and out with 41, past a robot with a full hopper that waited beside it."""
    yard = [(-6.5 + 0.1 * (i % 8), 1.0 + 0.1 * (i // 8)) for i in range(40)]
    v = match([bot(0, label, -1.7, -1.4, hop=50), rival(-5.4, 1.4, hop=25)], yard, active=False, phase="shift2", clock=15.0)
    d, seen = AdvancedDriver(robot(label)), []
    run(d, v, 25, seen=seen)
    assert d.thief_ is not None and d.note["job"] == "defend"
    assert -S.HUB_X + 0.7 < seen[-1][0] < -S.HUB_X + 2.4 and 0.4 < seen[-1][1] < 2.4


def test_only_one_of_us_goes_for_a_thief():
    yard = [(-6.5 + 0.1 * (i % 8), 1.0 + 0.1 * (i // 8)) for i in range(40)]
    v = match([bot(0, "6328", 0.5, -1.4, hop=50), bot(2, "9496", -1.6, 1.0, hop=50), rival(-5.4, 1.4, hop=25)], yard, active=False, phase="shift2", clock=15.0)
    d = AdvancedDriver(robot("6328"))
    d.act(v, v["robots"][0])
    assert d.thief_ is None


def test_with_most_of_a_load_it_goes_home():
    """118 went on to beyond the middle of the field for six balls, with 40 of 46 on board."""
    v = match([bot(0, "118", -1.9, 1.5, hop=40)], [(0.5 + 0.2 * i, 0.4) for i in range(8)], active=True, clock=20.0)
    d, seen = AdvancedDriver(robot("118")), []
    run(d, v, 14, seen=seen)
    assert max(x for x, _ in seen) < -1.0 and seen[-1][0] < -S.HUB_X + 0.5


def test_slips_past_one_that_stands_to_the_side_of_the_bump():
    """581 went to and fro between the bumps for a minute with 52 balls: the defender was at the other one as soon as it was."""
    v = match([bot(0, "581", -3.8, 1.5, hop=52), rival(-4.75, 1.95)], MIDDLE, active=True, clock=20.0)
    d, seen = AdvancedDriver(robot("581")), []
    for _ in range(40):
        x, z = v["robots"][0]["pos"][0], v["robots"][0]["pos"][2]
        run(d, v, 1, seen=seen)
        me = v["robots"][0]["pos"]
        if math.dist(me[::2], (-4.75, 1.95)) < 0.95:            # it does not budge
            far = math.dist((x, me[2]), (-4.75, 1.95)) >= 0.95
            me[0], me[2] = x, me[2] if far else z
        if me[0] < -4.6:
            break
    assert me[0] < -4.6 and max(x for x, _ in seen) < -3.0


def test_does_not_back_out_into_their_zone():
    """Held up in front of their bump in auto, 9496 backed out through it."""
    v = match([bot(0, "9496", 2.95, -1.4, hop=20), rival(2.0, -1.2)], MIDDLE, active=True, clock=20.0)
    d, seen = AdvancedDriver(robot("9496")), []

    def wall(i, v):                                             # it stays in front of it
        me, o = v["robots"][0]["pos"], v["robots"][1]["pos"]
        o[0], o[2] = me[0] - 0.96, me[2]
        me[0] = max(me[0], 2.9)
    run(d, v, 20, seen=seen, before=wall)
    assert max(x for x, _ in seen) < 3.4


def test_goes_round_the_hub_close_by_when_held_up():
    """It backed out more than two metres to change bumps, and the defender was always there first."""
    v = match([bot(0, "1114", -2.2, 1.5, hop=70), rival(-5.1, 1.5)], MIDDLE, active=True, clock=20.0)
    d, seen = AdvancedDriver(robot("1114")), []

    def wall(i, v):
        me = v["robots"][0]["pos"]
        if me[2] > 0.9:
            me[0] = max(me[0], -3.8)
    run(d, v, 45, seen=seen, before=wall)
    assert min(z for _, z in seen) < -1.2                      # it did go to the other one
    assert max(x for x, _ in seen) < -1.6


@pytest.mark.parametrize("x, z, yaw", [(-7.6, -1.9, 2.1 - math.pi), (-4.8, -0.6, 2.6 - math.pi)])
def test_drives_clear_when_it_cannot_turn_far_enough_to_aim(x, z, yaw):
    """498 stood against the back wall, and right in front of the hub, for 20 and 14 seconds with the shoot key down: the game went on aiming."""
    d, me = AdvancedDriver(robot("498")), bot(0, "498", x, z, hop=41, yaw=yaw, state="AIMING", special=True)
    v, keys, drives = match([me], active=True, clock=22.0, phase="shift1"), [], []
    for _ in range(40):                                       # it does not move and nothing comes out
        a = d.act(v, me)
        keys.append(a[4] > 0.5)
        if any(keys) and a[4] < 0.5 and math.hypot(a[0], a[1]) > 0.5:
            drives.append((a[0], a[1]))
    assert any(keys) and len(drives) >= 5
    assert drives[0][0] < -0.3 if x > -5 else drives[0][0] > 0.3        # back from the hub, off the wall


def test_does_not_drive_clear_while_it_is_still_turning():
    d, me = AdvancedDriver(robot("498")), bot(0, "498", -6.0, -1.0, hop=41, yaw=0.0, state="AIMING", special=True)
    v = match([me], active=True, clock=22.0, phase="shift1")
    for i in range(25):
        me["quat"] = [0, math.sin(0.05 * i), 0, math.cos(0.05 * i)]
        d.act(v, me)
        assert not d.clears


def test_passes_its_load_out_of_their_zone_when_it_is_shut_in_there():
    """2046 defended with 67 balls, and as our shift began the other one held it in their zone for 25 seconds."""
    d = AdvancedDriver(robot("2046"))
    v = match([bot(0, "2046", 4.9, -1.5, hop=67, yaw=0.0), rival(2.4, -1.5)], active=True, clock=26.0, phase="shift3")

    def mirrors(i, v):
        v["robots"][1]["pos"][2] = max(-1.8, min(1.8, v["robots"][0]["pos"][2]))
    outs = run(d, v, 80, before=mirrors)
    assert any(a[4] for a in outs) and v["robots"][0]["hopperFuel"] < 15


def test_keeps_its_load_when_it_is_kept_out_in_mid_field_or_late():
    for x, foe, clock in ((-2.2, -4.6, 26.0), (4.9, 2.4, 4.0)):
        d = AdvancedDriver(robot("2046"))
        v = match([bot(0, "2046", x, -1.5, hop=67, yaw=0.0), rival(foe, -1.5)], active=True, clock=clock, phase="shift3")

        def mirrors(i, v):
            v["robots"][1]["pos"][2] = max(-1.8, min(1.8, v["robots"][0]["pos"][2]))
        run(d, v, 30, before=mirrors)
        assert not d.over


# --- notes on the matches of 359, 2046 with 4946, and 498 with 254 against people
def test_drives_at_full_speed_behind_the_tower():
    """359 crawled along there at 1.1 m/s, as if it were shooting."""
    v = match([bot(0, "359", -7.7, -0.7, hop=20, yaw=math.pi / 2), rival(3.0, 1.0)], [(-7.9, -2 + 0.08 * i) for i in range(70)] + MIDDLE[:20], active=True, phase="shift1", clock=15.0)
    d, seen = AdvancedDriver(robot("359")), []
    d.clearing = True
    out = run(d, v, 12, seen=seen)
    inside = [math.hypot(*a[:2]) for a, q in zip(out, seen) if q[0] < -6.9 and -0.6 < q[1] < 0.9]
    assert inside and max(inside) > 0.8, inside


@pytest.mark.parametrize("x, hop, clock, over", [(2.0, 67, 0.8, True), (-2.5, 40, 4.0, False), (2.0, 67, 9.0, False), (0.0, 4, 1.5, True), (0.0, 4, 14.0, False)])
def test_stays_out_when_it_could_not_shoot_its_load_in_time(x, hop, clock, over):
    """2046 drove home with 67 balls 2.2 seconds before the end of the shift, and 254 set out for a load it could not bring back."""
    v = match([bot(0, "2046", x, 1.5, hop=hop), rival(5.5, 1.0, hop=30)], MIDDLE, active=True, phase="shift3", clock=clock)
    d = AdvancedDriver(robot("2046"))
    d.act(v, v["robots"][0])
    assert d.done_for == over


def test_the_last_shift_is_not_over_early():
    v = match([bot(0, "2046", 2.0, 1.5, hop=67), rival(5.5, 1.0)], MIDDLE, active=True, phase="shift4", clock=0.8)
    d = AdvancedDriver(robot("2046"))
    d.act(v, v["robots"][0])
    assert not d.done_for                                      # our hub counts in the endgame as well


def test_goes_to_steal_early_when_nothing_is_left_to_shoot():
    lots = [(6.0 + 0.12 * i, -2 + 0.12 * k) for i in range(10) for k in range(10)]
    for fuel, early in ((lots, True), (lots + MIDDLE, False)):
        v = match([bot(0, "2046", 0.0, 1.5), rival(2.0, -3.0)], fuel, active=True, phase="shift1", clock=8.0)
        d = AdvancedDriver(robot("2046"))
        d.act(v, v["robots"][0])
        assert d.done_for == early


def test_defends_first_against_the_one_about_to_cross():
    """2046 let one in with 49 balls, for another with 54 that was still in mid-field."""
    near, far = rival(2.9, 1.5, hop=45), rival(-1.5, -1.0, hop=60)
    near["id"], far["id"] = 11, 12
    v = match([bot(0, "7558", 5.0, 0.0, hop=60), near, far], [], phase="shift2", clock=15.0)
    d = AdvancedDriver(robot("7558"))
    for _ in range(6):
        d.act(v, v["robots"][0])
    assert d.target == 11


def test_keeps_after_a_thief_until_our_shift_begins():
    thief = rival(-5.0, 1.4, hop=60, vel=(2.0, 0.0))
    v = match([bot(0, "498", -2.3, 0.3, hop=40), thief], [], phase="shift2", clock=4.0)
    d = AdvancedDriver(robot("498"))
    for clock in (4.0, 3.5, 2.8, 2.4, 1.8, 1.2):
        v["clock"] = clock
        d.act(v, v["robots"][0])
    assert d.thief_ is not None


def test_the_other_bump_is_free_while_an_opponent_holds_a_partner_at_one():
    v = match([bot(0, "254", -1.5, 0.0, hop=60), bot(2, "498", -2.4, -1.5, hop=30), rival(-2.0, -1.0), rival(-1.8, 2.9)], [], active=True, phase="shift3", clock=15.0)
    v["robots"][3]["id"] = 9
    d = AdvancedDriver(robot("254"))
    for _ in range(3):
        d.act(v, v["robots"][0])
    assert d.lane in (1.55, None) and (d.dodging is None or d.dodging[1] == 1.55), (d.lane, d.dodging)


def test_takes_another_pass_only_if_it_clearly_pays():
    """With 41 of 61 balls on board 359 made a loop for 24 more, which brought 8."""
    few = [(0.0 + 0.25 * i, -3.0 + 0.25 * k) for i in range(3) for k in range(3)]
    v = match([bot(0, "254", -1.5, 1.5, hop=45), rival(5.0, 1.0)], few, active=True, phase="shift1", clock=18.0)
    d, seen = AdvancedDriver(robot("254")), []
    d.outside = 40
    run(d, v, 15, seen=seen)
    assert seen[-1][0] < -2.0 and all(z > 0 for _, z in seen)


def test_a_turret_shoots_what_it_has_before_it_goes_out():
    """In auto 4946 drove out with 27 balls when there was nothing more to collect at home."""
    v = match([bot(0, "4946", -5.4, -1.5, hop=27), rival(3.0, 1.0)], MIDDLE, active=True, clock=12.0, phase="auto")
    d = AdvancedDriver(robot("4946"))
    d.raced = d.swept = True
    out = run(d, v, 5)
    assert d.firing and out[-1][4] > 0.5


def test_kept_in_their_zone_by_one_that_moves_along_it_passes_its_load_home():
    """The count of how long it was shut in only looked at our own hub, so in a match it never began."""
    v = match([bot(0, "1114", 5.0, 0.6, hop=80), rival(2.8, 0.6, hop=56)], [], active=True, phase="shift4", clock=24.0)
    d, passed = AdvancedDriver(robot("1114")), []
    d.dodge = lambda *a: None                                  # this one falls for nothing
    def follows(i, v):
        v["robots"][1]["pos"] = [2.8, 0, max(-1.6, min(1.6, v["robots"][0]["pos"][2]))]
        v["clock"] = 24.0 - 0.1 * i
        passed.append(d.over)
    run(d, v, 40, before=follows)
    assert any(passed[:25])


# --- whole trips on one line ---------------------------------------------------------------------------------------
def trip(fuel, x=-2.9, z=-1.55, room=60, had=0, way_in=lambda n: LANES, vel=(2.5, 0.0), **k):
    return A.loops(np.array(fuel, float), x, z, 0.0, room, 2.8, 9.0, vel, had, 15.0, way_in, 40.0, **k)


def test_sweeps_the_fuel_in_front_of_our_own_hub():
    """1114 drove past 90 balls right there, to the far side of the field, and was away for 12 seconds."""
    heap = [(-2.9 + 0.12 * (i % 5), -0.6 + 0.13 * (i // 5)) for i in range(90)]
    worth, line, balls, lane = trip(heap + spread(30, 1.5, 2.5, -3.0, 3.0))
    assert lane > 0 and balls >= 30 and max(x for x, _, _ in line) < -1.0 and len(line) * A.STRIDE < 8
    assert all(x > A.LOOP_LOW - 0.05 or min(abs(z + 1.55), abs(z - lane)) < A.IN_LANE + 0.05 for x, z, _ in line)      # not into the hub


def test_one_line_through_two_piles():
    piles = [(-1.6 + 0.1 * (i % 5), -2.6 + 0.1 * (i // 5)) for i in range(35)] + [(-0.9 + 0.1 * (i % 5), 1.2 + 0.1 * (i // 5)) for i in range(35)]
    plain, fine = trip(piles, fine_=False), trip(piles)
    assert fine[0] >= plain[0] and fine[2] >= 30
    turns = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(fine[1], fine[1][1:])]
    assert max(abs((q - p + math.pi) % (2 * math.pi) - math.pi) for p, q in zip(turns, turns[1:])) < 1.0       # and no corner in it


def test_a_line_never_ends_at_a_trench_it_is_too_full_for():
    """7769 came to the trench with 53 balls, did not fit, and drove to the bump on the other side of the hub."""
    fuel = [(-1.5 + 0.1 * (i % 10), 2.6 + 0.1 * (i // 10)) for i in range(100)]
    assert abs(trip(fuel, z=1.55, way_in=lambda n: LANES if n <= 40 else LANES[:2])[3]) == 1.55


def test_goes_straight_home_past_a_few_balls():
    few = [(0.0 + 0.25 * (i % 3), -3.0 + 0.25 * (i // 3)) for i in range(9)]
    _, line, _, lane = trip(few, x=-1.0, z=1.5, had=45, room=15, vel=(0.0, 0.0))
    assert lane == 1.55 and len(line) * A.STRIDE < 2.2


def test_home_by_the_bump_it_is_in_front_of():
    """With 62 of 70 balls 7769 turned away from the bump in front of it: more fuel lay outside the one on the other side."""
    v = match([bot(0, "7769", -1.6, 1.8, hop=62), rival(7.2, 2.3)], [(-2.6 + 0.12 * (i % 10), -2.0 + 0.1 * (i // 10)) for i in range(60)], active=True, clock=20.0)
    d, seen = AdvancedDriver(robot("7769")), []
    run(d, v, 20, seen=seen)
    assert seen[-1][0] < -S.HUB_X and min(z for _, z in seen) > 0.8


def test_finishes_its_line_right_at_the_lane():
    heap = [(-1.5 + 0.12 * (i % 8), 0.0 + 0.12 * (i // 8)) for i in range(96)]
    v = match([bot(0, "254", -4.9, -1.55, hop=0), rival(7.0, 2.0)], heap, active=True, clock=20.0)
    d, seen = AdvancedDriver(robot("254")), []
    run(d, v, 60, seen=seen)
    out = [q for q in seen if q[0] > -3.0]
    way = sum(math.dist(a, b) for a, b in zip(out, out[1:]))
    assert v["robots"][0]["pos"][0] < -S.HUB_X and way < 10, way


# --- past defenders, and against those who try the same --------------------------------------------------------------
def test_goes_round_an_opponent_in_mid_field():
    v = match([bot(0, "254", -1.9, 0.0, hop=10), rival(0.0, 0.1)], [(2.0 + 0.1 * (i % 6), -0.4 + 0.1 * (i // 6)) for i in range(48)], active=True, clock=20.0)
    d, near = AdvancedDriver(robot("254")), []
    d.near_out = []
    d.going = (3.0, 0.0)
    for _ in range(4):
        me = v["robots"][0]
        d.sways, d.evade = {}, None
        d.board = None
        foe_ = {"id": 1, "x": 0.0, "z": 0.1, "vx": 0.0, "vz": 0.0, "speed": 0.0, "hop": 0, "cap": 60, "doing": "intaking", "turret": False}
        past = d.evades(-1.9, 0.0, 2.0, 0.0, [foe_])
        near.append(past)
    assert all(p and abs(p[1] - 0.1) > 0.7 for p in near)
    assert d.evades(-1.9, 0.0, 2.0, 0.0, [{**foe_, "z": 3.0}]) is None


@pytest.mark.parametrize("hub,x", [(-S.HUB_X, -2.3), (S.HUB_X, 5.0), (-S.HUB_X, -5.0)])
def test_cuts_past_a_defender_only_once_that_one_comes_too_late(hub, x):
    d, side = AdvancedDriver(robot("254")), math.copysign(1, x - hub)
    d.going, d.saw_v, o = (0.0, 2.0), -3.5, (hub - 1.2 * side, -1.2)                 # it still races to where we pretended to go
    room, lane, points = d.slices(x, 0.6, hub, side, o, [1.55, -1.55])
    assert room > A.SURE_OF and lane == 1.55
    assert (points[0][0] - hub) * side > 0 > (points[1][0] - hub) * side and all(0.95 < q[1] < 2.2 for q in points)
    d.going, d.saw_v = (0.0, 0.0), 0.0                         # it stands right in front of us: no lane is free
    assert d.slices(x, 1.55, hub, side, (o[0], 1.55), [1.55])[0] < A.SURE_OF


def test_keeps_to_a_cut_until_it_is_through():
    d = AdvancedDriver(robot("254"))
    d.b, hub = 1, -S.HUB_X
    d.cut, d.going = (hub, 1.0, [(hub + 1.12, 1.0), (hub - 1.25, 2.1)], 20), (0.0, 3.0)
    assert d.cuts(-2.4, 0.2, LANES) and d.flow[1] > 3 and len(d.cut[2]) == 2
    d.going = (-3.0, 1.0)
    assert d.cuts(hub + 0.4, 1.4, LANES) and d.flow[0] < -3 and len(d.cut[2]) == 1
    assert not d.cuts(hub - 1.2, 2.0, LANES) and d.cut is None


def test_shoots_its_load_leaning_on_the_bar():
    v = match([bot(0, "2481", -5.2, 2.0, hop=60, yaw=math.pi / 2), rival(-6.3, 1.2, hop=5)], PILE, active=True, clock=18.0)
    d, leant, me = AdvancedDriver(robot("2481")), 0, v["robots"][0]
    for _ in range(80):
        if me["hopperFuel"] < 10:
            break
        me["state"], had, at = "SHOOTING", me["hopperFuel"], me["pos"][2]
        a = run(d, v, 1)[0]
        v["robots"][1]["pos"] = [min(-5.0, me["pos"][0] - 1.0), 0, me["pos"][2] - 0.2]
        if d.prop and at > 3.15 and had > 10:
            leant += 1
            assert a[0] == 1.0 and a[4], (me["pos"], had)      # against the bar with all it has, and shooting
            me["pos"][0] = min(me["pos"][0], -4.3)             # which holds it
    assert leant > 5 and me["hopperFuel"] < 10


def test_leans_on_the_bar_while_it_shoots_and_somebody_pushes():
    d = AdvancedDriver(robot("581"))
    pusher = {"x": -6.4, "z": 1.0, "id": 1}
    assert d.props(-5.2, 2.0, 40, [pusher], [], True) == 1
    assert d.props(-5.2, 2.0, 40, [], [], True) == 0 and d.props(-5.2, 2.0, 40, [pusher], [], False) == 0
    assert d.props(-5.2, 2.0, 40, [{**pusher, "x": -4.9, "z": 2.9}], [], True) == 0  # it stands in the way there
    d.robot = robot("9496")                                    # its hood goes under the bar
    assert d.props(-5.2, 2.0, 40, [pusher], [], True) == 0


def test_a_defender_does_not_dodge_away_from_its_post():
    v = match([bot(0, "254", 2.4, 0.0, hop=60), foe(5.2, 1.6, hop=5, vel=(-1.0, 0))], clock=24.0)
    d = AdvancedDriver(robot("254"))
    run(d, v, 20)
    assert d.target == 1 and not d.dodging


def test_does_not_run_after_a_bait():
    """The opponent runs along the hub at a speed at which it can still turn round: go along only as far as we can be back."""
    d = AdvancedDriver(robot("254"))
    d.note = {"by": []}
    o = {"id": 1, "x": S.HUB_X + 2.2, "z": 0.6, "vx": 0.0, "vz": 2.0, "lanes": LANES}
    d.sways[1] = 0.0, 2.0, 0.0, 0.0
    fake = d.sees_through(o, 0.6, S.HUB_X, -1.0, 3.4)
    d.ready = None
    o.update(x=S.HUB_X + 1.1, z=3.2, vx=-3.5, vz=0.5)          # now it means it
    real = d.sees_through(o, 2.6, S.HUB_X, -1.0, 3.4)
    assert fake < 2.4 and real > 2.6, (fake, real)


def test_remembers_who_baits():
    v, d = match([bot(0, "254", 2.4, 0.0, hop=60), foe(5.4, 0.0, hop=5)], clock=24.0), AdvancedDriver(robot("254"))
    for i in range(24):
        v["robots"][1]["vel"] = [0, 0, 2.5 if i // 6 % 2 else -2.5]
        d.act(v, v["robots"][0])
    assert d.baits[1][2] >= 2


def test_leaves_an_opponent_in_its_zone_in_time_for_our_own_shift():
    """1114 kept one in until our hub had opened, and was home 18 seconds later."""
    for clock, holds in ((12.0, True), (3.0, False)):
        v, d = match([bot(0, "1114", 5.0, 1.55, hop=80), foe(6.2, 1.5, hop=5, vel=(-1.0, 0))], clock=clock), AdvancedDriver(robot("1114"))
        d.hold, d.target = (1, True), 1
        d.act(v, v["robots"][0])
        assert (d.hold is not None) == holds, clock


def test_lets_go_of_one_that_stands_at_its_exit_and_shoots():
    """7769 pushed against an opponent in its trench while that one shot everything it had."""
    v, d = match([bot(0, "7769", 2.4, 3.4, hop=60), foe(3.9, 3.4, hop=50, state="SHOOTING")], clock=20.0), AdvancedDriver(robot("7769"))
    d.hold, d.target = (1, True), 1
    for _ in range(14):
        d.act(v, v["robots"][0])
    assert d.hold is None


def test_backs_out_of_a_corner_it_cannot_turn_in():
    """1360 pushed against both walls for 3 seconds, trying to turn with its intake out."""
    v = match([bot(0, "1360", -7.64, 3.51, hop=9, yaw=0.3)], [(-8.1, 2.5 - 0.12 * i) for i in range(25)], active=True, clock=20.0)
    d = AdvancedDriver(robot("1360"))
    outs = [d.act(v, v["robots"][0]) for _ in range(8)]        # it does not move
    assert d.jam >= A.JAMMED and "backs out of the corner to turn" in d.note["by"]
    side = d.last
    assert abs(side[0]) > 0.5 and abs(side[1]) > 0.5 and side[0] > 0 > side[1], outs[-1]


def test_drives_in_beside_an_opponent_that_stands_in_the_middle_of_the_bump():
    """254 pushed against its side for 3 seconds, with half the bump free ahead."""
    for m in (1, -1):
        v = match([bot(0, "254", -2.5, -2.07 * m, hop=46), rival(-2.5, -0.93 * m)], active=True, clock=18.0)
        d = AdvancedDriver(robot("254"))
        for _ in range(4):                                     # it is held where it is
            d.act(v, v["robots"][0])
        assert d.last[0] < -0.9 and abs(d.last[1]) < 0.2, d.last


def test_does_not_pass_in_front_of_a_free_lane_at_their_hub():
    """2481 stood in front of a free bump in their zone with 93 balls, and passed all of them for 6 seconds of our shift."""
    v, d = match([bot(0, "2481", 4.8, 1.3, hop=91), rival(4.0, -1.5, hop=61)], active=True, clock=20.0), AdvancedDriver(robot("2481"))
    d.over, d.shut = True, 30
    d.act(v, v["robots"][0])
    assert not d.over
    seen = []
    run(d, v, 25, seen=seen)
    assert v["robots"][0]["pos"][0] < 2.6 and v["robots"][0]["hopperFuel"] > 85, seen[-1]


def test_last_trip_of_autonomous_fills_up():
    """7558 came home with 38 of 59 balls and 8 seconds left: not enough for another trip."""
    fuel = [(-1.8 + 0.1 * (i % 6), -1.6 + 0.1 * (i // 6)) for i in range(20)] + [(0.6 + 0.12 * (i % 6), 1.0 + 0.12 * (i // 6)) for i in range(48)]
    quick, last = trip(fuel, fine_=False), trip(fuel, fine_=False, left=13.0)
    assert last[2] > quick[2] and trip(fuel, fine_=False, left=30.0)[2] == quick[2]


def test_no_blockade_at_our_own_hub_once_our_shift_is_over():
    """Twice 30 points, 0.3 seconds after our hub closed: one shot at one bump, its partner was held up by an opponent on the other."""
    partner, foes_ = dict(id=1, x=-3.5, z=-1.4, vx=0.0, vz=0.0), [dict(x=-4.4, z=-1.5)]
    assert A.blockaded(-5.2, 1.6, 2, [partner], foes_) == []     # while our hub counts it is none
    assert A.blockaded(-5.2, 1.6, 2, [partner], foes_, True) == [(-S.HUB_X, 1.55)]
    me, mate = dict(id=2, x=-5.2, z=1.6, vx=0.0, vz=0.0), partner
    assert sum(bool(A.blockaded(a["x"], a["z"], a["id"], [b], foes_, True)) for a, b in ((me, mate), (mate, me))) >= 1
    for clock, leaves in ((10.0, False), (1.0, True)):
        v = match([bot(3, "2481", -5.2, 1.6, hop=20, state="SHOOTING"), {**bot(1, "118", -3.5, -1.4, hop=36), "alliance": "blue"}, {**foe(-4.4, -1.5, hop=50), "id": 2}], active=True, clock=clock)
        d = AdvancedDriver(robot("2481"))
        d.act(v, v["robots"][0])
        assert bool(d.banned) == leaves, clock


def test_goes_straight_home_when_it_is_nearly_full():
    """With 66 balls on board 4414 went round through mid-field for four seconds, while our hub was open."""
    rng = np.random.default_rng(3)
    fuel = np.stack([rng.uniform(-2.5, 2.2, 150), rng.uniform(-3.4, 3.4, 150)], 1)
    lines = 0
    for x, z, a in rng.uniform((-1.5, -3, -3.1), (2.4, 3, 3.1), (25, 3)).tolist():
        d = A.AdvancedDriver(cli.robot("4414"))
        d.b = 1.0
        cap = d.robot["capacity"]
        if d.homeward(fuel, x, z, a, int(0.9 * cap), cap, (2.5 * math.cos(a), 2.5 * math.sin(a)), [1.55, -1.55], []) is None:
            continue
        line = [(x, z), *(q[:2] for q in d.leg["path"])]
        lines += 1
        assert sum(math.dist(p, q) for p, q in zip(line, line[1:])) <= A.ROUND_HOME * math.dist(line[0], line[-1]) + A.BENDS_FOR + 0.01
    assert lines >= 8


def test_goes_less_far_over_the_line_the_nearer_an_opponent_is():
    """5000 stood 0.4 m over the line in a crowd of four in autonomous, and was pushed on to 0.58: wholly beyond, touching one, twice 30 points."""
    def far(gap):
        v = match([bot(0, "5000", 0.0, 1.0), rival(gap, 1.0), bot(2, "5460", -2.0, -2.5)], MIDDLE, active=True, clock=17.5, phase="auto")
        d = AdvancedDriver(robot("5000"))
        d.act(v, v["robots"][0])
        return d.limit
    assert far(1.5) < 0.22 and far(1.5) < far(1.8) < far(3.0) and far(3.0) >= A.CUP - 0.01
