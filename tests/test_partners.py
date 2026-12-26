"""The advanced driver beside partners: who goes first in a lane, who clears up at home, and who defends."""
import math

import frs_ai.advanced as A
import pytest

from frs_ai import field as S
from frs_ai.advanced import AdvancedDriver
from test_advanced import spread, bot, match, rival, robot, run
from test_starts import MIDDLE


def pile(x, z, n, step=0.17):
    k = int(math.ceil(math.sqrt(n)))
    return [(x + step * (i % k), z + step * (i // k)) for i in range(n)]


def test_lets_a_loaded_partner_in_first():
    def goes(hop):
        d = AdvancedDriver(robot("2481"))                      # only bumps, and it stands at this one
        v = match([bot(0, "2481", -5.4, -1.55), bot(1, "254", -1.6, -1.55, hop=hop, vel=(-3.0, 0.0))], MIDDLE, active=True, clock=20.0, phase="shift2")
        d.act(v, v["robots"][0])
        return d
    d = goes(50)
    assert d.coming == [-1.55] and (d.lane == 1.55 or any("lets a loaded" in q for q in d.note["by"]))
    d = goes(2)
    assert not d.coming and not any("lets a loaded" in q for q in d.note["by"])


def test_does_not_wait_for_ever():
    d = AdvancedDriver(robot("2481"))
    v = match([bot(0, "2481", -5.4, -1.55), bot(1, "254", -1.6, -1.55, hop=50, vel=(-3.0, 0.0)), bot(2, "254", -1.6, 1.55, hop=50, vel=(-3.0, 0.0))],
              MIDDLE, active=True, clock=20.0, phase="shift2")
    said = []
    for _ in range(40):
        d.act(v, v["robots"][0])
        said.append(any("lets a loaded" in q for q in d.note["by"]))
    assert said[0] and not said[-1]


def test_comes_home_by_a_lane_where_no_partner_shoots():
    def lane(z):
        d = AdvancedDriver(robot("2481"))
        v = match([bot(0, "2481", -1.2, -1.2, hop=70, vel=(-1.0, 0.0)), bot(1, "254", -4.9, z, hop=60, state="SHOOTING")], [], active=True, clock=20.0, phase="shift2")
        for _ in range(3):
            d.act(v, v["robots"][0])
        return d.lane or (d.leg or {}).get("lane")
    assert lane(-1.55) == 1.55 and lane(3.4) == -1.55


def test_steps_aside_for_a_partner_that_comes_in(monkeypatch):
    monkeypatch.setattr(A, "MAKES_WAY", True)
    d = AdvancedDriver(robot("254"))
    v = match([bot(0, "254", -5.3, -1.6, hop=40, state="SHOOTING"), bot(1, "2481", -2.0, -1.55, hop=60, vel=(-3.0, 0.0))], MIDDLE, active=True, clock=20.0, phase="shift2")
    for _ in range(3):
        d.act(v, v["robots"][0])
    assert d.aside and abs(d.aside[1] + 1.55) > 0.95


def test_leaves_what_lies_at_home_to_a_turret():
    """A dense pile at home, more than a load."""
    def clears(partner, clock, n=130, out=80, deep=1):
        d = AdvancedDriver(robot("2481"))
        v = match([bot(0, "2481", -5.6, -1.5), bot(1, partner, -5.6, 1.5, hop=20, state="SHOOTING")], pile(-7.0, -1.2, n) * deep + MIDDLE[:out], active=True, clock=clock, phase="shift4")
        v["phase"] = "endgame" if clock < 10 else "shift4"
        for _ in range(3):
            d.act(v, v["robots"][0])
        return d.clearing
    assert clears("1114", 20.0)                                # no turret: it takes the pile itself
    assert not clears("1690", 20.0)
    assert clears("1690", 20.0, 130, 10, 5)                       # nothing to fetch in mid-field, and more here than the turret can shoot
    assert clears("1690", 5.0, 220)                             # more than the turret can still shoot, and no time to go out
    assert not clears("1690", 5.0, 12)


def test_one_defender_in_each_part_of_the_field():
    d = AdvancedDriver(robot("254"))
    d.id = 0
    foes = [{"x": 5.0, "z": -1.5}, {"x": 5.0, "z": 1.5}]
    m = {"id": 1, "x": 2.6, "z": -1.5, "doing": "intaking", "speed": 0.2}
    assert d.watched(0, 0.0, 1.5, [m], foes)                   # it is nearer, and holds the bump from mid-field
    assert not d.watched(1, 0.0, 1.5, [m], foes)               # their zone is free
    assert not d.watched(0, 3.2, 1.5, [m], foes)               # we are nearer
    assert not d.watched(0, 0.0, 1.5, [{**m, "doing": "passing"}], foes)


def test_no_constant_is_defined_twice():
    """The later one won silently, for everything that used the first: a share of a load was 0.2 instead of 0.45."""
    import collections, re
    names = collections.Counter()
    for line in open(A.__file__, encoding="utf8"):
        if m := re.match(r"([A-Z][A-Z0-9_]*(?:, *[A-Z][A-Z0-9_]*)*) *=", line):
            names.update(q.strip() for q in m[1].split(","))
    assert [k for k, n in names.items() if n > 1] == []


@pytest.mark.parametrize("label", sorted(A.FOLDS_HIGH))
def test_intake_is_out_before_it_reaches_the_bar(label):
    """Folded it hits the bar: shooting beside a trench, all its fuel behind that, it never drives at the bar too soon."""
    d, out, at_bar, farthest = AdvancedDriver(robot(label)), 0.0, [], -9.0
    v = match([bot(0, label, -5.0, -3.3, hop=6, state="SHOOTING")], [(-3.5 + 0.1 * (i % 8), -3.6 + 0.1 * (i // 8)) for i in range(48)] + [(-1.0, -2.8 + 0.05 * i) for i in range(20)], active=True, clock=24.0, phase="shift2")
    d.stow = True                                              # it has been shooting for a while
    for _ in range(50):
        a, x = run(d, v, 1)[0], v["robots"][0]["pos"]
        out = 0.0 if a[9] else out + 0.1
        farthest = max(farthest, x[0])
        if abs(x[2]) > 2.6 and -4.2 < x[0] < -3.9:
            at_bar.append(out)
    assert farthest > -S.HUB_X and at_bar and at_bar[0] >= A.FOLDS_HIGH[label] - 0.3


def test_1323_shoots_with_its_intake_out():
    """It shoots over it: pulled in and turned to the hub, it blocked two of three shots."""
    d = AdvancedDriver(robot("1323"))
    outs = run(d, match([bot(0, "1323", -5.2, 1.5, hop=60, state="SHOOTING")], MIDDLE, active=True), 15)
    assert all(a[4] and not a[9] for a in outs[2:])


@pytest.mark.parametrize("label, z", [("254", 1.55), ("1690", -1.55), ("9785", 3.3)])
def test_does_not_wait_for_the_last_balls(label, z):
    d, v, since = AdvancedDriver(robot(label)), match([bot(0, label, -4.8, z, hop=30, state="SHOOTING")], MIDDLE, active=True, clock=20.0), 0
    me = v["robots"][0]
    for _ in range(80):
        run(d, v, 1)
        since += me["hopperFuel"] <= 6
        if me["pos"][0] > -4.24:
            break
    assert me["pos"][0] > -4.24 and since <= 12


def test_shoots_the_last_balls_when_there_is_no_time_for_another_trip():
    d = AdvancedDriver(robot("254"))
    v = match([bot(0, "254", -5.0, 1.55, hop=20, state="SHOOTING")], MIDDLE, active=True, clock=5.0, phase="endgame")
    d.firing, left = True, []
    run(d, v, 30, before=lambda i, v: left.append(v["robots"][0]["hopperFuel"]))
    assert min(left) == 0


def test_sweeps_the_fuel_in_front_of_the_tower():
    front = [(-6.95 + 0.15 * (i % 2), -0.7 + 0.2 * (i // 2)) for i in range(18)]
    d, v = AdvancedDriver(robot("1690")), match([bot(0, "1690", -5.2, 1.5, hop=10)], front + MIDDLE, active=True, clock=20.0)
    line = []
    run(d, v, 20, before=lambda i, v: line.append(tuple(v["robots"][0]["pos"][::2])) if d.front and d.front["on"] else None)
    assert line and max(b for _, b in line) > 0.9 and min(b for _, b in line) < -0.5
    assert all(-6.7 < a < -6.1 for a, _ in line)


def test_two_do_not_plow_into_the_same_trench():
    def lane(board):
        d = AdvancedDriver(robot("254"))
        d.board = board
        row = [(-2.8 + 0.15 * i, n) for i in range(16) for n in (3.4, -3.4)]
        v = match([bot(0, "254", 0.5, 2.0, hop=72), bot(1, "254", 0.8, 0.0, hop=72)], row, active=False, clock=20.0)
        for _ in range(4):
            d.act(v, v["robots"][0])
        return d.plowing
    import time
    assert lane(None) == 3.4 and lane({1: (time.monotonic(), [(0.0, 0.0)] * len(A.LOOKS_ON), 3.4)}) == -3.4


# Notes from watching a 2v2
@pytest.mark.parametrize("label", ["254", "1690", "9785"])
@pytest.mark.parametrize("side", [1, -1])
def test_the_first_swipe_of_auto_stays_on_its_own_side(label, side):
    """Both swept all across mid-field and met in the middle."""
    heap = [(-0.8 + 0.15 * i, -2.3 + 0.15 * k) for i in range(12) for k in range(32)]
    d = AdvancedDriver(robot(label))
    v = match([bot(0, label, -3.8, 3.4 * side, hop=8), bot(1, "254", -3.8, -3.4 * side, hop=8)], heap, active=True, clock=20.0, phase="auto")
    seen = []
    for _ in range(35):
        run(d, v, 1, seen)
        v["clock"] -= 0.1
        if v["robots"][0]["pos"][0] < -3.9:
            break
    assert min(z * side for _, z in seen) > -0.25
    assert max(x for x, _ in seen) > -0.2 and v["robots"][0]["hopperFuel"] >= 35


def test_a_turret_passes_while_a_partner_defends():
    foe = rival(1.4, 1.5, hop=60, vel=(1.0, 0.0))
    def target(label, *partners):
        d, v = AdvancedDriver(robot(label)), match([bot(0, label, 2.2, 1.2, hop=40), *partners, foe], MIDDLE, active=False, clock=18.0)
        for _ in range(8):
            d.act(v, v["robots"][0])
        return d.target
    assert target("1690", bot(1, "254", 0.0, -2.0, hop=40)) is None
    assert target("254", bot(1, "1690", 2.6, 1.9, hop=40)) is not None      # a turret beside it does not count as defending
    assert target("1690", bot(1, "2056", 0.0, -2.0, hop=40)) == target("1690")          # only turrets: as ever


def test_drives_right_along_the_side_wall():
    row = [(-1.6 + 0.12 * i, 3.95) for i in range(28)] + [(-1.6 + 0.12 * i, 3.75) for i in range(28)]
    line = A.loops(A.np.array(row), -1.8, 1.55, 0.0, 60, 3.6, 9.0, (2.5, 0.0), 0, 22.0, lambda n: list(A.LANES), 34.0)[1]
    assert sum(z > 3.5 for _, z, _ in line) >= 5
    along = [(q[0] - p[0]) for p, q in zip(line, line[1:]) if p[1] > 3.4 and q[1] > 3.4]
    assert sum(along) < 0                                      # homewards: outwards it would push them to the opponents


def test_wall_fuel_makes_it_leave_by_the_bump():
    row = [(-2.4 + 0.12 * i, z) for i in range(24) for z in (3.95, 3.8, 3.65)]
    d, v = AdvancedDriver(robot("254")), match([bot(0, "254", -5.0, 2.5)], row, active=True, clock=25.0)
    seen = []
    run(d, v, 14, seen)
    out = next(z for x, z in seen if x > -S.HUB_X)
    assert abs(out) < 2.4, seen


def test_1323_pulls_its_intake_in_for_a_moment_when_nothing_comes_out():
    d, v = AdvancedDriver(robot("1323")), match([bot(0, "1323", -5.2, 1.5, hop=20, state="SHOOTING")], MIDDLE, active=True)
    d.firing = True
    outs = [d.advise(v, v["robots"][0]) for _ in range(40)]
    assert 0 < sum(a[9] for a in outs) < 35


def test_leans_on_the_wall_while_fuel_lies_against_it():
    """Its middle at 3.45 or more takes that fuel, 5 cm less leaves most of it."""
    for row, leans in (([(-1.5 + 0.1 * i, 3.96) for i in range(30)], True), ([(-1.5 + 0.1 * i, 3.6) for i in range(30)], False)):
        d, v = AdvancedDriver(robot("254")), match([bot(0, "254", 1.8, 3.3, yaw=math.pi, vel=(-2.5, 0.0))], row, active=True)
        outs, why = [], []
        for _ in range(8):
            outs += run(d, v, 1)
            why += d.note["by"]
        assert any("leans on the wall" in q for q in why) == leans, why


@pytest.mark.parametrize("label", ["1690", "971", "2056"])
@pytest.mark.parametrize("z", [2.25, 2.7, -2.36, 3.3])
def test_passes_what_it_steals_instead_of_standing_there(label, z):
    """In front of a trench in their zone it kept its hood down, and stood still for 11 seconds with 11 balls beside 270 others."""
    stock = [(5.2 + 0.2 * (i % 14), -3.6 + 0.3 * (i // 14)) for i in range(270)]
    d, v = AdvancedDriver(robot(label)), match([bot(0, label, 5.3, z, hop=20), rival(7.5, -z, hop=40, state="SHOOTING")], stock, active=False, clock=20.0)
    outs = run(d, v, 50)
    assert sum(a[4] for a in outs) >= 10


@pytest.mark.parametrize("side", [1, -1])
def test_stands_in_front_of_the_trench_before_the_opponent_is_there(side):
    """It waited near the bump until the other was 1.7 m from the hub line, half a second before it was through."""
    d, foe = AdvancedDriver(robot("254")), rival(-1.8, 3.4 * side, hop=30, vel=(3.6, 0.0))
    v = match([bot(0, "254", S.HUB_X + 1.15, 1.3 * side, hop=50), foe], [], active=False, clock=18.0)
    me = v["robots"][0]
    while foe["pos"][0] < S.HUB_X - 0.9:
        run(d, v, 1)
        foe["pos"][0] += 0.36
    assert me["pos"][0] > S.HUB_X and abs(me["pos"][2] - 3.4 * side) < 0.75, me["pos"]


def test_goes_home_by_the_lane_beside_it_with_a_good_load():
    """In the second cycle of auto it stood at the left bump with 27 balls, and drove round to the right one for 19 more."""
    few = [(-1.7 + 0.1 * (i % 6), -0.6 + 0.2 * (i // 6)) for i in range(48)]
    _, line, _, lane = A.loops(A.np.array(few), -1.5, -1.3, math.pi, 20, 3.9, 0.4, (-2.0, 0.2), 27, 13.0, lambda n: [1.55, -1.55], 34.0)
    assert lane == -1.55, line


def shoots(d):
    """The game's own word for what robot 0 does: while it shoots, what comes in does not show."""
    def before(i, v):
        v["robots"][0]["state"] = "SHOOTING" if d.firing and v["robots"][0]["hopperFuel"] > 0 else "INTAKING"
    return before


@pytest.mark.parametrize("label", ["604", "1690", "4414"])
def test_stays_with_a_large_stockpile_while_it_shoots(label):
    """It took the hopper going down for finding nothing, and left 154 balls behind the tower for 60 in mid-field."""
    pile = [(-7.9 + 0.17 * (i % 6), 2.6 + 0.05 * (i // 6)) for i in range(150)]
    d, v = AdvancedDriver(robot(label)), match([bot(0, label, -6.4, -0.6, hop=60)], pile + spread(3, -1.5, 1.5, -3.0, 3.0), active=True, clock=24.0)
    me = v["robots"][0]
    for i in range(112):                                       # it shoots, and what comes in does not show
        me["state"], me["hopperFuel"] = "SHOOTING", 60 - i // 2
        d.act(v, me)
    assert d.clearing and not d.barren
    me["state"] = "INTAKING"                                   # empty now, and really finding nothing: then it does give up
    for _ in range(A.WATCH + 40):
        d.act(v, me)
    assert d.barren


@pytest.mark.parametrize("gone, passes", [((2.3, -3.3), False), ((-3.4, 1.4), True)])
def test_drives_in_once_nobody_keeps_it_out(gone, passes):
    """It went on passing from mid-field for 8 seconds of its own shift, long after the opponent had left."""
    d, v = AdvancedDriver(robot("604")), match([bot(0, "604", -1.2, 2.4, hop=48), rival(*gone, hop=2)], [], active=True, clock=8.0)
    d.act(v, v["robots"][0])
    d.over = True
    d.act(v, v["robots"][0])
    assert d.over == passes
    if not passes:
        run(d, v, 25)
        assert v["robots"][0]["pos"][0] < -3.9


@pytest.mark.parametrize("label", ["604", "4414", "1690", "971"])
def test_makes_up_its_mind_about_fuel_at_home_and_keeps_to_it(label):
    """While it shot it went for the depot and away from it again on every decision, and turned round for good just before it."""
    depot = [(-7.9 + 0.15 * (i % 5), -2.2 + 0.15 * (i // 5)) for i in range(30)]
    d, v = AdvancedDriver(robot(label)), match([bot(0, label, -5.4, -1.4, hop=int(0.67 * robot(label)["capacity"]))],
                                               depot + spread(120, -2.5, 0.5, -3.0, 3.0), active=True, clock=12.9, phase="auto")
    own, seen = shoots(d), []

    def before(i, v):
        own(i, v)
        v["clock"] = 12.9 - 0.1 * i
        if v["robots"][0]["pos"][0] < A.EDGE:
            seen.append(bool(d.clearing))
    run(d, v, 80, before=before)
    assert sum(a != b for a, b in zip(seen, seen[1:])) <= 2, seen


@pytest.mark.parametrize("z, stick", [(-0.1, 1.0), (0.1, -1.0)])
def test_slides_past_the_hub_from_one_post_to_the_next(z, stick):
    """In front of the middle of the hub it backed off half a metre and stopped, and it turned round on the way: the other was through."""
    d, foe = AdvancedDriver(robot("1114")), rival(2.3, 1.2 * stick, hop=60, vel=(0.8, 3.5 * stick))
    v = match([bot(0, "1114", S.HUB_X + 1.15, z, hop=50, yaw=math.pi / 2, vel=(0.0, 2.0 * stick)), foe], [], active=False, clock=18.0)
    d.target, d.hold, d.post = 1, (1, False), 1.55 * stick
    a = d.advise(v, v["robots"][0])
    assert a[1] * stick > 0.8 and abs(a[2]) < 0.3, a


@pytest.mark.parametrize("home, defends", [(40, False), (200, True)])
def test_a_turret_with_enough_at_home_keeps_an_empty_one_from_its_stock(home, defends):
    stock = [(5.5 + 0.1 * (i % 20), -3.0 + 0.3 * (i // 20)) for i in range(80)]
    pile = [(-7.8 + 0.1 * (i % 20), -3.0 + 0.3 * (i // 20)) for i in range(home)]
    d, v = AdvancedDriver(robot("4414")), match([bot(0, "4414", 1.2, 0.8, hop=75), rival(-0.4, 1.8, hop=4, vel=(0.5, 0.0))], stock + pile, active=False, clock=18.0)
    for _ in range(6):
        d.act(v, v["robots"][0])
    assert (d.note["job"] == "defend") == defends, d.note.get("foes")
