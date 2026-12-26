"""The advanced driver beside partners: who goes first in a lane, who clears up at home, and who defends."""
import math

import frs_ai.advanced as A
import pytest

from frs_ai import field as S
from frs_ai.advanced import AdvancedDriver
from test_advanced import bot, match, robot, run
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
    v = match([bot(0, label, -5.0, -3.3, hop=6, state="SHOOTING")], [(-3.0 + 0.1 * (i % 8), -3.6 + 0.1 * (i // 8)) for i in range(48)], active=True, clock=24.0, phase="shift2")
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
