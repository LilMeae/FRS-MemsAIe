"""Where the robots of an alliance start, and how they keep apart in auto."""
import asyncio
import math

import pytest

from frs_ai import field as S
from frs_ai.advanced import LANES, AdvancedDriver, depot_first
from frs_ai.starts import kept_apart, lineup, named, own_place, places, take_places

from test_advanced import bot, match, robot, run

LOBBY = """SEATS
FIELD
BLUE ALLIANCE
2/3
F
Falcon 6944
HOST
YOU
Blue captain · The Cheesy Poofs
Ping
37 ms
254
K
Kraken 4076
Blue 1 · Roboteers
Ping
87 ms
67 V1
Open
Blue 2
RED ALLIANCE
1/3
F
Ready
Falcon 5195
Red captain · Orbit
Ping
34 ms
1690
Open
Red 1
Drag people between slots"""


def at(*labels, **k):
    return dict(zip(labels, (z for _, z in places([named(q) for q in labels], **k))))


def test_two_robots_start_as_far_apart_as_they_can():
    a = at("254", "1690")
    assert sorted(a.values()) == [-3.4, 3.4]
    a = at("2481", "254")                                      # 2481 is too tall for a trench
    assert abs(a["2481"]) == 1.55 and abs(a["254"]) == 3.4 and a["2481"] * a["254"] < 0
    assert sorted(at("1114", "604").values()) == [-1.55, 1.55]


def test_of_three_the_fastest_take_the_trenches_and_the_third_stands_with_the_smaller_one():
    a = at("254", "7558", "7407")                              # 4.39, 4.51 and 4.30 m/s; 72, 59 and 50 balls
    assert abs(a["7558"]) == abs(a["254"]) == 3.4 and abs(a["7407"]) == 1.55 and a["7407"] * a["7558"] > 0
    a = at("2481", "1114", "254")                              # two over the bumps, and 1114 holds less than 2481
    assert a["2481"] * a["1114"] < 0 and abs(a["254"]) == 3.4 and a["254"] * a["1114"] > 0


def test_a_robot_that_hangs_on_the_bar_starts_at_a_bump():
    """1833 was still unfolding its intake there, and lost 3 seconds of auto."""
    for label in ("1833", "9785"):
        a = at(label, "498")
        assert abs(a[label]) == 1.55 and abs(a["498"]) == 3.4


def test_the_slowest_turret_starts_on_the_side_of_the_depot_and_leaves_the_trenches_to_the_others():
    a = at("1690", "1323", "254")
    assert depot_first([robot(q) for q in ("1690", "1323", "254")]) == 0
    assert a["1690"] == -1.55 and abs(a["1323"]) == abs(a["254"]) == 3.4
    assert depot_first([robot("1690"), robot("254")]) is None and depot_first([robot("254")] * 3) is None


@pytest.mark.parametrize("team", [("254", "254", "254"), ("2481", "1114", "604"), ("1690", "1690", "2231"), ("67 V1", "955", "5940")])
def test_no_two_start_at_the_same_place(team):
    spots = places([named(q) for q in team])
    assert len(set(spots)) == 3 and all(abs(z) != 3.4 or named(q)["label"] not in ("2481", "1114", "604") for q, (_, z) in zip(team, spots))


def test_a_person_stays_where_they_are():
    spots = places([named("254"), named("1690")], taken={0: (-3.85, -3.4)})
    assert spots == [(-3.85, -3.4), (-3.85, 3.4)]


def test_reads_the_lobby():
    assert lineup(LOBBY) == {"blue": [("Falcon 6944", "254", True), ("Kraken 4076", "67 V1", False)], "red": [("Falcon 5195", "1690", False)]}
    seats = lineup(LOBBY)
    assert own_place(seats, {"blue": [(-3.85, 3.4)], "red": []}, {"Falcon 6944"}) == (-3.85, -3.4)      # a person stands at the other one
    flipped = {"red": seats["blue"], "blue": seats["red"]}
    assert own_place(flipped, {"red": [(3.85, -3.4)], "blue": []}, {"Falcon 6944"}) == (3.85, 3.4)     # red looks at it from the other end
    assert own_place({"blue": seats["blue"][:1]}, {"blue": []}, set()) is None


class Lobby:
    def __init__(self, me): self.me, self.moves, self.z = me, [], -3.4

    async def lobby(self, tab):
        if tab == "SEATS":
            text = LOBBY.replace("YOU\n", "")
            return text.replace(self.me + "\n", self.me + "\nYOU\n")
        return {"own": (-3.85, self.z), "blue": [(-3.85, -3.4)], "red": []}

    async def move_mark(self, x, z): self.moves.append((x, z)); self.z = z


def test_our_robots_agree_on_their_places_and_move_only_once():
    wins = [Lobby("Falcon 6944"), Lobby("Kraken 4076")]
    first = asyncio.run(take_places(wins))
    assert sorted(z for _, z in first) == [-3.4, 3.4]
    assert asyncio.run(take_places(wins)) == first and sum(len(w.moves) for w in wins) == 1


def test_waiting_for_the_match_survives_a_lobby_that_is_gone():
    class Gone:
        async def lobby(self, tab): raise RuntimeError("the match has begun")

    async def wait():
        async with kept_apart([Gone()], every=0.001):
            await asyncio.sleep(0.01)
    asyncio.run(wait())


# --- in auto ---------------------------------------------------------------------------------------------------
MIDDLE = [(-1.0 + 0.2 * i, -3.6 + 0.2 * j) for i in range(11) for j in range(37)]
DEPOT = [(-7.9 + 0.15 * i, -2.3 + 0.15 * j) for i in range(4) for j in range(6)]


def test_the_third_robot_empties_the_depot_first():
    team = [bot(0, "1690", -4.6, -1.55, hop=8), bot(1, "254", -3.85, 3.4), bot(2, "9785", -3.85, -3.4)]
    d = AdvancedDriver(robot("1690"))
    d.advise(v := match(team, MIDDLE + DEPOT, active=True, clock=19.9, phase="auto"), v["robots"][0])
    assert d.opens and d.note["goal"][0] < -5.0
    other = AdvancedDriver(robot("254"))
    team = [dict(r, local=i == 1) for i, r in enumerate(team)]
    other.advise(v := match(team, MIDDLE + DEPOT, active=True, clock=19.9, phase="auto"), v["robots"][1])
    assert not other.opens and other.note["goal"][0] > -4.0


def test_with_partners_out_by_the_trenches_and_home_over_the_bumps():
    d = AdvancedDriver(robot("254"))
    d.auto, d.partners, d.begins, d.gone_out = True, [(0.0, -3.0)], 3.4, True
    assert d.one_way(LANES, True, 1.0) == [3.4] and d.one_way(LANES, False, 1.0) == [1.55]
    d.partners = [(-5.0, 1.5)]                                 # a partner shoots there: the other one will do as well
    assert sorted(d.one_way(LANES, False, 1.0)) == [-1.55, 1.55]
    assert d.one_way(LANES[:2], True, 1.0) == LANES[:2]        # too tall for the trenches
    d.partners = []
    assert d.one_way(LANES, True, 1.0) == LANES                # alone it goes as it likes


def test_each_robot_has_its_own_strip_of_mid_field():
    for z, sign in ((3.4, 1), (-3.4, -1)):
        d = AdvancedDriver(robot("254"))
        d.advise(v := match([bot(0, "254", -3.85, z), bot(1, "254", -3.85, -z)], MIDDLE, active=True, clock=19.9, phase="auto"), v["robots"][0])
        assert d.share[0] * sign >= -0.01 or d.share[1] * sign > 0
        assert (d.share[0] + d.share[1]) * sign > 0


def test_goes_round_a_partner_that_stands_in_its_way(monkeypatch):
    def nearest():
        d, near = AdvancedDriver(robot("2481")), []            # too tall for a trench, so its bump is the way
        v = match([bot(0, "2481", -7.2, -0.9), bot(1, "254", -5.6, -1.4, state="SHOOTING", hop=40)], MIDDLE, active=True, clock=20.0, phase="shift2")
        run(d, v, 30, before=lambda i, v: near.append(math.dist(v["robots"][0]["pos"], v["robots"][1]["pos"])))
        assert v["robots"][0]["pos"][0] > -S.HUB_X
        return min(near)
    gap = nearest()                                            # it sees it from 1.7 m away, at nearly full speed
    monkeypatch.setattr("frs_ai.advanced.CLEARANCE", 0.01)
    assert gap > nearest() + 0.15


def test_9785_has_its_intake_out_in_time_for_a_trench():
    d, left = AdvancedDriver(robot("9785")), []
    v = match([bot(0, "9785", -5.2, 1.5, hop=40, state="SHOOTING")], active=True)
    outs = run(d, v, 20, before=lambda i, v: left.append(v["robots"][0]["hopperFuel"]))
    shots = [(n, a) for n, a in zip(left, outs) if a[4]]
    assert any(n > 20 and a[9] for n, a in shots) and any(n < 12 for n, _ in shots) and all(a[3] and not a[9] for n, a in shots if n < 12)


def test_does_not_defend_against_a_robot_nobody_drives():
    """In the 3v0 matches 2481 pushed one that stood in its trench for a whole shift."""
    d = AdvancedDriver(robot("254"))
    v = match([bot(0, "254", 2.0, 1.5, hop=60), bot(1, "254", 5.0, 1.5, "red", hop=30)], active=False, clock=20.0)
    guards = []
    for i in range(100):
        d.act(v, v["robots"][0])
        guards.append(d.target)
    assert guards[5] == 1 and guards[-1] is None


def test_one_that_can_empty_the_depot_while_it_shoots_starts_on_its_side():
    team = [named(q) for q in ("7769", "5460")]
    for order in (team, team[::-1]):
        at = places(order)
        assert at[order.index(team[1])][1] < 0 < at[order.index(team[0])][1]


def test_two_programs_do_not_chase_each_other_round_the_lobby():
    """9999 and 6328, each in a program of its own, stood side by side when the match began."""
    seats = lambda me: {"red": [("A", "9999", me == 0), ("B", "6328", me == 1)], "blue": []}
    for order in ((0, 1), (1, 0)):
        at = [3.4, 1.55]
        for _ in range(3):
            for i in order:
                at[i] = own_place(seats(i), {"own": (0.0, at[i]), "red": [(0.0, at[1 - i])], "blue": []}, {"AB"[i]})[1]
        assert at[0] * at[1] < 0 and max(map(abs, at)) < 2.0, at
