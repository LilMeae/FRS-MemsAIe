"""The game's robots, with the stats its robot picker shows. A random one is used for every match."""
import json
import random
from pathlib import Path

ALL = json.loads((Path(__file__).parent / "robots.json").read_text(encoding="utf8"))
BANNED = {"7415 B", "2056 V1", "341", "2910 V1"}     # excluded by request: no shooter, or a hopper of 1 to 16 balls
BENCHED = {"5460", "67 V1"}             # left out of training for now: the first by request, it mostly aims; the second shoots sideways, which driver.py cannot. Can still be chosen by name
POOL = [r for r in ALL if r["label"] not in BANNED | BENCHED]


# What the robot special does, where it changes how to play. Measured in live matches; the game's own numbers
# leave it out: it always gives one hopper size. The extended sizes, 85, 75 and 75, are in robots.json, set by request.
FOLDED = {"1678": 55, "498": 42, "5460": 48, "5940": 58}             # balls that fit until the special extends the hopper
STOPS = {"1678": 77, "498": 67, "5460": 69, "5940": 69}               # where the live game stopped filling the extended ones: as good as full
TWO_SIDED = {"2910 V1", "5000"}         # collects on its left, and with the special on on its right
SIDE_INTAKE = {"67 V1": -1.5707963267948966}             # collects only on its right: radians from the end where the others have their intake
BLOCKER = {"1323"}                      # raises a panel against shots; it folds again while the intake is down


def special_kind(r):
    return [float(r["label"] in group) for group in (FOLDED, TWO_SIDED, BLOCKER)]


def pick():
    return random.choice(POOL)


def deal(left):
    """The next robot from `left`, a list of labels that is changed here. It is refilled in a new random order,
    so every robot has a turn before any comes back."""
    pool = {r["label"]: r for r in POOL}
    left[:] = [x for x in left if x in pool]                 # a saved list may name robots that have since been left out
    if not left:
        left.extend(random.sample(list(pool), len(pool)))
    return pool[left.pop()]


def features(r):
    return [r["speed"] / 5, r["accel"] / 10, r["push"] / 150, r["fire"] / 30, r["intake"] / 50,
            r["capacity"] / 100, r["shoot_on_move"], float(r["turret"]),
            {"back": 1.0, "front": -1.0}.get(r["shoots"], 0.0), float(r["tall"]), r["lanes"] / 4,
            r["feeds"] / 16.5, r["hang"] / 3]


def from_stats(stats):
    """The robot whose first features these are; older recordings hold those and no name."""
    return min(ALL, key=lambda r: sum(abs(a - b) for a, b in zip(features(r), stats)))
