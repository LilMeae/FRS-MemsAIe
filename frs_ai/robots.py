"""The game's robots, with the stats its robot picker shows. A random one is used for every match."""
import json
import random
from pathlib import Path

ALL = json.loads((Path(__file__).parent / "robots.json").read_text(encoding="utf8"))
BANNED = {"7415 B"}                     # excluded by request; it also has no shooter
POOL = [r for r in ALL if r["label"] not in BANNED]


def pick():
    return random.choice(POOL)


def features(r):
    return [r["speed"] / 5, r["accel"] / 10, r["push"] / 150, r["fire"] / 30, r["intake"] / 50,
            r["capacity"] / 100, r["shoot_on_move"], float(r["turret"]),
            {"back": 1.0, "front": -1.0}.get(r["shoots"], 0.0), float(r["tall"]), r["lanes"] / 4,
            r["feeds"] / 16.5, r["hang"] / 3]


def from_stats(stats):
    """The robot whose first features these are; older recordings hold those and no name."""
    return min(ALL, key=lambda r: sum(abs(a - b) for a, b in zip(features(r), stats)))
