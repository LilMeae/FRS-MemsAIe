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
            r["capacity"] / 100, r["shoot_on_move"], float(r["turret"])]
