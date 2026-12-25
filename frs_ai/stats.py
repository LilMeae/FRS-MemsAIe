"""Match statistics: what every robot did, worked out from the live game state. No torch, no network."""
from __future__ import annotations

import asyncio
import json
import math
import re
import time

import numpy as np

from .field import HALF_X, PHASES, ZONE_DEPTH

HZ = 10.0                                                    # decisions a second


class Pace:
    """Holds a loop to HZ on average. Windows wakes a sleeper late, so aim at fixed times, not fixed waits."""

    def __init__(self, hz=HZ):
        self.step, self.next = 1 / hz, time.perf_counter()

    async def wait(self):
        now = time.perf_counter()
        self.next = max(self.next + self.step, now)          # after a slow decision, go on from here: no rush to catch up
        await asyncio.sleep(self.next - now)


def total(view, al):
    return float((view["score"].get(al) or {}).get("total") or 0)


def rough(before, after):
    """How suddenly the robot changed its movement in one decision, in m/s. Slowing down does not count.

    Speeding up, swerving and shaking do. Braking is left out, so that stopping to shoot is never punished.
    """
    return max(0.0, math.dist(before, after) - max(0.0, math.hypot(*before) - math.hypot(*after)))


def play_row(i, model, room):
    """A match from `play` or `join`, as a line for matches.jsonl."""
    return {"kind": "play", "model": model, "room": room,
            **{k: i.get(k) for k in ("robot", "alliance", "score", "fire_speed", "fire_rough", "special", "stow", "hz")}, **i.get("stats", {})}

# What a robot is doing. Robots name their states differently, so go by the words in the name.
DOING = (("shooting", r"SHOOT|SCOR|FIR|DUMP|UNLOAD"), ("aiming", r"AIM|SPIN|PREP|REV|TRACK"),
         ("passing", r"PASS|FEED|FERRY|OUTTAK|EJECT|SPIT"), ("intaking", r"INTAK|COLLECT"),
         ("climbing", r"CLIMB|HANG|TOWER"), ("disabled", r"DISABL"))
ACTIONS = [n for n, _ in DOING] + ["idle"]
FLOOR, AIR, HELD, HUB = 0, 1, 2, 3                       # the game's codes for where a ball is


def doing(state):
    return next((n for n, words in DOING if re.search(words, str(state or ""), re.I)), "idle")


def status(r, driver=None):
    """One robot's live status as numbers: what it is doing, its shooter, and what it has scored and passed."""
    now, d = doing(r.get("state")), driver or {}
    return [float(now == a) for a in ACTIONS] + [float(bool(r.get("firing"))), (r.get("rpm") or 0) / 4000,
                                                 (d.get("fuel") or 0) / 200, (d.get("fed") or 0) / 200]


STATUS = len(ACTIONS) + 4


def in_own_zone(r):
    x = r["pos"][0] if r["alliance"] == "blue" else -r["pos"][0]
    return x + HALF_X < ZONE_DEPTH


class Tracker:
    """Feed it every view of one match; ask it for any robot's numbers at any time."""

    def __init__(self):
        self.where = self.pos = self.robots = None
        self.shooter, self.at_hub = np.full(504, -1), np.zeros(504, bool)
        self.r, self.points, self.last, self.fouls, self.phase, self.score = {}, {}, {}, {"blue": 0, "red": 0}, None, {}

    def _of(self, i):
        return self.r.setdefault(i, {"shots": 0, "made": 0, "passes": 0, "collected": 0, "dist": 0.0, "ticks": 0,
                                     "scored": 0, "fed": 0, "doing": dict.fromkeys(ACTIONS, 0), "hopper": 0.0})

    def update(self, v):
        if v["phase"] not in PHASES:
            return
        if v["phase"] != "gap" or self.phase is None:        # balls landing in the gap belong to the period before it
            self.phase = v["phase"]
        robots = {r["id"]: r for r in v["robots"]}
        for i, r in robots.items():
            me = self._of(i)
            me["ticks"] += 1
            me["doing"][doing(r["state"])] += 1
            me["hopper"] += (r["hopperFuel"] or 0) / max(1, r["hopperCapacity"] or 1)
            if self.robots and i in self.robots:
                before = self.robots[i]
                step = math.dist(r["pos"][::2], before["pos"][::2])
                me["dist"] += step if step < 2 else 0        # a bigger jump is a reset, not driving
                me["collected"] += max(0, (r["hopperFuel"] or 0) - (before["hopperFuel"] or 0))
        for d in v.get("drivers") or []:                     # the game's own count for each robot
            if d["robot"] in robots:
                self._of(d["robot"]).update(scored=d["fuel"], fed=d["fed"])
        self._balls(v["fuel"], robots)
        self._points(v)
        self.robots = robots

    def _balls(self, fuel, robots):
        if not fuel or fuel.get("where") is None:
            return
        where = np.asarray(fuel["where"])
        pos = np.asarray(fuel["pos"], np.float32).reshape(-1, 3)
        if self.where is not None and len(where) == len(self.where) == len(self.shooter) and self.robots:
            left = np.flatnonzero((self.where == HELD) & ((where == AIR) | (where == HUB)))
            ids = list(self.robots)
            if len(left) and ids:
                at = np.array([self.robots[i]["pos"] for i in ids])[:, [0, 2]]
                near = np.linalg.norm(self.pos[left][:, None, [0, 2]] - at[None], axis=2).argmin(1)
                for b, k in zip(left, near):
                    self.shooter[b], self.at_hub[b] = ids[k], in_own_zone(self.robots[ids[k]])
                    self._of(ids[k])["shots" if self.at_hub[b] else "passes"] += 1
            for b in np.flatnonzero((self.shooter >= 0) & (where != AIR)):
                if where[b] == HUB and self.at_hub[b]:
                    self._of(int(self.shooter[b]))["made"] += 1
                self.shooter[b] = -1
        self.where, self.pos = where, pos

    def _points(self, v):
        for al in ("blue", "red"):
            s = v["score"].get(al) or {}
            now, before = s.get("total") or 0, self.last.get(al, 0)
            by = self.points.setdefault(al, dict.fromkeys(PHASES, 0))
            by[self.phase] += max(0, now - before)
            if (s.get("foulPoints") or 0) > (self.score.get(al, {}).get("foulPoints") or 0):
                self.fouls[al] += 1
            self.last[al], self.score[al] = max(before, now), dict(s)

    def result(self, i, alliance):
        """One robot's match as a flat record. Points and fouls belong to its whole alliance."""
        me, other = self._of(i), "red" if alliance == "blue" else "blue"
        n = max(1, me["ticks"])
        mine, theirs = self.score.get(alliance, {}), self.score.get(other, {})
        return {"score": self.last.get(alliance, 0), "opp": self.last.get(other, 0),
                "scored": me["scored"], "fed": me["fed"], "shots": me["shots"], "made": me["made"], "passes": me["passes"],
                "accuracy": round(me["made"] / me["shots"], 3) if me["shots"] else None,
                "collected": me["collected"], "distance": round(me["dist"], 1), "hopper": round(me["hopper"] / n, 3),
                # Foul points are listed under the alliance that receives them.
                "fouls": self.fouls[other], "foul_points": theirs.get("foulPoints") or 0,
                "fouls_drawn": self.fouls[alliance], "foul_points_drawn": mine.get("foulPoints") or 0,
                "climb": (mine.get("towerAuto") or 0) + (mine.get("towerTele") or 0), "inactive": mine.get("inactiveFuel") or 0,
                "phases": self.points.get(alliance, {}), "opp_phases": self.points.get(other, {}),
                "doing": {k: round(x / n, 3) for k, x in me["doing"].items()}}


def record(path, row):
    """Add one robot's match to the history the dashboard reads."""
    path.parent.mkdir(exist_ok=True)
    with open(path, "a", encoding="utf8") as f:
        f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}) + "\n")
