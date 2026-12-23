"""Hand-written driver: collect dense fuel, return to the shooting spot, unload. Used for demos."""
from __future__ import annotations

import math
import random

import numpy as np

from . import field as S
from .live import heading


class Driver:
    def __init__(self):
        self.firing, self.hist, self.escape = False, [], (0, 0, 0)

    def act(self, view, me):
        side = -1.0 if me["alliance"] == "blue" else 1.0       # everything below is in blue's frame
        x, z = -side * me["pos"][0], -side * me["pos"][2]
        yaw = heading(me["quat"]) + (math.pi if side > 0 else 0)
        hop, cap = me["hopperFuel"] or 0, me["hopperCapacity"] or 47
        active, clock, phase = view["hubs"][me["alliance"]]["active"], view["clock"] or 0, view["phase"]
        p = np.asarray(view["fuel"]["pos"], np.float32).reshape(-1, 3)
        w = np.asarray(view["fuel"]["where"])
        f = -side * p[(w <= 1) & (p[:, 1] < 0.2)][:, [0, 2]]
        f = f[(f[:, 0] < 2.3) & (np.abs(f[:, 1]) < 3.6) & (f[:, 0] > -7.4)
              & ~((np.abs(f[:, 0] + S.HUB_X) < 1.1) & (np.abs(f[:, 1]) < 2.9))]

        self.firing = active and hop > 0 and (self.firing or hop >= 0.75 * cap or
                                               (phase in ("auto", "endgame") and clock < 6 and hop > min(5, 0.2 * cap)))
        home = self.firing or hop >= max(1, 0.95 * cap)
        if home or len(f) == 0:
            tx, tz = -S.HUB_X - 2.3, max(-1.0, min(1.0, z))
        else:
            d = np.hypot(f[:, 0] - x, f[:, 1] - z)
            near = (np.abs(f[:, None] - f[None]).max(-1) < 0.5).sum(1)
            cross = (f[:, 0] < -S.HUB_X) != (x < -S.HUB_X)
            tx, tz = f[np.argmax(near / (d + 1.0 + 2.5 * cross))].tolist()
        there = math.hypot(tx - x, tz - z) < 0.6
        # Cross the hub line through the lane beside it.
        if (x < -S.HUB_X) != (tx < -S.HUB_X) and abs(x + S.HUB_X) < 2.6:
            lane = 1.55 if z >= 0 else -1.55
            tx, tz = (x, lane) if abs(z - lane) > 0.35 and abs(x + S.HUB_X) > 1.1 else (tx, lane)

        dx, dz = tx - x, tz - z
        dist = max(1e-3, math.hypot(dx, dz))
        k = min(1.0, dist / 0.4)
        err = (math.atan2(-dz, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
        shoot = self.firing and x < -S.HUB_X - 1.2 and there
        out = [k * dx / dist, k * dz / dist, 0.0 if shoot else max(-1, min(1, -1.5 * err)), 1.0, float(shoot), 0.0, 0.0, 0.0]

        self.hist = (self.hist + [(x, z)])[-15:]
        if self.escape[0] > 0:
            n, ax, az = self.escape
            self.escape = (n - 1, ax, az)
            out[0], out[1] = ax, az
        elif len(self.hist) == 15 and not shoot and math.dist(self.hist[0], self.hist[-1]) < 0.15:
            t = random.uniform(0, 2 * math.pi)
            self.escape, self.hist = (8, math.cos(t), math.sin(t)), []
        return out
