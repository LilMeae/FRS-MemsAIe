"""Translate the real game's state/controls to and from the policy. Makes no connection itself.

view:   the live match object (phase, clock, robots[], fuel{pos,where,count}, hubs, score)
result: the game's own input record {x, y, turn, intake, score, outtake, climb, ...}
"""
from __future__ import annotations

import math

import torch

from . import field as S
from .model import build_obs
from .robots import ALL, features
from .stats import STATUS, status

BY_TEAM = {r["team"]: features(r) for r in ALL}

ALLOWED_MODES = {"singleplayer", "private_room", "multiplayer", "leaderboard"}


class RankedRefused(PermissionError):
    pass


def check_mode(mode: str):
    """The developers' condition: anything but ranked. Unknown modes are refused too."""
    if mode not in ALLOWED_MODES:
        raise RankedRefused(f"mode {mode!r} is not permitted")


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2 * (w * y + x * z), 1 - 2 * (y * y + z * z))


def heading(q):
    """Direction the intake faces. Every robot in the game has its intake on the -x end."""
    return yaw_of(q) + math.pi


class Special:
    """Is our "robot special" (X key) on? The game toggles it each time the button goes down."""

    def __init__(self):
        self.on, self.held, self.rest = False, False, None

    def press(self, down):
        if down and not self.held:
            self.on = not self.on
        self.held = down

    def read(self, me):
        """1323's blocker can also fold by itself (lowering the intake does it), so look at the part."""
        b = me.get("blocker")
        if b:
            self.rest = self.rest or b
            self.on = max(abs(p - q) for p, q in zip(b, self.rest)) > 0.3
        return self.on


class Intake:
    """Is our intake pulled in? The game's "Intake in" key brings it in, where it stays until Intake is pressed.

    With both pressed, in wins. The network holds Intake nearly always, which would undo one press at the next
    decision, so a press keeps the intake in for HOLD decisions (a second): long enough to have an effect.
    """
    HOLD = 10

    def __init__(self):
        self.inside, self.left, self.presses = False, 0, 0

    def see(self, stow, intake):
        """Follow what was pressed, by us or by a person."""
        self.inside = bool(stow or (self.inside and not intake))

    def apply(self, inp):
        """Our own controls, with the press held on."""
        if inp["stow"]:
            self.presses += not self.left
            self.left = self.HOLD
        if self.left:
            self.left -= 1
            inp = {**inp, "stow": True, "intake": False}
        self.see(inp["stow"], inp["intake"])
        return inp


def view_to_obs(view, local_id, robot, special=False, device="cpu", stowed=False):
    robots = {"blue": [], "red": []}
    for r in view["robots"]:
        robots[r["alliance"]].append(r)
    d = torch.device(device)
    drivers = {x["robot"]: x for x in view.get("drivers") or []}
    # Filled as plain lists and turned into tensors once: writing tensors cell by cell is slow.
    place, stat, kind, playing, me = [[0.0] * 6 + [47.0]] * 6, [[0.0] * STATUS] * 6, [[0.0] * len(features(robot))] * 6, [False] * 6, None
    for base, al in ((0, "blue"), (3, "red")):
        rs = sorted(robots[al], key=lambda r: r["id"] != local_id)[:3]  # never drop ourselves
        for i, r in enumerate(rs, base):
            place[i] = [r["pos"][0], r["pos"][2], r["vel"][0], r["vel"][2], heading(r["quat"]),
                        r.get("hopperFuel") or 0, r.get("hopperCapacity") or 47]
            stat[i], kind[i], playing[i] = status(r, drivers.get(r["id"])), BY_TEAM.get(r["team"], kind[i]), True
            if r["id"] == local_id:
                me = i
    many = lambda x: torch.tensor([x], dtype=torch.float32, device=d)
    place, stat, kind, active = many(place), many(stat), many(kind), torch.tensor([playing], device=d)
    pos, vel, (yaw, hop, cap) = place[..., :2], place[..., 2:4], place[..., 4:].unbind(-1)
    if me is None:
        raise ValueError("our robot is not in this match (spectating?)")
    side = torch.tensor([-1.0] * 3 + [1.0] * 3, device=d)
    team = torch.tensor([0] * 3 + [1] * 3, device=d)
    phase = torch.tensor([S.PHASE_ID.get(view["phase"], S.PHASE_ID["gap"])], device=d)
    fu = view["fuel"]
    p = torch.tensor(fu["pos"], dtype=torch.float32, device=d).view(-1, 3)
    where = torch.tensor(fu["where"], device=d) if fu.get("where") is not None else torch.zeros(len(p), device=d)
    floor = (p[:, 1] < 0.2) & (where <= 1) & (p[:, 0].abs() < S.HALF_X + 0.05) & (p[:, 2].abs() < S.HALF_Z + 0.05)
    score = torch.tensor([[float((view["score"].get(a) or {}).get("total") or 0) for a in ("blue", "red")]], device=d)
    hubs = torch.tensor([[bool(view["hubs"][a]["active"]) for a in ("blue", "red")]], device=d)
    which = (torch.tensor([0], device=d), torch.tensor([me], device=d))
    ego, oth, grids = build_obs(pos, vel, yaw, hop, cap, active, side, team, score, hubs, phase,
                     torch.tensor([float(view["clock"])], device=d), p[None][..., [0, 2]], floor[None],
                     torch.zeros(1, 6, device=d), torch.full((1, 6), robot["speed"], device=d), which,
                     torch.tensor(features(robot) + [float(special)], device=d), stat, kind)
    return torch.cat([ego, torch.full((1, 1), float(stowed), device=d)], 1), oth, grids


def action_to_input(a):
    a = [float(v) for v in a]
    c = lambda v: max(-1.0, min(1.0, v))
    on = lambda i: a[i] > 0.5
    a += [0.0] * (S.ACT_DIM - len(a))
    if on(S.STILL):                   # exploring shakes the axes, so zero must be a choice of its own
        a[:S.N_AXES] = [0.0] * S.N_AXES
    return {"x": c(a[1]), "y": c(a[0]), "turn": -c(a[2]), "intake": on(3), "score": on(4), "outtake": on(5),
            "climb": on(6), "block": on(7), "stow": on(S.STOW), "hood": False, "fieldRelative": True}


@torch.no_grad()
def decide(net, view, local_id, robot, mode, special=False, device="cpu"):
    check_mode(mode)
    a, _, _ = net.act(*view_to_obs(view, local_id, robot, special, device), greedy=True)
    return action_to_input(a[0].tolist())
