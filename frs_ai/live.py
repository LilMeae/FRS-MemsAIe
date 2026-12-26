"""Translate the real game's state/controls to and from the policy. Makes no connection itself.

view:   the live match object (phase, clock, robots[], fuel{pos,where,count}, hubs, score)
result: the game's own input record {x, y, turn, intake, score, outtake, climb, ...}
"""
from __future__ import annotations

import math

from . import field as S
from .robots import ALL, FOLDED, SIDE_INTAKE, STOPS, TWO_SIDED, features, special_kind
from .stats import STATUS, status

BY_TEAM = {r["team"]: features(r) for r in ALL}
LABEL = {r["team"]: r["label"] for r in ALL}
BY_LABEL = {r["label"]: r for r in ALL}
KIND = {r["team"]: special_kind(r) for r in ALL}
SPILL = 4                                               # balls a hopper may briefly hold beyond its size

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


def facing(r):
    """Direction the robot collects in: its intake end, or for a robot with an intake on each side, the one in use."""
    label = LABEL.get(r["team"])
    if label not in TWO_SIDED:
        return heading(r["quat"]) + SIDE_INTAKE.get(label, 0.0)
    return heading(r["quat"]) + (-math.pi / 2 if r.get("special") else math.pi / 2)


class Special:
    """Which robots have their "robot special" (X key) on? The game toggles it each time the button goes down.

    Ours is known from the presses. The moving parts show it for some robots, opponents too, and a hopper
    holding more than fits when folded must be extended.
    """
    LAG = 15                                             # tenths of a second until the parts have followed a press; a full 1323 is slow

    def __init__(self):
        self.on, self.held, self.wait, self.rest, self.state = False, False, 0, {}, {}

    def press(self, down):
        if down and not self.held:
            self.on, self.wait = not self.on, self.LAG
        self.held = down

    def _look(self, r, on):
        label, b, arms = LABEL.get(r["team"]), r.get("blocker"), r.get("arms")
        if b:                                            # 1323's blocker can also fold by itself
            rest = self.rest.setdefault(r["id"], b)
            return max(abs(p - q) for p, q in zip(b, rest)) > 0.3
        if arms and abs(abs(arms[0]) - abs(arms[1])) > 0.1:     # left and right intake: the one in use is folded out
            return abs(arms[1]) > abs(arms[0])
        return on or (r.get("hopperFuel") or 0) > FOLDED.get(label, 1e9) + SPILL

    def see(self, view, my_id, beat=1):
        """Note on every robot whether its special is on, and how much its hopper really holds. Returns ours.
        beat: has a tenth of a second gone by since the last beat? Always, at 10 decisions a second."""
        for r in view["robots"]:
            mine = r["id"] == my_id
            on = self.on if mine else self.state.get(r["id"], False)
            if not (mine and self.wait):
                on = self._look(r, on)
            if mine:
                self.on, self.wait = on, max(0, self.wait - beat)
            self.state[r["id"]] = r["special"] = on
            label = LABEL.get(r["team"])
            if label in FOLDED:
                r["hopperCapacity"] = BY_LABEL[label]["capacity"] if on else FOLDED[label]
                r["stops"] = STOPS[label] if on else FOLDED[label]
        return self.on


class Intake:
    """Is our intake pulled in? The game's "Intake in" key brings it in, where it stays until Intake is pressed.

    With both pressed, in wins. The network holds Intake nearly always, which would undo one press at the next
    decision, so a press keeps the intake in for HOLD tenths of a second: long enough to have an effect.
    """
    HOLD = 10
    RAISED = 30                                          # tenths of a second without Intake after raising a blocker: time to stop a volley

    def __init__(self):
        self.inside, self.left, self.presses, self.up = False, 0, 0, 0

    def see(self, stow, intake):
        """Follow what was pressed, by us or by a person."""
        self.inside = bool(stow or (self.inside and not intake))

    def apply(self, inp, raising=False, beat=1):
        """Our own controls, with the press held on. raising: a blocker was just raised, so let go of Intake for a while."""
        self.up = self.RAISED if raising else max(0, self.up - beat)
        if self.up:
            inp = {**inp, "intake": False}
        if inp["stow"]:
            self.presses += not self.left
            self.left = self.HOLD
        if self.left:
            self.left -= beat
            inp = {**inp, "stow": True, "intake": False}
        self.see(inp["stow"], inp["intake"])
        return inp


def view_to_obs(view, local_id, robot, special=False, device="cpu", stowed=False, advice=None):
    """advice: what the hand-written driver would do now, see Driver.advise()."""
    import torch                                             # only here and in decide(): the driver alone plays without it

    from .model import build_obs
    robots = {"blue": [], "red": []}
    for r in view["robots"]:
        robots[r["alliance"]].append(r)
    d = torch.device(device)
    drivers = {x["robot"]: x for x in view.get("drivers") or []}
    # Filled as plain lists and turned into tensors once: writing tensors cell by cell is slow.
    place, stat, kind, playing, me = [[0.0] * 6 + [47.0]] * 6, [[0.0] * STATUS] * 6, [[0.0] * len(features(robot))] * 6, [False] * 6, None
    extra = [[0.0] * 4] * 6                                  # special on, and what it does
    for base, al in ((0, "blue"), (3, "red")):
        rs = sorted(robots[al], key=lambda r: r["id"] != local_id)[:3]  # never drop ourselves
        for i, r in enumerate(rs, base):
            place[i] = [r["pos"][0], r["pos"][2], r["vel"][0], r["vel"][2], facing(r),
                        r.get("hopperFuel") or 0, r.get("hopperCapacity") or 47]
            stat[i], kind[i], playing[i] = status(r, drivers.get(r["id"])), BY_TEAM.get(r["team"], kind[i]), True
            extra[i] = [float(r.get("special") or False)] + KIND.get(r["team"], [0.0] * 3)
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
                     torch.tensor(features(robot) + [float(special)], device=d), stat, kind, many(extra))
    mine = next(r for r in view["robots"] if r["id"] == local_id)
    if mine.get("stops"):
        ego[:, 8] = float((mine.get("hopperFuel") or 0) >= mine["stops"])
    return torch.cat([ego, torch.tensor([[float(stowed)] + special_kind(robot) + list(advice or [0.0] * S.ACT_DIM)], device=d)], 1), oth, grids


def action_to_input(a):
    a = [float(v) for v in a]
    c = lambda v: max(-1.0, min(1.0, v))
    on = lambda i: a[i] > 0.5
    a += [0.0] * (S.ACT_DIM - len(a))
    if on(S.STILL):                   # exploring shakes the axes, so zero must be a choice of its own
        a[:S.N_AXES] = [0.0] * S.N_AXES
    return {"x": c(a[1]), "y": c(a[0]), "turn": -c(a[2]), "intake": on(3), "score": on(4), "outtake": on(5),
            "climb": on(6), "block": on(7), "stow": on(S.STOW), "hood": False, "fieldRelative": True}


def decide(net, view, local_id, robot, mode, special=False, device="cpu"):
    import torch
    check_mode(mode)
    with torch.no_grad():
        a, _, _ = net.act(*view_to_obs(view, local_id, robot, special, device), greedy=True)
    return action_to_input(a[0].tolist())
