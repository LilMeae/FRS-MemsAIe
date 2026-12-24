"""Observations and the end-to-end policy network.

Observation for one robot, always seen as if it were blue (red is rotated 180 degrees):
  ego     (EGO,)            own pose, hopper, hub, score, phase, clock, robot type, live status and the driver's suggestion
  others  (5, OTHER)        every other robot: where it is, its load, status and type; masked when absent
  grids   (2, 16, 32)       floor fuel: whole field, and a fine patch in the robot's own frame
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import field as S
from .robots import ALL, FOLDED, STOPS, features, from_stats, special_kind
from .stats import STATUS

STATE, STATS = 28, len(features(ALL[0]))
PLACE = 22                                           # position, motion and load of another robot
SPECIAL = STATE + STATS                              # our special on/off
KINDS = 3                                            # what the special does: extends the hopper, swaps sides, blocks
KIND = STATE + STATS + 1 + STATUS + 1                 # after match state, our robot's stats, special on/off, live status, intake in
EGO = KIND + KINDS + S.ACT_DIM                       # and at the end what the hand-written driver would do now
OTHER = PLACE + STATUS + STATS + 1 + KINDS           # the same for every other robot, friend or opponent
GW, GH = 32, 16
OLD_STATS = 8                                        # files from before robot types hold only the first 8 stats
LOCAL_CELL = 0.2  # metres per cell of the robot-frame patch (6.4 m x 3.2 m)


def build_obs(pos, vel, yaw, hop, cap, active, side, team, score, hub_active, phase, clock,
              fuel, on_floor, climb_t, speed, which=None, robot=None, status=None, stats=None, extra=None):
    """All inputs batched over n matches; returns one row per playing robot."""
    n, R, d = pos.shape[0], pos.shape[1], pos.device
    flip = -side[None]                                   # +1 for blue, -1 for red
    cp, cv = pos * flip[..., None], vel * flip[..., None]
    cyaw = yaw + torch.where(side > 0, math.pi, 0.0)[None]
    cos, sin = torch.cos(cyaw), torch.sin(cyaw)
    hub = torch.tensor([-S.HUB_X, 0.0], device=d)
    to_hub = hub - cp
    own, opp = score[:, team], score[:, 1 - team]
    e = lambda x: x[:, None].expand(n, R)
    ego = torch.stack([
        cp[..., 0] / S.HALF_X, cp[..., 1] / S.HALF_Z, cos, sin, cv[..., 0] / 5, cv[..., 1] / 5,
        hop / cap, hop / 50, (hop >= cap).float(), to_hub[..., 0] / 8, to_hub[..., 1] / 4,
        to_hub.norm(dim=-1) / 8, ((S.HALF_X + cp[..., 0]) < S.ZONE_DEPTH).float(),
        hub_active[:, team].float(), hub_active[:, 1 - team].float(),
        (own - opp).clamp(-200, 200) / 100, e(clock) / 30, climb_t / 7.5, speed / 5,
        e(on_floor.float().mean(1)),
    ], -1)
    ego = torch.cat([ego, F.one_hot(phase, len(S.PHASES)).float()[:, None].expand(n, R, -1)], -1)

    robot = torch.zeros(STATS + 1, device=d) if robot is None else robot
    status = torch.zeros(n, R, STATUS, device=d) if status is None else status
    stats = torch.zeros(n, R, STATS, device=d) if stats is None else stats
    extra = torch.zeros(n, R, 1 + KINDS, device=d) if extra is None else extra
    ego = torch.cat([ego, robot.expand(n, R, STATS + 1), status], -1)
    rel, relv = cp_pair(cp, pos, flip), cp_pair(cv, vel, flip)
    ry = yaw[:, None] + torch.where(side > 0, math.pi, 0.0)[None, :, None]
    mate = (team[None, :] == team[:, None]).float()[None].expand(n, R, R)
    dist = rel.norm(dim=-1)
    ahead = rel[..., 0] * cos[..., None] - rel[..., 1] * sin[..., None]   # in our own robot's frame, as in the close-up map
    beside = rel[..., 0] * sin[..., None] + rel[..., 1] * cos[..., None]
    theirs = pos[:, None] * flip[:, :, None, None]                        # where they are on the field, seen as blue
    home = pos * flip[..., None]                                          # the same, seen from their own alliance
    each = lambda x: x[:, None].expand(n, R, R)
    oth = torch.stack([
        active[:, None].expand(n, R, R).float(), mate, rel[..., 0] / 8, rel[..., 1] / 4,
        rel.norm(dim=-1) / 8, relv[..., 0] / 5, relv[..., 1] / 5, torch.cos(ry), torch.sin(ry),
        (hop / cap)[:, None].expand(n, R, R), hub_active[:, team].float()[:, None].expand(n, R, R),
        theirs[..., 0] / S.HALF_X, theirs[..., 1] / S.HALF_Z, ahead / 8, beside / 8,
        -(rel * relv).sum(-1) / dist.clamp(min=0.1) / 5, (dist < 1.2).float(),   # closing in on us; touching us
        each(vel.norm(dim=-1)) / 5, each(hop) / 50, each((hop >= cap).float()),
        each((S.HALF_X + home[..., 0] < S.ZONE_DEPTH).float()), each((home - hub).norm(dim=-1)) / 8,
    ], -1)
    assert oth.shape[-1] == PLACE
    oth = torch.cat([oth, status[:, None].expand(n, R, R, STATUS), stats[:, None].expand(n, R, R, STATS),
                     extra[:, None].expand(n, R, R, 1 + KINDS)], -1)
    oth = oth * oth[..., :1]
    idx = torch.tensor([[j for j in range(R) if j != i] for i in range(R)], device=d)
    oth = oth.gather(2, idx[None, :, :, None].expand(n, R, R - 1, OTHER))

    ei, ri = active.nonzero(as_tuple=True) if which is None else which   # only robots that are playing
    w = on_floor.float()[ei]
    cf = fuel[ei] * flip[0, ri][:, None, None]
    whole = grid(cf[..., 0] + S.HALF_X, cf[..., 1] + S.HALF_Z, 2 * S.HALF_X / GW, 2 * S.HALF_Z / GH, w)
    r = cf - cp[ei, ri][:, None]
    co, si = cos[ei, ri][:, None], sin[ei, ri][:, None]
    f = r[..., 0] * co - r[..., 1] * si
    l = r[..., 0] * si + r[..., 1] * co
    local = grid(f + 1.6, l + GH * LOCAL_CELL / 2, LOCAL_CELL, LOCAL_CELL, w)
    grids = (torch.stack([whole, local], 1) * 16).clamp(max=255).to(torch.uint8)
    return ego[ei, ri], oth[ei, ri], grids


def cp_pair(canon_self, raw, flip):
    """Vector from robot i to robot j, in robot i's canonical frame."""
    return raw[:, None] * flip[:, :, None, None] - canon_self[:, :, None]


def grid(x, y, cx, cy, w):
    m = x.shape[0]
    ix, iy = (x / cx).floor().long(), (y / cy).floor().long()
    ok = (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH)
    flat = iy.clamp(0, GH - 1) * GW + ix.clamp(0, GW - 1)
    g = torch.zeros(m, GH * GW, device=x.device)
    g.scatter_add_(1, flat, w * ok)
    return g.view(m, GH, GW)


# How sure a model that follows the driver starts out, before the sigmoid: a button the driver presses is let go in 1 of
# 90 decisions, one it leaves alone is tried in 1 of 250. The special is a switch, so a stray press lasts: 1 in 1100.
PRESS, LEAVE, LEAVE_SPECIAL = 4.5, S.RARELY, -7.0
# Random stick movement stops turrets from locking on. In live matches 1323, 5460, 1690 and 1360 scored 25 to 40% more
# with this share of it left while the driver shoots.
QUIET = 0.25


def suggested(ego):
    """The driver's suggestion as network outputs: before the tanh for the axes, before the sigmoid for the buttons."""
    a = ego[..., -S.ACT_DIM:]
    buttons = torch.where(a[..., S.N_AXES:] > 0.5, PRESS, LEAVE)
    special = S.BUTTONS.index("special")
    buttons[..., special] = torch.where(a[..., S.N_AXES + special] > 0.5, PRESS, LEAVE_SPECIAL)
    return torch.cat([torch.atanh(a[..., :S.N_AXES].clamp(-0.97, 0.97)), buttons], -1)


class Policy(nn.Module):
    """Game data in, joystick axes and buttons out. Works with any number of other robots.

    It adds its own output to the hand-written driver's suggestion. A new model adds nothing, so it plays
    like the driver, and training teaches it when to do something else.
    """

    def __init__(self, hidden=384):
        super().__init__()
        self.hidden = hidden
        self.cnn = nn.Sequential(
            nn.Conv2d(2, 32, 3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten(),
            nn.Linear(64 * 4 * 8, 256), nn.ReLU())
        self.ego = nn.Sequential(nn.Linear(EGO, 128), nn.ReLU())
        self.other = nn.Sequential(nn.Linear(OTHER, 96), nn.ReLU(), nn.Linear(96, 96))
        self.query = nn.Linear(128, 96)
        self.trunk = nn.Sequential(nn.Linear(256 + 128 + 192, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.pi, self.v = nn.Linear(hidden, S.ACT_DIM), nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((S.N_AXES,), -1.6))            # explore gently around the driver
        self.register_buffer("follows", torch.ones(()))      # 0 for models from before the suggestions
        nn.init.zeros_(self.pi.weight)
        nn.init.zeros_(self.pi.bias)
        nn.init.orthogonal_(self.v.weight, 1.0)

    def forward(self, ego, oth, grids):
        h = self.hidden_state(ego, oth, grids)
        return self.pi(h) + self.follows * suggested(ego), self.v(h).squeeze(-1)

    def hidden_state(self, ego, oth, grids):
        e = self.ego(ego)
        o = self.other(oth)
        present = oth[..., 0] > 0
        att = (o * self.query(e)[:, None]).sum(-1) / 96 ** 0.5
        att = torch.where(present, att, torch.full_like(att, -1e4)).softmax(-1) * present
        mean = (o * att[..., None]).sum(1)
        mx = torch.where(present[..., None], o, torch.zeros_like(o)).amax(1)
        g = self.cnn(torch.log1p(grids.float() / 16))
        return self.trunk(torch.cat([g, e, mean, mx], -1))

    def dist(self, out, ego):
        std = self.log_std.clamp(-2.5, 0.3).exp()
        shooting = self.follows * (ego[..., S.BUTTONS.index("score") + S.N_AXES - S.ACT_DIM] > 0.5)
        std = std * (1 - (1 - QUIET) * shooting)[..., None]
        return (torch.distributions.Normal(torch.tanh(out[..., :3]), std),
                torch.distributions.Bernoulli(logits=out[..., 3:].clamp(-8, 8)))

    def act(self, ego, oth, grids, greedy=False):
        out, v = self(ego, oth, grids)
        ax, bt = self.dist(out, ego)
        if greedy:
            return torch.cat([ax.mean, (bt.logits > 0).float()], -1), None, v
        a = torch.cat([ax.sample(), bt.sample()], -1)
        return a, self.logp(ax, bt, a), v

    @staticmethod
    def logp(ax, bt, a):
        return ax.log_prob(a[..., :3]).sum(-1) + bt.log_prob(a[..., 3:]).sum(-1)


def widen_to(x, n):
    return torch.nn.functional.pad(x, (0, n - x.shape[-1])) if x.shape[-1] < n else x


def upgrade_ego(ego):
    """Bring older recorded observations up to date. What was not recorded then (live status) stays zero."""
    if ego.shape[1] <= STATE + OLD_STATS + 1:                # from before robot types
        stats = ego[0, STATE:STATE + OLD_STATS].tolist()
        now = torch.tensor(features(from_stats(stats)), dtype=ego.dtype).expand(len(ego), -1)
        special = ego[:, STATE + OLD_STATS:] if ego.shape[1] > STATE + OLD_STATS else torch.zeros(len(ego), 1)
        ego = torch.cat([ego[:, :STATE], now, special], 1)
    if ego.shape[1] < EGO:
        ego = widen_to(ego, EGO).clone()
        ego[:, KIND:KIND + KINDS] = torch.tensor(special_kind(from_stats(ego[0, STATE:SPECIAL].tolist())), dtype=ego.dtype)
    return ego


def real_hopper(ego, act):
    """Older recordings, and replays, give an extendable hopper its full size throughout.

    Without a press on record it was extended if it ever held more than fits when folded. With presses, follow
    them, and correct that whenever it holds too much: a quick press can be missed.
    """
    robot = from_stats(ego[0, STATE:SPECIAL].tolist())
    if robot["label"] not in FOLDED:
        return ego
    ego, fold, held = ego.clone(), FOLDED[robot["label"]], 50 * ego[:, 7]
    down, more = (act[:, 7] > 0.5).tolist(), (held > fold + 4).tolist()
    on, flags = not any(down) and any(more), []
    for i, much in enumerate(more):
        on = on or much
        flags.append(float(on))
        on = on != (down[i] and not (i and down[i - 1]))     # a new press switches it for the next decision
    ego[:, SPECIAL] = torch.tensor(flags, dtype=ego.dtype)
    cap = torch.where(ego[:, SPECIAL] > 0.5, float(robot["capacity"]), float(fold))
    stops = torch.where(ego[:, SPECIAL] > 0.5, float(STOPS[robot["label"]]), float(fold))
    ego[:, 6], ego[:, 8] = held / cap, (held >= stops - 1e-3).to(ego.dtype)
    return ego


def upgrade_net(net):
    """Older models get new inputs with zero weight and new buttons unpressed: they play as before, then learn to use them.

    Returns the same object when there was nothing to change.
    """
    w, o = net["ego.0.weight"], net["other.0.weight"]
    pi, bias = net["pi.weight"], net["pi.bias"]
    if w.shape[1] == EGO and o.shape[1] == OTHER and len(pi) == S.ACT_DIM and "follows" in net:
        return net
    new = S.ACT_DIM - len(pi)
    start = bias.new_tensor([-8.0 if i == S.STILL else S.RARELY for i in range(len(pi), S.ACT_DIM)])   # "still" is taught instead
    net = {"follows": bias.new_zeros(()), **net, "pi.weight": torch.cat([pi, pi.new_zeros(new, pi.shape[1])]), "pi.bias": torch.cat([bias, start])}
    if w.shape[1] == STATE + OLD_STATS + 1:                  # from before robot types
        cut = STATE + OLD_STATS
        w = torch.cat([w[:, :cut], w.new_zeros(len(w), STATS - OLD_STATS), w[:, cut:]], 1)
    return {**net, "ego.0.weight": widen_to(w, EGO), "other.0.weight": widen_to(o, OTHER)}
