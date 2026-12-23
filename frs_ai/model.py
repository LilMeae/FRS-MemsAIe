"""Observations and the end-to-end policy network.

Observation for one robot, always seen as if it were blue (red is rotated 180 degrees):
  ego     (EGO,)            own pose, hopper, hub, score, phase and clock
  others  (5, OTHER)        every other robot, relative to us; masked when absent
  grids   (2, 16, 32)       floor fuel: whole field, and a fine patch in the robot's own frame
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import field as S
from .robots import ALL, features, from_stats

STATE, STATS = 28, len(features(ALL[0]))
EGO, OTHER, GW, GH = STATE + STATS + 1, 11, 32, 16   # EGO: match state, our robot's stats, special on/off
OLD_STATS = 8                                        # files from before robot types hold only the first 8 stats
LOCAL_CELL = 0.2  # metres per cell of the robot-frame patch (6.4 m x 3.2 m)


def build_obs(pos, vel, yaw, hop, cap, active, side, team, score, hub_active, phase, clock,
              fuel, on_floor, climb_t, speed, which=None, robot=None):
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
    ego = torch.cat([ego, robot.expand(n, R, STATS + 1)], -1)
    rel, relv = cp_pair(cp, pos, flip), cp_pair(cv, vel, flip)
    ry = yaw[:, None] + torch.where(side > 0, math.pi, 0.0)[None, :, None]
    mate = (team[None, :] == team[:, None]).float()[None].expand(n, R, R)
    oth = torch.stack([
        active[:, None].expand(n, R, R).float(), mate, rel[..., 0] / 8, rel[..., 1] / 4,
        rel.norm(dim=-1) / 8, relv[..., 0] / 5, relv[..., 1] / 5, torch.cos(ry), torch.sin(ry),
        (hop / cap)[:, None].expand(n, R, R), hub_active[:, team].float()[:, None].expand(n, R, R),
    ], -1)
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


class Policy(nn.Module):
    """Game data in, joystick axes and buttons out. Works with any number of other robots."""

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
        self.log_std = nn.Parameter(torch.full((S.N_AXES,), -0.5))
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)
        nn.init.orthogonal_(self.v.weight, 1.0)

    def forward(self, ego, oth, grids):
        e = self.ego(ego)
        o = self.other(oth)
        present = oth[..., 0] > 0
        att = (o * self.query(e)[:, None]).sum(-1) / 96 ** 0.5
        att = torch.where(present, att, torch.full_like(att, -1e4)).softmax(-1) * present
        mean = (o * att[..., None]).sum(1)
        mx = torch.where(present[..., None], o, torch.zeros_like(o)).amax(1)
        g = self.cnn(torch.log1p(grids.float() / 16))
        h = self.trunk(torch.cat([g, e, mean, mx], -1))
        return self.pi(h), self.v(h).squeeze(-1)

    def dist(self, out):
        std = self.log_std.clamp(-2.5, 0.3).exp()
        return (torch.distributions.Normal(torch.tanh(out[..., :3]), std),
                torch.distributions.Bernoulli(logits=out[..., 3:].clamp(-8, 8)))

    def act(self, ego, oth, grids, greedy=False):
        out, v = self(ego, oth, grids)
        ax, bt = self.dist(out)
        if greedy:
            return torch.cat([ax.mean, (bt.logits > 0).float()], -1), None, v
        a = torch.cat([ax.sample(), bt.sample()], -1)
        return a, self.logp(ax, bt, a), v

    @staticmethod
    def logp(ax, bt, a):
        return ax.log_prob(a[..., :3]).sum(-1) + bt.log_prob(a[..., 3:]).sum(-1)


def upgrade_ego(ego):
    """Bring recorded observations from before robot types up to date."""
    if ego.shape[1] == EGO:
        return ego
    stats = ego[0, STATE:STATE + OLD_STATS].tolist()
    now = torch.tensor(features(from_stats(stats)), dtype=ego.dtype).expand(len(ego), -1)
    special = ego[:, STATE + OLD_STATS:] if ego.shape[1] > STATE + OLD_STATS else torch.zeros(len(ego), 1)
    return torch.cat([ego[:, :STATE], now, special], 1)


def upgrade_net(net):
    """Older models get the new inputs with zero weight: they play exactly as before, then learn to use them."""
    w = net["ego.0.weight"]
    if w.shape[1] == STATE + OLD_STATS + 1:
        cut = STATE + OLD_STATS
        net = {**net, "ego.0.weight": torch.cat([w[:, :cut], w.new_zeros(len(w), STATS - OLD_STATS), w[:, cut:]], 1)}
    return net
