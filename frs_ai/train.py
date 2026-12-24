"""Train on real frsim.com matches: several Chrome windows play, then the network updates.

Two models, trained in turn:  solo = one robot, best score;  unified = any mix of teammates
and opponents, all driven by the same network in a private room.  Started by `frs-ai train`.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
from playwright.async_api import async_playwright

from . import live
from .browser import SiteBlocked, Window
from .driver import Driver
from .model import GW, KINDS, OTHER, SPECIAL, STATE, STATS, Policy, real_hopper, upgrade_ego, upgrade_net, widen_to
from .paths import RUNS
from .robots import ALL, BLOCKER, FOLDED, SPECIALS, TWO_SIDED, deal, from_stats, pick
from .stats import Tracker, record

HZ = 10.0
GAMMA, LAM = 0.9985, 0.98                                    # a reward 46 seconds away counts half
HOLD, ZONE = 0.15, 0.10                                     # in points; see worth()
MOVE_COST, ROUGH_COST = 1.0, 0.3                            # in points; see unsteady(). Much more for roughness and
                                                            # the shaking of training would make shooting not worth it
WIN_BONUS = 2.0                                             # a fifth of the robot's usual score; see rescale()
PEOPLE = 0.75                                               # share of the copying that goes to matches by people, if any
PULL, FADE = 0.1, 100                                       # training's pull towards them, halved every FADE updates
SCHEME = 4                                                  # raise this when rewards change
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def unsteady(before, after, robot):
    """The cost of moving while shooting, in points: for speed (up to MOVE_COST) and for roughness (up to ROUGH_COST).

    Both weigh fully on a robot that cannot shoot on the move. The best still pay a tenth. Standing still is free.
    """
    weight = 0.1 + 0.9 * (1 - robot["shoot_on_move"])
    return weight * (MOVE_COST * min(1.0, math.hypot(*after) / robot["speed"]) + ROUGH_COST * min(1.0, rough(before, after)))


def reward(prev, cur, robot, shooting):
    """prev/cur: (own points, opponent points, fuel held, (velocity x, z)). In tenths of a point. shaped() adds the fuel.

    Zero-sum: a point for the opponents costs exactly what a point for us earns.
    Shooting costs extra while moving fast or roughly: see unsteady().
    """
    margin = (cur[0] - prev[0]) - (cur[1] - prev[1])
    move = unsteady(prev[3], cur[3], robot) if shooting else 0.0
    return 0.1 * (margin - move)


def worth(tr):
    """What the fuel is worth to the alliance at each decision, in points, from the recorded observations.

    A ball in one of its robots is worth HOLD and one on the floor of its own zone ZONE; anywhere else, nothing.
    So passing and plowing fuel home pay at once, and passing costs much less than losing the ball.
    """
    cols = round(live.S.ZONE_DEPTH / (2 * live.S.HALF_X / GW))  # of the whole-field map: the 8 nearest our wall
    floor = tr["grid"][:, 0, :, :cols].float().sum((1, 2)) / 16
    mates = (tr["oth"][..., 1] * tr["oth"][..., 18]).sum(1)
    return HOLD * 50 * (tr["ego"][:, 7] + mates) + ZONE * floor


def finished(tr):
    """Did the recording run to the end of the match? (endgame, under 3 seconds left)"""
    last = tr["ego"][-1]
    return bool(last[20 + live.S.PHASE_ID["endgame"]] > 0 and last[16] < 0.1)


def shaped(tr):
    """The rewards, plus pay for moving fuel to better places.

    Each step pays GAMMA * worth after - worth before, and the end of the match takes back what is left.
    In total that is the same for every way of playing, so it guides learning but cannot be farmed.
    """
    w, rew = worth(tr), tr["rew"].clone()
    if "points_only" not in tr:                              # older recordings already hold pay for the robot's own fuel
        rew[:-1] -= 0.1 * 0.15 * 50 * tr["ego"][:, 7].diff()
    rew[:-1] += 0.1 * (GAMMA * w[1:] - w[:-1])
    if finished(tr):
        rew[-1] -= 0.1 * w[-1]
    return rew


def mirror(n, robot=None):
    """Bot-vs-bot matches are mirrors: one robot (random unless given), driven by everyone in the match."""
    return [robot or pick()] * n


def scale(usual, label):
    """How big this robot's scores usually are, where 1 means 100 points.

    Rewards are divided by it, so a robot that scores 30 teaches as much as one that scores 600.
    A robot with little history leans on the average of the others.
    """
    n, avg = usual.get(label, (0, 0.0))
    overall = sum(a for _, a in usual.values()) / len(usual) if usual else 100.0
    return min(6.0, max(0.25, (n * avg + 2 * overall) / (n + 2) / 100))


def remember(usual, label, score):
    n, avg = usual.get(label, (0, 0.0))
    usual[label] = [n + 1, avg + (score - avg) * max(0.1, 1 / (n + 1))]


def outcome(ours, theirs):
    return float((ours > theirs) - (ours < theirs))


def rescale(tr, usual, label):
    """Add the pay for fuel, weigh robots equally, then add the win bonus (or take it away) at the end of a finished room match.

    The bonus comes after the scaling, so a win is worth the same with every robot.
    """
    rew = shaped(tr) / scale(usual, label)
    rew[-1] += WIN_BONUS * float(tr.get("win", 0.0))
    return {**tr, "rew": rew}


def recorded(tr):
    """Which robot a recording shows, and what it scored."""
    label = from_stats(tr["ego"][0, STATE:STATE + STATS].tolist())["label"]
    if "score" in tr:
        return label, float(tr["score"])
    # Older recordings lack the score. Rewards add up to it when alone; with opponents they only give the
    # lead, so add up every rise of the lead instead (input 15, in hundreds, capped at 200 points).
    rises = 100 * float(tr["ego"][:, 15].diff().clamp(min=0).sum())
    return label, max(rises, 10 * float(tr["rew"].sum()))


async def play(win, net, robot, seconds=175.0, driver=None, greedy=False, mode="singleplayer", teach=False):
    """One full match. Returns the trajectory and the final score. Room matches are already started.

    With teach the network plays, and the driver only notes what it would have done: see corrected().
    """
    live.check_mode(mode)
    await (win.start_solo(robot) if mode == "singleplayer" else win.wait_match())
    tr = {k: [] for k in ("ego", "oth", "grid", "act", "logp", "val", "rew")}
    prev, score, oppo, al, t0, ticks = None, 0.0, 0.0, None, time.time(), 0
    shooting, fire_speed, fire_rough, special, presses, intake = False, [], [], live.Special(), 0, live.Intake()
    notes = []
    if driver is not None:
        driver.robot, driver.noting = robot, teach
    seen, my_id, over, pace = Tracker(), None, False, Pace()
    try:
        while time.time() - t0 < seconds:
            v = await win.state()
            if not v or v["phase"] not in live.S.PHASE_ID:
                if prev is not None:
                    over = True
                    break
                await asyncio.sleep(0.05)
                continue
            me = next((r for r in v["robots"] if r["local"] or r["id"] == v["localId"]), None)
            if me is None:
                break
            if me["team"] != robot["team"]:
                raise RuntimeError(f"playing {me['team']}, expected {robot['label']}")
            my_id = me["id"]
            mine = special.see(v, my_id)
            seen.update(v)
            obs = live.view_to_obs(v, my_id, robot, mine, stowed=intake.inside)
            al = me["alliance"]
            sc, op = total(v, al), total(v, "red" if al == "blue" else "blue")
            hop = me["hopperFuel"] or 0
            cur = (sc, op, hop, (me["vel"][0], me["vel"][2]))
            if prev is not None:                             # reward for the previous action
                tr["rew"].append(reward(prev, cur, robot, shooting))
                if shooting:
                    fire_speed.append(math.hypot(*cur[3])); fire_rough.append(rough(prev[3], cur[3]))
            prev, score, oppo = cur, max(score, sc), max(oppo, op)
            with torch.no_grad():
                a, lp, val = net.act(*obs, greedy=greedy)
            if driver is not None:
                says = with_still(torch.tensor([driver.act(v, me)], dtype=torch.float32))
                if teach:
                    notes.append(says[0])
                else:
                    a, lp = says, torch.zeros(1)
            for k, o in zip(("ego", "oth", "grid"), obs):
                tr[k].append(o[0])
            tr["act"].append(a[0]); tr["logp"].append((lp if lp is not None else torch.zeros(1))[0]); tr["val"].append(val[0])
            depth = live.S.HALF_X - abs(me["pos"][0]) if (me["pos"][0] < 0) == (al == "blue") else 99
            shooting = float(a[0, 4]) > 0.5 and hop > 0 and depth < live.S.ZONE_DEPTH
            down = float(a[0, 7]) > 0.5
            presses += down and not special.held
            special.press(down)
            raising = robot["label"] in BLOCKER and special.on and special.wait == special.LAG
            await win.send(intake.apply(live.action_to_input(a[0].tolist()), raising), mode)
            ticks += 1
            await pace.wait()
    finally:
        await win.release()
    if len(tr["rew"]) < len(tr["act"]):
        tr["rew"].append(0.0)
    tr = {k: torch.stack([torch.as_tensor(x) for x in xs]) for k, xs in tr.items() if xs}
    if notes:
        tr["teach"] = torch.stack(notes)
    tr["score"], tr["points_only"], tr["sides"] = torch.tensor(score), torch.tensor(True), torch.tensor(True)
    alone = len(seen.robots or ()) < 2 or all(r["alliance"] == al for r in seen.robots.values())
    tr["win"] = torch.tensor(0.0 if alone or not over else outcome(score, oppo))
    return tr, {"score": score, "opp": oppo, "alliance": al, "robot": robot["label"], "special": presses, "stow": intake.presses,
                "fire_rough": round(float(np.mean(fire_rough)), 3) if fire_rough else None,
                "fire_speed": round(float(np.mean(fire_speed)), 2) if fire_speed else None, "steps": ticks, "hz": round(ticks / max(1e-3, time.time() - t0), 1),
                "stats": seen.result(my_id, al) if al else {}}


def gae(tr):
    adv, last, nv = torch.zeros(len(tr["rew"])), 0.0, 0.0
    for t in reversed(range(len(adv))):
        last = float(tr["rew"][t]) + GAMMA * nv - float(tr["val"][t]) + GAMMA * LAM * last
        adv[t], nv = last, float(tr["val"][t])
    return adv, adv + tr["val"]


def returns(tr):
    out, r = torch.zeros(len(tr["rew"])), 0.0
    for t in reversed(range(len(out))):
        r = float(tr["rew"][t]) + GAMMA * r
        out[t] = r
    return out


def with_still(act):
    """Add the "still" button to recorded actions: pressed when all three axes were let go."""
    if act.shape[1] <= live.S.STILL:
        act = torch.nn.functional.pad(act, (0, live.S.STILL - act.shape[1]))          # older buttons were off
        act = torch.cat([act, (act[:, :live.S.N_AXES].abs().amax(1, keepdim=True) < 0.1).to(act.dtype)], 1)
    return torch.nn.functional.pad(act, (0, live.S.ACT_DIM - act.shape[1])) if act.shape[1] < live.S.ACT_DIM else act


def widen(d):
    """Older recordings lack newer inputs and buttons: fill in what can be told."""
    act, ego = with_still(d["act"]), upgrade_ego(d["ego"])
    if "lesson" not in d:                                    # the presses in a correction are the driver's notes, not what was done
        ego = real_hopper(ego, act)
    return {**d, "ego": ego, "oth": widen_to(d["oth"], OTHER), "act": act}


def tells_side(d):
    """Older recordings of robots with two intakes do not tell which one was in use, so they would teach the wrong side."""
    return "sides" in d or recorded(d)[0] not in TWO_SIDED


def recordings(path):
    return [d for d in map(widen, torch.load(path, weights_only=True)) if tells_side(d)] if path.exists() else []


def corrected(tr):
    """A match the network played while the driver took notes, as a lesson: the driver's choices in place of its own."""
    return {**{k: x for k, x in tr.items() if k not in ("teach", "logp", "val")}, "act": tr["teach"]}


def about_special(D, R):
    """Lessons on the special: keep an extendable hopper extended, and try any other special about once in 100 decisions.

    Hardly any recorded decision shows a folded hopper, so a tenth of them are repeated as if it were.
    A robot with two intakes is copied as it is.
    """
    D, (fold, two, _) = dict(D), (D["ego"][:, -KINDS:] > 0.5).unbind(1)
    D["act"] = act = D["act"].clone()
    act[~two, 7] = 0.01
    act[fold, 7] = torch.where(D["ego"][fold, SPECIAL] > 0.5, 0.002, 1.0).to(act.dtype)
    i = torch.nonzero(fold)[:, 0][::10]
    if len(i):
        more = {k: x[i].clone() for k, x in D.items()}
        ego, sizes = more["ego"], torch.tensor([[r["capacity"], FOLDED[r["label"]]] for r in ALL if r["label"] in FOLDED], device=act.device)
        capacity = 100 * ego[:, STATE + 5]                   # as in robots.features()
        size = sizes[(capacity[:, None] - sizes[:, 0]).abs().argmin(1), 1]
        held = torch.minimum(50 * ego[:, 7], size)
        ego[:, SPECIAL], ego[:, 6], ego[:, 7], ego[:, 8] = 0.0, held / size, held / 50, (held >= size).to(ego.dtype)
        more["act"][:, 7] = 1.0
        D, R = {k: torch.cat([x, more[k]]) for k, x in D.items()}, torch.cat([R, R[i]])
    return D, R, i


class Stopped(Exception):
    """Training was asked to end while a model was learning."""


def imitate(net, demos, epochs=30, people=(), tick=lambda share: None):
    """Copy the choices in the recordings, and teach the critic what they led to.

    People play much better than the hand-written driver but there are fewer of their matches, so
    those are repeated until they make up PEOPLE of the lessons.
    Stopping where it predicts unseen matches best (after 2 to 4 passes) made it play far worse: it wavers between choices.
    `tick` hears often how far this is, from 0 to 1, and may raise Stopped.
    """
    sure = [d.get("sure", torch.ones(len(d["act"]), dtype=torch.bool)) for d in (*demos, *people)]
    n, demos = int(sum(s.sum() for s in sure[:len(demos)])), [*demos, *people]
    D = {k: torch.cat([d[k][s] for d, s in zip(demos, sure)]).to(DEV) for k in ("ego", "oth", "grid", "act")}
    R = torch.cat([returns(d)[s] for d, s in zip(demos, sure)]).to(DEV)
    order = torch.randperm(len(R), device=DEV)
    test, train = order[:len(R) // 10], order[len(R) // 10:]
    theirs, ours = train[train >= n], train[train < n]
    D, R, again = about_special(D, R)
    fresh = torch.arange(len(order), len(R), device=DEV)      # the repeated ones; not those whose original is in the test
    fresh = fresh[~torch.isin(again, test)]
    if len(theirs) and len(ours):
        times = PEOPLE / (1 - PEOPLE) * len(ours) / len(theirs)
        train = torch.cat([ours, theirs.repeat(max(1, min(10, round(times))))])
    n, train = len(order), torch.cat([train, fresh])
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def loss(i):
        out, v = net(D["ego"][i], D["oth"][i], D["grid"][i])
        return ((torch.tanh(out[:, :3]) - D["act"][i, :3]) ** 2).mean() + bce(out[:, 3:], D["act"][i, 3:]) \
            + 0.1 * torch.nn.functional.smooth_l1_loss(v, R[i])
    steps = -(-len(train) // 512)
    for e in range(epochs):
        for s, mb in enumerate(train[torch.randperm(len(train), device=DEV)].split(512)):
            if s % 100 == 0:
                tick((e + s / steps) / epochs)
            opt.zero_grad(); loss(mb).backward(); opt.step()
    with torch.no_grad():
        if not D["act"][:, live.S.STOW].any():               # the driver never pulls the intake in; recorded people may
            net.pi.weight[live.S.STOW].zero_()
            net.pi.bias[live.S.STOW] = live.S.RARELY
        net.log_std.fill_(-1.2)                              # explore gently around what it copied
        return {"samples": n, "train_loss": round(loss(train[:4096]).item(), 4), "test_loss": round(sum(loss(i).item() * len(i) for i in test.split(4096)) / len(test), 4)}


def stack(trs):
    """Matches by people, ready for `ppo` to draw from."""
    return {k: torch.cat([t[k] for t in trs]) for k in ("ego", "oth", "grid", "act")} if trs else None


def unlike(net, people, n=256):
    """How far the network is from what people did, on a random handful of their decisions."""
    i = torch.randint(len(people["act"]), (n,))
    ego, oth, grid, act = (people[k][i].to(DEV) for k in ("ego", "oth", "grid", "act"))
    out, _ = net(ego, oth, grid)
    # The robot special and pulling the intake in leave no trace in replays, so nothing is learned about them.
    seen = [3, 4, 5, 6, live.S.STILL]
    return ((torch.tanh(out[:, :3]) - act[:, :3]) ** 2).mean() \
        + torch.nn.functional.binary_cross_entropy_with_logits(out[:, seen], act[:, seen])


def teach_still(net, demos, people=(), steps=400):
    """Show a model when to press "still". Nothing else about the model changes.

    In recordings a robot standing still is already at rest. Learned as it is, that becomes "press it once
    stopped", which a robot shaken by exploring never is. So each match is also shown with some drift added.
    """
    y, w, at = [], [], 0
    h = torch.empty(3 * sum(len(t["act"]) for t in (*demos, *people)), net.hidden, device=DEV)     # close to 1 GB, so there is only one
    for part, share in ((demos, 1 - PEOPLE if people else 1.0), (people, PEOPLE if demos else 1.0)):
        n = sum(len(t["act"]) for t in part)
        for t in part:
            for drift in (0.0, 0.15, 0.15):                  # in 5 m/s, as the network sees speed
                ego = t["ego"].clone()
                ego[:, 4:6] += drift * torch.randn(len(ego), 2)
                with torch.no_grad():
                    h[at:at + len(ego)] = net.hidden_state(ego.to(DEV), t["oth"].to(DEV), t["grid"].to(DEV))
                at += len(ego)
                y.append(t["act"][:, live.S.STILL].to(DEV)); w.append(torch.full((len(ego),), share / n / 3, device=DEV))
    y, w = torch.cat(y), torch.cat(w)
    mid, spread = h.mean(0), h.std(0) + 1e-3                 # evened out, so that it learns quickly
    x = h.sub_(mid).div_(spread)
    row, bias = torch.zeros(x.shape[1], device=DEV, requires_grad=True), torch.zeros((), device=DEV, requires_grad=True)
    opt = torch.optim.Adam([row, bias], lr=0.02)
    for _ in range(steps):
        loss = (w * torch.nn.functional.binary_cross_entropy_with_logits(x @ row + bias, y, reduction="none")).sum() + 1e-4 * (row ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        net.pi.weight[live.S.STILL] = row / spread
        net.pi.bias[live.S.STILL] = bias - (row / spread * mid).sum()
        right = (((x @ row + bias) > 0) == (y > 0.5)).float()
        return {"samples": len(y), "right": round((w * right).sum().item(), 3)}


def ppo(net, opt, trs, epochs=6, critic_only=False, people=None, pull=0.0):
    B = {k: torch.cat([t[k] for t in trs]).to(DEV) for k in ("ego", "oth", "grid", "act", "logp")}
    g = [gae(t) for t in trs]
    adv, ret = torch.cat([a for a, _ in g]).to(DEV), torch.cat([r for _, r in g]).to(DEV)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    kls, vls = [], []
    for _ in range(epochs):
        for mb in torch.randperm(len(adv), device=DEV).split(1024):
            out, v = net(B["ego"][mb], B["oth"][mb], B["grid"][mb])
            ax, bt = net.dist(out)
            lr = net.logp(ax, bt, B["act"][mb]) - B["logp"][mb]
            kl = (lr.exp() - 1 - lr).mean().item()
            vl = torch.nn.functional.smooth_l1_loss(v, ret[mb])
            pg = -torch.min(lr.exp() * adv[mb], lr.exp().clamp(0.85, 1.15) * adv[mb]).mean()
            ent = ax.entropy().sum(-1).mean() + bt.entropy().sum(-1).mean()
            loss = 0.5 * vl if critic_only else pg + 0.5 * vl - 0.001 * ent
            if people and pull and not critic_only:
                loss = loss + pull * unlike(net, people)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            kls.append(kl); vls.append(vl.item())
            if kl > 0.03:
                return {"kl": round(np.mean(kls), 4), "vloss": round(np.mean(vls), 4), "early_stop": True}
    return {"kl": round(np.mean(kls), 4), "vloss": round(np.mean(vls), 4)}


def save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Learner:
    def __init__(self, name, fresh=False):
        self.name, self.path = name, RUNS / f"{name}.pt"
        self.net, self.opt = Policy().to(DEV), None
        # robots: those still to come before any plays again; see deal()
        # usual: each robot's [matches, average score]; warm: updates left that only train the critic
        self.st = {"matches": 0, "updates": 0, "best": -1e9, "usual": {}, "warm": 2, "scheme": SCHEME, "lessons": 0, "robots": []}
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-4, eps=1e-5)
        self.knows_still = True
        self.loaded = self.path.exists() and not fresh
        if self.loaded:
            ck = torch.load(self.path, map_location=DEV, weights_only=True)
            net = upgrade_net(ck["net"])
            self.knows_still = len(ck["net"]["pi.bias"]) > live.S.STILL
            self.net.load_state_dict(net)
            self.st.update({"scheme": 1, "lessons": LESSONS, **ck["state"]})     # a file without "usual" re-learns its critic first
            if self.st["scheme"] != SCHEME:
                self.st["warm"] = 2                          # let the critic learn the new rewards first
            self.st["scheme"] = SCHEME
            if ck.get("opt") and "usual" in ck["state"] and net is ck["net"]:
                self.opt.load_state_dict(ck["opt"])

    def copy(self, base):
        """Start as a specialist: everything the shared model knows, with its own counts."""
        self.net.load_state_dict(base.net.state_dict())
        self.st.update(usual=dict(base.st["usual"]), warm=base.st["warm"], lessons=LESSONS)
        self.knows_still = base.knows_still

    def actor(self):
        net = Policy()
        net.load_state_dict({k: v.cpu() for k, v in self.net.state_dict().items()})
        return net.eval()

    def save(self, path=None, **extra):
        save(path or self.path, {"net": self.net.state_dict(), "opt": self.opt.state_dict(), "state": self.st, **extra})


def special_name(robot):
    """File name ending for one robot's own model: "-254", "-2910-V2", or nothing for the shared one."""
    return "-" + robot["label"].replace(" ", "-") if robot else ""


LESSONS = 6                              # rounds in which the driver corrects a new model


def share(first, windows):
    """Split the windows into matches: a room match of `first` robots, then more rooms from what is left (1: a solo match)."""
    sizes = [first]
    while sum(sizes) < windows:
        sizes.append(min(6, windows - sum(sizes)))
    return sizes


def by_people(name, robot):
    """Matches by people that suit this model. The unified model learns to play alone from solo ones too."""
    from .human import load                                  # it needs this module
    label = robot["label"] if robot else None
    room = load(room=True, label=label) if name == "unified" else []
    return load(room=False, label=label), room


async def main(a):
    RUNS.mkdir(exist_ok=True)
    torch.set_num_threads(1)                                 # the small network is fastest this way
    log = open(RUNS / "log.jsonl", "a", buffering=1)

    def say(row):
        row = {"time": time.strftime("%H:%M:%S"), **row}
        log.write(json.dumps(row) + "\n"); print(json.dumps(row), flush=True)

    def keep(got, **about):                                  # history for `frs-ai dashboard`
        for _, i in got:
            others = [j for _, j in got] if about["room"] else [i]
            record(RUNS / "matches.jsonl", {**about, **{k: i.get(k) for k in ("robot", "alliance", "score", "fire_speed", "fire_rough", "special", "stow", "hz")},
                                            **i.get("stats", {}), "mates": sum(j["alliance"] == i["alliance"] for j in others),
                                            "foes": sum(j["alliance"] != i["alliance"] for j in others)})

    async def safe(w, coro):                                 # one bad page must not stop the others
        try:
            return await coro
        except SiteBlocked:
            raise                                            # but a block page stops everything
        except Exception as e:
            say({"window": w.index, "error": repr(e)[:300]})

    async def windows_ready(wins):
        """Reopen a window that was closed. If every one is closed, somebody wants training to end."""
        gone = [w for w in wins if w.closed]
        if len(gone) == len(wins):
            say({"stopped": "every bot window was closed"})
            return False
        for w in gone:
            say({"window": w.index, "reopening": True})
            await w.connect()
        return True

    def stopping():                                          # `frs-ai stop` leaves this file
        if (RUNS / "STOP").exists():
            say({"stopped": "you asked it to stop"})
            return True

    usable = lambda rs: [r for r in rs if r and len(r[0].get("rew", [])) > 100]

    async def solo_round(wins, net, turns, driver=lambda: None, robots=(), **how):
        return usable(await asyncio.gather(*(
            safe(w, play(w, net, a.robot or (robots[i] if i < len(robots) else deal(turns)), a.seconds, driver(), **how)) for i, w in enumerate(wins))))

    async def room_match(wins, net, turns, opening, driver, robot, **how):
        bots = mirror(len(wins), a.robot or robot or deal(turns))
        async with opening:                                  # one room at a time, to go easy on the site
            code = await wins[0].host_room(bots[0])
            for w, b in zip(wins[1:], bots[1:]):             # one at a time, so teams fill evenly
                await w.join_room(code, b)
            await wins[0].start_room(len(wins))
        return usable(await asyncio.gather(*(
            safe(w, play(w, net, b, a.seconds, driver(), mode="private_room", **how)) for w, b in zip(wins, bots))))

    async def room_round(wins, L, single, n, driver=lambda: None, robot=None, **how):
        """Room matches in every window. Returns (the room matches, the solo matches).

        A window left over, or whose room did not open, plays a solo match as the model `single`.
        """
        net, alone = L.actor(), single.actor()
        rooms, solos, opening, at = [], [], asyncio.Lock(), 0

        async def match(some):
            if len(some) > 1:
                try:
                    rooms.append(await room_match(some, net, L.st["robots"], opening, driver, robot, **how))
                    return
                except SiteBlocked:
                    raise
                except Exception as e:
                    say({"windows": [w.index for w in some], "room": "did not open, so these play solo", "error": repr(e)[:300]})
            solos.extend(await solo_round(some, alone, single.st["robots"], driver, **how))
        jobs = []
        for size in share(n, len(wins)):
            jobs.append(match(wins[at:at + size]))
            at += size
        await asyncio.gather(*jobs)
        return [got for got in rooms if got], solos

    async with async_playwright() as pw:
        wins = [await Window(pw, i).connect() for i in range(a.windows)]
        say({"window_gpus": [w.gpu for w in wins]})
        kinds = ("solo", "unified") if a.mode == "both" else (a.mode,)
        fresh = a.imitate or bool(a.demos)
        solo, uni = (Learner(n + special_name(a.robot), fresh) for n in ("solo", "unified"))
        for L, kind in ((solo, "solo"), (uni, "unified")):
            if a.robot and kind in kinds and not L.loaded:
                base = Learner(kind)
                if not base.loaded:
                    raise SystemExit(f"There is no {kind} model to specialise yet; train without --robot first.")
                L.copy(base)
                L.loaded = True
                say({"model": L.name, "copied_from": kind})

        sizes = list(range(2, min(a.windows, 6) + 1))
        people = {L.name: by_people(kind, a.robot) for L, kind in ((solo, "solo"), (uni, "unified")) if kind in kinds}
        pulls = {name: stack(room or alone) for name, (alone, room) in people.items()}
        for name, (alone, room) in people.items():
            if alone or room:
                say({"model": name, "matches_by_people": {"solo": len(alone), "room": len(room)}})
        # Each new model first copies the driver. The unified one must also see it play among other
        # robots: shown solo matches only, it froze when anyone else was on the field.
        solo_demos, room_demos = [recordings(RUNS / f) for f in ("demos.pt", "room_demos.pt")]
        for L, shown in ((solo, solo_demos), (uni, solo_demos + room_demos)):
            theirs = sum(people.get(L.name, ()), [])
            if L.name in people and L.loaded and not L.knows_still and (shown or theirs):
                say({"model": L.name, "learned_to_stand_still": teach_still(L.net, shown, theirs)})
                L.save()

        halt = threading.Event()

        def learn(L):
            """A new network that copies every recording for this model."""
            demos, theirs, usual = [], [], {}
            for part in ([solo_demos] if L is solo else [solo_demos, room_demos]):
                usual = {}                                   # solo and room scores differ, so keep them apart
                for t in part:
                    remember(usual, *recorded(t))
                demos += [rescale(t, usual, recorded(t)[0]) for t in part]
            L.st["usual"] = usual
            for part in people[L.name]:                      # their scores are far higher, so weigh them apart
                usual = {}
                for t in part:
                    remember(usual, *recorded(t))
                theirs += [rescale(t, usual, recorded(t)[0]) for t in part]
            L.net.load_state_dict(Policy().state_dict())
            began, told = time.time(), [0]

            def tick(share):
                if halt.is_set() or (RUNS / "STOP").exists() or all(w.closed for w in wins):
                    raise Stopped
                if share * 10 >= told[0] + 1:                # to the terminal only
                    told[0] = int(share * 10)
                    print(f"  {L.name}: learned {share:.0%}, about {(time.time() - began) * (1 - share) / share / 60:.1f} minutes left", flush=True)
            say({"model": L.name, "learning_from": len(demos) + len(theirs), "note": "no matches are played meanwhile"})
            try:
                say({"model": L.name, "imitation": imitate(L.net, demos, people=theirs, tick=tick), "learned_to_stand_still": teach_still(L.net, demos, theirs)})
                L.save()
            finally:
                if DEV.type == "cuda":
                    torch.cuda.empty_cache()                 # the game windows need that memory too

        async def learned(L):
            """Learn beside the event loop, so that Ctrl+C and closed windows are noticed. False if it was cut short."""
            try:
                await asyncio.to_thread(learn, L)
                return True
            except Stopped:                                  # nothing is saved; the next start learns from the same recordings
                if not stopping():
                    await windows_ready(wins)
                return False
            except asyncio.CancelledError:                   # Ctrl+C
                halt.set()
                raise

        for L, saved, file in ((solo, solo_demos, "demos.pt"), (uni, room_demos, "room_demos.pt")):
            if ("solo" if L is solo else "unified") not in kinds or L.loaded:
                continue
            part = RUNS / (file + ".part")                   # rounds done, while a set of recordings is unfinished
            done = int(part.read_text()) if part.exists() and a.demos is None else 0
            n = a.demos if a.demos is not None else 3 if part.exists() or not saved else 0
            L.st["lessons"] = max([int(t["lesson"]) + 1 for t in saved if "lesson" in t], default=0)    # those it can reuse
            for k in range(done, n):
                if stopping() or not await windows_ready(wins):
                    return
                # Up to half the windows show robots whose special matters, a different one each time.
                some = [SPECIALS[(k * max(1, len(wins) // 2) + i) % len(SPECIALS)] for i in range(max(1, len(wins) // 2))]
                if L is solo:
                    rooms, solos = [], await solo_round(wins, L.actor(), L.st["robots"], Driver, some)
                    saved += [t for t, _ in solos]
                else:
                    rooms, solos = await room_round(wins, L, L, sizes[-1 - k % len(sizes)], Driver, SPECIALS[2 * k % len(SPECIALS)] if k % 2 == 0 else None)
                    saved += [t for got in rooms for t, _ in got]
                    solo_demos += [t for t, _ in solos]
                    if solos and (RUNS / "demos.pt").exists():     # else the solo model would take these few for a whole set
                        save(RUNS / "demos.pt", solo_demos)
                for got in rooms:
                    keep(got, kind="demonstration", model=L.name, room=True)
                keep(solos, kind="demonstration", model=solo.name, room=False)
                got = sum(rooms, []) + solos
                say({"model": L.name, "demo_scores": [[i["robot"], i["alliance"], i["score"]] for _, i in got], "hz": [i["hz"] for _, i in got], "kept": True})
                save(RUNS / file, saved)
                part.write_text(str(k + 1))
            part.unlink(missing_ok=True)
            if stopping():                                   # the next start copies the recordings
                return
            if not await learned(L):
                return

        # Copying alone leaves a model lost as soon as it gets somewhere the driver never goes, such as against a wall.
        # So it plays, the driver notes what it would have done instead, and the model starts over with those notes added.
        for L, saved, file in ((solo, solo_demos, "demos.pt"), (uni, room_demos, "room_demos.pt")):
            if ("solo" if L is solo else "unified") not in kinds:
                continue
            have = max([int(t["lesson"]) + 1 for t in saved if "lesson" in t], default=0)
            if have > L.st["lessons"]:                       # stopped before it had learned from the last ones
                L.st["lessons"] = have
                if not await learned(L):
                    return
            for k in range(L.st["lessons"], LESSONS):
                if stopping() or not await windows_ready(wins):
                    return
                if L is solo:
                    rooms, solos = [], await solo_round(wins, L.actor(), L.st["robots"], Driver, teach=True)
                else:
                    rooms, solos = await room_round(wins, L, L, sizes[-1 - k % len(sizes)], Driver, teach=True)
                got = sum(rooms, []) + solos
                if not got:
                    continue
                for some in rooms:
                    keep(some, kind="correction", model=L.name, room=True)
                keep(solos, kind="correction", model=L.name, room=False)
                say({"model": L.name, "correction": k + 1, "of": LESSONS, "scores": [[i["robot"], i["alliance"], i["score"]] for _, i in got], "hz": [i["hz"] for _, i in got]})
                # Solo matches from room rounds stay with these: they correct the unified model, not the solo one.
                saved += [{**corrected(t), "lesson": torch.tensor(k)} for t, _ in got]
                save(RUNS / file, saved)
                L.st["lessons"] = k + 1
                if not await learned(L):
                    return

        r, waiting = 0, []                                   # waiting: solo matches from room rounds, for the solo model's next update
        while a.rounds < 0 or r < a.rounds:
            if stopping() or not await windows_ready(wins):
                break
            L = solo if a.mode == "solo" or (a.mode == "both" and r % 2 == 0) else uni
            r += 1
            net = L.actor()
            rooms, solos, extra = [], [], 0
            try:
                if L is solo:
                    solos = await solo_round(wins, net, L.st["robots"])
                    if solos:                                # its network has not changed since those were played
                        solos, waiting = solos + waiting, []
                else:
                    rooms, solos = await room_round(wins, L, solo if a.mode == "both" else L, sizes[L.st["updates"] % len(sizes)])
                    extra = len(solos)
                    if a.mode == "both":
                        solos, waiting = [], waiting + solos
            except SiteBlocked:
                raise
            except Exception as e:
                say({"model": L.name, "error": repr(e)[:300]})
            got = sum(rooms, []) + solos
            if not got:
                await asyncio.sleep(10)
                continue
            # Scores alone and in a room differ. Only with --mode unified does one model play both.
            usual = L.st["usual"], (L.st["usual"] if L is solo else L.st.setdefault("usual_alone", {}))
            each = [(t, i, usual[k]) for k, part in enumerate((sum(rooms, []), solos)) for t, i in part]
            info = ppo(L.net, L.opt, [rescale(t, u, i["robot"]) for t, i, u in each], critic_only=L.st["warm"] > 0,
                       people=pulls[L.name], pull=PULL * 0.5 ** (L.st.get("pulled", 0) / FADE))
            L.st["pulled"] = L.st.get("pulled", 0) + (pulls[L.name] is not None and L.st["warm"] == 0)
            L.st["warm"] = max(0, L.st["warm"] - 1)
            for _, i, u in each:
                remember(u, i["robot"], i["score"])
            L.st["updates"] += 1
            for part in rooms:
                keep(part, kind="training", model=L.name, room=True, update=L.st["updates"])
            keep(solos, kind="training", model=L.name, room=False, update=L.st["updates"])
            L.st["matches"] += len(rooms) + len(solos)
            scores = [i["score"] for _, i in got]
            mean = sum(scores) / len(scores)
            # Robots differ a lot, so "best" goes by a running average rather than one lucky draw.
            L.st["avg"] = mean if "avg" not in L.st else 0.85 * L.st["avg"] + 0.15 * mean
            if L is solo and L.st["updates"] >= 6 and L.st["avg"] > L.st["best"]:
                L.st["best"] = L.st["avg"]
                save(RUNS / f"{L.name}_best.pt", {"net": net.state_dict(), "score": mean})
            L.save()
            row = {"model": L.name, "update": L.st["updates"], "matches": L.st["matches"], "mean": round(mean, 1),
                   "avg": round(L.st["avg"], 1),
                   "scores": [[i["robot"], i["alliance"], i["score"], i["fire_speed"], i["special"]] for _, i in got], "hz": min(i["hz"] for _, i in got), "kept": True, **info}
            if L is uni:
                row["teams"] = " + ".join(["%dv%d" % tuple(sum(i["alliance"] == c for _, i in part) for c in ("blue", "red")) for part in rooms]
                                          + ["solo"] * extra)
            say(row)
