"""Train on real frsim.com matches: several Chrome windows play, then the network updates.

Two models, trained in turn:  solo = one robot, best score;  unified = any mix of teammates
and opponents, all driven by the same network in a private room.  Started by `frs-ai train`.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from playwright.async_api import async_playwright

from . import live
from .browser import SiteBlocked, Window
from .driver import Driver
from .model import EGO, Policy
from .paths import RUNS
from .robots import pick

HZ = 10.0
GAMMA, LAM = 0.997, 0.95
HOLD, MOVE_COST, OPP_COST = 0.15, 1.0, 0.5                  # in points; see reward()
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def total(view, al):
    return float((view["score"].get(al) or {}).get("total") or 0)


def reward(prev, cur, robot, shooting):
    """prev/cur: (own points, opponent points, fuel held, speed). In tenths of a point.

    Each point the opponents score costs OPP_COST, so stopping two is worth making one.
    Shooting while driving costs up to MOVE_COST points a tick at full speed, scaled by how badly
    this robot shoots on the move: nothing at 100%, the full amount at 0%, and zero when stopped.
    """
    margin = (cur[0] - prev[0]) - OPP_COST * (cur[1] - prev[1])
    held = HOLD * (cur[2] - prev[2])                         # repaid when the fuel leaves, so not farmable
    move = MOVE_COST * (1 - robot["shoot_on_move"]) * min(1.0, cur[3] / robot["speed"]) if shooting else 0.0
    return 0.1 * (margin + held - move)


def mirror(n):
    """Bot-vs-bot matches are mirrors: one random robot, driven by everyone in the match."""
    return [pick()] * n


async def play(win, net, robot, seconds=175.0, driver=None, greedy=False, mode="singleplayer"):
    """One full match. Returns the trajectory and the final score. Room matches are already started."""
    live.check_mode(mode)
    await (win.start_solo(robot) if mode == "singleplayer" else win.wait_match())
    tr = {k: [] for k in ("ego", "oth", "grid", "act", "logp", "val", "rew")}
    prev, score, oppo, al, t0, ticks = None, 0.0, 0.0, None, time.time(), 0
    shooting, fire_speed, special, presses = False, [], live.Special(), 0
    try:
        while time.time() - t0 < seconds:
            tick = time.time()
            v = await win.state()
            if not v or v["phase"] not in live.S.PHASE_ID:
                if prev is not None:
                    break                                    # match over
                await asyncio.sleep(0.05)
                continue
            me = next((r for r in v["robots"] if r["local"] or r["id"] == v["localId"]), None)
            if me is None:
                break
            if me["team"] != robot["team"]:
                raise RuntimeError(f"playing {me['team']}, expected {robot['label']}")
            obs = live.view_to_obs(v, me["id"], robot, special.read(me))
            al = me["alliance"]
            sc, op = total(v, al), total(v, "red" if al == "blue" else "blue")
            hop = me["hopperFuel"] or 0
            cur = (sc, op, hop, math.hypot(me["vel"][0], me["vel"][2]))
            if prev is not None:                             # reward for the previous action
                tr["rew"].append(reward(prev, cur, robot, shooting))
                if shooting:
                    fire_speed.append(cur[3])
            prev, score, oppo = cur, max(score, sc), max(oppo, op)
            with torch.no_grad():
                a, lp, val = net.act(*obs, greedy=greedy)
            if driver is not None:
                a, lp = torch.tensor([driver.act(v, me)], dtype=torch.float32), torch.zeros(1)
            for k, o in zip(("ego", "oth", "grid"), obs):
                tr[k].append(o[0])
            tr["act"].append(a[0]); tr["logp"].append((lp if lp is not None else torch.zeros(1))[0]); tr["val"].append(val[0])
            depth = live.S.HALF_X - abs(me["pos"][0]) if (me["pos"][0] < 0) == (al == "blue") else 99
            shooting = float(a[0, 4]) > 0.5 and hop > 0 and depth < live.S.ZONE_DEPTH
            down = float(a[0, 7]) > 0.5
            presses += down and not special.held
            special.press(down)
            await win.send(live.action_to_input(a[0].tolist()), mode)
            ticks += 1
            await asyncio.sleep(max(0.0, 1 / HZ - (time.time() - tick)))
    finally:
        await win.release()
    if len(tr["rew"]) < len(tr["act"]):
        tr["rew"].append(0.0)
    tr = {k: torch.stack([torch.as_tensor(x) for x in xs]) for k, xs in tr.items() if xs}
    return tr, {"score": score, "opp": oppo, "alliance": al, "robot": robot["label"], "special": presses,
                "fire_speed": round(float(np.mean(fire_speed)), 2) if fire_speed else None, "steps": ticks, "hz": round(ticks / max(1e-3, time.time() - t0), 1)}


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


def widen(d):
    """Older recordings lack newer inputs/buttons (special): those were simply off."""
    for k, n in (("ego", EGO), ("act", live.S.ACT_DIM)):
        d[k] = torch.nn.functional.pad(d[k], (0, n - d[k].shape[1]))
    return d


def recordings(path):
    return [widen(d) for d in torch.load(path, weights_only=True)] if path.exists() else []


def imitate(net, demos, epochs=30):
    """Copy the driver's choices, and teach the critic what they led to."""
    D = {k: torch.cat([d[k] for d in demos]).to(DEV) for k in ("ego", "oth", "grid", "act")}
    R = torch.cat([returns(d) for d in demos]).to(DEV)
    n = len(R)
    order = torch.randperm(n, device=DEV)
    test, train = order[:n // 10], order[n // 10:]
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def loss(i):
        out, v = net(D["ego"][i], D["oth"][i], D["grid"][i])
        return ((torch.tanh(out[:, :3]) - D["act"][i, :3]) ** 2).mean() + bce(out[:, 3:], D["act"][i, 3:]) \
            + 0.1 * torch.nn.functional.smooth_l1_loss(v, R[i])
    for _ in range(epochs):
        for mb in train[torch.randperm(len(train), device=DEV)].split(512):
            opt.zero_grad(); loss(mb).backward(); opt.step()
    with torch.no_grad():
        # The driver never uses the special, so give it a small chance (about 1% a tick) to be tried.
        net.pi.weight[7].zero_()
        net.pi.bias[7] = -4.6
        net.log_std.fill_(-1.2)                              # explore gently around what it copied
        return {"samples": n, "train_loss": round(loss(train[:4096]).item(), 4), "test_loss": round(loss(test).item(), 4)}


def ppo(net, opt, trs, epochs=6, critic_only=False):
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
        self.st = {"matches": 0, "updates": 0, "best": -1e9}
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-4, eps=1e-5)
        self.loaded = self.path.exists() and not fresh
        if self.loaded:
            ck = torch.load(self.path, map_location=DEV, weights_only=True)
            self.net.load_state_dict(ck["net"]); self.st = ck["state"]
            if ck.get("opt"):
                self.opt.load_state_dict(ck["opt"])

    def actor(self):
        net = Policy()
        net.load_state_dict({k: v.cpu() for k, v in self.net.state_dict().items()})
        return net.eval()

    def save(self, path=None, **extra):
        save(path or self.path, {"net": self.net.state_dict(), "opt": self.opt.state_dict(), "state": self.st, **extra})


async def main(a):
    RUNS.mkdir(exist_ok=True)
    torch.set_num_threads(1)                                 # the small network is fastest this way
    log = open(RUNS / "log.jsonl", "a", buffering=1)

    def say(row):
        row = {"time": time.strftime("%H:%M:%S"), **row}
        log.write(json.dumps(row) + "\n"); print(json.dumps(row), flush=True)

    async def safe(w, coro):                                 # one bad page must not stop the others
        try:
            return await coro
        except SiteBlocked:
            raise                                            # but a block page stops everything
        except Exception as e:
            say({"window": w.index, "error": repr(e)[:300]})

    usable = lambda rs: [r for r in rs if r and len(r[0].get("rew", [])) > 100]

    async def solo_round(wins, net, driver=lambda: None):
        return usable(await asyncio.gather(*(
            safe(w, play(w, net, pick(), a.seconds, driver())) for w in wins)))

    async def room_round(wins, net, n, driver=lambda: None):
        bots = mirror(n)
        code = await wins[0].host_room(bots[0])
        for w, b in zip(wins[1:n], bots[1:]):                # one at a time, so teams fill evenly
            await w.join_room(code, b)
        await wins[0].start_room(n)
        return usable(await asyncio.gather(*(
            safe(w, play(w, net, b, a.seconds, driver(), mode="private_room")) for w, b in zip(wins, bots))))

    async with async_playwright() as pw:
        wins = [await Window(pw, i).connect() for i in range(a.windows)]
        say({"window_gpus": [w.gpu for w in wins]})
        solo, uni = (Learner(n, a.imitate or bool(a.demos)) for n in ("solo", "unified"))

        sizes = list(range(2, min(a.windows, 6) + 1))
        # Each new model first copies the driver. The unified one must also see it play among other
        # robots: shown solo matches only, it froze when anyone else was on the field.
        solo_demos, room_demos = [recordings(RUNS / f) for f in ("demos.pt", "room_demos.pt")]
        for L, saved, file in ((solo, solo_demos, "demos.pt"), (uni, room_demos, "room_demos.pt")):
            if a.mode not in ("both", L.name) or L.loaded:
                continue
            n = a.demos if a.demos is not None else 0 if saved else 3
            for k in range(n):
                got = await (solo_round(wins, L.actor(), Driver) if L is solo else
                             room_round(wins, L.actor(), sizes[-1 - k % len(sizes)], Driver))
                saved += [t for t, _ in got]
                say({"model": L.name, "demo_scores": [[i["robot"], i["alliance"], i["score"]] for _, i in got], "hz": [i["hz"] for _, i in got]})
                save(RUNS / file, saved)
            say({"model": L.name, "imitation": imitate(L.net, saved if L is solo else solo_demos + saved)})
            L.save()

        r = 0
        while not (RUNS / "STOP").exists() and (a.rounds < 0 or r < a.rounds):
            L = solo if a.mode == "solo" or (a.mode == "both" and r % 2 == 0) else uni
            r += 1
            net = L.actor()
            try:
                got = await (solo_round(wins, net) if L is solo else
                             room_round(wins, net, sizes[L.st["updates"] % len(sizes)]))
            except SiteBlocked:
                raise
            except Exception as e:
                say({"model": L.name, "error": repr(e)[:300]})
                got = []
            if not got:
                await asyncio.sleep(10)
                continue
            info = ppo(L.net, L.opt, [t for t, _ in got], critic_only=L.st["updates"] < 2)
            L.st["updates"] += 1
            L.st["matches"] += len(got) if L is solo else 1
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
                   "scores": [[i["robot"], i["alliance"], i["score"], i["fire_speed"], i["special"]] for _, i in got], "hz": min(i["hz"] for _, i in got), **info}
            if L is uni:
                row["teams"] = "%dv%d" % tuple(sum(i["alliance"] == c for _, i in got) for c in ("blue", "red"))
            say(row)
