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
from .model import GW, OTHER, STATE, STATS, Policy, real_hopper, suggested, upgrade_ego, upgrade_net, widen_to
from .paths import RUNS
from .robots import BLOCKER, TWO_SIDED, deal, from_stats, pick
from .stats import Tracker, record

HZ = 10.0
GAMMA, LAM = 0.9985, 0.98                                    # a reward 46 seconds away counts half
HOLD, ZONE = 0.15, 0.10                                     # in points; see worth()
MOVE_COST, ROUGH_COST = 1.0, 0.3                            # in points; see unsteady(). Much more for roughness and
                                                            # the shaking of training would make shooting not worth it
WIN_BONUS = 2.0                                             # a fifth of the robot's usual score; see rescale()
ROUNDS = 3                                                  # rounds of matches behind every update: from one, it learned mostly luck
LR, CRITIC_LR, CRITIC_EPOCHS = 1e-4, 5e-4, 15               # the critic's are for a new model, before it changes how it plays
HOLD_ON, FADE = 0.02, 100                                   # pull back towards the driver, halved every FADE updates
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


async def play(win, net, robot, seconds=175.0, greedy=False, mode="singleplayer"):
    """One full match. Returns the trajectory and the final score. Room matches are already started."""
    live.check_mode(mode)
    await (win.start_solo(robot) if mode == "singleplayer" else win.wait_match())
    tr = {k: [] for k in ("ego", "oth", "grid", "act", "logp", "val", "rew")}
    prev, score, oppo, al, t0, ticks = None, 0.0, 0.0, None, time.time(), 0
    shooting, fire_speed, fire_rough, special, presses, intake = False, [], [], live.Special(), 0, live.Intake()
    driver = Driver(robot) if net.follows else None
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
            obs = live.view_to_obs(v, my_id, robot, mine, stowed=intake.inside, advice=driver and driver.advise(v, me))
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


def ppo(net, opt, trs, epochs=4, critic_only=False, hold=0.0):
    """One update. critic_only: learn to predict the rewards, changing nothing about how it plays (only for a new model).
    hold: the pull back towards the driver's suggestion."""
    B = {k: torch.cat([t[k] for t in trs]).to(DEV) for k in ("ego", "oth", "grid", "act", "logp")}
    g = [gae(t) for t in trs]
    adv, ret = torch.cat([a for a, _ in g]).to(DEV), torch.cat([r for _, r in g]).to(DEV)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for group in opt.param_groups:
        group["lr"] = CRITIC_LR if critic_only else LR
    kls, vls = [], []
    for _ in range(CRITIC_EPOCHS if critic_only else epochs):
        for mb in torch.randperm(len(adv), device=DEV).split(1024):
            out, v = net(B["ego"][mb], B["oth"][mb], B["grid"][mb])
            vl = torch.nn.functional.smooth_l1_loss(v, ret[mb])
            kl, loss = 0.0, 0.5 * vl
            if not critic_only:
                ax, bt = net.dist(out, B["ego"][mb])
                lr = net.logp(ax, bt, B["act"][mb]) - B["logp"][mb]
                kl = (lr.exp() - 1 - lr).mean().item()
                pg = -torch.min(lr.exp() * adv[mb], lr.exp().clamp(0.85, 1.15) * adv[mb]).mean()
                ent = ax.entropy().sum(-1).mean() + bt.entropy().sum(-1).mean()
                own = out - net.follows * suggested(B["ego"][mb])
                loss = loss + pg - 0.001 * ent + hold * (own ** 2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            kls.append(kl); vls.append(vl.item())
            if kl > 0.03:
                return {"kl": round(np.mean(kls), 4), "vloss": round(np.mean(vls), 4), "early_stop": True}
    return {"kl": round(float(np.mean(kls)), 4), "vloss": round(float(np.mean(vls)), 4)}


def save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Learner:
    def __init__(self, name):
        self.name, self.path = name, RUNS / f"{name}.pt"
        self.net, self.opt = Policy().to(DEV), None
        # robots: those still to come before any plays again; see deal()
        # usual: each robot's [matches, average score]; warm: updates left that only train the critic
        self.st = {"matches": 0, "updates": 0, "best": -1e9, "usual": {}, "warm": 2, "scheme": SCHEME, "rounds": 0, "robots": []}
        self.opt = torch.optim.Adam(self.net.parameters(), lr=LR, eps=1e-5)
        self.loaded = self.path.exists()
        if self.loaded:
            ck = torch.load(self.path, map_location=DEV, weights_only=True)
            net = upgrade_net(ck["net"])
            self.net.load_state_dict(net)
            self.st.update({"scheme": 1, **ck["state"]})     # a file without "usual" re-learns its critic first
            if self.st["scheme"] != SCHEME:
                self.st["warm"] = 2                          # let the critic learn the new rewards first
            self.st["scheme"] = SCHEME
            if ck.get("opt") and "usual" in ck["state"] and net is ck["net"]:
                self.opt.load_state_dict(ck["opt"])

    def copy(self, base):
        """Start as a specialist: everything the shared model knows, with its own counts."""
        self.net.load_state_dict(base.net.state_dict())
        self.st.update(usual=dict(base.st["usual"]), warm=base.st["warm"])

    def actor(self):
        net = Policy()
        net.load_state_dict({k: v.cpu() for k, v in self.net.state_dict().items()})
        return net.eval()

    def save(self, path=None, **extra):
        save(path or self.path, {"net": self.net.state_dict(), "opt": self.opt.state_dict(), "state": self.st, **extra})


def special_name(robot):
    """File name ending for one robot's own model: "-254", "-2910-V2", or nothing for the shared one."""
    return "-" + robot["label"].replace(" ", "-") if robot else ""


def set_aside():
    """Models from before the driver's suggestions play on as they are, but cannot go on training here: keep them in runs/old.

    Their history goes along, unless models of the new kind are there too. Returns the folder, if any was needed.
    """
    files = [p for p in RUNS.glob("*.pt") if p.name.startswith(("solo", "unified"))]
    old = [p for p in files if "follows" not in torch.load(p, map_location="cpu", weights_only=True)["net"]]
    if not old:
        return None
    if len(old) == len(files):
        old = [p for p in RUNS.glob("*") if p.is_file() and p.name not in ("STOP", "TRAINING")]
    folder = RUNS / "old" / time.strftime("%Y-%m-%d-%H%M%S")
    folder.mkdir(parents=True)
    for p in old:
        p.rename(folder / p.name)
    return folder


def share(first, windows):
    """Split the windows into matches: a room match of `first` robots, then more rooms from what is left (1: a solo match)."""
    sizes = [first]
    while sum(sizes) < windows:
        sizes.append(min(6, windows - sum(sizes)))
    return sizes


async def main(a):
    RUNS.mkdir(exist_ok=True)
    torch.set_num_threads(1)                                 # the small network is fastest this way
    aside = set_aside()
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

    async def solo_round(wins, net, turns):
        return usable(await asyncio.gather(*(
            safe(w, play(w, net, a.robot or deal(turns), a.seconds)) for w in wins)))

    async def room_match(wins, net, turns, opening):
        bots = mirror(len(wins), a.robot or deal(turns))
        async with opening:                                  # one room at a time, to go easy on the site
            code = await wins[0].host_room(bots[0])
            for w, b in zip(wins[1:], bots[1:]):             # one at a time, so teams fill evenly
                await w.join_room(code, b)
            await wins[0].start_room(len(wins))
        return usable(await asyncio.gather(*(
            safe(w, play(w, net, b, a.seconds, mode="private_room")) for w, b in zip(wins, bots))))

    async def room_round(wins, L, single, n):
        """Room matches in every window. Returns (the room matches, the solo matches).

        A window left over, or whose room did not open, plays a solo match as the model `single`.
        """
        net, alone = L.actor(), single.actor()
        rooms, solos, opening, at = [], [], asyncio.Lock(), 0

        async def match(some):
            if len(some) > 1:
                try:
                    rooms.append(await room_match(some, net, L.st["robots"], opening))
                    return
                except SiteBlocked:
                    raise
                except Exception as e:
                    say({"windows": [w.index for w in some], "room": "did not open, so these play solo", "error": repr(e)[:300]})
            solos.extend(await solo_round(some, alone, single.st["robots"]))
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
        solo, uni = (Learner(n + special_name(a.robot)) for n in ("solo", "unified"))
        if aside:
            say({"note": f"the models so far do not use the driver's suggestions, so new ones start; the old ones are in {aside}"})
        for L, kind in ((solo, "solo"), (uni, "unified")):
            if a.robot and kind in kinds and not L.loaded:
                base = Learner(kind)
                if not base.loaded:
                    raise SystemExit(f"There is no {kind} model to specialise yet; train without --robot first.")
                L.copy(base)
                L.loaded = True
                say({"model": L.name, "copied_from": kind})

        sizes = list(range(2, min(a.windows, 6) + 1))
        for L, kind in ((solo, "solo"), (uni, "unified")):
            if kind in kinds and not L.loaded:
                say({"model": L.name, "new": "it starts out playing like the hand-written driver"})
        both, r, turn = a.mode == "both", 0, 0
        waiting = []                                         # solo matches from room rounds, for the solo model's next update
        ended = lambda: (RUNS / "STOP").exists() or all(w.closed for w in wins) or r == a.rounds
        while r != a.rounds:
            if stopping() or not await windows_ready(wins):
                break
            L = solo if a.mode == "solo" or (both and turn % 2 == 0) else uni
            turn += 1
            net, single = L.actor(), solo if both else L     # single: who plays a window left over from a room round
            rooms, solos, teams, hz = [], [], [], []
            if L is solo:                                    # its network has not changed since those were played
                solos, waiting = waiting, []
            for k in range(ROUNDS):
                if k and (ended() or not await windows_ready(wins)):
                    break                                    # learn from the rounds played so far
                r += 1
                some, alone = [], []
                try:
                    if L is solo:
                        alone = await solo_round(wins, net, L.st["robots"])
                    else:
                        some, alone = await room_round(wins, L, single, sizes[L.st["rounds"] % len(sizes)])
                except SiteBlocked:
                    raise
                except Exception as e:
                    say({"model": L.name, "error": repr(e)[:300]})
                L.st["rounds"] += 1
                got = sum(some, []) + alone
                if not got:
                    await asyncio.sleep(10)
                    continue
                for part in some:
                    keep(part, kind="training", model=L.name, room=True, update=L.st["updates"] + 1)
                    teams.append("%dv%d" % tuple(sum(i["alliance"] == c for _, i in part) for c in ("blue", "red")))
                keep(alone, kind="training", model=single.name if L is uni else L.name, room=False, update=(single if L is uni else L).st["updates"] + 1)
                teams += ["solo"] * len(alone)
                hz += [i["hz"] for _, i in got]
                rooms += some
                if L is uni and both:
                    waiting += alone
                else:
                    solos = solos + alone
                print(f"  {L.name}: round {k + 1} of {ROUNDS}, scores " + ", ".join(f"{i['robot']} {i['score']:.0f}" for _, i in got), flush=True)
            got = sum(rooms, []) + solos
            if not got:
                continue
            # Scores alone and in a room differ. Only with --mode unified does one model play both.
            usual = L.st["usual"], (L.st["usual"] if L is solo else L.st.setdefault("usual_alone", {}))
            each = [(t, i, usual[k]) for k, part in enumerate((sum(rooms, []), solos)) for t, i in part]
            for _, i, u in each:                             # first, so that a new model does not start from a guess
                remember(u, i["robot"], i["score"])
            new = L.st["warm"] > 0
            info = await asyncio.to_thread(ppo, L.net, L.opt, [rescale(t, u, i["robot"]) for t, i, u in each], critic_only=new,
                                           hold=HOLD_ON * 0.5 ** (L.st["updates"] / FADE))
            L.st["warm"] = max(0, L.st["warm"] - 1)
            L.st["updates"] += 1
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
                   "scores": [[i["robot"], i["alliance"], i["score"], i["fire_speed"], i["special"]] for _, i in got], "hz": min(hz or [i["hz"] for _, i in got]), "kept": True, **info}
            if L is uni:
                row["teams"] = " + ".join(teams)
            say(row)
