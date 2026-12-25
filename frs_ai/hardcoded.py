"""Play with a hand-written driver alone: no network, no trained model, no PyTorch.

`--model driver` plays the rules in driver.py, the ones whose suggestions the models build on. `--model advanced` plays
those in advanced.py, which training never sees. Models are played by play.py instead.
"""
import asyncio
import math
import time

import numpy as np
from playwright.async_api import async_playwright

from . import live
from .advanced import AdvancedDriver
from .browser import Window
from .driver import Driver
from .paths import RUNS
from .robots import BLOCKER
from .stats import Pace, Tracker, play_row, record, rough, total

DRIVERS = {"driver": Driver, "advanced": AdvancedDriver}
FIRST_WINDOW = 10                       # as in play.py: well clear of the training windows


async def drive(win, robot, seconds=175.0, mode="singleplayer", name="driver"):
    """One full match. Returns the same summary as train.play(). Room matches are already started."""
    live.check_mode(mode)
    await (win.start_solo(robot) if mode == "singleplayer" else win.wait_match())
    driver, special, intake, seen, pace = DRIVERS[name](robot), live.Special(), live.Intake(), Tracker(), Pace()
    score, oppo, al, my_id, before = 0.0, 0.0, None, None, None
    shooting, fire_speed, fire_rough, presses, ticks, t0 = False, [], [], 0, 0, time.time()
    try:
        while time.time() - t0 < seconds:
            v = await win.state()
            if not v or v["phase"] not in live.S.PHASE_ID:
                if before is not None:                       # the match is over
                    break
                await asyncio.sleep(0.05)
                continue
            me = next((r for r in v["robots"] if r["local"] or r["id"] == v["localId"]), None)
            if me is None:
                break
            if me["team"] != robot["team"]:
                raise RuntimeError(f"playing {me['team']}, expected {robot['label']}")
            my_id, al = me["id"], me["alliance"]
            special.see(v, my_id)                            # also notes the real hopper size, which the driver needs
            seen.update(v)
            score = max(score, total(v, al))
            oppo = max(oppo, total(v, "red" if al == "blue" else "blue"))
            vel = me["vel"][0], me["vel"][2]
            if shooting:
                fire_speed.append(math.hypot(*vel))
                fire_rough.append(rough(before, vel))
            before = vel

            a = driver.advise(v, me)
            depth = live.S.HALF_X - abs(me["pos"][0]) if (me["pos"][0] < 0) == (al == "blue") else 99
            shooting = a[4] > 0.5 and (me["hopperFuel"] or 0) > 0 and depth < live.S.ZONE_DEPTH
            down = a[7] > 0.5
            presses += down and not special.held
            special.press(down)
            raising = robot["label"] in BLOCKER and special.on and special.wait == special.LAG
            # No hand-written driver may climb. Only the advanced one uses the "Hood up" key.
            inp = {**live.action_to_input(a), "climb": False, "hood": bool(getattr(driver, "hood", False))}
            await win.send(intake.apply(inp, raising), mode)
            ticks += 1
            await pace.wait()
    finally:
        await win.release()
    return {"score": score, "opp": oppo, "alliance": al, "robot": robot["label"], "special": presses, "stow": intake.presses,
            "fire_rough": round(float(np.mean(fire_rough)), 3) if fire_rough else None,
            "fire_speed": round(float(np.mean(fire_speed)), 2) if fire_speed else None,
            "steps": ticks, "hz": round(ticks / max(1e-3, time.time() - t0), 1), "stats": seen.result(my_id, al) if al else {}}


def keep(i, name, room):
    record(RUNS / "matches.jsonl", play_row(i, name, room))


async def solo(robot, seconds, name="driver"):
    async with async_playwright() as pw:
        w = await Window(pw, FIRST_WINDOW).connect()
        print(f"The hand-written driver ({name}) is playing {robot['label']} in singleplayer", flush=True)
        info = await drive(w, robot, seconds, name=name)
    keep(info, name, False)
    print(f"{robot['label']} scored {info['score']:.0f} ({info['hz']} decisions a second)")


async def join(code, robots, wait, name="driver"):
    async with async_playwright() as pw:
        wins = [await Window(pw, FIRST_WINDOW + i).connect() for i in range(len(robots))]
        for w, r in zip(wins, robots):
            await w.join_room(code, r)
            print(f"{r['label']} joined {code} and is ready (hand-written driver: {name})", flush=True)
        print("Start the match whenever you like.", flush=True)

        async def one(w, r):
            await w.wait_match(wait)
            return await drive(w, r, mode="private_room", name=name)
        for i in await asyncio.gather(*(one(w, r) for w, r in zip(wins, robots))):
            keep(i, name, True)
            print(f"{i['robot']} ({i['alliance']}): {i['score']:.0f} for, {i['opp']:.0f} against")
