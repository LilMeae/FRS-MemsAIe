"""Play with a hand-written driver alone: no network, no trained model, no PyTorch.

`--model driver` plays the rules in driver.py, the ones whose suggestions the models build on. `--model advanced` plays
those in advanced.py, which training never sees. Models are played by play.py instead.
"""
import asyncio
import contextlib
import ctypes
import math
import sys
import time

import numpy as np
from playwright.async_api import async_playwright

from . import live, thoughts
from .advanced import AdvancedDriver
from .browser import Window
from .driver import Driver
from .paths import RUNS
from .robots import BLOCKER
from .starts import kept_apart
from .stats import HZ, Pace, Tracker, play_row, record, rough, total

DRIVERS = {"driver": Driver, "advanced": AdvancedDriver}
BOARD = {}                                                     # by the game's number of the robot; see AdvancedDriver.tells
RATED, FASTEST = {"advanced"}, 60        # drivers that can decide more than 10 times a second; the game itself moves on 60 times a second
FIRST_WINDOW = 10                       # as in play.py: well clear of the training windows


@contextlib.contextmanager
def punctual(on=True):
    """Windows wakes a program that waits only every 15.6 ms, which is too coarse for more than 30 decisions a second."""
    timer = ctypes.WinDLL("winmm") if on and sys.platform == "win32" else None
    if timer:
        timer.timeBeginPeriod(1)
    try:
        yield
    finally:
        if timer:
            timer.timeEndPeriod(1)


async def drive(win, robot, seconds=175.0, mode="singleplayer", name="driver", hz=HZ, keep_logs=None):
    """One full match. Returns the same summary as train.play(). Room matches are already started.

    hz: decisions a second. Only the advanced driver can decide more than 10 times: see advanced.py. The key presses and the
    statistics go by a beat of a tenth of a second at any rate, so that they mean the same.
    keep_logs: what the advanced driver thinks is written to a log for `frs-ai watch`, and this many of them are kept; 0: no log."""
    live.check_mode(mode)
    fast, sending = hz != HZ, None
    if fast and not (name in RATED and HZ <= hz <= FASTEST):
        raise ValueError(f"the {name} driver cannot decide {hz} times a second")
    if name in RATED:                                          # straight ahead, with the intake out
        win.ready = live.action_to_input([1.0, 0.0, 0.0, 1.0])
    await (win.start_solo(robot) if mode == "singleplayer" else win.wait_match())
    driver, special, intake, seen, pace = DRIVERS[name](robot), live.Special(), live.Intake(), Tracker(), Pace(hz)
    if getattr(driver, "board", 0) is None:                    # our robots in one room tell each other where they are going
        driver.board = BOARD
    now, beat, since, pressed = time.perf_counter(), 1, 0.0, None      # beat: a tenth of a second is over; since: seconds since the last one; pressed: when the special was
    keep_logs = thoughts.KEEP if keep_logs is None else keep_logs
    log, result = thoughts.Log(robot, mode, hz, keep_logs) if keep_logs and isinstance(driver, AdvancedDriver) else None, None
    score, oppo, al, my_id, before = 0.0, 0.0, None, None, None
    shooting, fire_speed, fire_rough, presses, ticks, t0 = False, [], [], 0, 0, time.time()
    try:
        with punctual(fast):
            while time.time() - t0 < seconds:
                asked = time.perf_counter()
                v = await win.state()
                read = time.perf_counter()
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
                if fast:
                    before_, now = now, time.perf_counter()
                    step = min(0.1, now - before_)               # what it really took since the last decision
                    since += step
                    beat = int(since > 0.099)
                    since = min(0.1, since - 0.1 * beat)
                    driver.t = 10 * step
                special.see(v, my_id, beat)                      # also notes the real hopper size, which the driver needs
                if beat:
                    seen.update(v)
                score = max(score, total(v, al))
                oppo = max(oppo, total(v, "red" if al == "blue" else "blue"))
                vel = me["vel"][0], me["vel"][2]
                if shooting and beat:
                    fire_speed.append(math.hypot(*vel))
                    fire_rough.append(rough(before, vel))
                before = vel if beat or before is None else before

                begun = time.perf_counter()
                a = driver.advise(v, me)
                thought = time.perf_counter() - begun
                depth = live.S.HALF_X - abs(me["pos"][0]) if (me["pos"][0] < 0) == (al == "blue") else 99
                shooting = a[4] > 0.5 and (me["hopperFuel"] or 0) > 0 and depth < live.S.ZONE_DEPTH
                down = a[7] > 0.5
                if fast:                                     # held until the game has seen it for a tenth of a second: it can stall for longer
                    if down and not pressed:
                        pressed = v["clock"], now
                    down = bool(pressed) and abs(v["clock"] - pressed[0]) < 0.08 and now - pressed[1] < 0.5
                    pressed = pressed if down else None
                presses += down and not special.held
                special.press(down)
                raising = robot["label"] in BLOCKER and special.on and special.wait == special.LAG
                # No hand-written driver may climb. Only the advanced one uses the "Hood up" key.
                inp = {**live.action_to_input(a), "block": down, "climb": False, "hood": bool(getattr(driver, "hood", False))}
                sent = intake.apply(inp, raising, beat)
                if fast:                                     # no need to wait until the page says it has it
                    if sending:
                        await sending
                    sending = asyncio.ensure_future(win.send(sent, mode))
                else:
                    await win.send(sent, mode)
                if log:
                    try:
                        log.add(v, me, driver, sent, (1000 * (read - asked), 1000 * thought))
                    except Exception as e:                       # a mistake in the log must not end a match
                        print(f"No log of this match any more: {type(e).__name__}: {e}", flush=True)
                        log.close()
                        log = None
                ticks += 1
                await pace.wait()
            result = {"score": score, "opp": oppo, "alliance": al, "robot": robot["label"], "special": presses, "stow": intake.presses,
                      "fire_rough": round(float(np.mean(fire_rough)), 3) if fire_rough else None,
                      "fire_speed": round(float(np.mean(fire_speed)), 2) if fire_speed else None,
                      "steps": ticks, "hz": round(ticks / max(1e-3, time.time() - t0), 1), "stats": seen.result(my_id, al) if al else {}}
    finally:
        if sending:
            await asyncio.wait([sending])                    # or it would press the keys again after they are let go
        await win.release()
        if log:
            await asyncio.to_thread(log.close, result)
    return result


def keep(i, name, room):
    record(RUNS / "matches.jsonl", play_row(i, name, room))


async def solo(robot, seconds, name="driver", hz=HZ, keep_logs=None):
    async with async_playwright() as pw:
        w = await Window(pw, FIRST_WINDOW, every_frame=hz > HZ).connect()
        print(f"The hand-written driver ({name}) is playing {robot['label']} in singleplayer", flush=True)
        info = await drive(w, robot, seconds, name=name, hz=hz, keep_logs=keep_logs)
    keep(info, name, False)
    print(f"{robot['label']} scored {info['score']:.0f} ({info['hz']} decisions a second)")


async def join(code, robots, wait, name="driver", hz=HZ, keep_logs=None):
    async with async_playwright() as pw:
        wins = [await Window(pw, FIRST_WINDOW + i, every_frame=hz > HZ).connect() for i in range(len(robots))]
        for w, r in zip(wins, robots):
            await w.join_room(code, r)
            print(f"{r['label']} joined {code} and is ready (hand-written driver: {name})", flush=True)
        print("Start the match whenever you like.", flush=True)

        for w in wins if name in RATED else ():
            w.ready = live.action_to_input([1.0, 0.0, 0.0, 1.0])
        async with (kept_apart(wins) if name == "advanced" else contextlib.nullcontext()):
            await asyncio.gather(*(w.wait_match(wait) for w in wins))

        async def one(w, r):
            return await drive(w, r, mode="private_room", name=name, hz=hz, keep_logs=keep_logs)
        for i in await asyncio.gather(*(one(w, r) for w, r in zip(wins, robots))):
            keep(i, name, True)
            print(f"{i['robot']} ({i['alliance']}): {i['score']:.0f} for, {i['opp']:.0f} against")
