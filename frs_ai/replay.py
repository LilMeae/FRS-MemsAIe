"""Read the replay files that frsim.com saves (.frcreplay): the whole match, 30 frames a second.

A file is "RBRP", a version byte, the length of a JSON header, the header, then the frames. The
header holds the robots, and every change of phase, score and hubs. Each frame gives the time, the
robots as one list of whole numbers, and the balls. Every 40th frame is complete; the others only
list what changed since the frame before.
The file does not hold the drivers' controls.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

FPS = 30
MARK, VERSION = b"RBRP", 2
FULL, CHANGES = 3, 4
POS, TURN, VEL = 2000.0, 32767.0, 1000.0                    # file units per metre, per quaternion part, per m/s
ARMS = {29101: (94, 129), 5000: (115, 157)}                 # moving parts: tilt of the left and the right intake
ROBOT = 15                                                  # numbers per robot before its moving parts


class BadReplay(ValueError):
    pass


def read(path):
    """The header and the raw frames."""
    b = Path(path).read_bytes()
    if b[:4] != MARK:
        raise BadReplay("not a frsim replay file")
    if b[4] != VERSION:
        raise BadReplay(f"replay version {b[4]}; only version {VERSION} is understood")
    try:
        n, = struct.unpack_from("<I", b, 5)
        head, at = json.loads(b[9:9 + n]), 9 + n
        count, = struct.unpack_from("<I", b, at)
        at, frames = at + 4, []
        for _ in range(count):
            n, = struct.unpack_from("<I", b, at)
            frames.append(b[at + 4:at + 4 + n])
            at += 4 + n
    except (struct.error, ValueError) as e:
        raise BadReplay(f"damaged file: {e}") from None
    if at != len(b):
        raise BadReplay("damaged file: it does not end where it should")
    return head, frames


def decode(frames):
    """Yield (clock, robot numbers, ball places in file units, ball where-codes) for every frame.

    The arrays are reused between frames: copy what you keep.
    """
    nums = balls = where = None
    for i, f in enumerate(frames):
        kind, = struct.unpack_from("<H", f, 0)
        clock, = struct.unpack_from("<f", f, 8)
        if kind == FULL:
            n, = struct.unpack_from("<H", f, 24)
            nums, at = np.frombuffer(f, "<i2", n, 26).copy(), 26 + 2 * n
            n, = struct.unpack_from("<H", f, at)
            rec = np.frombuffer(f, np.dtype([("id", "<u2"), ("pos", "<i2", 3), ("turn", "i1", 4)]), n, at + 2)
            balls, where = rec["pos"].astype(np.int32), (rec["id"] >> 12).astype(np.int8)
        elif kind == CHANGES and nums is not None:
            runs, = struct.unpack_from("<H", f, 20)
            at, k = 22, 0
            for _ in range(runs):
                k, n = k + f[at], f[at + 1]
                nums[k:k + n] = np.frombuffer(f, "<i2", n, at + 2)
                k, at = k + n, at + 2 + 2 * n
            for size, whole in ((12, True), (9, False), (10, True), (7, False)):
                n, = struct.unpack_from("<H", f, at)
                at += 2
                if n:
                    rec = np.frombuffer(f, np.dtype({"names": ["id", "pos"], "formats": ["<u2", ("<i2" if whole else "i1", 3)],
                                                     "offsets": [0, 2], "itemsize": size}), n, at)
                    j = rec["id"] & 0xFFF
                    balls[j] = rec["pos"] + (0 if whole else balls[j])
                    where[j] = rec["id"] >> 12
                    at += size * n
            if at != len(f):
                raise BadReplay(f"frame {i} has an unknown layout")
        else:
            raise BadReplay(f"frame {i} is of an unknown kind ({kind})")
        yield clock, nums, balls, where


# What the drivers pressed is worked out from the motion. The numbers below were measured in matches
# with known inputs: the direction comes back exactly, the strength of a push only roughly.
LAG, GAIN, REACH = 2, 0.10, 0.7       # frames from stick to motion; seconds of acceleration to add; part of top speed a full stick gives while intaking
BRIDGE, BEFORE = 20, 9                # frames: shorter pauses in shooting are one press; the press comes this long before the first ball


def controls(pos, vel, yaw, firing, towers, top, side):
    """The inputs behind one robot's motion, one row per frame, in the network's own order.

    pos, vel: (frames, 2) on the field; side: +1 for blue, -1 for red. Three buttons do
    not show in a replay: intake is taken as always held, outtake and the special as never pressed.
    (Balls also spill out by themselves, so losing some does not mean outtake.)
    """
    n = len(pos)
    ahead = lambda a: np.concatenate([a[LAG:], np.repeat(a[-1:], min(LAG, n), 0)])[:n]
    smooth = np.stack([np.convolve(np.pad(vel[:, j], 1, "edge"), np.ones(3) / 3, "valid") for j in (0, 1)], 1)
    push = side * (ahead(vel) + GAIN * ahead(np.gradient(smooth, 1 / FPS, axis=0))) / (REACH * top)
    push /= np.maximum(1, np.linalg.norm(push, axis=1, keepdims=True))
    spin = ahead(np.gradient(np.unwrap(yaw), 1 / FPS))
    spin = np.clip(-spin / np.clip(np.percentile(np.abs(spin), 99), 4.0, 5.2), -1, 1)

    score = firing.copy()
    on = np.flatnonzero(firing)
    for a, b in zip(on[:-1], on[1:]):
        if b - a <= BRIDGE:
            score[a:b] = True
    for a in np.flatnonzero(np.diff(score.astype(int), prepend=0) == 1):
        score[max(0, a - BEFORE):a] = True

    climb = np.zeros(n, bool)
    for i in np.flatnonzero(np.diff(towers, prepend=towers[0]) > 0):
        climb[max(0, i - 3 * FPS):i + 1] = True
    act = np.zeros((n, 8), np.float32)
    act[:, :2], act[:, 2], act[:, 3], act[:, 4], act[:, 5], act[:, 6] = push, spin, True, score, False, climb
    return act


def views(path, every=3):
    """A whole replay as live-looking views, FPS/every a second, with every robot's inputs.

    Returns (views, {robot id: inputs}, the header's list of robots). Driver names stay in the header.
    """
    from .robots import ALL
    head, frames = read(path)
    robots = head["start"]["robots"]
    at = np.cumsum([0] + [ROBOT + r["partsLen"] + r["netLen"] for r in robots])
    metas, m, info, out, rows, arms = head["metas"], -1, {}, [], [], []
    for i, (clock, nums, balls, where) in enumerate(decode(frames)):
        while m + 1 < len(metas) and metas[m + 1][0] <= i:
            m += 1
            info = metas[m][1]
        now = np.stack([nums[a:a + ROBOT] for a in at[:-1]])
        rows.append(now)
        if i % every == 0:
            arms.append([[nums[a + ROBOT + j] / TURN for j in ARMS[r["team"]]] if r["team"] in ARMS else None
                         for a, r in zip(at, robots)])
            out.append((i, {"phase": info["phase"], "clock": clock, "score": info["score"], "hubs": info["hubs"], "drivers": info["drivers"],
                            "fuel": {"count": len(where), "pos": balls.reshape(-1) / POS, "where": where.copy()}}))
    rows = np.stack(rows).astype(float)                      # frames, robots, numbers
    tower = {al: np.zeros(len(rows)) for al in ("blue", "red")}
    for (i, info), (j, _) in zip(metas, metas[1:] + [[len(rows), None]]):
        for al in tower:
            s = info["score"][al]
            tower[al][i:j] = (s.get("towerAuto") or 0) + (s.get("towerTele") or 0)
    tops, acts = {r["team"]: r["speed"] for r in ALL}, {}
    for k, r in enumerate(robots):
        a, q = rows[:, k], rows[:, k, 3:7]
        yaw = np.arctan2(2 * (q[:, 3] * q[:, 1] + q[:, 0] * q[:, 2]), TURN ** 2 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
        # Tower points belong to the alliance, so credit the climb to whoever is off the ground.
        high = a[:, 1] / POS > 0.1
        climbed = np.where(high, tower[r["alliance"]], 0) if len(robots) > 1 else tower[r["alliance"]]
        acts[r["id"]] = controls(a[:, [0, 2]] / POS, a[:, [7, 9]] / VEL, yaw, (a[:, 11].astype(int) & 1) > 0,
                                 climbed, tops.get(r["team"], 4.4), 1 if r["alliance"] == "blue" else -1)
    done = []
    for (i, v), tilt in zip(out, arms):
        v["localId"], v["robots"] = None, []
        for k, r in enumerate(robots):
            a, act = rows[i, k], acts[r["id"]][i]
            one = {"id": r["id"], "team": r["team"], "alliance": r["alliance"], "local": False, "pos": (a[:3] / POS).tolist(),
                   "quat": (a[3:7] / TURN).tolist(), "vel": (a[7:10] / VEL).tolist(), "rpm": a[12], "hopperFuel": int(a[13]),
                   "hopperCapacity": int(a[14]) or 47, "firing": bool(int(a[11]) & 1), "blocker": None, "arms": tilt[k]}
            one["state"] = state(one, act)
            v["robots"].append(one)
        done.append(v)
    acts = {i: a[::every] for i, a in acts.items()}
    for k, r in enumerate(robots):                           # a change of intake shows the special being pressed just before
        tilt = [t[k] for t in arms]
        if tilt and tilt[0]:
            right, on = [], False
            for a, b in tilt:
                on = abs(b) > abs(a) if abs(abs(a) - abs(b)) > 0.1 else on
                right.append(on)
            for i in range(1, len(right)):
                if right[i] != right[i - 1]:
                    acts[r["id"]][i - 1, 7] = 1.0
    return done, acts, robots


def state(r, act):
    """Replays leave out what each robot was doing; name it the way the live game does."""
    from .stats import in_own_zone
    if r["firing"]:
        return "SHOOTING" if in_own_zone(r) else "PASSING"
    return "CLIMBING" if act[6] else "AIMING" if act[4] and r["hopperFuel"] else "INTAKING"
