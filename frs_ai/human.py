"""Matches by people as demonstrations: replay files, and matches recorded while somebody plays.

Each becomes one file per robot in replays/ready, in the same form as the AI's own recordings.
Driver names are never stored in them.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time

import torch

from . import live, replay
from .driver import Driver
from .paths import REPLAYS
from .robots import ALL, BANNED
from .train import Pace, outcome, reward, save, tells_side, total, widen

IDLE = 0.5                                                  # skip a match when the robot did nothing for this much of it
SHORTEST = 600                                              # decisions (a minute); shorter matches teach bad endings
BY_TEAM = {r["team"]: r for r in ALL}
WINDOW = 9                                                  # clear of training (0-5) and play (10 up)


def demonstration(steps, my_id):
    """steps: [(view, inputs)] of one match. The same record the AI makes of its own matches."""
    tr = {k: [] for k in ("ego", "oth", "grid", "act", "rew")}
    prev, shooting, special, robot, al = None, False, live.Special(), None, None
    intake, driver = live.Intake(), None
    for v, act in steps:
        if v["phase"] not in live.S.PHASE_ID:
            continue
        me = next((r for r in v["robots"] if r["id"] == my_id), None)
        if me is None:
            break
        robot, al = BY_TEAM[me["team"]], me["alliance"]
        if driver is None:
            driver = Driver(robot)
            driver.noting = True                             # somebody else drives, so its own escapes are no use
        mine = special.see(v, my_id)
        for k, o in zip(("ego", "oth", "grid"), live.view_to_obs(v, my_id, robot, mine, stowed=intake.inside, advice=driver.advise(v, me))):
            tr[k].append(o[0])
        hop = me["hopperFuel"] or 0
        cur = (total(v, al), total(v, "red" if al == "blue" else "blue"), hop, (me["vel"][0], me["vel"][2]))
        if prev is not None:
            tr["rew"].append(reward(prev, cur, robot, shooting))
        prev = cur
        tr["act"].append(torch.tensor(act, dtype=torch.float32))
        depth = live.S.HALF_X - abs(me["pos"][0]) if (me["pos"][0] < 0) == (al == "blue") else 99
        shooting = act[4] > 0.5 and hop > 0 and depth < live.S.ZONE_DEPTH
        special.press(act[7] > 0.5)
        intake.see(len(act) > live.S.STOW and act[live.S.STOW] > 0.5, act[3] > 0.5)
    if not tr["act"]:
        return None
    tr["rew"].append(0.0)
    tr = {k: torch.stack([torch.as_tensor(x) for x in xs]).float() if k != "grid" else torch.stack(xs) for k, xs in tr.items()}
    last = steps[-1][0]                                      # the view after the match holds the final score
    ours, theirs = max(prev[0], total(last, al)), max(prev[1], total(last, "red" if al == "blue" else "blue"))
    foes = any(r["alliance"] != al for r in last["robots"])
    over = last["phase"] not in live.S.PHASE_ID
    tr["score"], tr["win"] = torch.tensor(float(ours)), torch.tensor(outcome(ours, theirs) if foes and over else 0.0)
    tr["sides"] = torch.tensor(True)                         # see train.tells_side()
    tr["points_only"] = torch.tensor(True)                   # see train.shaped()
    tr["room"] = torch.tensor(len(last["robots"]) > 1)
    return tr


def idle(tr):
    """The part of a match in which the robot neither drove, turned nor shot."""
    a = tr["act"]
    return float(((a[:, :2].norm(dim=1) < 0.1) & (a[:, 2].abs() < 0.1) & (a[:, 4:].sum(1) == 0)).float().mean())


def keep(tr, name):
    folder = REPLAYS / "ready"
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / f"{name}.pt", tr)


def convert(path, drivers=None):
    """Turn a replay into demonstrations, one per robot. Returns what was done with each robot."""
    name = hashlib.sha256(path.read_bytes()).hexdigest()[:12]   # the same match under another file name is the same
    vs, acts, robots = replay.views(path)
    blue = sum(r["alliance"] == "blue" for r in robots)
    out = []
    for k, r in enumerate(robots):
        known = BY_TEAM.get(r["team"])
        row = {"robot": known["label"] if known else str(r["team"]), "driver": r["name"], "alliance": r["alliance"],
               "teams": f"{blue}v{len(robots) - blue}" if len(robots) > 1 else "solo"}
        out.append(row)
        if not known or known["label"] in BANNED:
            row["skipped"] = "excluded robot" if known else "unknown robot"
        elif drivers and r["name"].lower() not in drivers:
            row["skipped"] = "driver not chosen"
        else:
            tr = demonstration(list(zip(vs, acts[r["id"]])), r["id"])
            if tr is None or len(tr["act"]) < SHORTEST:
                row["skipped"] = "shorter than a minute"
            elif idle(tr) > IDLE:
                row["skipped"] = f"idle for {idle(tr):.0%} of the match"
            else:
                keep(tr, f"{name}-{k}")
                own = next(d for d in vs[-1]["drivers"] if d["robot"] == r["id"])
                row.update(score=int(tr["score"]), scored=own["fuel"], passed=own["fed"], decisions=len(tr["act"]))
    return out


def load(room=None, label=None):
    """Every match by people, but for excluded robots. room: only room matches (True) or solo (False); label: only this robot."""
    from .train import recorded
    out = []
    for p in sorted((REPLAYS / "ready").glob("*.pt")):
        tr = widen(torch.load(p, weights_only=True))
        if recorded(tr)[0] not in BANNED and tells_side(tr) and (room is None or bool(tr["room"]) == room) and (label is None or recorded(tr)[0] == label):
            out.append(tr)
    return out


# In the page: remember which mode was chosen, and every button touched between two looks at the game.
MODE_JS = """(() => {
  document.addEventListener('click', e => {
    const b = e.target.closest && e.target.closest('button, a');
    if (!b) return;
    const t = (b.innerText || '').trim().toUpperCase();
    if (/RANKED/.test(t)) window.__frsMode = 'ranked';
    else if (t === 'SINGLEPLAYER') window.__frsMode = 'singleplayer';
    else if (t === 'MULTIPLAYER') window.__frsMode = 'multiplayer';
    else if (b.tagName === 'A' || t === 'REPLAYS') window.__frsMode = null;
  }, true);
})()"""
HUMAN_JS = """() => {
  const g = window.__frsHook && window.__frsHook.findGame();
  if (!g) return null;
  const on = ['intake', 'score', 'outtake', 'climb', 'block', 'stow'];
  if (!g.__watched) {
    let cur = g.input; const h = g.__watched = {n: 0, x: 0, y: 0, turn: 0, down: {}, field: true};
    Object.defineProperty(g, 'input', {configurable: true, enumerable: true, get() { return cur; }, set(v) {
      cur = v; if (!v) return;
      h.n++; h.x += v.x || 0; h.y += v.y || 0; h.turn += v.turn || 0; h.field = h.field && v.fieldRelative !== false;
      for (const k of on) if (v[k]) h.down[k] = true;
    }});
  }
  const h = g.__watched, i = g.input || {}, n = h.n, r = {mode: window.__frsMode || null, field: h.field,
    x: n ? h.x / n : i.x || 0, y: n ? h.y / n : i.y || 0, turn: n ? h.turn / n : i.turn || 0};
  for (const k of on) r[k] = !!(n ? h.down[k] : i[k]);
  h.n = h.x = h.y = h.turn = 0; h.down = {}; h.field = true;
  return r;
}"""


def input_to_action(i):
    """The game's input record as the network's outputs: the reverse of live.action_to_input."""
    axes = [i["y"], i["x"], -i["turn"]]
    still = float(max(map(abs, axes)) < 0.1)
    return axes + [float(i[k]) for k in ("intake", "score", "outtake", "climb", "block")] + [still, float(i.get("stow", False))]


async def watch(win):
    """Wait for one match by the person at the window. Returns (steps, robot id, mode, field relative)."""
    steps, me_id, mode, field, pace = [], None, None, True, Pace()
    while True:
        i, v = json.loads(json.dumps(await win.page.evaluate(HUMAN_JS))), await win.state()
        playing = v and v["phase"] in live.S.PHASE_ID
        me = next((r for r in v["robots"] if r["local"]), None) if v else None
        if steps:
            if i:                                            # inputs since the last look belong to that look
                steps[-1] = (steps[-1][0], input_to_action(i))
                field = field and i["field"]
            if not playing or me is None or me["id"] != me_id:
                if v and me and me["id"] == me_id:
                    steps.append((v, steps[-1][1]))
                return steps, me_id, mode, field
            if v["phase"] == "auto" and steps[-1][0]["phase"] != "auto":
                return steps, me_id, mode, field             # a new match began without a pause
        if playing and me and (steps or v["phase"] == "auto"):
            if not steps:
                me_id, mode = me["id"], i and i["mode"]
            steps.append((v, [0.0] * live.S.ACT_DIM))
        await pace.wait()


async def record(matches=None):
    from playwright.async_api import async_playwright

    from .browser import URL, Window
    torch.set_num_threads(1)
    n = 0
    async with async_playwright() as pw:
        w = await Window(pw, WINDOW, (1280, 800), person=True).connect()
        await w.page.context.add_init_script(MODE_JS)
        await w.page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        print("Play in the new Chrome window: singleplayer or any room, never ranked. Every finished match is saved.\n"
              "Close the window or press Ctrl+C here when you are done.", flush=True)
        while matches is None or n < matches:
            try:
                steps, me, mode, field = await watch(w)
            except Exception:
                if w.closed:
                    break
                await asyncio.sleep(1)                       # the page was reloading
                continue
            text = judge(steps, me, mode, field)
            n += text.startswith("Saved")
            print(text, flush=True)
    print(f"{n} match{'' if n == 1 else 'es'} recorded.")


def judge(steps, me_id, mode, field):
    """Save a watched match if it may and should be used. Says what happened."""
    try:
        live.check_mode(mode)
    except live.RankedRefused:
        return "Not saved: ranked matches are never recorded." if mode == "ranked" else \
            "Not saved: could not tell the mode. Start from the main menu with SINGLEPLAYER or MULTIPLAYER."
    robot = next((BY_TEAM.get(r["team"]) for r in steps[0][0]["robots"] if r["id"] == me_id), None)
    if not robot or robot["label"] in BANNED:
        return "Not saved: this robot is not used."
    if not field:
        return "Not saved: switch on field-relative driving in the game's settings; the AI drives that way."
    tr = demonstration(steps, me_id)
    if tr is None or len(tr["act"]) < SHORTEST:
        return "Not saved: shorter than a minute."
    if idle(tr) > IDLE:
        return f"Not saved: idle for {idle(tr):.0%} of the match."
    if steps[-1][0]["phase"] in live.S.PHASE_ID and steps[-1][0]["phase"] != "endgame":
        return "Not saved: the match was left early."
    keep(tr, time.strftime("recorded-%Y%m%d-%H%M%S"))
    return f"Saved: {robot['label']}, {int(tr['score'])} points, {len(tr['act'])} decisions."
