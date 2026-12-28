"""Where the robots of an alliance start, and which of them empties the depot first. Only the advanced driver uses this.

Everything is in the driver's own frame: our wall is at -x, our depot at negative z, and yaw 0 faces out.
Every window works this out by itself from what the lobby shows, so the same alliance must always give the same answer.
"""
import asyncio
import contextlib
import itertools
import random
import re

from .advanced import AIMS_ITSELF, LANES, TRENCH, depot_first, fits, known
from .robots import ALL

# (metres out, z). The game keeps a robot on its strip along the starting line, so these need not be exact.
TRENCHES = [(-3.85, n) for n in LANES if abs(n) == TRENCH]
BUMPS = [(-4.6, n) for n in LANES if abs(n) < TRENCH]
MIDDLE = (-4.7, 0.0)                    # behind the hub: only for a third robot that fits under no trench
DEPOT_SIDE = -1.0
# Their intake is still unfolding when they reach the trench's bar: in 7 of 8 starts there 1833 hung on it, for 1.5 seconds or more.
HANGS = {"1833", "9785"}


def named(label):
    return known(next((r for r in ALL if r["label"] == label), None))


def mobile(robot):
    """Can it empty the depot while it shoots? Turrets, and the one that turns a little."""
    return bool(robot and (robot["turret"] or robot["label"] in AIMS_ITSELF))


def places(team, taken=None):
    """Where each robot of this alliance starts. team: robots in the order of the lobby. taken: {its number: where a person put it}."""
    taken = taken or {}
    depot = depot_first(team)
    free = [i for i in range(len(team)) if i not in taken]
    low = [bool(r) and TRENCHES[0][1] in fits(r, False) and r["label"] not in HANGS for r in team]
    size = [r["capacity"] if r else 0 for r in team]
    spots = TRENCHES + BUMPS + [MIDDLE]

    def bad(at):
        """The less of this the better, the first number before the others."""
        trench = [i for i, p in enumerate(at) if abs(p[1]) > 2.4]
        bumps = [i for i in range(len(at)) if i not in trench]
        gaps = [abs(p[1] - q[1]) for p, q in itertools.combinations(at, 2)]
        lone, pair = (bumps, trench) if len(trench) == 2 else (trench, bumps)
        beside = 0
        if len(at) == 3 and len(lone) == 1 and len(pair) == 2:         # the odd one out goes to the side of the one that holds less
            near = [i for i in pair if at[i][1] * at[lone[0]][1] > 0]
            beside = size[near[0]] - min(size[i] for i in pair) if near else 999
        return (sum(not low[i] for i in trench), sum(p == MIDDLE for p in at), min(gaps, default=9.0) < 1.0,
                -len(trench) if len(at) == 3 else -round(min(gaps, default=0.0), 2),
                sum(i == depot for i in trench),                       # it goes for the depot: another one is at the fuel in the middle first
                -round(sum(team[i]["speed"] if team[i] else 0 for i in trench), 2), beside,
                0 if depot is None else at[depot][1] * DEPOT_SIDE < 0,
                sum(mobile(r) and p[1] * DEPOT_SIDE < 0 for r, p in zip(team, at)))

    best = None
    for some in itertools.permutations(spots, len(free)):
        at = [taken.get(i) for i in range(len(team))]
        for i, p in zip(free, some):
            at[i] = p
        rank = bad(at)
        if best is None or rank < best[0]:
            best = rank, at
    return best[1]


def lineup(text):
    """The lobby's seats: {"blue": [(name, label, is it this window)], "red": [...]}, in the order of the seats."""
    out = {}
    for alliance, block in re.findall(r"(BLUE|RED) ALLIANCE\s*\d/3(.*?)(?=(?:BLUE|RED) ALLIANCE|Drag people|LEAVE|$)", text, re.S):
        rows, name, mine = [], None, False
        lines = [q.strip() for q in block.split("\n") if q.strip()]
        for i, q in enumerate(lines):
            if q == "YOU":
                mine = True
            elif re.fullmatch(r"\d+ ms", q):
                label = next((w for w in lines[i + 1:i + 2] if named(w)), None)
                rows.append((name, label, mine))
                name, mine = None, False
            elif re.match(r"(Blue|Red) (captain|\d)\b", q):
                before = [w for w in lines[:i] if w not in ("HOST", "YOU", "Ready")]
                name = before[-1] if before else None
        out[alliance.lower()] = rows
    return out


def own_place(seats, marks, ours):
    """Where this window's robot starts, on the field map, or None if it plays alone and there is nothing to choose.
    marks: as Window.lobby("FIELD") gives them. ours: the names of all windows this driver plays in; a partner who is not one of them
    may be a person, and stays where they put their robot."""
    side = next((a for a, t in seats.items() if any(me for _, _, me in t)), None)
    if side is None or len(seats[side]) < 2:
        return None
    team, s = seats[side], 1 if side == "blue" else -1           # the driver's own frame has our wall at -x
    others = [i for i, (_, _, me) in enumerate(team) if not me]
    where = dict(zip(others, marks[side])) if len(marks[side]) == len(others) else {}       # drawn in the order of the seats
    taken = {i: min(TRENCHES + BUMPS + [MIDDLE], key=lambda p: abs(p[1] - s * where[i][1])) for i in others if team[i][0] not in ours and i in where}
    # Two drivers in different programs each take the other for a person. Both moved at once, saw the other gone, and moved back, until both
    # stood side by side when the match began. So whoever stands well already, alone in its half, stays there.
    me_ = next(i for i, (_, _, me) in enumerate(team) if me)
    here = s * marks["own"][1] if "own" in marks else 0.0
    robot, at = named(team[me_][1]), min(TRENCHES + BUMPS, key=lambda p: abs(p[1] - here))
    if len(team) == 2 and len(taken) == 1 and robot and abs(here - at[1]) < 0.3 and at[1] in fits(robot, False) and all(p[1] * here < 0 and abs(p[1] - at[1]) >= 3.0 for p in taken.values()):
        return s * at[0], s * at[1]
    x, z = places([named(label) for _, label, _ in team], taken)[next(i for i, (_, _, me) in enumerate(team) if me)]
    return s * x, s * z


async def take_places(wins):
    """In the lobby: every robot of ours to its place. Can be repeated: it moves only what is not there yet."""
    seats = [lineup(await w.lobby("SEATS")) for w in wins]
    ours = {name for q in seats for t in q.values() for name, _, me in t if me}
    out = []
    for w, q in zip(wins, seats):
        place = None
        if any(len(t) > 1 and any(me for _, _, me in t) for t in q.values()):
            marks = await w.lobby("FIELD")
            place = own_place(q, marks, ours) if marks else None
            if place and abs(marks["own"][1] - place[1]) > 0.3:
                await w.move_mark(*place)
            await w.lobby("SEATS")
        out.append(place)
    return out


@contextlib.asynccontextmanager
async def kept_apart(wins, every=3.0):
    """While waiting for the match: take the places, and again when somebody joins, leaves or changes robots."""
    async def watch():
        while True:
            with contextlib.suppress(Exception):               # the lobby may be gone at any moment: then the match begins
                await take_places(wins)
            await asyncio.sleep(every * random.uniform(0.6, 1.4))      # never in step with another program
    task = asyncio.ensure_future(watch())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
