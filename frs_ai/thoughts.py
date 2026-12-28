"""What the advanced driver is thinking, put into words and written down, for `frs-ai watch`. It only reads the driver.

A log is one line of JSON for each decision, between a line about the match and one with its result. The dashboard follows the
file while it is being written, so watching a match live and looking at an old one are the same thing. Afterwards it is
packed, and the oldest logs are deleted. Everything is in blue's frame, as in advanced.py: our wall at -x, theirs at +x.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import shutil
import time

import numpy as np

from . import field as S
from .live import facing
from .paths import RUNS
from .robots import ALL
from .stats import doing

LOGS, KEEP = RUNS / "thoughts", 30      # matches; one takes less than 1 MB
NAME = re.compile(r"\d{4}-\d\d-\d\d_\d{6}_[A-Za-z0-9-]+\.jsonl(\.gz)?")
FUEL = 0.2                              # seconds between two pictures of the fuel
LABEL = {r["team"]: r["label"] for r in ALL}
# What the driver remembers but nobody needs to see: long lists, or what is shown in another way.
HIDDEN = {"robot", "board", "note", "last", "sticks", "leg", "hist", "skip", "heap", "yields", "gains", "partners", "near_out", "ahead", "track", "pours", "t", "b", "late", "since_beat", "goal", "vain", "noting", "id", "going", "flow", "saw", "saw_v", "lying", "choice", "takes", "spots"}


def tidy(v):
    """As plain, short JSON."""
    if isinstance(v, dict):
        return {str(k): tidy(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [tidy(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 2) if math.isfinite(v) else None
    return int(v) if isinstance(v, np.integer) else v


def lane_name(z):
    return f"{'left' if z < 0 else 'right'} {'trench' if abs(z) > 2.5 else 'bump'}"       # as seen from our wall


def zone(x):
    return "at home" if x < -S.HUB_X else "in their zone" if x > S.HUB_X else "in mid-field"


def headline(d, foes):
    """What it is doing, in one line."""
    n, leg = d.note, d.leg
    job, guard = n.get("job"), n.get("guard")
    if n.get("by"):
        return n["by"][-1][0].upper() + n["by"][-1][1:]
    if job == "defend":
        who = foes.get(d.target, "an opponent")
        return {"bump": f"Bumping {who} to spoil its shots", "push": f"Pushing {who} back", "slow": f"Getting in the way of {who} to slow it down", "catch": f"Keeping {who} from getting home with our fuel", "let go": f"Letting go of {who}, so that it is no pin"}.get(guard, f"Standing in the way of {who}")
    if job == "collect" and leg:
        return f"{'Passing and collecting' if d.passing else 'Shooting and collecting' if n.get('shooting') else 'Stealing' if d.raiding else 'Collecting'} {zone(leg['to'][0])}"
    lane = f" by the {lane_name(d.lane)}" if d.lane else ""
    if job in ("shoot", "shoot and leave", "creep", "loop home"):
        if not n["at_home"]:
            return f"Driving home to shoot{lane}"
        if not n["active"]:
            return "Waiting at home for our hub to open"
        if not n.get("shooting"):
            return "Driving to where it can shoot"
        return {"shoot": "Shooting", "creep": "Shooting, and creeping into a pile"}.get(job, f"Shooting on the way to the {lane_name(n['goal'][1])}")
    return {"sweep the tower": "Clearing up in front of our tower", "gather": f"Pushing fuel together at the wall, in front of the {lane_name((getattr(d, 'gather', None) or {}).get('lane', 0))}", "plow": f"Pushing fuel into the {lane_name(d.plowing or 0)}", "line up": f"Lining up in front of the {lane_name(n['goal'][1])}", "pass": "Driving to where it can pass",
            "race to the line": "Out to the centre line, round behind the fuel and home", "screen": "Standing beside a defender, so that it cannot get to a partner", "pass over": "Passing its load home over an opponent", "wait for them": "Waiting where an opponent has to come out",
            "under the tower": "Sweeping the wall behind the tower"}.get(job, "Nothing to do: driving to its shooting spot")


def reasons(d, foes):
    """Why it does that, most important first."""
    n, leg, out = d.note, d.leg, []
    add, job = out.append, n.get("job")
    if d.note.get("by"):
        add("This overrules the plan for a moment.")
    left = f"{n['left']:.0f} s"
    if n["active"]:
        add("Our hub is about to open." if n["early"] else "Our hub has just closed, but still counts." if n["late"] else f"Our hub counts for another {left}.")
    else:
        add("Our hub is closed: shots at it bring nothing." + (" It builds up a stock at home." if n["stocking"] else ""))
    if job == "defend":
        seen = n.get("foes", {}).get(d.target)
        if seen:
            add(f"{foes.get(d.target, 'Opponent')}: {seen}.")
        if d.touch:
            add(f"It has been holding it still for {d.touch / 10:.1f} s; 3 s would be a pin.")
    elif not n["active"] and n.get("idle"):
        add(f"It does not defend: {n['idle']}.")
    elif not n["active"] and n.get("foes"):
        for i, why in n["foes"].items():
            add(f"It does not defend against {foes.get(i, i)}: {why}.")
    if n["home"] and job != "defend":
        why = ("the hopper is full" if n["full"] else "it has started to empty its hopper" if n["at_home"] and d.firing else "it has a good load" if n["fill"] >= 0.75
               else "there is hardly time for more" if n["last_call"] else "nothing at home is worth collecting first" if n["cleared"] else "it has begun to go home")
        add(f"It goes for the hub because {why} ({n['fill']:.0%} full).")
        if job == "shoot and leave":
            add("It can shoot on the move, so it uses the time to get to an exit.")
        if n["thief"]:
            add("An opponent is after our stock, so it shoots from beside it.")
    if job == "collect" and leg:
        way = "a loop that ends in front of the " + lane_name(leg["lane"]) if leg.get("lane") else "one smooth bend" if leg.get("path") else "the wall behind the tower" if leg["under"] else "a straight pass"
        add(f"{leg['count']} balls lie on {way}" + ("" if leg["on"] else ", which it is driving to") + ".")
        j = n.get("judge")
        if j and n["active"]:
            best = max(j["home, then shoot"], j["home, shooting meanwhile"])
            better, over = best > j["out"] * n["hurdle"], n["hurdle"]         # what the comparison says, and how clear it has to be
            if better == bool(d.clearing):
                close = (best > j["out"]) != better
                verdict = ("it stays" if better else "it goes out") + (
                    "" if not close else ", because it changes its mind only for something clearly better" if over < 2
                    else f", because turning back now takes {over:.0f} times as much")
            elif d.clearing:
                verdict = "it stays all the same, to finish what it set off for"
            else:
                verdict = "it goes out all the same, because " + ("home brought in too little a moment ago" if d.barren else "another rule comes first")
            add(f"Fuel at home is worth {best:.1f} balls a second, a trip out {j['out']:.1f}: {verdict}.")
        if n.get("claimed"):
            add(f"{n['claimed']} balls it leaves alone: another robot gets to them first.")
        if d.fetch:
            add("A load lies at home already: that comes first.")
        if d.raiding:
            add(f"{n['stock']} balls lie in their zone. Each one stolen counts twice.")
        if d.passing:
            add("What it passes home can still be replaced in time.")
    if d.plowing is not None:
        add("Enough fuel lies in front of that lane to push it home.")
    if n["waits"] and job in ("line up", "wait for them"):
        add(f"It takes {n['way_home']:.1f} s to be at the exit at home, so there is time to wait here.")
    if d.lane and n.get("lanes") and len(n["lanes"]) > 1 and d.lane in n["lanes"]:
        others = sorted((c, k) for k, c in n["lanes"].items() if k != d.lane)
        add(f"The {lane_name(d.lane)} costs {n['lanes'][d.lane]:.1f} m, the {lane_name(others[0][1])} {others[0][0]:.1f} m.")
    if d.dodging:
        add("It runs from side to side to get past an opponent." if d.dodging[1] is None else f"It got ahead of an opponent on the {lane_name(d.dodging[1])}.")
    if len(d.open) == 2:
        add("It does not fit under a trench now" + (": it got stuck at one." if d.barred else "."))
    if getattr(d, "second", False):
        add("A partner is in their zone already, so it stays out of there.")
    if d.banned:
        add("A partner is at the other lane of a pair on their side: using this one would be a blockade.")
    if d.avoid:
        add("It keeps out of the " + " and the ".join(lane_name(k) for k in d.avoid) + ", where it was held up.")
    if d.stow and n.get("shooting"):
        add("The intake is in, to push the last balls out.")
    return out


def way(d, x, z):
    """The points it means to drive through, from where it is to its goal."""
    n, leg, out = d.note, d.leg, []
    if n.get("by") or "goal" not in n:
        return [n["steer"]] if "steer" in n else []
    if leg and n["job"] in ("collect", "under the tower") and not d.lane:
        if leg.get("path"):
            i = min(range(len(leg["path"])), key=lambda k: math.dist(leg["path"][k][:2], (x, z)))
            return [p[:2] for p in leg["path"][i + 1:]] or [leg["to"]]
        return ([] if leg["on"] else [leg["from"]]) + [leg["to"]]
    if d.lane:                                                 # past a hub line: in at one side and out at the other
        gx = n["goal"][0]
        hub = min((h for h in (-S.HUB_X, S.HUB_X) if (x < h) != (gx < h)), key=lambda h: abs(h - x), default=None)
        if hub is not None:
            on = math.copysign(1.4, gx - hub)
            out = [p for p in ((hub - on, d.lane), (hub + on, d.lane)) if (p[0] - x) * on > 0.1]
    elif math.dist(n["steer"], n["goal"]) > 0.6:
        out = [n["steer"]]
    return out + ([leg["from"], leg["to"]] if leg and n["job"] == "collect" else [n["goal"]])


class Log:
    """One match, written down decision by decision."""

    def __init__(self, robot, mode, hz, keep=KEEP, folder=None):
        self.folder, self.keep, self.known, self.seen, self.head = folder or LOGS, keep, {}, -9.0, False
        self.about = {"robot": robot["label"], "mode": mode, "hz": hz, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self.folder.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y-%m-%d_%H%M%S_") + re.sub(r"[^A-Za-z0-9]", "-", robot["label"])
        for more in ["", *(f"-{i}" for i in range(2, 99))]:    # two robots of the same kind in one room
            self.path = self.folder / f"{stem}{more}.jsonl"
            try:
                self.file = open(self.path, "x", encoding="utf8")
                break
            except FileExistsError:
                pass
        self.start = time.perf_counter()

    def write(self, row):
        self.file.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.file.flush()                                      # somebody may be watching

    def add(self, view, me, d, sent, ms):
        """After a decision. sent: what went to the game. ms: milliseconds for reading the game and for thinking."""
        side = -1.0 if me["alliance"] == "blue" else 1.0
        turn, now = (math.pi if side > 0 else 0.0), time.perf_counter() - self.start
        if not self.head:
            self.head = True
            self.write({"about": {**self.about, "alliance": me["alliance"], "robots": {r["id"]: {"label": LABEL.get(r["team"], str(r["team"])), "us": r["alliance"] == me["alliance"], "me": r["id"] == me["id"]} for r in view["robots"]}}})
        other = "red" if me["alliance"] == "blue" else "blue"
        foes = {r["id"]: LABEL.get(r["team"], str(r["team"])) for r in view["robots"] if r["alliance"] != me["alliance"]}
        x, z = -side * me["pos"][0], -side * me["pos"][2]
        row = {"t": round(now, 3), "phase": view["phase"], "clock": round(view["clock"] or 0, 2), "open": [bool(view["hubs"][a]["active"]) for a in (me["alliance"], other)],
               "score": [(view["score"].get(a) or {}).get("total") or 0 for a in (me["alliance"], other)], "ms": [round(q, 1) for q in ms],
               "robots": [[r["id"], round(-side * r["pos"][0], 2), round(-side * r["pos"][2], 2), round((facing(r) + turn + math.pi) % (2 * math.pi) - math.pi, 2),
                           round(-side * r["vel"][0], 2), round(-side * r["vel"][2], 2), r["hopperFuel"] or 0, r["hopperCapacity"] or 0, doing(r.get("state")), int(bool(r.get("special")))] for r in view["robots"]],
               "sticks": [round(sent["y"], 2), round(sent["x"], 2), round(sent["turn"], 2)], "keys": [k for k in ("intake", "score", "block", "stow", "hood") if sent.get(k)]}
        n = d.note
        if "job" in n:
            row |= {"job": n["job"], "say": headline(d, foes), "why": reasons(d, foes), "path": tidy(way(d, x, z)), "goal": tidy(n["goal"]), "steer": tidy(n["steer"])}
        # Its variables: only what changed since the decision before.
        vars_ = {**{f"note.{k}": v for k, v in n.items() if k not in ("by", "goal", "steer", "job")}, **{f"self.{k}": v for k, v in vars(d).items() if k not in HIDDEN}}
        flat = {}
        for k, v in vars_.items():
            v = tidy(v)
            if self.known.get(k, self) != v:
                flat[k] = self.known[k] = v
        for k in [k for k in self.known if k not in vars_]:    # not worked out this time
            del self.known[k]
            flat[k] = None
        row["vars"] = flat
        if now - self.seen >= FUEL:
            self.seen = now
            where = np.asarray(view["fuel"]["where"])
            p = np.asarray(view["fuel"]["pos"], np.float32).reshape(-1, 3)
            p = p[(where <= 1) & (np.abs(p[:, 0]) < S.HALF_X + 0.1) & (np.abs(p[:, 2]) < S.HALF_Z + 0.1)]
            row["fuel"] = np.round(-side * 100 * p[:, [0, 2]]).astype(int).ravel().tolist()        # in centimetres
        self.write(row)

    def close(self, result=None):
        """Pack it, and delete the oldest logs beyond those to keep."""
        if self.file.closed:
            return None
        if not self.head:                                      # the match never began
            self.file.close()
            self.path.unlink()
            return None
        self.write({"end": result or {}})
        self.file.close()
        packed = self.path.with_suffix(".jsonl.gz")
        part = packed.with_suffix(".part")
        with open(self.path, "rb") as a, gzip.open(part, "wb", compresslevel=6) as b:
            shutil.copyfileobj(a, b)
        part.replace(packed)
        try:
            self.path.unlink()
        except OSError:                                        # the dashboard is reading it this very moment; `logs` skips the double
            pass
        tidy_up(self.keep, self.folder)
        return packed


def logs(folder=None):
    """All logs, the newest first. A log that is packed and not is one."""
    folder = folder or LOGS
    found = {p.name.removesuffix(".gz"): p for p in sorted(folder.glob("*.jsonl*")) if NAME.fullmatch(p.name)} if folder.exists() else {}
    return [found[k] for k in sorted(found, reverse=True)]


def tidy_up(keep, folder=None):
    """Delete all but the newest logs. Files this program did not name are left alone, and so is one still being written."""
    folder = folder or LOGS
    for p in logs(folder)[max(1, keep):]:
        for q in {p, p.with_name(p.name.removesuffix(".gz")), p.with_name(p.name.removesuffix(".gz") + ".gz")}:
            try:
                if q.suffix == ".gz" or time.time() - q.stat().st_mtime > 60:
                    q.unlink()
            except OSError:
                pass


# Every variable in a log: (group, name, meaning). "note." ones are worked out anew at each decision, "self." ones it remembers.
SITUATION, CHOICE, MEMORY, COLLECT, SHOOT, DEFENCE, LANES_, CONTROL = (
    "Situation", "What it chooses between", "Mode it is in", "Collecting", "Shooting and passing", "Defence", "Getting through lanes", "Controls and getting unstuck")
WORDS = {
    "note.active": (SITUATION, "Our hub counts", "Also just before it opens and just after it closes"),
    "note.early": (SITUATION, "Hub opens soon", "Close enough to line up already"),
    "note.late": (SITUATION, "Hub just closed", "Balls still count for two seconds"),
    "note.pays": (COLLECT, "Balls a second for this whole trip", "It goes home once collecting on brings in less than that"),
    "note.brings": (COLLECT, "Balls a second its next pass adds", "What really comes in of such a pass; it goes home unless that beats the whole trip clearly"),
    "self.combing": (COLLECT, "Clearing up at home for (0.1 s)", "Without a break; after 6 seconds it checks whether that still brings in enough"),
    "self.out": (COLLECT, "Lane its next loop begins at", "While it is still at home: the lane out and the loop behind it are chosen together"),
    "self.taken": (LANES_, "Lanes left to a partner", "It has a load and is about to go home through there"),
    "self.heading": (COLLECT, "Lane its loop leads to", "A trip is one line from here through the fuel and into this lane"),
    "self.exits": (LANES_, "Lane out it has settled on", "Kept for 3 seconds unless another one is clearly better"),
    "self.slips": (LANES_, "Times it tried to slip past", "Over the hub line already it does not back out before the fifth"),
    "self.looped": (COLLECT, "At the end of a loop, with a load", "Then it goes home"),
    "self.outside": (COLLECT, "Outside for (0.1 s)", "Since it left our zone"),
    "note.left": (SITUATION, "Seconds left to score", "Until our hub closes for good or for a shift"),
    "note.at_home": (SITUATION, "In our zone", ""),
    "note.fill": (SITUATION, "Hopper filled", "Share of its capacity"),
    "note.full": (SITUATION, "Hopper counts as full", ""),
    "note.speed": (SITUATION, "Speed (m/s)", ""),
    "note.ours": (SITUATION, "Balls at home", "On the floor of our zone, and worth going for"),
    "note.out": (SITUATION, "Balls farther out", "That it could fetch"),
    "note.stock": (SITUATION, "Balls in their zone", ""),
    "note.thickest": (SITUATION, "Thickest pile there to steal", "Without what an opponent stands at and shoots from"),
    "note.guarded": (SITUATION, "Balls there that are guarded", "An opponent stands at them and shoots: left alone"),
    "note.middle": (SITUATION, "Thickest pile in mid-field", "With more there than in their zone it stops stealing"),
    "note.pile": (SITUATION, "Biggest pile there", "Balls within three by three metres in their zone"),
    "note.wanted": (SITUATION, "Balls it may go for", "After everything out of reach or not worth it is left out"),
    "note.thief": (SITUATION, "Opponent after our stock", ""),
    "note.judge": (CHOICE, "Balls a second for each choice", "What collecting at home or a trip out is worth"),
    "note.hurdle": (CHOICE, "How much better home has to be", "Times the worth of a trip out. Below 1 once it is collecting at home: it does not change its mind for a trifle"),
    "note.lanes": (CHOICE, "Cost of each lane (m)", "Metres to drive, plus opponents, partners and fouls; less for fuel to push along. The lowest is taken"),
    "note.spare": (LANES_, "Room to cut past its defender (m)", "What the best line would leave beside that one; from 0.08 on it goes"),
    "note.foes": (CHOICE, "Verdict on each opponent", "Whether to defend against it, and why not"),
    "note.idle": (CHOICE, "Why nobody is defended", ""),
    "note.guard": (CHOICE, "How it defends", "stand, push, bump, or let go to avoid a pin"),
    "note.gate": (CHOICE, "Exit it would use", "Metres across the field from the middle: 1.55 is a bump, 3.4 a trench"),
    "note.home": (MEMORY, "Going for the hub", "With a load to shoot"),
    "note.waits": (MEMORY, "Time to wait outside", "Our hub is closed and there is no hurry home"),
    "note.stocking": (MEMORY, "Building a stock", "Passing fuel home for our next shift"),
    "note.loaded": (MEMORY, "Has a load to pass", ""),
    "note.last_call": (MEMORY, "Last chance to shoot", "Going home now, or its load is lost"),
    "note.cleared": (MEMORY, "Nothing left at home", "So it shoots what it has"),
    "note.home_in": (MEMORY, "Seconds to its shooting spot", ""),
    "note.way_home": (MEMORY, "Seconds to the exit at home", "By way of the lane it would use"),
    "note.sweep": (MEMORY, "Shoots while collecting", ""),
    "note.siege": (MEMORY, "Expects to be kept out", "It was kept out before in this match, so it carries less and stays home longer"),
    "self.siege": (MEMORY, "Remembers being kept out", "For the rest of the match"),
    "self.auto": (MEMORY, "Autonomous period", ""),
    "self.begins": (MEMORY, "Where it started (z)", "In auto with partners it keeps to that side"),
    "self.share": (COLLECT, "Its strip of mid-field (z)", "In auto with partners, as long as enough lies in it"),
    "self.opens": (COLLECT, "Empties the depot first", "One turret of three does, so that it comes and goes at other times than the others"),
    "self.coming": (MEMORY, "Lanes a loaded partner comes in by", "It goes first: others wait, or take another lane"),
    "self.blocked": (MEMORY, "Lanes a shooting partner stands in", "Coming home it takes another one if it can"),
    "self.gave": (MEMORY, "How long a partner has been coming in", "In tenths of a second. After 2.5 seconds it no longer waits"),
    "self.aside": (MEMORY, "Steps aside to", "Out of the way of a loaded partner, while it shoots"),
    "self.out_for": (MEMORY, "How long its intake has been out (s)", "Four robots hit a trench's bar with it folded"),
    "self.unfolds": (MEMORY, "Puts its intake out for a trench", "While it still shoots, or it would have to wait at the bar"),
    "self.swerve": (MEMORY, "Goes round a partner by (radians)", "Off its way, to keep clear of one that stands or drives there"),
    "self.at_hub": (LANES_, "Hub line it dodges at", "Metres from the middle: ours is negative"),
    "self.sways": (MEMORY, "How each opponent moves", "By number: speed out and across (m/s), and how fast both grow (m/s2)"),
    "self.baits": (MEMORY, "Baits by each opponent", "By number: the side it last ran to, how long ago (0.1 s), and how often it doubled back"),
    "self.ready": (MEMORY, "Where it stands against baits", "Metres across the field: from there it is in time for every lane"),
    "self.evade": (MEMORY, "Goes round an opponent in mid-field", "To which side, how long it keeps to that, which opponent, and how long already (0.1 s)"),
    "self.routed": (CONTROL, "Works out its way through a lane", "In this decision"),
    "self.shuttles": (LANES_, "Runs to and fro for (0.1 s)", "In front of a defender; the longer, the tighter a gap it takes"),
    "self.cut": (LANES_, "Cuts past a defender", "The hub line, the side it comes from, the points of its line, and for how long it keeps to that (0.1 s)"),
    "self.prop": (SHOOT, "Leans on a trench's bar", "While it shoots and somebody pushes: which side of the field, or 0"),
    "self.until": (MEMORY, "Our hub opens in (s)", "On a trip before that: no use being home sooner"),
    "self.behind": (MEMORY, "How long it has been going round partners", "In tenths of a second: it comes nearer the longer that takes"),
    "self.fence": (COLLECT, "Its part of mid-field in auto", "Its way stays between these two, so that it does not meet its partner"),
    "self.at_home_": (MEMORY, "Balls lying at home", "With a shift's worth of them a turret keeps an opponent from its own stock, too"),
    "self.passes_": (MEMORY, "Balls in mid-field it could pass", "With enough of them a turret leaves defending to a partner without one"),
    "self.front": (COLLECT, "Pass along the front of our tower", "Fuel collects there that no other pass reaches"),
    "self.front_rest": (MEMORY, "Next sweep of the tower in", "Tenths of a second"),
    "self.leaving": (MEMORY, "Drives off with the last balls", "It shoots them on the way out"),
    "self.dozing": (MEMORY, "How long each opponent has not moved", "By number: where it was last seen moving, and tenths of a second since. After 8 seconds it is not defended against"),
    "self.gone_out": (MEMORY, "Has left its starting place", "Until then it leaves by the lane it stands at"),
    "self.swept": (MEMORY, "First auto load is in", ""),
    "self.thin": (LANES_, "Thin side ahead for (0.1 s)", "Past a defender, sideways and with the intake in: less of it to hit"),
    "self.corral": (COLLECT, "Balls count that it pushes home", "On the first sweep of auto: round behind the fuel, and home through it"),
    "self.quit": (MEMORY, "Stopped defending in", "The shift in which it left to be home in time"),
    "self.clearing": (COLLECT, "Clearing up at home", ""),
    "self.sweeping": (COLLECT, "Collect and shoot at once", "Better than collecting first"),
    "self.raiding": (COLLECT, "Stealing", "Taking fuel from their zone"),
    "self.hoard": (COLLECT, "Their stock is huge", "So stealing it comes before other fuel"),
    "self.fetch": (COLLECT, "Fetch the load at home", "1: a dense load, 2: whatever lies there. Comes before a trip out"),
    "self.had": (COLLECT, "Balls at the last beat", "To see whether balls come in or go out"),
    "self.peak": (COLLECT, "Most balls on this trip", ""),
    "self.dull": (COLLECT, "Collecting without a gain (0.1 s)", "After three seconds the hopper counts as full"),
    "self.tops": (COLLECT, "Hopper turned out full at", "Balls"),
    "self.dug": (COLLECT, "Balls gained clearing up", ""),
    "self.barren": (COLLECT, "Leaves home fuel alone for (0.1 s)", "It brought in too little"),
    "self.wall": (COLLECT, "Clearing the back wall", ""),
    "self.limit": (COLLECT, "Farthest out it may go (m)", "At the centre line in auto; 9 is no limit"),
    "self.falling": (COLLECT, "Fuel falls out of the hubs for (0.1 s)", "Ours, theirs"),
    "note.sweeping_wall": (COLLECT, "On a pass behind a tower", ""),
    "note.shot": (SHOOT, "Could hit from here", ""),
    "note.shooting": (SHOOT, "Holds Score for the hub", ""),
    "note.moving": (SHOOT, "Can shoot while driving", ""),
    "self.shot": (SHOOT, "Is in range and emptying", ""),
    "self.firing": (SHOOT, "Emptying its hopper", "From setting off home to the last ball"),
    "self.aimed": (SHOOT, "Aiming without turning for (0.1 s)", "Then it drives clear: something is in its way, or the hub is too close"),
    "self.clears": (SHOOT, "Still drives clear for (0.1 s)", ""),
    "self.faced": (SHOOT, "Its angle one step ago", "To see whether it still turns"),
    "self.dry": (SHOOT, "No ball came out for (0.1 s)", "Then it moves its intake, drives to and fro, or leaves"),
    "self.flows": (SHOOT, "Balls have come out for (0.1 s)", ""),
    "self.jams": (SHOOT, "Times this load got stuck", ""),
    "self.loose": (SHOOT, "Shoots with the intake out", "It got stuck with it in"),
    "self.shaking": (SHOOT, "Freeing stuck balls for (0.1 s)", ""),
    "self.passing": (SHOOT, "Passing", ""),
    "self.stuck": (SHOOT, "Pass without a ball out (0.1 s)", ""),
    "self.pause": (SHOOT, "No passing for (0.1 s)", ""),
    "self.raced": (COLLECT, "Has been to the line", "In auto it first drives straight there, and only then into the fuel"),
    "self.rounds": "In auto: starts far enough out to turn along the centre line at full speed",
    "self.inside": (DEFENCE, "Time in their zone (0.1 s)", "Of each of our robots"),
    "self.second": (DEFENCE, "A partner is in their zone", "One of us is enough there: this one stays out, and defends or passes from mid-field"),
    "self.saves": (COLLECT, "Saves its last balls", "Next to nothing to shoot: it collects at full speed first"),
    "self.nearest": (COLLECT, "Comes home over the nearest bump", "The second time in auto"),
    "self.outings": (MEMORY, "Times it left our zone", ""),
    "self.outside_": (MEMORY, "Is outside our zone", ""),
    "self.guarding": (MEMORY, "Who shot from a pile lately", "For how much longer that pile is left alone"),
    "self.free_for": (MEMORY, "How long each opponent stood free", "Propped up against something, hitting it does nothing"),
    "self.knocks": (MEMORY, "Whom it is hitting", "And for how much longer it does not let go"),
    "self.mound": (COLLECT, "Pile it is stealing", "Where, and how much lay there: the densest first"),
    "self.carry": (COLLECT, "Bringing a stolen load out", "It passes all of it home before it goes back in"),
    "self.over": (SHOOT, "Passing over an opponent", "It was kept out too long"),
    "self.stand": (SHOOT, "Spot beside a pile", "Where it wants to shoot from"),
    "self.stay": (SHOOT, "Shoots from where it came in", ""),
    "self.shoved": (SHOOT, "Pushed while it aims", "For so many tenths of a second; then it drives clear"),
    "self.clear": (SHOOT, "Driving clear of a pusher", "Where to, and for how much longer"),
    "self.stopped": (COLLECT, "Somebody in its way at home", "For so many tenths of a second"),
    "self.leaves": (COLLECT, "Does not turn back home for (0.1 s)", "After its last ball it leaves, whatever thin fuel lies there"),
    "self.harmless": (LANES_, "Opponents that do not guard our exits", "They collect, shoot, pass or stand idle: it does not dodge them"),
    "self.fills": (LANES_, "Balls on board each opponent lately", "One that takes fuel in is not guarding anything"),
    "self.thief_": (DEFENCE, "Thief it holds up", "The opponent it keeps from getting home with fuel from our zone"),
    "self.done_for": (DEFENCE, "Our shift is over for it", "Nothing more can be brought home and shot in time, so it defends or steals already"),
    "self.pin": (DEFENCE, "Has held the thief still for (0.1 s)", "It lets go before that is a pin"),
    "self.came": (LANES_, "Came from (x)", "Where it was before it came near a hub line: it only backs out to there"),
    "self.slip": (LANES_, "Slips past a defender on the bump", "Where across the bump it goes, which way, and for how long (0.1 s)"),
    "self.slipped": (LANES_, "Until it may slip past again (0.1 s)", ""),
    "self.nest": (SHOOT, "Spot in front of our stock", "Because of a thief"),
    "self.creep": (SHOOT, "Creeps towards", "Into a pile while it shoots"),
    "self.crept": (SHOOT, "Is creeping", ""),
    "self.parked": (SHOOT, "Stands still to shoot", ""),
    "self.target": (DEFENCE, "Robot it defends against", ""),
    "self.hold": (DEFENCE, "Robot it keeps back", "And whether in their zone or out of it"),
    "self.post": (DEFENCE, "Where it stands (m across)", ""),
    "self.heads": (DEFENCE, "Where that one is heading (m/s)", "Averaged over the last moments"),
    "self.eager": (DEFENCE, "Has wanted to defend for (0.1 s)", ""),
    "self.touch": (DEFENCE, "Held it still for (0.1 s)", "It lets go at 24; 30 is a pin"),
    "self.off": (DEFENCE, "Lets go for another (0.1 s)", ""),
    "self.ram": (DEFENCE, "Leaning on a shooter for (0.1 s)", "Then it backs off for another run"),
    "self.ramming": (DEFENCE, "Bumping a shooter", ""),
    "self.pushing": (DEFENCE, "Pushing back", ""),
    "self.idles": (DEFENCE, "Holding one that need not leave (0.1 s)", ""),
    "self.spent": (DEFENCE, "Defended in vain", "The shift, and for how many tenths of a second"),
    "self.lane": (LANES_, "Lane it uses", "Metres across the field: 1.55 is a bump, 3.4 a trench"),
    "self.open": (LANES_, "Lanes it fits through", ""),
    "self.avoid": (LANES_, "Lanes to keep out of (0.1 s)", "It was held up in them"),
    "self.screen": (DEFENCE, "Screens at", "Where it stands so that a defender cannot get to a partner"),
    "self.screened": (DEFENCE, "Screening while empty", "Decisions it has screened with next to nothing on board; after 20 it leaves"),
    "self.leant": (DEFENCE, "Screen leans on it", "Decisions it has held that defender still; below 0 it is letting go"),
    "self.banned": (LANES_, "Lanes that would be a blockade", "Hub line and lane"),
    "self.plowing": (LANES_, "Lane it plows", ""),
    "self.gather": (LANES_, "Stroke towards a wall", "From, to and lane of the run that pushes fuel together for a plow"),
    "self.plowed": (LANES_, "Plows no more for (0.1 s)", "It has just let go of a load of fuel in front of a trench"),
    "self.lined": (LANES_, "Behind what it plows", "In line with the trench, pushing"),
    "self.shutters": (LANES_, "Opponent at our exits for (0.1 s)", "Then what lies about at home is worth more than a trip"),
    "self.halting": (LANES_, "Lets the fuel roll on", "It stops in front of the trench; the fuel it pushed goes through by itself"),
    "self.exit": (LANES_, "Exit it shoots at", "Metres across the field from the middle. It keeps the one it is at"),
    "self.space": (COLLECT, "Room for more", "Balls"),
    "note.claimed": (COLLECT, "Balls left to others", "Another robot is on its way to them and gets there first"),
    "self.dodging": (LANES_, "Dodging", "The side it runs to, the lane it settled on, and for how long"),
    "self.retreat": (LANES_, "Backing out of a lane", "Hub line, lane and side"),
    "self.delay": (LANES_, "Extra time for crossing (s)", "Opponents have held it up lately"),
    "self.held_up": (LANES_, "Held up", ""),
    "self.waited": (LANES_, "An opponent waits at our exits (0.1 s)", ""),
    "self.shut": (LANES_, "Kept out with a load for (0.1 s)", ""),
    "self.kept_out": (LANES_, "Kept out in all (0.1 s)", ""),
    "self.barred": (LANES_, "No trenches for (0.1 s)", "It got stuck at one"),
    "note.slimmer": (LANES_, "Load at which it goes home (balls)", "Less than full, to fit under a trench; 999 is no limit"),
    "note.crooked": (LANES_, "Not square to the trench yet", ""),
    "note.face": (CONTROL, "Heading it wants (radians)", ""),
    "note.turn_left": (CONTROL, "Still to turn (radians)", ""),
    "note.push": (CONTROL, "How far it may push the stick", ""),
    "note.flow": (CONTROL, "Speed it steers for (m/s)", "Along the field, across it"),
    "note.posted": (CONTROL, "Standing broadside in the way", ""),
    "self.stow": (CONTROL, "Intake pulled in", ""),
    "self.hood": (CONTROL, "Hood held up", "To be pinned against a trench"),
    "self.snag": (CONTROL, "Pinned for (0.1 s)", ""),
    "self.since": (CONTROL, "Since the special was pressed (0.1 s)", ""),
    "self.leaning": (CONTROL, "Stopped by an opponent for (0.1 s)", ""),
    "self.escape": (CONTROL, "Getting unstuck", "For how long, and the three sticks"),
    "self.jam": (CONTROL, "Stuck in a corner for (0.1 s)", "Too near two walls to turn: it backs out of the corner first"),
    "self.left": (SITUATION, "Time left for a last trip (s)", "In autonomous and at the end of the match: a trip after which no other fits fills up instead of hurrying"),
    "self.tries": (CONTROL, "Tries to get unstuck", ""),
    "self.free": (CONTROL, "Moving freely for (0.1 s)", ""),
    "self.close": (CONTROL, "Opponent it could touch in auto", ""),
    "self.wedged": (CONTROL, "Inside a tower for (0.1 s)", ""),
    "self.beside": (CONTROL, "Side of the tower it was on", ""),
}
