"""Hand-written driver: collect fuel, shoot it, repeat. Used for demos.

While its hub is active it weighs clearing up its own zone against a denser pile out on the field, by the balls
a second each should bring this robot (see `rate`). At home it can shoot while collecting, slower the worse the
robot shoots on the move, or collect first and then stop to shoot, whichever is quicker. While the hub is
inactive it builds up a stock at home: it fills up out on the field and passes the fuel back (the game's Score
does that outside the zone), keeping the last load to shoot when the hub opens.
"""
from __future__ import annotations

import math
import random

import numpy as np

from . import field as S
from .live import facing
from .robots import ALL, FOLDED, TWO_SIDED

EDGE = S.ZONE_DEPTH - S.HALF_X          # where our zone ends, seen as blue
WIDE = 0.7                              # metres an intake sweeps
CRUISE = 0.6                            # average speed over a trip, as a share of top speed (people: 2.5 of 4.4 m/s)
GRAB = 0.6                              # of its rated intake speed, what a robot reaches in a match
DETOUR = 1.5                            # the way out leads around the hub, so it is longer than it looks
SETTLE = 1.0                            # seconds to line up and stop before shooting, if it has to
SWEEP = 0.6                             # stick while collecting and shooting at once, for a perfect shoot-on-the-move rating
SIDEWAYS = 0.4                          # share of the balls a robot without a turret still collects while it faces the hub
BODY_AIM = 0.5                          # and of its shots on the move that would land with a turret, those that do
CRAWL = 0.1                             # below this stick, stand still instead
LATE = 0.5                              # worth of a load that only gets home after the hub has closed
SWITCH = 1.1                            # how much better the other choice must be to change plans
TRIP, FILL = 4.0, 10.0                  # for the last load before the hub opens: seconds to get home, balls a second
PATIENCE, PAUSE = 30, 100               # decisions spent on one ball, or on a pass, before giving up, and for how long
JAMMED = 15                             # decisions without a shot after which the last few balls will not come out
SWAP = 2.0                              # turn (radians) from which a robot with two intakes uses the other one instead
LANES = (1.55, 3.4)                      # ways past the hub, metres to either side: the wide one, and the narrow one at the wall
BESIDE = 1.3                            # this close to the hub line there is no room to change lanes
NEAR, FAR, WIDEST = 2.1, 3.0, math.radians(50)   # where to stop and shoot: metres from the hub, and how far round to its side
APART, TOUCHING = 1.2, 0.9              # metres to keep from teammates who shoot; once in place, only make room below this
EARLY, SHIFT = 2.0, 25.0                # shots land this much later, so begin before the hub opens; seconds a shift lasts
TOWER = (-6.5, -1.0, 1.4)               # at our wall: where it begins, and from side to side, with room for a robot


# Opponents score mostly from the stock they made in their own zone. During their shift, fetch a load of it if a tight pile
# (3 x 3 metres) holds at least STOCK balls; one robot per that many. Only the tight part is worth it: leave once no pile
# there holds LEFTOVER. Set out with at least SET_OUT seconds left, and give up with GIVE_UP. IN_REACH: how far out a pass
# still reaches home.
STOCK, LEFTOVER, SET_OUT, GIVE_UP, IN_REACH = 80, 30, 15.0, 8.0, 2.3


def spot(x, z, mates=(), apart=APART):
    """The nearest place around the hub to stop and shoot from, if possible clear of these teammates."""
    away, side = math.hypot(x + S.HUB_X, z), math.atan2(z, -(x + S.HUB_X))
    best = None
    for a in [max(-WIDEST, min(WIDEST, side))] + [WIDEST * i / 5 for i in range(-5, 6)]:
        r = max(NEAR, min(FAR, away))
        p = max(TOWER[0] + 0.4, -S.HUB_X - r * math.cos(a)), r * math.sin(a)
        d = math.dist(p, (x, z))
        taken = any(math.dist(p, m) < apart for m in mates)
        if best is None or (taken, d) < best[0]:
            best = (taken, d), p
    return best[1]


def round_tower(x, z, tx, tz):
    """Where to steer for (tx, tz) without hitting our tower: line up in front of it, not across it."""
    deep, aim_deep = x < TOWER[0], tx < TOWER[0]
    across = min(z, tz) < TOWER[2] and max(z, tz) > TOWER[1]
    if deep and TOWER[1] < z < TOWER[2]:                       # beside it, where a robot gets wedged: out sideways
        return x, TOWER[1] - 0.3 if z < 0.2 else TOWER[2] + 0.3
    if aim_deep and not deep and across and abs(z - tz) > 0.4:
        return TOWER[0] + 0.4, tz
    if deep and across and (not aim_deep or (z - 0.2) * (tz - 0.2) < 0) and abs(z - tz) > 0.4:
        return TOWER[0] + 0.4, z
    return tx, tz


def pace(robot):
    """How far to push the stick while shooting: the worse a robot shoots on the move, the slower it goes."""
    k = SWEEP * robot["shoot_on_move"]
    return k if k >= CRAWL else 0.0


def rate(robot, held, room, count, density, there, back, at_home, left=99.0, sweep=False):
    """Balls a second scored from collecting one load and shooting it.

    count: balls to be had; density: per square metre; there, back: metres to the pile and on to the shooting spot;
    left: seconds until the hub goes inactive. With little time a smaller load can be the better one, and a trip
    that cannot be back by then counts for less.
    sweep: collect and shoot at once, at the robot's `pace`. That saves the way back and the stop, but some shots
    miss and it collects slower, most of all without a turret: the robot then faces the hub, not the balls.
    Otherwise it collects first, then stops to shoot.
    Collecting is limited by the intake and by how thinly the balls lie; shooting by the robot's fire rate.
    """
    v, most, k = CRUISE * robot["speed"], min(room, count), pace(robot)
    if most < 1 or (sweep and not k):
        return 0.0
    speed = k * robot["speed"] if sweep else v
    reach = speed * max(WIDE * density, 1.4 * density ** 0.5)     # ploughing through a pile, or steering from ball to ball
    hits = 1 - (1 - robot["shoot_on_move"]) * k / SWEEP if sweep else 1.0
    if sweep and not robot["turret"]:
        reach, hits = reach * SIDEWAYS, hits * BODY_AIM
    best = 0.0
    for load in (most, most / 2, most / 4):
        collect = load / max(0.1, min(GRAB * robot["intake"], reach))
        shoot = (held + load) / max(1.0, robot["fire"])
        if sweep:
            time = there / v + max(collect, shoot)
        elif at_home:
            time = (there + back) / v + collect + shoot + SETTLE
        else:
            time = DETOUR * (there + back) / v + collect + shoot + SETTLE
        best = max(best, hits * (held + load) / time * (LATE if time - shoot / 2 > left else 1))
    return best


class Driver:
    def __init__(self, robot=None):
        self.robot, self.noting = robot, False                 # noting: somebody else drives, so its own escapes are no use
        self.firing, self.hist, self.escape, self.tries, self.free = False, [], (0, 0, 0, 0), 0, 0
        self.clearing, self.pause, self.had, self.dry = False, 0, 0, 0
        self.goal, self.vain, self.skip = None, 0, []          # the ball it is after, for how long, and those to leave
        self.passing, self.stuck, self.sweeping, self.raiding = False, 0, False, False
        self.since = 99                                        # decisions since the special was pressed

    def judge(self, f, crowd, ours, x, z, hop, cap, left):
        """Is it worth collecting at home now, rather than going out?"""
        def option(mine, at_home, sweep=False):
            n = int(mine.sum())
            if not n:
                return 0.0
            near = crowd[mine]
            best = f[mine][near.argmax()]
            load = max(1, min(n, int(cap - hop)))
            density = np.sort(near)[-load:].mean() / 9       # crowd counts the 3 x 3 metres around each ball
            return rate(self.robot, hop, cap - hop, n, density, math.hypot(best[0] - x, best[1] - z),
                        math.dist(best, spot(*best)), at_home, left, sweep)
        stop, sweep, out = option(ours, True), option(ours, True, True), option(~ours, False)
        self.sweeping = sweep * (SWITCH if self.sweeping else 1 / SWITCH) > stop
        home = max(stop, sweep)
        return home * (SWITCH if self.clearing else 1 / SWITCH) > out

    def advise(self, view, me):
        """What it would do now, as the network's own outputs."""
        a = self.act(view, me)
        return a + [float(max(map(abs, a[:S.N_AXES])) < 0.1), 0.0]        # "still"; it never pulls the intake in

    def act(self, view, me):
        self.robot = self.robot or next((r for r in ALL if r["team"] == me["team"]), ALL[0])
        side = -1.0 if me["alliance"] == "blue" else 1.0       # everything below is in blue's frame
        x, z = -side * me["pos"][0], -side * me["pos"][2]
        yaw = facing(me) + (math.pi if side > 0 else 0)
        hop, cap = me["hopperFuel"] or 0, me["hopperCapacity"] or 47
        full = hop >= 0.95 * min(cap, me.get("stops") or cap)
        active, clock, phase = view["hubs"][me["alliance"]]["active"], view["clock"] or 0, view["phase"]
        early = not active and phase.startswith("shift") and clock <= EARLY      # shifts alternate, so ours is next
        active = active or early
        mates = [(-side * r["pos"][0], -side * r["pos"][2], r["id"]) for r in view.get("robots", ())
                 if r["alliance"] == me["alliance"] and r["id"] != me["id"]]
        # Teammates nearer to a shooting spot than this robot go first; at the same distance, the lower number does.
        turn = lambda a, b, i: (round(2 * math.dist((a, b), spot(a, b))), i)
        mine = turn(x, z, me.get("id", 0))
        place = spot(x, z, [(a, b) for a, b, i in mates if turn(a, b, i) < mine], APART if mine[0] else TOUCHING)
        p = np.asarray(view["fuel"]["pos"], np.float32).reshape(-1, 3)
        w = np.asarray(view["fuel"]["where"])
        f = -side * p[(w <= 1) & (p[:, 1] < 0.2)][:, [0, 2]]
        stocking = not active and phase.startswith("shift") and clock > TRIP + cap / FILL
        stock = f[f[:, 0] > -EDGE]                             # theirs
        pile = int((np.abs(stock[:, None] - stock[None]).max(-1) < 1.5).sum(1).max()) if len(stock) else 0
        toward = np.where(f[:, 0] < 0, 1, -1)                  # the field looks the same from both ends, turned round
        f = f[(np.abs(f[:, 1]) < np.where(np.abs(f[:, 0]) > -EDGE, 3.9, 3.6))
              & ~((toward * f[:, 0] < TOWER[0]) & (toward * f[:, 1] > TOWER[1] + 0.3) & (toward * f[:, 1] < TOWER[2] - 0.3))
              & ~((np.abs(np.abs(f[:, 0]) - S.HUB_X) < 1.1) & (np.abs(f[:, 1]) < 2.9))]
        self.skip = [(gx, gz, n - 1) for gx, gz, n in self.skip if n > 1]
        for gx, gz, _ in self.skip:
            f = f[np.hypot(f[:, 0] - gx, f[:, 1] - gz) > 0.4]
        theirs = f[:, 0] > -EDGE
        others = [r for r in view.get("robots", ()) if r["id"] != me["id"]]
        nearer = sum(-side * r["pos"][0] > x for r in others                       # teammates who are free to go first
                     if r["alliance"] == me["alliance"] and (r["hopperFuel"] or 0) < 0.75 * (r["hopperCapacity"] or 47))
        self.raiding = bool(theirs.any() and not active and not self.passing and phase.startswith("shift") and hop < 0.75 * cap
                            and any(r["alliance"] != me["alliance"] for r in others)
                            and (clock > GIVE_UP and pile >= LEFTOVER if self.raiding else
                                 clock > SET_OUT and pile // STOCK > nearer))
        f = f[theirs if self.raiding else f[:, 0] < IN_REACH]
        apart = np.abs(f[:, None] - f[None]).max(-1)

        ours, at_home = f[:, 0] < EDGE, x < EDGE
        # Our hub stays active into the endgame, and from the transition into the first shift if theirs is the one to close.
        ours_first = phase == "transition" and view.get("firstInactive") not in (None, me["alliance"])
        left = clock + (SHIFT if early or ours_first else 30 if phase == "shift4" else 0)
        home_in = math.dist(place, (x, z)) / (CRUISE * self.robot["speed"]) * (1 if at_home else DETOUR)
        last_call = left < home_in + SETTLE + hop / max(1.0, self.robot["fire"]) + 1    # shoot now or keep them
        self.pause = max(0, self.pause - 1)
        self.clearing = (active and not full and
                         self.judge(f, (apart < 1.5).sum(1), ours, x, z, hop, cap, left))
        loaded = stocking and not at_home and not self.pause and hop > 0 and (self.passing or hop >= 0.75 * cap)
        self.passing = loaded and x < IN_REACH
        self.stuck = self.stuck + 1 if self.passing and hop >= self.had else 0
        if self.stuck > PATIENCE:                              # cannot pass from here: drive on and try again later
            self.stuck, self.pause, self.passing = 0, PAUSE // 2, False
        self.dry = self.dry + 1 if self.firing and hop >= self.had else 0
        self.had = hop
        pick = ours if self.clearing else ~ours if not ours.all() else ours
        f, apart = f[pick], apart[pick][:, pick]
        slow = pace(self.robot)
        sweep = self.sweeping and self.clearing and at_home and hop > 0                  # collect and shoot at once
        cleared = at_home and not self.clearing and hop >= 0.3 * cap    # a part load is worth shooting when already there

        self.firing = active and hop > 0 and not sweep and (self.firing or hop >= 0.75 * cap or cleared or
                                               (last_call and hop > min(5, 0.2 * cap)))
        if self.dry > JAMMED and hop < 0.3 * cap:               # it would wait here for the rest of the shift
            self.firing = False
        home = self.firing or (full and hop >= 1 and not sweep and not stocking)
        if home or len(f) == 0:
            tx, tz = place
        elif loaded and not self.passing:                      # out of their zone first, to where a pass reaches home
            tx, tz = IN_REACH - 1, z
        else:
            d = np.hypot(f[:, 0] - x, f[:, 1] - z)
            near = (apart < 0.5).sum(1)
            cross = (f[:, 0] < -S.HUB_X) != (x < -S.HUB_X)
            if self.raiding:                                   # the tightest pile, wherever it lies
                crowd = (apart < 1.5).sum(1)
                near = near * (crowd >= 0.8 * crowd.max())
            tx, tz = f[np.argmax(near / (d + 1.0 + 2.5 * cross))].tolist()
            if self.goal and math.dist(self.goal, (tx, tz)) < 0.3:
                self.vain += 1
                if self.vain > PATIENCE and math.dist(self.goal, (x, z)) < 1.5:    # beside it all this time: out of reach
                    self.skip.append((tx, tz, PAUSE))
            else:
                self.goal, self.vain = (tx, tz), 0
        if x < 0:
            tx, tz = round_tower(x, z, tx, tz)
        else:                                                  # theirs, on a raid
            tx, tz = (-q for q in round_tower(-x, -z, -tx, -tz))
        there = math.hypot(tx - x, tz - z) < 0.6
        # Cross a hub line through the lane beside the hub: ours, or on a raid theirs.
        hub = -S.HUB_X if x < 0 else S.HUB_X
        off, way = x - hub, min(LANES, key=lambda w: abs(abs(z) - w))
        if abs(off) < BESIDE and (way == LANES[1] or abs(abs(z) - way) > 0.45):
            if abs(abs(z) - way) > 0.45:                       # against the hub or the wall between the lanes: straight back out
                tx, tz = hub + math.copysign(BESIDE + 0.4, off), z
            else:                                              # in the narrow lane: along it, and turn only once past the wall
                tx, tz = hub + math.copysign(BESIDE + 0.4, tx - hub), math.copysign(way, z)
        elif (x < hub) != (tx < hub) and abs(off) < 2.6:
            lane = 1.55 if z >= 0 else -1.55
            tx, tz = (x, lane) if abs(z - lane) > 0.35 and abs(off) > 1.1 else (tx, lane)

        dx, dz = tx - x, tz - z
        dist = max(1e-3, math.hypot(dx, dz))
        halt = self.passing and not slow
        k = min(slow if sweep or self.passing else 1.0, dist / 0.4)
        err = (math.atan2(-dz, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
        shoot = self.firing and x < -S.HUB_X - 1.2 and there
        aiming = shoot or halt or (sweep and not self.robot["turret"])     # the game turns the robot to the hub
        out = [k * dx / dist, k * dz / dist, 0.0 if aiming else max(-1, min(1, -1.5 * err)), 1.0,
               float(shoot or sweep or self.passing), 0.0, 0.0, 0.0]
        # The special: extend the hopper, or collect with the intake that is nearer to facing the ball.
        label, self.since = self.robot["label"], self.since + 1
        if self.since > 15 and ((label in FOLDED and not me.get("special")) or
                                (label in TWO_SIDED and not aiming and dist > 0.4 and abs(err) > SWAP)):
            out[7], self.since = 1.0, 0

        self.hist = (self.hist + [(x, z)])[-15:]
        if self.escape[0] > 0:
            n, ax, az, turn = self.escape
            self.escape = (n - 1, ax, az, turn)
            out[:3] = ax, az, turn
        elif not self.noting and len(self.hist) == 15 and not shoot and not self.passing and math.dist(self.hist[0], self.hist[-1]) < 0.15:
            t = random.uniform(0, 2 * math.pi)
            self.tries, self.free = min(4, self.tries + 1), 0  # longer each time it is stuck again
            self.escape, self.hist = (8 * self.tries, math.cos(t), math.sin(t), random.choice((-1.0, 0.0, 1.0))), []
        else:
            self.free += 1
            if self.free > 30:
                self.tries = 0
        return out
