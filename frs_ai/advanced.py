"""The advanced hand-written driver: driver.py's plan, played harder. `--model advanced` plays it; training never sees it.

The models build on what driver.py suggests, and the behaviours here are ones they should find by themselves. So this
file may use driver.py, but driver.py, train.py, human.py and model.py must not use this one (a test checks).

What it does differently:
  - pulls the intake in while it shoots without collecting, and folds an extendable hopper once the load fits
  - weighs clearing up at home against a trip to mid-field by the extra balls for each extra second
  - turns to the hub on the way home, and goes on shooting until just after the hub has closed
  - if it can shoot on the move, shoots on its way to the nearest exit; if not, creeps into a pile in front of its intake
  - drives at full speed while passing, and passes on what it can replace instead of going home early
  - plows: pushes fuel into a trench and lets it roll home, without driving through itself
  - goes out through a trench with the intake ahead, and leaves fuel alone that another robot gets to first
  - collects in straight passes through the densest fuel, instead of steering at one ball after another
  - takes a trench only if it fits under the bar: with its nets, its hopper and its hood
  - speeds up and turns gently while shooting, more so the worse it shoots on the move
  - defends while its own hub is inactive, takes a turret's stock away, and goes around opponents who defend
  - never climbs

Everything is in blue's frame: our wall at -x, theirs at +x.

It can decide 10 to 60 times a second. Steering is worked out at every decision; whatever is counted "in decisions" below is
counted in tenths of a second, on a beat (self.b), so that it means the same at any rate.
"""
from __future__ import annotations

import math
import random
import time

import numpy as np

from . import field as S
from .driver import (APART, BODY_AIM, CRUISE, DETOUR, EARLY, EDGE, FILL, GIVE_UP, GRAB, IN_REACH, LATE, NEAR, PATIENCE, PAUSE, SET_OUT,
                     SETTLE, SHIFT, SIDEWAYS, SWAP, SWITCH, TOUCHING, TOWER, TRIP, WIDE, WIDEST, Driver, pace, round_tower, spot)
from .live import facing
from .robots import ALL, FOLDED, TWO_SIDED
from .stats import doing

BUMP, TRENCH = 1.55, 3.4                # the ways past a hub, metres to either side
LANES = (BUMP, -BUMP, TRENCH, -TRENCH)
# The first sweep takes what lies at the line, as long as there is a load of it (FRONT metres deep): the rest stays for us.
# Without a turret the depot (DEPOT metres out and farther) takes longer in auto than it brings.
FRONT, DEPOT = 1.3, -6.2
# In auto, touching an opponent is a foul for a robot entirely beyond the centre line; with its middle up to 0.45 m beyond, a
# part of it is still over the line. In contact it gets pushed on by half a metre, so with an opponent near its middle stays
# this near to it (ON_LINE). For each two metres they are farther away than ALONE it goes a metre farther.
ON_LINE, ALONE, SPELL = 0.1, 2.5, 10.0  # SPELL: our hub goes on counting this long after auto
# The first sweep of auto goes round behind the fuel at the line and comes home through it, as people drive it: what the intake
# leaves is pushed to where the robot is heading. So far its middle may be beyond the line for that whoever comes near (a part of
# it is still over the line then), and what a ball counts that it pushes home, or away from there.
CUP, CUP_FAR, CORRAL = 0.4, 1.2, 0.3
# In auto whoever is at the line first has the fuel there: straight on until this far before it, and only then into the pile. Aiming for the
# middle of the pile the way there was longer, and two people pushed ours off it.
# People go from the trench on one flat slant to the edge of the pile and take fuel from there on, without ever slowing down: 17 balls after
# 1.15 seconds, where ours had 2 to 9. RACES_AT: how far from the middle that slant meets the line. And how far its middle may get beyond it
# then: braking for less, it slowed from 4 to 2.5 m/s a metre and a half before the line.
# From there it goes round along the line at full stick (`RACES_ROUND`: over how many metres it turns), as people do. Braking at the line instead
# left it at 1.5 m/s in the thin edge of the pile: 20 balls after two seconds, where turning in early gave 40.
# Turning over 1.8 metres it was only at the line 1.0 m from the middle, half a metre short of it before, and pushed the outer half of the pile
# away. Opponents with the same robots were there 2.0 m from the middle, and had 61 balls on board after 2.6 seconds, ours 46.
RACES_ROUND, RACES_IN, RACES_X = 1.1, 0.5, 0.1               # ... until this near the middle; how far over the line its middle goes
# From RACES_BACK on it turns home in the same sweep, instead of handing over in the middle of the pile and stopping there to look for a new way.
RACES_BACK, RACES_HOME = 1.3, 0.8
# Not these: they take fuel in too slowly for it, had half a load when the pile was gone, and came home too late for a second one (0 of 6 autos won
# against the old way in; the others won 4 of 5). From a bump it swings out the same way first: straight ahead it stopped at the line, in the middle of the pile, with 17 balls.
SLOW_IN = "2481", "6329"
# An opponent this near to a partner of ours, and to our hub line, is busy with it; what the other lane of that pair then counts, in metres.
TIED, OTHER_LANE = 2.4, 5.0
# In its way is an opponent this much nearer to where we go, and less than this beside the middle of the lane. 5460 stood in line with a bump, the
# defender 1.2 m beside it, and turned back.
NEARER, BESIDE_US = 0.25, 1.0
# Screening: a robot of ours at home stands beside the opponent that keeps a loaded partner out, on the side it would have to go to. How near to it,
# how far from the middle of the hub at most (the bumps stay free), from how far away a turret does that, and one without a turret.
SCREENS, SCREEN_Z, SCREEN_FAR, SCREEN_NEAR = 1.05, 0.55, 4.5, 2.5
# With next to nothing on board only for so long (decisions): then it uses the free bump itself, to fetch the next load.
SCREENS_EMPTY = 20
# In mid-field: stand this far ahead of a loaded opponent, where it is going; look so far ahead for a place to be there first; and a second one stands
# this far beside the first, as a wall.
AHEAD_OF_IT, MEETS_IN, WALL = 1.15, (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6), 1.05
# Whom to defend: so many balls on board are about as many; and what the one it is defending counts more, so that it does not go to and fro.
ALIKE, KEEPS_ON = 10, 15
# Another pass has to raise the balls a second of the whole trip by this factor, or it goes home with what it has: one that is less than half
# full, and with more on board. Against people 41 of 61 balls were followed by a loop for 24 more, which brought 8 and cost a second.
# DELIVERS: what really comes in of the balls counted on a pass, measured in 1800 of them: straight ones, bends, loops.
MORE_BY, MORE_BY_FULL, GOES_WITH, DELIVERS = 1.15, 1.5, 0.4, (0.4, 0.9, 0.7)
# With our hub about to close: it only comes home if it can still shoot this share of its load, and at least so many balls. Otherwise their
# shift has begun for it already, and it defends or steals. And with little left out there (in loads) it goes to steal before that.
SHOOTS_REST = 10                        # a turret does not leave home with more: 4946 twice drove out with 27 balls it had been shooting
IN_TIME_FOR, AT_LEAST, BARE_FIELD = 0.6, 12, 0.35
SOON_OVER, SOON_OVER_KEPT, SURELY = 1.0, 1.8, 200               # an opponent this many seconds from their hub line comes before any that is not (the one it holds: longer)
SLIPS_MOST = 5                          # times it tries to get past sideways when it is over the hub line already, before it backs out
KEEPS_EXIT, EXIT_FOR = 2.5, 30          # metres by which another lane out has to be better than the one it chose, for so many decisions
RACES_TO, RACES_FOR, RACES_AT, RACES_OVER, FRESH = 1.0, 14.0, 2.65, 0.45, 17.0         # RACES_FOR, FRESH: seconds left in auto until which these hold
# With a load it keeps to the lane its line leads to: another has to be this much better. And what turning round costs in metres, for
# each metre a second it goes the other way.
KEEPS_LANE, AGAINST = 1.15, 0.8
# Fuel in front of our exits (nearer the hub than this) is for the end of a trip: taken first it leads away from the way home, and back
# again. What such a ball counts on the way out; and balls with which a loop is worth it, however big the hopper.
AT_EXITS, EARLY_ONE, LOOP_LOAD = -1.9, 0.6, 45
# The end of auto: so many seconds before it, it leaves with this share of a load at most, and stands as deep in mid-field as it may when the bell
# rings. Then and on the first trip after it goes for what lies beyond the line, which the opponents would have at their door.
BELL, BELL_LEFT, DEEP_FROM = 2.4, 0.12, 0.0
BESIDE_IT, BESIDE_WORTH = 1.4, 1.25     # so near a lane, and so much more a loop that ends there is worth
BESIDE = 1.3                            # this close to a hub line there is no room to change lanes
MOUTH = 1.8                             # where to line up for a lane, metres before the hub line
EXIT = 1.1                               # where to wait at an exit of our zone while shooting: still inside
# Nets that overfill: the most balls with which these got under the trench's bar, measured in live matches with the hopper
# extended. Pulled in, the same load stands higher: 7558 fitted with 19 balls. With 46 it got stuck, and 44 is the most that ever fitted.
NETS = {"254": 40, "7558": 44, "359": 47, "2056": 43, "2046": 50, "1706": 45, "971": 41, "4414": 62, "7769": 61, "1833": 48,
        "9496": 55, "9785": 45, "6329": 54, "180": 40, "581": 50,
        "5940": 47, "9470": 47, "67 V1": 38, "2231": 31}
CLOGS = {"1678", "5940"}                        # with its hopper extended nothing comes out while the intake is in
UNSNAGGED = {"9496", "118", "1706", "955"}      # robots whose hood goes under the bar, also with the "Hood up" key: tried live, alone, 28 Dec
# Robots whose hood, or whose height, stops them at the bar while they shoot, still in our zone: there nobody pushes them away. 1690, 971,
# 1323, 1360, 2056, 359 and 2231 stop 0.3 m farther on, where their shots count as passes; the others drive on under it.
PROPS = {"2910 V2", "7558", "4414", "1114", "7769", "4946", "254", "2481", "9999", "1833", "6329", "5000", "6328", "125", "604", "581", "2046", "498",
         "5940", "9470", "7407", "67 V1"}
PROP_X, PROPS_FOR, PROPS_FROM, PROPS_AT = 1.15, 10, 3.4, 2.3     # metres before the hub line it lines up at; balls worth it; metres it goes for that; and how near an opponent has to be
FLAT = {"9785", "9496", "118", "1706", "955"}                 # every other robot raises its hood to shoot or pass, and then hits the bar too
TOO_TALL = {"604", "4946"}               # their cards do not say so, but in 15 tries neither ever got through a trench
BARRED = 60                             # decisions to stay out of the trenches after getting stuck at a bar
READY = 2.6                             # have the intake out this far before the hub line: some hit the bar with it in
LOWER_THERE = 1.2                       # and only this far in their zone, as long as it steals there and is not on its way out
LOWER = 2.0                             # so it stops shooting this far from the hub line, in front of a trench
SQUARE, CROOKED, HALT = 3.2, 0.3, 1.45     # in line with a trench from this far before the hub line; more radians off than this it is not; and waits here until it is
SPARE = 6                               # balls it may still pick up between choosing a trench and reaching the bar
# Plowing: a strip as wide as the robot, along a lane. Worth going for with this many balls in it.
STRIP, PLOW, BALL = 0.45, 8, 0.16      # BALL: metres of detour one ball is worth when choosing the way home
LAST_PLOW = 1.5                         # seconds it takes longer than passing from where it is
# The balls roll on through a trench by themselves, so it stops outside: metres from the hub line, and beats until it plows again.
# Gathering for a plow: strokes from the middle to the wall push fuel together there. Balls that stay in front of it on the way, how far
# from the middle a stroke ends, balls one plow takes along at most, balls it has to come to, and how many a stroke has to bring.
KEPT, TO_WALL, MOST, ENOUGH_ROW, A_STROKE = 0.6, 2.95, 45, 16, 6
STROKES, FULL_ENOUGH = (-1.2, -0.4, 0.4, 1.2, 2.0), 0.85        # where strokes begin; and with this share of a load: with less it takes the balls in
OUTSIDE_IT, PLOWED, HIGH = 1.45, 40, 2.4                      # HIGH: a tall one starts no farther out
OPEN_TOP = {"4946", "9999", "3006"}                    # fuel that falls into it from a hub without touching the ground first is a foul
MOUTH_LONG, MOUTH_WIDE, FALLING = 2.4, 1.2, 25               # where that comes down: metres from the hub line, to either side; and decisions
# These shoot with their intake out. Pulled in, 3006 landed 31 % of its shots (560 points a match against 478). 1323 shoots over its
# intake: pulled in and turned to the hub it hit 17 of 53, out 68 of 72. In the other directions it makes little difference on average.
# In 6328 balls get stuck at the top of the hopper with it in: 610 and 630 points alone, out 735 and 746.
KEEPS_OUT = {"3006", "1323", "6328", "971"}            # 971: a person saw the same
# These four hit a trench's bar with the intake folded, measured in both directions for 32 robots: seconds it has to be out before they
# get there. 9785 never got through by pushing on, the others after two seconds.
FOLDS_HIGH = {"9785": 1.9, "1323": 1.25, "125": 1.25, "6329": 1.25, "1833": 1.25}      # 1833 hung on it for 1.2 seconds, half unfolded
LAST_OUT = 0.8                          # seconds before the last ball
AT_BAR = 0.55                           # metres before the hub line at which it would touch
ASLEEP = 80                             # decisions without moving or shooting after which an opponent is not worth defending against: nobody drives it
SLIM = 3                                # with at most this many balls, pull everything in to slip past a defender
CRAWL = 0.15                            # at least this much stick on the way to the exit while it shoots
LOOK = 2.0                              # metres before the start of a pass at which it begins to bend into it
BEHIND, FARTHEST = 0.6, 3.0             # start this far behind the last ball, but no farther out than this
# Collecting: straight passes. A pass is SHORT metres at most and takes in fuel this far to either side of its line.
SHORT, SWEEP, SWATH, ANGLES, CLOUDS = 3.5, 3.5, 0.36, 16, 6      # SWEEP: across mid-field, on a trip it wants to be home from soon
SCRAPS, WATCH, BARREN = 6, 30, 60       # clearing up at home that brings in less than this many balls in WATCH decisions is
                                        # not worth it: shoot what there is and go out, and do not come back to it for a while
SIDE = 3.35                             # how far to either side to stop for a pile
# Fuel piles up at the foot of the bumps and against the hub, 2.5 to 3.05 m from the middle: 90 balls on average, as many as in the
# rest of mid-field, and more in the mouths of the trenches. Along that face its middle gets this near, and into a trench this far.
FACE, SQUEEZE, INTO_TRENCH, TRENCH_FUEL = 3.05, 0.17, 3.0, 3.5
HALF, NOSE = 0.46, 0.26                 # metres from a robot's middle to its bumpers, and how much farther its intake reaches
HUGGING = 0.42                          # along a wall it takes in fuel this far to either side: also what lies against it
TURNING = 3.0                           # radians a second, to weigh a turn against a farther pass
WORTH_IT = 0.3                          # nor going home as the hub closes; at the end of the match any ball is
HOMEWARD = 1.0                          # how much of the way home counts in choosing a pass
REVERSE = 1.0                           # seconds to turn round at full speed and head back
TURN_IN = 0.4                           # the same on a trip, where stopping and the way back are counted themselves
# Bends: how sharp, in radians a metre; made of steps this long, this many at most; after how many one goes over into the other; the
# seconds a way costs besides its driving; metres a second squared a robot can turn with; and seconds for ending in front of a wall.
CURVES, STRIDE, STRIDES, SPLITS, FLOW = np.array([0.0, 0.3, -0.3, 0.7, -0.7, 1.2, -1.2, 1.8, -1.8]), 0.25, 26, np.array([3, 7, 12]), 0.8
# What it gains at each speed driving straight at full stick, measured in 60 live matches. Turning hard as well it gains 0.2 at 2.5 m/s
# instead of 3, and loses 2.4 at 3.5: so at speed it turns with this much stick at most, unless its intake has to come round to fuel right here.
PICKS_UP = (0.0, 1.5, 2.5, 3.5, 4.4), (4.6, 3.6, 2.8, 1.5, 0.0)
TURNS_FAST, TURNS_BY = 1.8, 0.45
GRIP, INTO_WALL, NEAREST, ROLLING = 6.0, 0.6, 220, 1.0         # only the NEAREST balls count; slower than ROLLING it can set out any way
ARCS = True
# A robot turns about two decisions after the stick, 0.37 radians for each decision at full stick (measured in live matches).
COMING = 0.25
ENDS_IT = 0.6                           # with this share of a load it drives a bend to its end, without planning again
AGAIN, GOES_ON, ON_LINE_AGAIN = 6, 3, 3.0                     # decisions after which it plans again; steps before the end; pull back to the way, 1/s
TOP, GAINS, STOPS_AT = 1.4, 2.4, 9.5     # top speed as a multiple of its average; and metres a second squared, measured: speeding up, and braking
TURN_COST = 0.3
EASE = 0.6                              # stick at the start of a pass while it still faces the wrong way
STOP_FOR = 0.6                          # seconds a pass costs besides its driving: a handful close by is not worth more than a pile farther on
HANDFUL = 0.12                          # nor is a trip home for less than this share of a load
THIN = 0.8                              # thinly spread fuel: balls a metre of driving, times the root of their density
GOING, ON_TIME = 0.6, 0.6               # for the last way home: share of its top speed, and seconds to spare
THINLY = 0.8                            # metres four balls may be spread over to begin a sweep along the wall there
HEAP, ALONG, WALL_LOAD, TAKING = 1.1, 0.8, 0.75, 2.5         # fuel at home for robots without a turret: half the width of a dense pile, how far
                                        # from the back wall still counts as along it, the share of a load it takes there; seconds to collect outside
NEARLY = 14                             # an extendable hopper goes out when only so many more balls fit in as it is
# Fuel others get to first: seconds it looks ahead, how far beside their way they take it in, how much sooner a partner and an opponent
# have to be there than we are (a partner's we leave alone even when we are a little sooner), and how slow one has to be to stand still.
OTHERS, REACHES, THEIRS_BY, IDLE = 1.8, 0.6, (-0.5, 0.2), 0.7
TURRET_HOME = 2.0, 0.6, 150             # loads that have to lie at home for a turret to clean up there, to go on with it, and at most so many balls
OUT_FOR = 2.0                           # how much better home has to be to turn back with an almost empty hopper
GRACE = 2.0                             # the hub goes on counting this long after it went inactive
IN_TIME = 1.0                            # seconds a turret allows itself on the way home from passing: with 0.2 it was late for one opening in four
REFILL, TOP_UP = 8.0, 12                # balls a second in mid-field; pass on part of a load if at least so many can be replaced in time
# A robot that stops to shoot creeps into a pile that lies right where its intake points, with at least PILE balls in it.
PILE, CREEP_REACH, CREEP_FAR = 6, 2.2, 3.9                   # metres ahead, metres from the hub
# How far a robot without a turret may push the stick while it shoots and still hit at least 90%. Measured in live matches,
# 50 to 150 balls for each robot and stick, driving across the hub's front and away from it. The game slows a robot that
# shoots, each to its own top speed, so this is not the speed itself: at 0.4 a 254 does 0.5 m/s. Its rating for shooting
# on the move does not tell: 7558 (20%) hits at full stick, 6329 (15%) at a half.
SAFE = {"7558": 1.0, "7769": 1.0, "1114": 1.0, "254": 0.4, "6329": 0.4, "1833": 0.5, "581": 0.35, "498": 0.35, "1678": 0.3, "5460": 0.35,
        "6328": 0.5, "9785": 0.3, "2046": 0.25, "9999": 0.2, "9496": 0.2, "2481": 0.15, "2910 V2": 0.0,
        "67 V1": 1.0, "955": 0.35, "5940": 0.2, "9470": 0.2, "7407": 0.2}
# Shooters that do not turn all the way: how far the hub may be from straight behind the robot, with some margin. The game
# turns robots without a turret to the hub, but not these.
ARC = {"604": math.radians(120), "971": math.radians(78), "118": math.radians(98), "5460": math.radians(10)}
SHOOTS_ASIDE = {"67 V1": -math.pi / 2}  # its intake is on its side: where that points when it shoots, from the direction of the hub (measured)
AIMS_ITSELF = {"5460"}                  # listed with a turret, but it turns only 18 degrees: play it as a dumper
IN_VAIN = 50                            # decisions a shift it may spend on defence without holding anybody up
HOPELESS = 45                           # decisions without a shot, so after two tries with the intake, after which it drives to and fro
UNWIND = 0.8                            # radians: with the hub this near to straight ahead a turret has to turn all the way round
LOWERED = 6                             # decisions after lowering a hopper before the intake follows
# Turned as far as it gets, against a wall or right in front of the hub, the game goes on "aiming" for ever: 498 stood like that for 20 seconds
# with 41 balls. After this many decisions of it, standing and not turning, it lets go of the key and drives clear for so many; hub closer than this: back.
AIMS_FOR, GETS_CLEAR, TOO_CLOSE, WELL_OFF = 12, 7, 1.7, 0.35
UNJAM, STROKE = 8, 12                   # decisions without a shot after which it moves its intake out, and then in: it needs a second for each
GIVE_UP_ON = 32                         # and after which it leaves with the last ones
A_LOAD, ROOM, NEST_NEAR = 0.45, 0.5, 2.5   # share of a load it shoots before it collects more at home; metres it needs beside the tower to turn;
                                        # how far one that has to stand still to shoot goes to do that beside its stock
IN_THERE = 20                           # balls behind the tower for which a turret stops shooting
ENOUGH, SLOW, BACK_OUT = 0.2, 12, 1.5   # share of a load it goes home with if more comes in too slowly; decisions that is measured over; seconds to get out again
TURRET_LOT = 0.2                        # share of a load from which a turret passes: it goes on collecting meanwhile, so there is nothing to wait for
TURNS_OUT, TURN_A_BEAT = (0.2, 0.6), 0.37  # stick with which a shooting turret turns to the exit; radians in 0.1 s at full stick
LONG_WAY = 4.2                          # radians: rather than turn so far, it lets its turret go round once
ROUND_IT = 1.2                          # metres longer the way to an exit on the other side of the hub is
HUB_CLEAR = 1.75                        # metres from the middle of the hub: nearer than this it hardly gets a shot off
OFF_FIRST = 14.0                        # until so late in auto a turret goes for mid-field, and not for the depot
SHARE, RATE = 0.58, 1.0                # of the balls in its way, and of its intake's rated speed: what it really takes in
SIDESTEP, GOES_OUT = 0.6, 0.85          # of its speed: on a few metres to another lane, and when it comes out of one
FREE_LANE = 3.0                         # with an opponent this near to a way into our zone it picks its way lane by lane
CHASES = 3                              # following a loop it steers at full stick for the point so many steps ahead on it
UNTIL, WAITING, GOES_IN = True, 1.0, 9.0       # it collects for its opening on loops that take that long; what a second of waiting counts; seconds before it a full one drives in
STRAIGHT_IN = True                      # at the end of a loop with a load: into the lane at once
WINDOW = 8                              # steps of its line it looks ahead for the place it has reached
MOUTH_HOME = 1.25                       # like MOUTH, where it goes out from our zone
NO_HAIRPIN = 1.5                        # a loop with a slower spot than this has to be better by a bit: what it drives there is slower still
DOUBLES_BACK = 4.0                      # a turn this tight, one over a radius in metres, is no bend: there it stops and goes back
SOON = 5                                # steps of its line: with fuel that near the intake has to be in front, before that it just drives
DRIVES_LOOPS = True                     # drives whole trips as one line; else in straight passes
SLIDES = 0.08                           # metres in a tenth of a second: slower than this against an opponent it slides round it, and leans on it
REPLANS = 5                             # tenths of a second between two plans for its way out while it shoots
STILL_THERE = 0.6                       # with less than this part of the fuel left on the rest of its loop it plans anew
LOOP_AGAIN = 30                         # tenths of a second it keeps to a loop: planning anew all the time, it wavered between two
LOOPS_FROM, LOOPS = 3.5, 1.5              # it plans loops within this of the middle; seconds another lane has to be better by at the end of one
# A loop begins and ends right at the lanes, and may sweep along our hub: the fuel that comes out of it lies there. With its ends 1.8 m before
# the hub line and one turning point, it drove past that to mid-field; in 29 trips of four matches lines laid by hand brought 15% more a second.
LOOP_START, LOOP_END, LOOP_LOW, IN_LANE = 0.75, 1.0, -2.5, 0.4    # metres from the hub line, coming out and going in; how near our hub it goes; and beside the middle of a lane
LOOP_SHARE, LEADS_ROUND = 0.8, 6.0      # of the balls in its way it takes in on a loop; radians a second it turns while it collects
LOOP_NEAR = 1.6                         # up to here it tries them evenly, and then once more along the bumps on the other side
LOOP_FAR, LOOP_POINTS, A_LOOP, LOOP_GRIP = 2.45, 13, 0.35, 14.0      # loops: how far out they go; points on each half; share of a load one has to bring home; and sideways, m/s2: people reach 10 and more
DASH = 1.0                              # metres to the next fuel at home from which a turret saves its last balls and drives there at full speed
LAST_LOT = 5                            # balls with which it does not stop shooting to collect
LAST_FEW = 3                            # decisions without a shot after which a nearly empty robot leaves with the rest
TRICKLE, DREGS = 0.4, 0.15              # with less than this share of a load, and balls coming out at less than this part of its rate, it leaves too
STEP = 1.5                              # metres a second a full stick changes in a decision, with the delay
MERGE, SLANT, AHEAD = 1.3, 0.5, 1.3      # metres: from this far beside a lane it curves into it, if there is room for that
OVERSHOOT = 0.25                        # metres past the middle of a lane
SHOOT_IN = 0.8                          # metres past the hub line from which it shoots; a person does from 0.6
BRAKE, SHOOTING_SPEED = 7.0, 1.4         # metres a second squared it can count on; and metres a second at full stick while it shoots
# Metres from the hub within which a robot without a turret shoots right away. Measured in live matches: 1678, 498 and 7558 hit 84 to 100%
# from beyond 3.8 m, so from anywhere in the zone; 254 only 70%, which costs more than driving closer.
FARTHEST_SHOT, SHORTER = 5.6, {"254": 3.8}
CLOSE = {"9496"}                        # hits 93% from 2.2 m and only 82% from 2.5 m and farther, even standing still
# Stick change per decision while shooting (1.0 is top speed), for a robot that cannot and one that can shoot on the move.
GENTLE, BRISK = 0.04, 0.16
GENTLE_TURN, BRISK_TURN = 0.06, 0.25
# Two turrets: raid for less, and pass from inside their zone, if a pass from there gets home: it has to come down HOME_FAR
# from the middle. In 30 matches a raid brought home 1.3 balls a second and passing from mid-field 3 to 5, so only for a big pile.
FLOW_IN_AUTO = 2.0                      # seconds a bend has to be better by in auto: there the fuel lies in straight rows
THEN = 0.1                              # seconds until a stick shows: it steers from where it will be
HELD, SWINGS, SQUARED = 2, 0.45, 0.6     # held in a corner for so many decisions it backs off this far, until it is this close to its heading
SOONER = 0.5                            # with ever more decisions a second it answers a stick in this share of the time it takes at 10: 80 ms at 60, against 140
ANSWERS = 0.34, 1.34                    # its speed a tenth of a second from now depends on the sticks sent from here to here, in tenths ago
KEEPS, FORESEES, SLOWS = 0.5, True, 0.2       # share of its speed left after one decision; use that; seconds for each metre a second it has to slow down for a bend
SIDEWAYS = 0.4                          # seconds a radian
SURE = 3                                # decisions
RESTART = 0.5                           # seconds for each metre a second
LOOKS = (0.0, 0.25, 0.5, 0.75, 1.0)       # seconds: in auto it looks so far ahead for how near an opponent will come
WAITED = 5                              # decisions
HOARD_BY = 11.0                         # seconds left in which a trip into their zone still brings something home
CARRY, CARRIED = 0.85, 5                # share of a load with which it comes back into reach to pass it home, and down to how many it then goes on
MOUND, MOUND_LEFT = 1.5, 0.25           # stealing, it takes the densest pile first: metres around its middle, and the share it may leave of it
TO_STEAL = 35                           # so many balls in their zone are worth going in for
PILE_ON, PILE_STAYS = 35, 25             # if so many of them lie in one pile; and what the next pile has to hold for it to stay
GUARDS, GUARDS_FOR = 2.0, 15            # a pile this near to one that shoots from it is not there to be stolen; for so many beats after its last shot
THIN_PILE, AND_MORE = 12, 1.3           # a smaller pile, down to this, is worth staying for if none in mid-field is thicker; and going in for if it is so much thicker
SAVES_TO = 0.25                         # nearly empty, a turret collects at full speed up to this part of a load before it shoots again
WRAPS_UP, SHOT_BY = 4.5, 2.0            # seconds before our hub closes for their shift: only fuel it has this long before that
SPOILED = 0.3                           # only one that shoots no better on the move than this (SAFE, or its card) is worth hitting while it shoots
KNOCKS, UNPROPPED = 12, 4               # beats it goes on hitting a shooter once it began, and for how many that one has to stand free first
IN_FRONT, FILLS_IT = 1.7, 0.5           # metres to either side of a bump that count as in front of it, and the part of what is missing that has to lie there
NEAREST_FROM, NEAREST_LOAD = 9.0, 0.4   # in auto with less time and this part of a load it comes home over the nearest bump
STEAL, STEAL_LEFT, HOME_FAR = 55, 25, 4.3      # balls that lie together for a trip into their zone, and down to how many it stays
TURRET_STOCK, TURRET_SCRAPS = 40, 20     # and with a turret among the opponents
# Under a tower: these fit between its uprights and the wall, measured in live matches, so they can sweep all along the back wall.
UNDER = {r["label"] for r in ALL} - {"2481"}             # that one got stuck in all of 33 tries
# These only just: straight ahead at full stick both caught an upright in half of the tries. Turned this much, so that they press
# flat against the wall, both got through every time (4 each); slower helps as well.
FLUSH = 7.72                            # metres from the middle of the field: this far out a robot touches the end wall
TIGHT, CAREFUL, TILT = {"4414", "4946"}, 0.6, 0.12
# Metres from a robot's middle to its ends: in front with the intake out, and behind. Measured by driving into a wall; an extended
# hopper adds height, no length.
ENDS = 0.63, 0.41
TOWER_IN, TOWER_OUT = 2.1, -1.7         # to the side of our tower: where such a sweep has to be in line with the wall
OUT_THERE, HURRIES = -0.6, 0.7          # a hurried trip: where it turns round, and the share of its speed it makes
KEPT_OUT, STAYS = 25, 0.35                # decisions kept out after which it plans for that; share of a load at home worth staying in for
FREE = 2.0                              # metres an opponent has to be farther from a lane than we are, for it to be free
# Passing over whoever keeps it out: off. The defender has to leave at the end of the shift, and then a full load is worth more than an empty robot.
PASSES_OVER = False
SHUT, SHUT_NETS, OVER_LEFT = 40, 25, 4    # decisions kept out before it passes its load over, with only two lanes to choose from; balls it may keep
# In their zone it is different: held there after it held somebody up itself, it lost 8 to 25 seconds of its own shift four times in 30 matches,
# as the opponent had just come to that bump. After this many decisions, with this much of the shift left, the load goes over that one's head.
SHUT_IN, SHUT_LEFT = 12, 7.0
DULL = 30                               # decisions; with half a load the next ball comes within one second
# Over a bump it takes half a second longer than through a trench (measured in 270 crossings), and fuel gathers along the wall there,
# which it takes in with the intake ahead: metres a bump costs, metres each of those balls is worth, for how many at most, and how far out.
BUMPY, ON_THE_WAY, ENOUGH_THERE = 1.2, 0.12, 20
AT_EXIT = 1.0                           # metres from an exit at which it shoots right there, instead of going to another
OUTSIDE = 0.04                          # metres of detour a ball right outside an exit is worth
# Defence
SPENT, ENDING = 0.2, 0.45               # a shooter with this share of a load left is not worth hitting; nor below this one, if it takes longer to its exit
HEAVY = 0.5                             # defend with at least this share of the hopper full: a heavy robot is hard to push
NEUTRAL, NEUTRAL_BUMPS, COMMITTED = 1.3, 0.8, 1.7      # to either side while it has not chosen a lane, and if it can only take the bumps; this near the hub line it has
REFILLS = 1.5                           # seconds longer that one shoots who has a stockpile beside it
# One that comes along the side wall is heading for the trench: seen from this far off the hub line, the post is in front of it, in reach of the bump.
SEES_TRENCH, AT_TRENCH, BY_WALL, HEADS_IN = 4.5, 3.1, 2.4, 1.2     # and coming at so many metres a second
SLIDES_BY = 0.95                        # metres from the hub line at which it slides past the hub without touching it
CLOSE_BY, LEAN_TO, LEANS = 2.4, 0.6, 2.3      # nearer the hub line than this it follows this share of the other's distance to the middle, up to so far
STAND_HUB, THEIR_PACE = 1.4, 3.5         # metres from the hub line in front of the hub itself; metres a second they come at
# Collecting or passing in their shift it stays loosely near the opponent, as people do: within this of where that one goes home, if there
# is that much fuel. And seconds it wants to be there before that one: from the far corner of their zone it came too late.
LOOSE, LOOSE_LEFT, FIRST_BY = 4.0, 15, 0.7
# With the intake in these are much wider than long (2481: 1.02 m and 0.71 m), measured by driving every robot against a wall with each
# side. Sideways over a bump there is less of them for a defender to hit: sideways with one this near in the way, for at least so many decisions.
SLENDER, IN_OUR_WAY, STAYS_THIN = {"2481", "6329", "1833", "4414", "3006"}, 2.8, 6
BROAD = {"2481", "4414"}                # wider than long even with the intake out: these block facing the opponent, the others sideways
STAND = 1.15                            # metres from the hub line to block at
FINISHES, ONE_PASS = 1, 1.5             # a turret goes for fuel at home while it shoots only if it can finish that; seconds for a pass
SETTLES, ALMOST = 1, 0.8                         # metres from an exit at which it no longer changes it for one that opens as the hopper empties
ENOUGH_HOME = 150                       # as much as a turret shoots in a shift: with that at home, keeping one from its stock is worth more than passing
LADEN, PLENTY, NEARBY = 0.3, 40, 5.0     # worth stopping: on its way home with this share of a load, or on its way out with
                                        # less than PLENTY balls lying in its zone; and no farther away than NEARBY metres
# In auto with a partner everyone leaves through the trenches and comes home over the bumps, so that they do not meet. Metres it goes round for that.
ONE_WAY = 5.0
FENCE = 0.3                             # and how far from the border of its share its middle turns round: the robots are 0.8 m wide
UP_TO_IT, CUPS_AT, CUPS_ROOM = 0.1, 1.3, 0.8                           # with a partner it also swings out over the line first, unless an opponent will be this near
# Along the side walls of mid-field: fuel lies right against them, so it drives where its bumper touches; and driving outwards there it
# pushes what it does not take to the opponents, so such a ball counts only so much on the way out.
AT_WALL, NEARS_WALL, WALL_FUEL, PUSHED_OUT = 3.57, 3.05, 3.1, 0.3
# It touches at 3.49. With its middle at 3.45 or more a pass took 84 % of the balls against the wall, nearer the middle 16 % (514 balls):
# so it leans on the wall while some lie ahead, from this z on, up to this x (then it lines up with the trench), with this much stick.
LEANS_FROM, LEANS_TO, LEANS_BY, AGAINST_IT = 3.05, 2.45, 0.35, 3.85
CUT_OFF = 0.7                           # a turret is kept in with less than this share of a load: spoiling its shots does not work, keeping it from fuel does
WORTH_PASSING = 15                      # balls in mid-field and on board for which a turret passes and leaves the defence to a partner
OVERLAPS, ENOUGH_OF_IT = 0.5, 0.5       # how far its share of mid-field reaches into the next one's; and the part of a load that has to lie in it
# Keeping clear of partners: how near two middles may come, how many seconds it looks ahead, and what a turn, a slower drive and
# changing its mind about the side cost against being too near for a moment. Whoever has the right of way looks ahead only so far.
CLEARANCE, LOOKS_ON, TURNS_AT, SLOWS_AT, SIDE_KEPT, INSISTS = 1.0, (0.2, 0.35, 0.5, 0.7, 0.9, 1.1), 0.35, 0.5, 0.8, 0.36
GIVES_IN = 20                           # and after so many it no longer minds: that partner does not move
TIGHTEST, SQUEEZES = 0.88, 0.02         # held up by one it comes nearer, by so much a decision: the robots are 0.8 m wide
SWERVES = (0.0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4, 1.9, -1.9)
WORTH_LEAVING = 10                      # balls out there without which it shoots its last ones first
FEW, FEW_LEFT = 3, 0.04                 # with so few balls, or this share of a load, it stops shooting and goes: they come along on the next trip
DRIVES_OFF = 0.3                        # and over a bump it drives off so many seconds before the last ball is out, still shooting
# In front of our tower fuel collects that no pass reaches: the robot does not fit in there, but its intake reaches it from the side.
AT_FRONT, FRONT_AT, FRONT_ENDS, FRONT_REST, SWEEPS_AT = 5, -6.42, (-0.95, 1.35), 40, 0.6
OPENING, OPENS_WITH = 9.0, 6            # the turret that empties the depot first: until so late in auto, or until so few balls are left in it
# Partners in the lanes at home. One that comes in with at least this share of a load, from so far out, goes first: a lane it uses costs
# another robot so many metres on its way out, and for at most so many decisions it waits beside it. Coming in, a lane that a
# shooting partner blocks costs so many metres. MAKES_WAY: the one that shoots steps aside for one that comes in there all the same. In 12
# matches of 3v0 partners touched for 3.8 seconds with both and 2.6 with only the detour, and scored the same. On since
# a person watched one wait with a full hopper for 3 seconds behind a partner that shot in its lane, three times in five matches.
BRINGS, COMES_IN, GIVES_WAY, WAITS_FOR, IN_ITS_WAY, MAKES_WAY = 0.25, 3.5, 5.0, 25, 5.0, True
# Beside a turret one without leaves the fuel at home to it: balls a second a turret gets rid of there (share of its rate of fire, at most).
CLEARS, CLEARS_MOST = 0.6, 7.0         # six turrets: 7 balls a second in 27 matches
DEFENDS = 2.2                           # a partner so near an opponent is defending; one is enough in each part of the field
SAME_TIME = 4                           # beats: both came into their zone at once
PARTNER = 1.5                           # metres it goes round for a lane without a partner in it
YIELDS, BUMPS = 0.4, 1.2                # in auto: metres it stays back from the line when an opponent will be this near: it pushes us over
LAG, TOUCHES = 0.2, 1.8                 # seconds from a stick to when it shows, for stopping at the line in auto with an opponent this near
POOR = 40, 14                           # decisions in mid-field with fewer than so many balls: then rather a load that lies at home
SHARES = 2.2                            # a partner this near an opponent has it: no use for two of us there
COMES, CLEARLY = 0.7, 0.9               # a partner this far from a lane, or that will be in 0.4 seconds, counts as on its way in
BUMP_FLOOR, TRENCH_FLOOR = (0.3, 2.9), (2.6, 9.0)      # the floor that belongs to a bump and to a trench, metres from the middle
AT_LANE, NEAR_LANE, CLEAR_OF = 1.7, 3.5, 2.1      # blockades: metres from the hub line that count as at a lane; an opponent this near; and how far to stay off
SNAG = 100                              # decisions to stay pinned at most
RAM, RUN_UP = 4, 6                      # when bumping: decisions of leaning on it, then of backing off for another go
PUSHED = {"2910 V2"}                    # turns more easily when pushed from the side than when hit on a corner
CORNER = 0.2                            # metres beside its way on the side of the corner, when it already steps across
GIVES_UP, SLACK = 0.5, 0.95               # metres a second away from us; metres in front of its post it goes along pushing at most
CROSSES, CROSSES_FROM, CROSSES_BY, CROSSES_OUT = (1.05, 2.1), 2.2, 0.35, 0.05      # where on a bump it stands in the way, metres from the middle; from this far before the hub line; seconds it looks ahead at most; and a little to the trench's side
CORNER_PUSH = 4                          # how hard it steps across for each metre too far beside, at the corner
PASSING_BY = 0.55                       # metres beside the way an opponent wants to go: farther than this it slips past
STAYS_CLEAR = 25                         # decisions it then shoots from there
SHOVED, DASHES, BREAKS = 10, 8, 2.4       # decisions it aims while an opponent pushes it, before it drives clear of it; for how long; and how far at most
CONTACT = 1.1                           # metres between two robots that touch
LEAN = 6                                # decisions stopped by an opponent on a pass before it looks for other fuel
HELD_IN = 0.15                          # seconds a trip counts for more, for each decision it is kept in
SETTLED = 10                            # decisions it keeps to a lane it has settled on
CLEAR = 1.0                             # metres from the hub line at which it can still run along the hub
MEETS = 1.1                             # metres from the hub line at which it is in line with the lane
PACE, GRIPS = 4.2, 0.8                  # its speed on those curves; how hard it corrects towards the speed it should have
TURNS, EASES = 5.5, 5.5                 # metres a second squared: turning round at an end, and coming into line with a lane
RACE, LEAD, LEADS = 1.0, 0.5, 0.25       # weight of being later at a lane than an opponent, in metres; margin; seconds we look ahead
HIT_FROM = 3.5                          # from its post it goes for a shooter only this close by
SHOOTS_FROM = 4.1                       # they shoot from this far out already, before they are off the bump
ACROSS = 1.2                            # metres past the hub line at which a robot is wholly in the next zone
STILL = 6                               # decisions over which a robot has to have moved, or it counts as held still
PINNED, BACK_OFF = 24, 9                # decisions of holding a robot still before letting go (a pin is 3 seconds), and for how long
SEES_AHEAD, ROOM_FOR, ROUND_BY, OPEN_FIELD = 2.4, 1.0, 1.35, 2.75      # an opponent in its way in mid-field: metres ahead; to either side; how far beside it to pass; and up to where, from the middle
KEEPS_SIDE, SEES_THROUGH, FOLLOWS_AT, OTHER_FUEL = 10, 5, 1.3, 15      # decisions it keeps to that side; after how many it may cut back; metres a second at which the opponent came along; and when it goes for other fuel
CUT_ENDS = 1.12, 2.08                     # metres from the middle between which a robot's middle can cross a bump beside the hub and its walls
CUT_FROM, CUT_TO = 1.12, 1.25             # metres before and behind the hub line at which such a crossing begins and ends
SLIDES_PAST, SURE_OF, CUT_FOR = 0.62, 0.08, 22 # metres beside a defender at which it slides past it; to spare; decisions it keeps to that line at most
SWINGS_BY = 0.12                             # seconds of its sideways speed by which it turns onto the crossing sooner
REVERSES = 8.0                            # metres a second squared at full stick the other way
PATIENT, TIGHTER = 15, 0.012              # after so many decisions of running to and fro it takes a gap so many metres tighter with each
CLIMBS = 2.5, 3.2                        # metres a second up a bump and down again, from the logs of 28 Dec
SHOWS_AT, ROUND_AT = 1.5, 1.6            # metres from the hub line at which it runs to and fro, and from the middle at which it turns round
COMMITS, REACTS, IN_HAND = 1.2, 0.25, 0.1      # speed at which an opponent runs along the hub; seconds before a defender reacts; seconds to spare
BLOCKS, ANSWERS_IN, TRICKS, TRICKED, CALM = 0.7, 0.15, 0.1, 12, 0.08      # defending: metres to its side it blocks; seconds before it moves; seconds a known baiter gets for each bait; decisions within which turning back is one; and a gain too small to move for
BLOCKED, AVOID = 5, 25                  # decisions stopped by an opponent before trying another lane, and for how long
HOLD, FADES = 4.0, 0.05                 # seconds one such stop makes crossing count for more, and how fast that wears off
# An opponent that scores this fast (balls a second times its load) is worth more than fuel: stop it, even with an empty hopper.
THREAT, FAR, CARRIES = 1000, 9.0, 0.2    # it is worth it from this far away, and from this share of a load it carries home
IN_VAIN_THREAT = 120
THIEF, NEST, NESTS = 1.0, 0.6, 3.6      # with a thief on its way, shoot from the stock at home if so many loads lie there, and so much of one together; how far from the hub
# Hesitation, as a person saw it in five matches: what it set out for has to stay the plan until something clearly better turns up.
GUARDS_IT, BESIDE_LINE, FILLING, OUT_AT = 1.8, 3.2, 4, 2.6      # an opponent guards our exits only up to so far behind the hub line and beside us; balls it took in a second that say it collects; and how near the line it runs from side to side at most on its way out
LEAVES_FOR = 20                         # beats after its last ball during which it does not turn back for fuel at home
HOME_PILE = 0.35                        # share of a load that has to lie together at home to stay in for while an opponent guards the exits
LAST_WORTH, HELD_MOST = 0.35, 2.0       # with less than this part of a load at home a last quick trip is better; and seconds being held up counts for that at most
GOES_HOME = 0.8                         # with this share of a load it goes home, taking along what lies on the way
WINDING, WINDS = 3.6, 0.25              # radians a trip has to turn anyway, and seconds each one beyond that costs: turns cost speed
KEEPS_PASS = 1.25                       # so much better another pass has to be than the one it is driving to
MATE_BACK, MATE_IN = 1.8, 1.0           # like RACES_BACK and RACES_IN with a partner, who comes from the other side
SHOOTS_DEEP, DEEP_LOAD = 1.3, 0.35      # metres farther in it shoots, with at least this share of a load left, while a loaded partner is still out
OURS_BY = 0.5                           # metres: fuel at home belongs to whichever of us is nearer
# One that comes for fuel into our zone in their shift: the nearest of us keeps it from getting home with that. From so far away, for so much of a load
# on board or so many balls lying there; where it stands outside our hub line; and how far to either side.
CATCHES_FROM, CATCHES, CATCH_OUT, CATCH_Z = 6.5, 0.15, 1.35, 2.3
# On a bump a robot's middle can be 1.0 to 2.1 metres from that of the hub: held up there by one that stands to one side (so far from where we would go)
# it first slips by on the other, for so many beats, and only then drives round to the other. A defender is at that one as soon as we are: 581 went to and fro for a minute with 52 balls. And
# beats until it tries that again.
# Held up, it goes round the hub to the other lane: this far from the hub line it is clear of the hub, and it brakes so hard (m/s2). It backed out
# more than two metres instead, and the defender was there first every time: 1114 spent 18 seconds so with 80 balls on board.
CLEARS_HUB, BRAKES = 1.22, 9.0
SLIPS, SLIP_Z, SLIPS_AGAIN, SLIP_ROOM = 6, (1.02, 2.08), 30, 0.7


def outwards(yaw, hub, arc=None):
    """How far a shooting turret still has to turn for its intake to face out of our zone. The hub does not come straight ahead on the
    way, where a turret has to turn all the way round, unless that saves most of a full turn. It stays within reach of one that cannot
    (arc, from straight behind)."""
    least = max(UNWIND, math.pi - arc if arc else 0.0)
    now, goal = (yaw - hub) % (2 * math.pi), -hub % (2 * math.pi)
    turn = min(max(goal, least), 2 * math.pi - least) - now
    if abs(turn) > LONG_WAY and not arc:
        turn -= math.copysign(2 * math.pi, turn)
    return max(-3.0, min(3.0, turn))


def round_hub(x, z, tx, tz):
    """While it shoots: where to steer to get to a place without coming too near the hub. Measured in 100 matches: from 1.25 m
    robots stand there aiming 84% of the time, from 1.75 m on 1%. One stood there for 14 seconds of auto with 49 balls."""
    dx, dz = x + S.HUB_X, z
    far = math.hypot(dx, dz)
    here, there = math.atan2(z, -dx), math.atan2(tz, -(tx + S.HUB_X))              # around the hub, 0 is straight in front of it
    way = math.copysign(1.0, there - here)
    if far >= HUB_CLEAR - 0.1:
        size = max(0.01, math.dist((x, z), (tx, tz)))
        along = -(dx * (tx - x) + dz * (tz - z)) / size
        if not 0 < along < size or abs(dx * (tz - z) - dz * (tx - x)) / size >= HUB_CLEAR:
            return tx, tz
    to = here + way * min(0.15 if far < HUB_CLEAR - 0.1 else 0.55, abs(there - here))             # too near already: straight out first
    return -S.HUB_X - (HUB_CLEAR + 0.25) * math.cos(to), (HUB_CLEAR + 0.25) * math.sin(to)


def fits(robot, extended, held=0, hood=False):
    """Which lanes can this robot use? Tall robots, extended hoppers, raised hoods and nets that bulge with fuel hit the trench's bar."""
    label = robot["label"]
    high = robot["tall"] or label in TOO_TALL or (label in FOLDED and extended) or held > NETS.get(label, 999) or (hood and label not in FLAT)
    return LANES[:2] if high else LANES


def depot_first(team):
    """Which robot of three empties the depot first, so that it comes and goes at other times than the others: the slowest turret.
    The number of its place in the team, or None. (Where they start: starts.py.)"""
    turrets = [i for i, r in enumerate(team) if r and r["turret"]] if len(team) == 3 else []
    return min(turrets, key=lambda i: (team[i]["speed"], team[i]["label"], i), default=None)


def known(robot):
    """The robot as it plays, where that is not what its card says."""
    return {**robot, "turret": False, "shoots": "back"} if robot and robot["label"] in AIMS_ITSELF else robot


def tempo(robot):
    """How far to push the stick while shooting. Measured for robots without a turret, from their rating for the others."""
    return pace(robot) if robot["turret"] else SAFE.get(robot["label"], 0.0)


def limit(robot, before, now, tenths=1.0):
    """Ease the stick towards what is wanted, for a robot that is shooting. Braking is free: standing still is what helps."""
    k = max(robot["shoot_on_move"], tempo(robot))
    most, twist = tenths * (GENTLE + (BRISK - GENTLE) * k), tenths * (GENTLE_TURN + (BRISK_TURN - GENTLE_TURN) * k)
    x, z = now[:2]
    size, was = math.hypot(x, z), math.hypot(*before[:2])
    if was > size:                                             # brake first, then change direction from there
        before = [before[0] * size / was, before[1] * size / was, before[2]]
    dx, dz = x - before[0], z - before[1]
    step = math.hypot(dx, dz)
    if step > most:
        x, z = before[0] + dx * most / step, before[1] + dz * most / step
    turn = now[2]
    if abs(turn) > abs(before[2]) or turn * before[2] < 0:
        start = before[2] if turn * before[2] >= 0 else 0.0
        turn = start + max(-twist, min(twist, turn - start))
    return [x, z, turn]


def propped(x, z, speed=0.0):
    """Is an opponent here braced against the trench bar, the trench's base or their tower? Bumping does not turn it then."""
    trench = abs(x - S.HUB_X) < 0.8 and abs(z) > 2.1
    tower = x > -TOWER[0] - 0.5 and -TOWER[2] - 0.2 < z < -TOWER[1] + 0.2
    wall = (x > 7.3 or abs(z) > 3.4) and speed < 0.4           # or against a wall; not while it drives along that, collecting
    return trench or tower or wall


def at_tower(x, z):
    """Our tower, with room for a robot. For theirs, turn the field round: (-x, -z)."""
    return x < TOWER[0] and TOWER[1] < z < TOWER[2]


def beside_tower(x, z):
    """At our tower or so close to its side that a robot without a turret has no room to turn to the hub."""
    return x < TOWER[0] and TOWER[1] - ROOM < z < TOWER[2] + ROOM


def under_mouth(x, z):
    """In mid-field right in front of a hub, where the fuel that was scored falls out."""
    return 0.4 < S.HUB_X - abs(x) < MOUTH_LONG and abs(z) < MOUTH_WIDE


def behind_tower(x, z):
    """At the wall behind a tower, ours or theirs, with room for a robot."""
    return at_tower(x, z) or at_tower(-x, -z)


def off_floor(z, lane):
    """Metres a robot is to the side of the floor that belongs to a lane. Measured in a 2v2: that of a bump begins 0.4 m from the middle."""
    inner, outer = BUMP_FLOOR if abs(lane) < TRENCH else TRENCH_FLOOR
    z = z * math.copysign(1.0, lane)
    return max(0.0, inner - z, z - outer)


def blockaded(x, z, me, mates, foes, ours=False):
    """Lanes a robot must keep away from: [(hub line, lane)]. Two of an alliance at both bumps, or both trenches, of the same side
    with an opponent near are a blockade, a foul of 30 points. Whoever is in its lane already, or clearly nearer to its
    middle, keeps it. Only at their hub: of 29 such fouls in 1200 recorded matches none was given to an alliance at its own, though two of us
    were at both lanes there 53 times with an opponent near. So a partner that is blocked at one of ours leaves the other one free. That holds
    while our hub counts: twice the foul was given 0.3 seconds after our shift had ended (ours: from shortly before that on).
    Otherwise the one with the lower number does, and rather both give way than neither: online each sees the other a moment late, so both may well be the nearer one."""
    out = []
    for hub in (-S.HUB_X, S.HUB_X):
        if hub < 0 and not ours:                               # at our own hub it is the others who block: see above
            continue
        for lane in LANES:
            for m in mates:
                there = math.hypot(max(0.0, abs(m["x"] - hub) - AT_LANE), off_floor(m["z"], lane))
                soon = math.hypot(max(0.0, abs(m["x"] + 0.4 * m["vx"] - hub) - AT_LANE), off_floor(m["z"] + 0.4 * m["vz"], lane))
                near = any(math.dist((o["x"], o["z"]), (hub, n)) < NEAR_LANE for o in foes for n in (lane, -lane))
                mine = math.hypot(max(0.0, abs(x - hub) - AT_LANE), off_floor(z, -lane))
                close = min(there, soon) if abs(m["z"]) < (BUMP_FLOOR if abs(lane) < TRENCH else TRENCH_FLOOR)[1] else 9.0       # in a trench is not at a bump
                more = abs(z + lane) - abs(m["z"] - lane)      # so much farther from the middle of its lane than the partner from that of its own
                if near and close < COMES and (mine >= COMES or more > (-CLEARLY if me > m["id"] else 0.4 * CLEARLY)) and (hub, -lane) not in out:
                    out.append((hub, -lane))
    return out


def in_tower(x, z):
    """Between the uprights of a tower and the wall, ours or theirs: a robot fits there only while it is in line with the wall."""
    if x > 0:
        x, z = -x, -z
    return x < -6.9 and -0.8 < z < 1.15


def apart(p, q):
    """How far each point of p is from each of q, along x or across, whichever is more."""
    return np.maximum(np.abs(p[:, 0, None] - q[None, :, 0]), np.abs(p[:, 1, None] - q[None, :, 1]))


def until(at, step, low, high):
    """How far one can go from `at` before leaving low..high, moving this much per metre."""
    return 99.0 if abs(step) < 1e-6 else ((high if step > 0 else low) - at) / step


def ahead(f, x, z, toward):
    """Balls a robot at (x, z) would take in by creeping this way while it shoots."""
    if not len(f):
        return 0
    ux, uz = math.cos(toward), -math.sin(toward)
    along, across = (f[:, 0] - x) * ux + (f[:, 1] - z) * uz, (f[:, 1] - z) * ux - (f[:, 0] - x) * uz
    return int(((along > 0.2) & (along < CREEP_REACH) & (np.abs(across) < SWATH)).sum())


def taken(f, x, z, speed, others, by):
    """Which fuel does another robot get to before us? Each goes on the way it is moving, taking in what lies there."""
    out = np.zeros(len(f), bool)
    if not len(f):
        return out
    ours = np.hypot(f[:, 0] - x, f[:, 1] - z) / speed
    for o in others:
        if o["hop"] >= 0.95 * o["cap"] or o["doing"] in ("shooting", "aiming", "passing") or o["speed"] < IDLE:
            continue                                           # full, busy, or no telling where it will go
        ux, uz = o["vx"] / o["speed"], o["vz"] / o["speed"]
        along, across = (f[:, 0] - o["x"]) * ux + (f[:, 1] - o["z"]) * uz, (f[:, 1] - o["z"]) * ux - (f[:, 0] - o["x"]) * uz
        there = np.maximum(0.0, along - HALF) / max(speed, o["speed"])
        # The farther ahead, the less sure is its way: only what lies well within it.
        out |= (along > -0.3) & (there < OTHERS) & (np.abs(across) < REACHES * (1 - 0.3 * there / OTHERS)) & (there < ours - by)
    return out


def to_hub(x, z):
    return math.atan2(z, -S.HUB_X - x)                         # the heading from here to our hub


def bounds(ux, uz, zone, intake=True):
    """How near the walls a robot's middle can get, facing this way: (low x, high x, low z, high z)."""
    box, nose = HALF * (abs(ux) + abs(uz)), NOSE * intake
    side = lambda u: S.HALF_Z - box - nose * max(0.0, u)
    near = lambda u: FACE + SQUEEZE * (abs(u) > 0.1) - box - nose * max(0.0, u)
    low, high = {-1: (-S.HALF_X + box + nose * max(0.0, -ux), -4.75), 0: (-near(-ux), near(ux)), 1: (4.75, S.HALF_X - box - nose * max(0.0, ux))}[zone]
    return low, high, -side(-uz), side(uz)


def drive(way, u, top):
    """Seconds for this many metres straight on, starting at u metres a second, and the speed at the end. Robots brake four times
    as well as they speed up, so what a stop or a corner costs is getting back to speed."""
    late = 0.0
    if u < 0:                                                  # moving the wrong way: stop first
        late, way, u = -u / STOPS_AT, way + u * u / (2 * STOPS_AT), 0.0
    end = math.sqrt(u * u + 2 * GAINS * max(0.0, way))
    if end <= top:
        return late + (end - u) / GAINS, end
    u = min(u, top)
    return late + (top - u) / GAINS + (way - (top * top - u * u) / (2 * GAINS)) / top, top


def takes_in(over, time, rate):
    """Balls on board after driving over so many: a bit more than half of them, and never more a second than the intake can.
    Measured in 21 matches with a person, who does no better: 31 a second where 100 lie in the way."""
    new = np.diff(over, axis=1, prepend=0) * SHARE
    most = rate * np.diff(time, axis=1, prepend=0)
    return np.cumsum(np.minimum(new, most), 1)


# Always the same nudges: the same place gives the same way. REFINES: how far they go, how many lines are kept, and how many nudges for each.
NUDGES, REFINES = np.random.default_rng(5).uniform(-1, 1, (60, 9)), ((1.0, 6, 24), (0.6, 4, 40), (0.3, 1, 40))
TAKES_NEAR = True                       # what lies near our exits counts for every trip: on its way home. Else only once little is left farther out
SAME_EXIT = 1.2                         # how much better another way out has to be than the one it chose: at 1.08 it changed over halfway there, and back
IN_CORNER, JAMMED = 0.85, 3             # this near to both walls a robot cannot turn; beats it stands there before it backs out
GOES_BY = 0.88                        # metres to the side of an opponent at which it can just drive past
FREE_THERE = 1.2                        # the same as FREE at their hub, where our hub counts and waiting costs more
NEXT_TRIP, LEFT_OVER, SPENDS, FILLS_UP = 7.0, 1.0, 0.8, 1.5   # seconds another trip takes at least; to spare at the end; share of the time left over that counts as spent; and with so much of it, it goes on collecting
SHIFT_OVER = 1.5                        # seconds before our shift ends at which two of us no longer stand at both bumps of our own hub
LOW_IN_AUTO, A_LOOP_IN_AUTO = -1.9, 0.6   # the same as LOOP_LOW and A_LOOP in autonomous: the fuel is in the middle then, and lines near our hub came home half empty
AS_GOOD_AS_FULL, ROUND_HOME, BENDS_FOR = 0.85, 1.15, 0.6   # share of a load from which it goes straight home; and how much longer than the direct way its line may be: this factor, and metres
GOES_WITH_IN_AUTO = 0.75               # the same as GOES_WITH in autonomous: only two or three trips fit in, and what is left behind on one is lost
SHOOTS_ON = 5                           # balls with which one that stands at its exit and shoots is not on its way out
LIKES_TRENCH = 1.05                     # a trip that begins through a trench: nobody can push it off its line in there
OPENS_IN = 12.0                         # seconds before our shift from which it collects on loops that lead home
LOOP_KINDS = 7                          # so many different loops get a second turning point


def loops(g, x, z, yaw, room, speed, limit, vel, had, fire, way_in, rate, keep=None, falls=(False, False), before=0.0, fine_=True, corral=0.0, fence=None, left=None, low=None, until=None):
    """One line for the whole trip, as people drive it: from where it is, the way it is moving, through the fuel, and into a lane
    facing home, without a stop. (balls it brings home a second, points with the speed there, balls, lane), or None.
    keep: the lane of the loop it is on, which it leaves only for something clearly better. before: seconds until it is at (x, z).
    fine_: also give the best ones a second turning point and bend them a little every way: through two piles, and wider turns.
    corral: what a ball counts that it does not take in but pushes a way home, and as much less if it pushes it away."""
    fast, top = math.hypot(*vel), speed * TOP
    # The balls with which each lane still takes it: with its nets full it no longer fits under a trench, and a line that led there anyway
    # ended in front of one, with the way to the other side of the field still to go.
    holds = {}
    for n in range(int(had) + 1, int(had + max(1, room)) + 2, 2):
        holds.update({lane: n + 1 for lane in way_in(n)})
    lanes = list(holds)
    if not lanes:
        return None
    limit -= 0.15 if limit < LOOP_NEAR and not corral else 0.0                # it swings out a little beyond its line
    low = LOOP_LOW if low is None else low                     # its turning points lie no nearer to our hub
    far, near = min(limit, LOOP_FAR), low + 0.1
    if corral and x < -0.8:                                    # round the near end of the fuel, and back through it
        s = 1.0 if z > 0 else -1.0
        wx, wz, h, e = (q.ravel() for q in np.meshgrid(np.linspace(0.1, max(0.1, min(limit, CUP_FAR)), 4), s * np.linspace(0.6, 2.7, 8), s * -math.pi / 2 + np.linspace(-0.8, 0.8, 5), np.array(lanes), indexing="ij"))
    else:
        wx, wz, h, e = (q.ravel() for q in np.meshgrid(np.append(np.linspace(near, max(near + 0.5, min(far, LOOP_NEAR)), 6), [far] if far > LOOP_NEAR else []), np.linspace(-3.4, 3.4, 11), np.arange(8) * math.pi / 4, np.array(lanes), indexing="ij"))
        # Straight there too, taking what lies on the way: often a few balls more are not worth the time.
        there = np.array(lanes, float)
        dx, dz = -S.HUB_X + LOOP_END - x, there - z
        wx, wz, h, e = np.append(wx, np.full(len(lanes), x + dx / 2)), np.append(wz, z + dz / 2), np.append(h, np.arctan2(dz, dx)), np.append(e, there)
    # Fuel on the way: how thick it lies around each point, as balls for each metre.
    cell = 0.15
    gx, gz = np.arange(-3.15, 3.16, cell), np.arange(-4.05, 4.06, cell)
    many = np.histogram2d(g[:, 0], g[:, 1], bins=(len(gx), len(gz)), range=((gx[0] - cell / 2, gx[-1] + cell / 2), (gz[0] - cell / 2, gz[-1] + cell / 2)))[0]
    pad = np.pad(many, 2)
    thick = sum(pad[2 + i:len(gx) + 2 + i, 2 + k:len(gz) + 2 + k] for i in range(-2, 3) for k in range(-2, 3)) / (5 * cell)       # in a square as wide as the robot
    finish = -S.HUB_X + LOOP_END
    def tried(wx, wz, h, wide, e):
        """wx, wz, h, wide: for each line its turning points, the direction there and how wide it turns. e: the lane it ends at."""
        n, many_ = wx.shape
        ax, az = np.concatenate([np.full((n, 1), x), wx, np.full((n, 1), finish)], 1), np.concatenate([np.full((n, 1), z), wz, e[:, None]], 1)
        d = np.hypot(np.diff(ax, axis=1), np.diff(az, axis=1))
        fine = d.min(1) > 0.4
        ux, uz = (np.full(n, vel[0] / fast), np.full(n, vel[1] / fast)) if fast > ROLLING else ((wx[:, 0] - x) / np.maximum(0.01, d[:, 0]), (wz[:, 0] - z) / np.maximum(0.01, d[:, 0]))
        tx, tz = np.concatenate([ux[:, None], np.cos(h) * wide, np.full((n, 1), -1.0)], 1), np.concatenate([uz[:, None], np.sin(h) * wide, np.zeros((n, 1))], 1)
        points = LOOP_POINTS if many_ == 1 else LOOP_POINTS - 4
        t = np.linspace(0, 1, points)[None, None, 1:]
        h1, h2, h3, h4 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        curve = lambda p, q: np.concatenate([p[:, :1], (p[:, :-1, None] * h1 + (d * q[:, :-1])[:, :, None] * h2 + p[:, 1:, None] * h3 + (d * q[:, 1:])[:, :, None] * h4).reshape(n, -1)], 1)
        px, pz = curve(ax, tx), curve(az, tz)
        # Near a side wall it goes right along it; not at the mouth of a trench, which it enters in the middle.
        q = np.clip((np.abs(pz) - NEARS_WALL) / 0.35, 0, 1)
        to = q * q * (3 - 2 * q) * np.clip((px + 2.0) / 0.9, 0, 1) * np.clip(np.hypot(px - x, pz - z) / 1.2, 0, 1)
        pz = pz + to * (AT_WALL - np.abs(pz)) * np.sign(pz) * (np.abs(pz) < AT_WALL + 0.4)
        if fence:                                              # not into a partner's part of mid-field, or no farther than it is
            fine &= (pz.min(1) > min(fence[0], z - 0.1)) & (pz.max(1) < max(fence[1], z + 0.1))
        # Along our hub it may go, but no nearer to it; only in front of the lane it comes out of or ends at.
        clear = (px > LOOP_LOW) | (np.abs(pz - z) < IN_LANE) & (px >= x - 0.1) | (np.abs(pz - e[:, None]) < IN_LANE)
        fine &= clear.all(1) & (px.max(1) < max(min(limit, FACE - HALF), x + 0.05)) & (px.min(1) > min(finish - 0.1, x - 0.1))
        fine &= ((np.abs(pz) + HALF - 0.01 < S.HALF_Z) | (np.abs(pz - z) < 0.1)).all(1)
        for q, on in zip((-1, 1), falls):
            if on:
                fine &= ~((q * px > S.HUB_X - MOUTH_LONG - HALF) & (np.abs(pz) < MOUTH_WIDE + 0.2)).any(1)
        kept = np.flatnonzero(fine)                            # the rest is worked out for these only
        if not len(kept):
            return None
        px, pz, e = px[kept], pz[kept], e[kept]
        dx, dz = np.diff(px, axis=1), np.diff(pz, axis=1)
        ds = np.maximum(1e-3, np.hypot(dx, dz))
        th = np.arctan2(dz, dx)
        bend = np.abs((np.diff(th, axis=1) + math.pi) % (2 * math.pi) - math.pi) / (0.5 * (ds[:, 1:] + ds[:, :-1]))
        # Coming to the wall at a small angle its corner slides along it; at a large one it runs into it.
        side = HALF - 0.01 + (NOSE * np.abs(np.sin(th)) + 0.18 * np.abs(np.sin(2 * th))) * np.where(np.abs(np.sin(th)) < 0.5, 0.25, 1.0)
        fine = ((np.abs(pz[:, 1:]) + side < S.HALF_Z) | (np.abs(pz[:, 1:] - z) < 0.1)).all(1)
        if not fine.any():
            return None
        kept = kept[fine]
        px, pz, ds, bend, e, th = px[fine], pz[fine], ds[fine], bend[fine], e[fine], th[fine]
        # As fast as the bends allow, speeding up and braking no faster than it can, and turning no faster either: its intake leads.
        tight = np.maximum(0.01, np.concatenate([bend[:, :1] * 0, bend], 1))
        most = np.minimum(top, np.minimum(np.sqrt(LOOP_GRIP / tight), LEADS_ROUND / tight))
        for i in range(most.shape[1] - 2, -1, -1):
            most[:, i] = np.minimum(most[:, i], np.sqrt(most[:, i + 1] ** 2 + 2 * STOPS_AT * 0.7 * ds[:, i + 1]))
        most = np.maximum(0.5, most)
        u, pace_ = np.full(len(px), max(0.8, min(top, fast))), np.empty_like(ds)
        for i in range(ds.shape[1]):
            u = np.minimum(most[:, i], np.sqrt(u * u + 2 * np.interp(u, *PICKS_UP) * ds[:, i]))
            pace_[:, i] = u
        time = np.cumsum(ds / pace_, 1)
        mx, mz = px[:, 1:] + 0.4 * np.cos(th), pz[:, 1:] + 0.4 * np.sin(th)
        i, k = np.clip(np.rint((mx - gx[0]) / cell).astype(int), 0, len(gx) - 1), np.clip(np.rint((mz - gz[0]) / cell).astype(int), 0, len(gz) - 1)
        takes = np.minimum(LOOP_SHARE * thick[i, k] * ds, rate * ds / pace_)
        # Where its line comes by a second time nothing lies any more.
        if many_ > 1:
            again = (np.hypot(mx[:, :, None] - mx[:, None, :], mz[:, :, None] - mz[:, None, :]) < 0.4) & (np.arange(ds.shape[1])[None, :, None] - np.arange(ds.shape[1])[None, None, :] > 5)[0]
            takes = takes * ~again.any(2)
        turn = np.abs((-th - yaw + math.pi) % (2 * math.pi) - math.pi)
        takes = takes * (time > np.maximum(0.0, turn - 0.8) / TURNING)
        # What it takes along by our exits on the way out leads away from the way home: that is for the end of a trip.
        first = np.arange(takes.shape[1])[None] < px[:, 1:].argmax(1)[:, None]
        counts = np.where(first & (mx < AT_EXITS), EARLY_ONE, 1.0) if not corral and room > had else 1.0
        counts = counts * np.where((np.abs(mz) > WALL_FUEL) & (np.cos(th) > 0.3) & (mx < 1.5), PUSHED_OUT, 1.0)
        load = had + np.minimum((takes * counts).sum(1), max(1, room))
        wound = (bend * 0.5 * (ds[:, 1:] + ds[:, :-1])).sum(1)
        whole = before + time[:, -1] + (LOOP_END + EXIT) / speed + load / fire + SETTLE + BACK_OUT + WINDS * np.maximum(0.0, wound - WINDING)
        pushed = corral * ((1 - SHARE) * thick[i, k] * ds * np.cos(th)).sum(1) if corral else 0.0
        # With a good load on board and a lane right beside it: home there, and not all the way back to one on the other side.
        here = np.where(np.abs(e - z) < BESIDE_IT, BESIDE_WORTH, 1.0) if had >= 0.4 * (had + room) and -2.6 < x < 0.5 else 1.0
        if until:                                              # home before the hub opens it would only wait there, or go out again for a moment
            whole = whole + WAITING * np.maximum(0.0, until - before - time[:, -1] - (LOOP_END + EXIT) / speed)
        if left:                                               # no other trip fits in after this one: coming home sooner gains nothing
            sooner = np.maximum(0.0, left - LEFT_OVER - whole)
            whole = whole + SPENDS * sooner * (sooner < NEXT_TRIP)
        worth = np.maximum(0.01, load - pushed) / whole * np.where(e == keep, KEEPS_LANE if had >= 0.4 * (had + room) else 1.08, 1.0) * here * np.where(pace_.min(1) < NO_HAIRPIN, 0.93, 1.0) * np.where(bend.max(1) > DOUBLES_BACK, 0.75, 1.0)
        worth = worth * (load * 1.1 <= np.array([holds[q] if holds[q] < had + room else 999 for q in e.tolist()]))
        return worth, kept, load, whole, px, pz, ds, most[:, :ds.shape[1]], e       # as fast as it may go there: it always pushes for that
    tries = wx[:, None], wz[:, None], h[:, None], np.ones((len(wx), 1)), e
    best = tried(*tries)
    if best is None:
        return None
    if fine_:
        # The best few that differ, each with one more turning point halfway along either part of it.
        order, few = np.argsort(-best[0])[:60], []
        for i in order:
            k = best[1][i]
            if all(abs(wz[k] - wz[q]) + abs(wx[k] - wx[q]) > 0.7 or e[k] != e[q] for q, _ in few):
                few.append((k, i))
            if len(few) == LOOP_KINDS:
                break
        rows = []
        for k, i in few:
            half = best[4].shape[1] // 2
            for j, at in ((half // 2, 0), (half + half // 2, 1)):
                px, pz = best[4][i], best[5][i]
                new = px[j], pz[j], math.atan2(pz[j + 1] - pz[j - 1], px[j + 1] - px[j - 1])
                old = wx[k], wz[k], h[k]
                one, two = (new, old) if at == 0 else (old, new)
                rows.append((one[0], two[0], one[1], two[1], one[2], two[2], 0.7 if at == 0 else 0.8, 0.8 if at == 0 else 0.7, e[k]))
        rows = np.array(rows)
        for size, stay, by in REFINES:
            grown = [rows]
            if len(rows):
                grown.append((rows[:, None, :] + size * NUDGES[None, :by] * np.array([0.6, 0.6, 0.9, 0.9, 0.7, 0.7, 0.3, 0.3, 0.0])).reshape(-1, 9))
            r = np.concatenate(grown)
            r[:, :2], r[:, 2:4], r[:, 6:8] = np.clip(r[:, :2], low, max(low, far)), np.clip(r[:, 2:4], -AT_WALL, AT_WALL), np.clip(r[:, 6:8], 0.3, 2.0)
            got = tried(r[:, :2], r[:, 2:4], r[:, 4:6], r[:, 6:8], r[:, 8])
            if got is None:
                break
            rows = r[got[1][np.argsort(-got[0])[:stay]]]
            if got[0].max() > best[0].max():
                best = got
    worth, _, load, whole, px, pz, ds, most, e = best
    b = int(worth.argmax())
    if worth[b] <= 0:
        return None
    way = np.concatenate([[0.0], np.cumsum(ds[b])])            # in even steps, which is what following it counts in
    at = np.arange(1, max(2, int(way[-1] / STRIDE)) + 1) * STRIDE
    line = [(float(p_), float(q_), float(v_)) for p_, q_, v_ in zip(np.interp(at, way, px[b]), np.interp(at, way, pz[b]), np.interp(at, way[1:], most[b]))]
    return float(load[b] / whole[b]), line, int(load[b] - had), float(e[b])


def curves(g, x, z, yaw, room, speed, zone, limit, vel, trip, turret, falls=(False, False), extra=None, rate=30.0, fence=None):
    """The smooth way through the fuel that brings in the most for its time, from where the robot is and the way it is moving:
    one bend that goes over into another, driven as fast as each allows, without a stop. (worth, points with the speed there, balls)."""
    fast, top = math.hypot(*vel), speed * TOP
    if fast > ROLLING:
        t0, first, then = np.array([math.atan2(-vel[1], vel[0])]), CURVES, CURVES
    else:                                                      # from a standstill any way is open
        t0, first, then = np.arange(ANGLES) * 2 * math.pi / ANGLES, CURVES[:5], CURVES[:1]
    a, k1, at, k2 = (q.ravel() for q in np.meshgrid(t0, first, SPLITS if len(then) > 1 else SPLITS[:1], then, indexing="ij"))
    once = (k1 != k2) | (at == SPLITS[0])                      # the same bend all along needs trying only once
    a, k1, at, k2 = a[once], k1[once], at[once], k2[once]
    bend = np.where(np.arange(STRIDES)[None] < at[:, None], k1[:, None], k2[:, None])
    ts = a[:, None] + STRIDE * (np.cumsum(bend, 1) - bend / 2)
    c, w = np.cos(ts), np.sin(ts)
    px, pz = x + np.cumsum(STRIDE * c, 1), z - np.cumsum(STRIDE * w, 1)
    wide = HALF * (np.abs(c) + np.abs(w)) + 0.05
    low, high = {-1: (-S.HALF_X, -4.75), 0: (-FACE + HALF, FACE - HALF), 1: (4.75, S.HALF_X)}[zone]
    lane = (np.abs(px) < S.HUB_X) & (np.abs(pz - z) < 0.3) & (abs(x) > 2.4) if zone == 0 else False          # still coming out of a lane
    inside = lambda qx, qz: (np.abs(qz) + wide + NOSE * np.abs(w) < S.HALF_Z) & (qx < limit) & ((qx > low) & (qx < high) | lane)
    fine = inside(px, pz)
    if zone:
        out = zone * px
        fine &= (out + wide + NOSE * np.maximum(0, zone * c) < S.HALF_X) & ~((out > -TOWER[0]) & (-zone * pz > TOWER[1]) & (-zone * pz < TOWER[2]))
    for side, on in zip((-1, 1), falls):                       # fuel comes down there that it may not catch
        if on:
            fine &= ~((side * px > S.HUB_X - MOUTH_LONG - HALF) & (np.abs(pz) < MOUTH_WIDE + 0.2))
    if fence:
        fine &= (pz > min(fence[0], z - 0.05)) & (pz < max(fence[1], z + 0.05))
    fine = np.logical_and.accumulate(fine, 1)
    if not fine[:, 5].any():
        return None
    keep = fine[:, 5]
    a, bend, ts, c, w, px, pz, fine = a[keep], bend[keep], ts[keep], c[keep], w[keep], px[keep], pz[keep], fine[keep]
    # How fast it gets through: as fast as the bend allows, and no sooner than it can speed up.
    most, pace_, clock, time = np.minimum(top, np.sqrt(GRIP / np.maximum(0.01, np.abs(bend)))), np.empty_like(px), np.zeros(len(px)), np.empty_like(px)
    for i in range(STRIDES - 2, -1, -1):                       # and slow enough in time for what comes
        most[:, i] = np.minimum(most[:, i], np.sqrt(most[:, i + 1] ** 2 + 2 * STOPS_AT * 0.7 * STRIDE))
    u = np.full(len(px), max(0.8, min(top, fast)))
    for i in range(STRIDES):
        u = np.minimum(most[:, i], np.sqrt(u * u + 2 * np.interp(u, *PICKS_UP) * STRIDE))
        clock = clock + STRIDE / u
        pace_[:, i], time[:, i] = u, clock
    # Which balls it has taken in by then: its intake is ahead of its middle, and has to have come round to the front first.
    turn = np.abs((a - yaw + math.pi) % (2 * math.pi) - math.pi)
    q = g[np.argsort(np.hypot(g[:, 0] - x, g[:, 1] - z))[:NEAREST]].astype(np.float32)
    nx, nz = (px + 0.4 * c).astype(np.float32), (pz - 0.4 * w).astype(np.float32)
    hit = (nx[:, :, None] - q[None, None, :, 0]) ** 2 + (nz[:, :, None] - q[None, None, :, 1]) ** 2 < SWATH ** 2
    hit &= (time > (turn / TURNING)[:, None])[:, :, None]
    if not zone:                                               # outwards along a side wall it pushes that fuel to the opponents
        hit &= ~((c > 0.3)[:, :, None] & (np.abs(q[:, 1]) > WALL_FUEL + 0.3)[None, None])
    got = takes_in(np.logical_or.accumulate(hit, 1).sum(2), time, rate)
    load = np.minimum(got, max(1, room)).astype(int)
    cost = time + SLOWS * np.maximum(0.0, fast - most[:, :3].min(1))[:, None] + (FLOW if extra is None else extra) + (SIDEWAYS * np.maximum(0.0, turn - 0.8))[:, None]          # until it has turned it pushes fuel aside
    # At its end it must be able to go on: heading for a wall it has to stop first.
    cost = cost + INTO_WALL * (np.abs(pz - 1.2 * w) > S.HALF_Z - HALF) + (INTO_WALL * (np.abs(px + 1.2 * c) > S.HALF_X - HALF) if zone else 0)
    if turret:
        cost = cost + 1.0 * (np.abs((ts - np.arctan2(pz, -S.HUB_X - px) + math.pi) % (2 * math.pi) - math.pi) < UNWIND)
    if trip:
        had, fire, way_in = trip
        home = np.full_like(px, 99.0)
        for n in LANES:
            on = np.array([n in way_in(had + i) for i in range(int(load.max()) + 1)])[load]
            way = np.hypot(px + S.HUB_X - MOUTH, pz - n) + MOUTH + EXIT
            away = np.abs((ts - np.arctan2(pz - n, -S.HUB_X - px) + math.pi) % (2 * math.pi) - math.pi)
            home = np.minimum(home, np.where(on, way / speed + REVERSE * away / math.pi, 99.0))
        cost = cost + HOMEWARD * home
    worth = np.where(fine & (got > 0), load / cost, 0.0)[:, 5:]
    i, j = np.unravel_index(int(worth.argmax()), worth.shape)
    if worth[i, j] <= 0:
        return None
    best, j = float(worth[i, j]), j + 5
    return best, [(float(a_), float(b_), float(u_)) for a_, b_, u_ in zip(px[i, :j + 1], pz[i, :j + 1], most[i, :j + 1])], int(got[i, j])


def plan(g, near_by, x, z, yaw, room, speed, only=None, limit=9.0, trip=None, vel=(0.0, 0.0), turret=False, under=False, falls=(False, False), extra=None, rate=30.0, trenches=False, fence=None, keep=None):
    """The straight pass that brings in the most fuel for its time: (start, end), or None. g: fuel worth having.

    Tried are lines at every angle through the densest clouds, and from where the robot stands now. only: the way the
    intake has to point, for a robot that faces home because it passes meanwhile. limit: how far out it may go.
    trip: (balls it has, balls it shoots a second, the lanes it can use with so many) if what counts is getting a load home and shooting it:
    vel: how it moves now, because turning back at speed takes time. turret: it shoots meanwhile, so the hub had better not be ahead.
    under: it fits under a tower, so it can also sweep all along the wall behind it.
    then the way home from the end of the pass counts too, so it sweeps across the field and ends in front of a lane.
    """
    crowd, middles = (near_by < 0.6).sum(1), [(x, z)]
    for i in np.argsort(-crowd, kind="stable"):
        if all(math.dist(g[i], m) > 0.8 for m in middles[1:]):
            middles.append((float(g[i][0]), float(g[i][1])))
        if len(middles) > CLOUDS:
            break
    # Stay on this side of the hubs. Fuel against a wall is taken by driving along it, right into the corner.
    zone = -1 if g[:, 0].max() < -S.HUB_X else 1 if g[:, 0].min() > S.HUB_X else 0
    best = None
    tries = [(k, m, n, False) for k, m in enumerate(middles) for n in ((SHORT, SWEEP) if trip and zone == 0 else (SHORT,))]
    if under and zone:
        tries.append((1, (zone * S.HALF_X, 0.0), 2 * S.HALF_Z, True))
    for k, (mx, mz), REACH, whole in tries:
        for a in ((ANGLES // 4, 3 * ANGLES // 4) if whole else range(ANGLES)):
            t = 2 * math.pi * a / ANGLES
            if only is not None and abs((t - only + math.pi) % (2 * math.pi) - math.pi) > 0.6:
                continue
            ux, uz = math.cos(t), -math.sin(t)                 # the heading t faces this way
            low, high, down, up = bounds(ux, uz, zone)
            deep = zone == 0 and trenches and k and abs(uz) < 0.1 and abs(mz) > 2.9          # straight into the mouth of a trench
            if deep:
                low, high = -INTO_TRENCH if ux < 0 else low, INTO_TRENCH if ux > 0 else high
            high = min(high, limit)
            px, pz = max(low, min(high, mx)), math.copysign(TRENCH, mz) if deep else max(down, min(up, mz))
            hugs = a % (ANGLES // 4) == 0 and (px, pz) != (mx, mz)
            along, across = (g[:, 0] - px) * ux + (g[:, 1] - pz) * uz, (g[:, 1] - pz) * ux - (g[:, 0] - px) * uz
            on = np.sort(along[(np.abs(across) < (HUGGING if hugs else SWATH)) & (along > (0 if k == 0 else -REACH / 2)) & (along < (REACH if k == 0 else REACH / 2))])
            while whole and len(on) > 4 and on[3] - on[0] > THINLY:                        # not into an empty corner for a stray ball
                on = on[1:]
            while whole and len(on) > 4 and on[-1] - on[-4] > THINLY:
                on = on[:-1]
            if not len(on):
                continue
            first, last = (0.0 if k == 0 else float(on[0]) - 0.9), float(on[-1]) - 0.3      # the intake is ahead of its middle
            # Cut the line short at the walls. It must not bend: the intake would no longer lead.
            front = min(until(px, ux, low, high), until(pz, uz, down, up))
            back = min(until(px, -ux, low, high), until(pz, -uz, down, up))
            first, last = max(-back, min(front, first)), max(-back, min(front, last))
            if whole:                                          # in line with the wall before the tower, and out again behind it
                a_, b_ = sorted((-zone * TOWER_IN * uz, -zone * TOWER_OUT * uz))
                first, last = max(-back, min(first, a_)), min(front, max(last, b_))
            start, end = (px + first * ux, pz + first * uz), (px + last * ux, pz + last * uz)
            length = math.dist(start, end)
            n = int((on < last + HALF + NOSE).sum())           # its intake reaches no farther
            if not n or length < 0.2 or (zone and not whole and any(at_tower(-zone * (start[0] + (end[0] - start[0]) * q / 6), -zone * (start[1] + (end[1] - start[1]) * q / 6)) for q in range(7))):
                continue
            if fence and not (fence[0] - 0.05 <= start[1] <= fence[1] + 0.05 and fence[0] - 0.05 <= end[1] <= fence[1] + 0.05):
                continue
            there, apart = math.dist((x, z), start), lambda p, q: abs((p - q + math.pi) % (2 * math.pi) - math.pi)
            turn = apart(t, yaw)
            if there > 1.0:                                    # it faces where it is going on the way, so that is two turns
                way = math.atan2(-(start[1] - z), start[0] - x)
                turn = apart(way, yaw) + apart(t, way)
            gx, gz = ((start[0] - x) / there, (start[1] - z) / there) if there > 0.4 else (ux, uz)
            first_leg, u = drive(there, vel[0] * gx + vel[1] * gz, speed * TOP)
            time = first_leg + drive(length, u * (gx * ux + gz * uz), speed * TOP)[0] + TURN_COST * turn / TURNING + STOP_FOR \
                + RESTART * max(0.0, math.hypot(*vel) - vel[0] * gx - vel[1] * gz) / 2                                  # speed it throws away by turning back
            if turret and apart(t, to_hub((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)) < UNWIND:
                time += 1.0
            in_ = min(SHARE * n, rate * (length + 0.5) / speed)    # what it really takes in of those
            worth = min(in_, max(1, room)) / time
            if trip:
                had, fire, way_in = trip
                got = min(in_, max(1, room))
                lanes = way_in(had + got)
                back = min(math.dist(end, (-S.HUB_X + MOUTH, w)) for w in lanes) + MOUTH + EXIT
                # Turning round at the end costs time as well.
                away = min(apart(t, math.atan2(-(w - end[1]), -S.HUB_X - end[0])) for w in lanes)
                worth = got / (time + HOMEWARD * (back / speed + REVERSE * away / math.pi))
            if zone == 0 and ux > 0.3 and abs(start[1] + end[1]) / 2 > WALL_FUEL:
                worth *= PUSHED_OUT
            if keep and math.dist(end, keep[1]) < 0.8 and math.dist(start, keep[0]) < 1.6:        # the one it is on its way to
                worth *= KEEPS_PASS
            if best is None or worth > best[0]:
                best = worth, start, end, t, n, whole
    bend = curves(g, x, z, yaw, room, speed, zone, limit, vel, trip, turret, falls, extra, rate, fence) if only is None else None
    if bend and (best is None or bend[0] > best[0]):
        path = bend[1]
        return (x, z), path[-1][:2], yaw, bend[2], False, path
    return best and (*best[1:], None)


def takes(way, speed, gains=5.0):
    """Seconds to get so many metres farther, from this speed (negative: it goes the other way and has to stop first)."""
    first, speed = 0.0, min(PACE, speed)
    if speed < 0:
        first, way, speed = -speed / gains, way + speed ** 2 / (2 * gains), 0.0
    if way <= 0:
        return first
    run = (PACE ** 2 - speed ** 2) / (2 * gains)               # metres until it is at full speed
    if way <= run:
        return first + (math.sqrt(speed ** 2 + 2 * gains * way) - speed) / gains
    return first + (PACE - speed) / gains + (way - run) / PACE


class AdvancedDriver(Driver):
    def __init__(self, robot=None, hz=10.0):
        super().__init__(known(robot))
        self.t, self.since_beat, self.b, self.late = 10.0 / hz, 0.0, 1, 1.0       # tenths of a second since the last decision, since the last beat; is this one?
        self.last, self.sticks = [0.0, 0.0, 0.0], []           # the sticks as last sent; and those of the last moments: (for how long, sticks)
        self.delay = 0.0                                       # seconds a crossing takes longer, as opponents have held it up lately
        self.parked, self.leaning = False, 0
        self.heads = 0.0, 0.0                                  # which way the one it defends has been moving lately
        self.screen, self.leant, self.screened = None, 0, 0                      # where it stands to keep a defender from a partner; how long it has held that one still
        self.ramming = self.pushing = False                    # it is hitting a shooter; it is holding one off that pushes
        self.falling = [0, 0]                                  # for how long fuel still falls out of our hub, and theirs
        self.nest = None                                       # where it shoots from next to its stock while a thief is near
        self.lane, self.avoid, self.held_up = None, {}, 0      # lane in use, lanes an opponent closed, and for how long it did
        self.plowing, self.plowed = None, 0                    # the lane it plows along; and for how long not to begin again
        self.lying, self.space = None, 0                       # all fuel on the floor, and how much more it may take in
        self.lined = False                                     # it is behind what it plows
        self.gather = None                                     # the stroke towards a wall it is on: from, to, lane, whether it has begun
        self.out = None                                        # the lane its next loop begins at, while it is still at home
        self.looped, self.heading = False, None                # at the end of a loop with a load; and the lane that one leads to
        self.outside, self.takes = 0, []                       # decisions since it left home, and what each of the last ones brought in
        self.shutters = 0                                      # for how long an opponent has stood at our exits while it is at home
        self.halting = False                                   # it has let go of what it plows, and stops in front of the trench
        self.exit = None                                       # the exit it shoots at, or on its way to
        self.choice = 0                                        # out of how many it chose that
        self.spots = []                                        # where the robot it touches was
        self.target, self.touch, self.off, self.post = None, 0, 0, None         # who it defends, how long it has held them, and letting go
        self.stow, self.quit, self.ram = False, None, 0
        self.mound = None                                      # the pile it is stealing: x, z, how many lay there
        self.carry = False                                     # on its way out of their zone with a load, or passing it
        self.heap, self.wall = np.zeros((0, 2)), False         # the dense pile, or the back wall, it is clearing
        self.dodging, self.saw, self.saw_v = None, None, 0.0   # running from side to side in front of an opponent; how fast that one moves sideways
        self.cut = None                                        # its line past a defender: (hub, points, decisions left)
        self.at_hub = None                                     # the hub line it dodges at
        self.shuttles = 0                                      # for how long it has run to and fro in front of a defender
        self.routed = False                                    # it worked out its way through a lane in this decision
        self.sways, self.baits = {}, {}                        # opponents: how each moves and gains speed; and (side it last ran to, when, how often it doubled back)
        self.ready = None                                      # where it stands so that a bait does not work
        self.evade = None                                      # round an opponent in mid-field: (side, decisions left, which one, how long already)
        self.flow = None                                       # the speed to go at, in metres a second, on a curve past an opponent
        self.retreat, self.going = None, (0.0, 0.0)            # (hub line, lane, side) it backs out to; and how it moves
        self.dug = 0                                           # balls since it began to clear up at home
        self.auto = False                                      # it is the autonomous period
        self.peak = 0                                          # the most it had on board on this trip
        self.eager = 0                                         # decisions in a row in which there was one to defend
        self.waited = 0                                        # decisions an opponent has stood at our exits while we are out
        self.prop = 0                                          # leaning on the bar of a trench while it shoots: which side, or 0
        self.hood, self.snag = False, 0                        # the "Hood up" key, to be pinned in front of a trench; for how long
        self.close = False                                     # in auto: an opponent it could touch
        self.yields = []                                       # balls taken in by each of the last decisions in mid-field
        self.partners = []                                     # where the others of our alliance are
        self.ahead = 0                                         # since when it plans its next way out while it shoots, in tenths of a second
        self.taken = []                                        # lanes a partner with a load is about to take
        self.pours = []                                        # balls that came out in each tenth of the last second of shooting
        self.track = []                                        # where it was in the last half second
        self.near_out = []                                     # and the opponents
        self.harmless, self.fills = [], {}                     # those of them that do not guard our exits; and what each took in during the last second
        self.until = None                                      # seconds until it can shoot again, while it collects the load for that
        self.left = None                                       # seconds until the end of autonomous or of the match, during those
        self.jam = 0                                           # beats it has been stuck in a corner of the field
        self.leaves = 0                                        # beats it still does not turn back for fuel at home, after its last ball
        self.thief_ = None                                     # the opponent it keeps from getting home with fuel from our zone
        self.pin = 0                                           # beats it has held that one still
        self.came = 0.0                                        # the zone it was in last before it came near a hub line: x there
        self.exits = None, 0                                   # the lane out of our zone it has settled on, and for how long yet
        self.slips = 0
        self.done_for = False                                  # nothing more can be brought home in time: their shift has begun for it
        self.slip = None                                       # slipping past a defender on a bump: (to which side to go, which way, beats left)
        self.slipped = 0                                       # beats until it may do that again
        self.hoard, self.banned = False, []                    # stealing a big stock; lanes that would make a blockade with a partner's
        self.corral = 0.0                                      # what a ball counts that it pushes home on the first sweep of auto
        self.thin = 0                                          # decisions it goes on driving with its thin side ahead
        self.opens = None                                      # whether it empties the depot first in auto; None: not decided yet
        self.passes_ = 0                                       # balls in mid-field that it could pass
        self.fence = None                                      # in auto with partners: between which z its loops stay
        self.begins = self.share = None                        # in auto with partners: z where it started, and the strip of mid-field that is its own
        self.coming, self.blocked, self.gave = [], [], 0       # lanes at home a loaded partner comes in by, or shoots in; decisions it has waited for one
        self.board = None                                      # where our own drivers tell each other where they are going: {robot: (when, places, lane it plows)}
        self.behind = 0                                        # decisions it has been going round partners
        self.swerve = 0.0                                      # how it is going round a partner: radians off its way
        self.front, self.front_rest = None, 0                  # the pass along the front of our tower; and decisions until the next one
        self.leaving = False                                   # drives off while the last balls come out
        self.out_for, self.unfolds = 0.0, False                # seconds its intake has been out; and it has to come out now, for a trench
        self.aside = None                                      # where it steps to, out of a partner's way
        self.dozing = {}                                       # opponents: where each was last seen moving, and for how long it has not
        self.gone_out = False                                  # in auto: has left the place it started at
        self.swept = False                                     # in auto: brought in its first load
        self.kept_out, self.siege = 0, False                   # decisions in all it was kept out with a load; so many that it plans for it
        self.guarding, self.free_for, self.knocks = {}, {}, (None, 0)      # who shot from a pile lately; how long it stood free; whom it hits, and how much longer
        self.outings, self.outside_ = 0, False                 # how often it has left our zone
        self.raced = False                                     # in auto: it has been to the line
        self.rounds = False                                    # ... and turns along it instead of stopping there
        self.inside, self.second = {}, False                   # for how long each of us has been in their zone; and it is one too many there
        self.saves, self.nearest = False, None                 # saves its last balls to collect faster; in auto the bump it comes home over
        self.shut, self.over, self.fetch = 0, False, 0     # decisions it was kept out with a load; passing that over; going in for it
        self.aimed, self.clears, self.faced = 0, 0, 0.0       # decisions it has been aiming without turning; that it still drives clear; its angle then
        self.idles = self.dull = 0                             # dull: decisions of collecting in which nothing came in
        self.tops = None                                       # the load at which the hopper turned out to be full
        self.hold = None                                       # whom it is keeping in, and whether in their zone
        self.leg = None                                        # the pass it is on
        self.shot, self.barred, self.limit = False, 0, 9.0
        self.note = {}                                         # why it decides what it does, for thoughts.py: nothing here reads it
        self.spent = [None, 0]                                 # decisions of defence this shift that held nobody up
        self.stopped = 0                                       # for how long an opponent has stood in its way at home
        self.shoved, self.clear = 0, None                      # for how long it has aimed while being pushed; and where it gets clear of that: x, z, decisions left
        self.shaking = 0                                       # for how long it has been driving to and fro to free stuck balls
        self.jams = 0                                          # how often this load got stuck
        self.flows = 0                                         # for how long balls have been coming out
        self.stay = None                                       # where it came home, if it can shoot from there
        self.loose = False                                     # it shoots with the intake out, because it got stuck with it in
        self.beside, self.wedged = 1.0, 0                      # the side of a tower it was last on, and for how long it has been inside
        self.creep, self.crept, self.stand = None, False, None  # into a pile while shooting, and where it stops for that
        self.combing = 0                                       # decisions it has been clearing up at home without a break
        self.gains, self.barren = [], 0                        # what clearing up at home brought in lately

    def advise(self, view, me):
        a = self.act(view, me)
        return a + [float(max(map(abs, a[:S.N_AXES])) < 0.02), float(self.stow)]

    def beat(self):
        """Has another tenth of a second gone by?"""
        self.since_beat += self.t
        self.b = int(self.since_beat > 0.999)
        self.since_beat = min(1.0, self.since_beat - self.b)
        self.late = SOONER + (1 - SOONER) * self.t

    def sent(self, i, start, end):
        """A stick's average from `start` to `end` tenths of a second ago: the robot answers it late."""
        total, at = 0.0, 0.0
        for t, sticks in reversed(self.sticks):
            total += max(0.0, min(at + t, end) - max(at, start)) * sticks[i]
            at += t
        return total / (end - start)

    def stroke(self, floor, x, z, lanes, left):
        """The next stroke that pushes fuel to the wall in front of a trench, and the way home behind it, within so many seconds; or None."""
        v, best = CRUISE * self.robot["speed"], None
        for n in lanes:
            row = floor[(np.abs(floor[:, 1] - n) < STRIP) & (floor[:, 0] > -S.HUB_X + 0.6) & (floor[:, 0] < FARTHEST)]
            there = min(MOST, len(row))
            if there >= MOST:
                continue
            back = lambda ex, ez, far: (math.dist((ex, ez), (far, n)) + far + S.HUB_X - OUTSIDE_IT) / v + 0.4
            behind = min(FARTHEST, float(row[:, 0].max()) + BEHIND) if there else 0.0
            s = math.copysign(1.0, n)
            for ax in STROKES:
                for slant in (0.0, 0.8, 1.6):
                    for az in (-0.6, 0.4, 1.2):
                        a, b = (ax, s * az), (max(-1.9, ax - slant), s * TO_WALL)
                        size = math.dist(a, b)
                        ux, uz = (b[0] - a[0]) / size, (b[1] - a[1]) / size
                        dx, dz = floor[:, 0] - a[0], floor[:, 1] - a[1]
                        along = dx * ux + dz * uz
                        got = KEPT * int(((along > 0.2) & (along < size) & (np.abs(dx * uz - dz * ux) < 0.42)).sum())
                        whole = min(MOST, there + got)
                        if whole - there < A_STROKE or whole < ENOUGH_ROW:
                            continue
                        first = math.dist((x, z), a) / v + 0.3 + size / v
                        time = first + back(*b, max(behind, b[0] + BEHIND))
                        if time > left:
                            continue
                        worth = whole / time
                        if best is None or worth > best[0]:
                            best = worth, a, b, n
        return best and {"from": best[1], "to": best[2], "lane": best[3], "on": False, "age": 0}

    def too_late_home(self, view, x, z, hop, cap, clock, phase, us, side):
        """Our hub still counts, but what it could bring home it cannot shoot any more. Or nothing lies out there, and a lot in their zone."""
        if not view.get("robots") or len(view["robots"]) < 2 or not (phase in ("shift1", "shift2", "shift3") or phase == "transition" and view.get("firstInactive") == us):
            return False
        if all(r["alliance"] == us for r in view["robots"]):
            return False
        left, speed, fire = clock + GRACE, CRUISE * self.robot["speed"], max(1.0, self.robot["fire"])
        p, w = np.asarray(view["fuel"]["pos"], np.float32).reshape(-1, 3), np.asarray(view["fuel"]["where"])
        fx = -side * p[(w <= 1) & (p[:, 1] < 0.2)][:, 0]
        home, theirs = int((fx < EDGE).sum()), int((fx > -EDGE).sum())
        shots = max(0.0, left - DETOUR * max(0.0, x - EDGE) / speed - (0.3 if self.robot["turret"] else 0.7 * SETTLE)) * fire
        if x > EDGE and shots >= max(AT_LEAST, (0.8 if self.done_for else IN_TIME_FOR) * hop) and (hop >= 0.5 * cap or not self.done_for and hop >= 0.3 * cap):
            return False                                       # home with it, also with what it went to steal
        barren = hop < 0.3 * cap and home < BARE_FIELD * cap and theirs >= STEAL and len(fx) - home - theirs < BARE_FIELD * cap
        if x > EDGE:
            return self.done_for or barren or shots < max(AT_LEAST, IN_TIME_FOR * hop)
        return hop < AT_LEAST / 2 and (barren or home < 10 and left < self.last_trip(x, cap, home))

    def last_trip(self, x, cap, lying=999):
        """Seconds a quick trip out takes, with part of a load and until that is shot: 7 to 9 for most. With less left it stays at home.
        With next to nothing lying there (lying: balls at home) even a hurried one brings more: 7769 was back with 50 balls after 5.6 seconds,
        while 5460 picked up 12 at home."""
        if lying < LAST_WORTH * cap:
            return (min(HELD_MOST, self.delay) if self.shutters else 0.0) + (max(0.0, OUT_THERE - x) + OUT_THERE + S.HUB_X + EXIT) / (HURRIES * self.robot["speed"]) + 1.0 + 0.2 * cap / max(1.0, self.robot["fire"])
        # held in by an opponent, the way out and back takes that much longer
        return 2 * min(HELD_MOST, self.delay) + 2 * DETOUR * (max(0.0, EDGE - x) + 2.5) / (CRUISE * self.robot["speed"]) + TAKING + SETTLE + 0.3 * cap / max(1.0, self.robot["fire"])

    def cleans(self, ours, x, hop, cap, left, far=None, phase=""):
        """Fuel at home a turret may go for: all or nothing. Against a person it spent 18 seconds a match on that, with 200 balls in mid-field."""
        enough = min(TURRET_HOME[2], TURRET_HOME[self.clearing] * cap)
        nothing_out = (~ours).sum() < 0.5 * cap                # then there is no better place to go
        # While it shoots a good load what lies at home costs nothing extra: it stands there anyway.
        # Collecting while it shoots does not count as firing (self.sweeping): without that it went for this fuel and away again 60 times a second.
        busy = (self.firing or self.clearing and self.sweeping and x < EDGE) and hop >= (0.2 if self.clearing else 0.35) * cap
        # It makes up its mind before it sets off: only for what it gets to, takes and is back from while it still shoots. In auto it
        # turned round just before the depot, when its hopper got too low for that, and had lost 4 seconds.
        begins = not self.clearing or self.leg is None
        if busy and begins and FINISHES and far is not None and x < EDGE:
            spare = (hop - (0.3 * cap if phase == "auto" else 0)) / max(1.0, self.robot["fire"])
            near = ours & (far < max(0.0, spare - ONE_PASS) / 2 * max(0.5, pace(self.robot) * self.robot["speed"]))
            busy = near.sum() >= SCRAPS + 4
        # Under way it finishes the pass it is on.
        busy = busy or FINISHES and self.clearing and self.leg is not None and x < EDGE and hop > 0
        return ours if self.fetch or nothing_out or busy or left < self.last_trip(x, cap, ours.sum()) or ours.sum() >= enough else np.zeros(len(ours), bool)

    def heaps(self, f, x, z, cap, left):
        """Fuel at home that a robot without a turret may go for: it has to stop once more to shoot it, so only a dense pile
        that fills its hopper, a good load along the back wall, or anything once there is no time left for a trip out."""
        home = f[:, 0] < EDGE
        if left < self.last_trip(x, cap, home.sum()):
            return home
        gaps = apart(f, f[home]) if home.any() else np.full((len(f), 1), 99.0)
        count = (gaps < HEAP).sum(1) * home
        if not self.clearing:
            self.heap, self.wall = np.zeros((0, 2)), False
        # One it has begun it finishes, but it does not go on to what else lies around.
        full = f[home & (count >= cap)]
        if len(full):
            self.heap = full
        fair = (apart(f, self.heap) < HEAP).any(1) & home if len(self.heap) else np.zeros(len(f), bool)
        wall = home & (f[:, 0] < -S.HALF_X + ALONG)
        self.wall = bool(wall.sum() >= (0.2 if self.wall else 1.0) * WALL_LOAD * cap)
        return fair | wall if self.wall else fair

    # --- home or out ---------------------------------------------------------------------------------------------
    def judge(self, f, crowd, ours, x, z, hop, cap, left):
        """Is it worth collecting at home now, rather than going out? Compared are the extra balls for each extra second.

        At home with a load to shoot, that gets scored either way, so it does not count for either choice, nor does the
        stop it takes. Otherwise whole trips are compared, up to the last shot: a stop costs a robot with a few balls as much
        as one with a full hopper, so a small pile at home has to be worth a stop of its own.
        """
        r, k, at_home = self.robot, pace(self.robot) if self.robot["turret"] else 0.0, x < EDGE     # facing the hub it cannot collect as well
        v, fire = CRUISE * r["speed"], max(1.0, r["fire"])
        shared = at_home and hop >= 0.3 * cap
        again = shared and self.firing                         # it stands there shooting already: more fuel takes another stop

        def option(mine, room):
            n = int(mine.sum())
            if not n or room < 1:
                return None
            q = f[mine]                                        # crowd counts 3 x 3 metres around each ball, here without
            wide = np.minimum(q[:, 0] + 1.5, S.HALF_X) - np.maximum(q[:, 0] - 1.5, -S.HALF_X)      # what lies outside the walls
            deep = np.minimum(q[:, 1] + 1.5, S.HALF_Z) - np.maximum(q[:, 1] - 1.5, -S.HALF_Z)
            near = crowd[mine] / (wide * deep)
            best, order, load = q[near.argmax()], np.argsort(-near, kind="stable"), min(n, int(room))
            loads = []
            for part in (load, load / 2, load / 4):
                if part < min(8, max(3, HANDFUL * cap)):
                    continue
                some = order[:max(1, round(part))]
                d = near[some].mean()
                # Two small piles are not one big one: count the way from one to the other.
                apart = max(0.0, float(np.hypot(*(q[some] - best).T).mean()) - 1.0)
                loads.append((part, max(WIDE * d, THIN * d ** 0.5), 2 * apart))
            return loads and (loads, math.hypot(best[0] - x, best[1] - z), math.dist(best, spot(*best)))

        def worth(load, time, whole):                          # whole: until the last of it is shot
            after = min(load, max(0.0, whole - left) * fire)   # what is shot once the hub has closed
            return (load - (1 - LATE) * after) / max(0.1, time)

        stop = sweep = out = 0.0
        o = option(ours, cap - hop)
        if o:
            loads, there, back = o
            for load, thick, between in loads:
                time = (there + between) / v + load / min(GRAB * r["intake"], v * thick) + load / fire + (0 if at_home else self.delay)
                whole = time + back / v + hop / fire + SETTLE + (0 if at_home else (DETOUR - 1) * there / v)
                time += back / v + SETTLE if again else 0
                stop = max(stop, worth(load, time, whole) if shared else worth(hop + load, whole, whole))
        o = option(ours, cap) if k else None
        if o:
            loads, there, back = o
            aside, hits = (1.0, 1.0) if r["turret"] else (SIDEWAYS, BODY_AIM)
            for load, thick, between in loads:
                time = max(there / v + between / (k * r["speed"]) + load / min(GRAB * r["intake"], k * r["speed"] * thick * aside), (hop + load) / fire)
                # It could be on its way to the exit meanwhile, hence the extra second.
                sweep = max(sweep, worth(hits * load, max(load / fire, time - hop / fire) + 1.0, time))
        o = option(~ours, cap if at_home else cap - hop)       # at home it shoots what it has before it leaves
        if o:
            loads, there, back = o
            for load, thick, between in loads[:2]:
                time = (there + between) / v + load / min(GRAB * r["intake"], v * thick) + load / fire
                if at_home:
                    time += ((DETOUR - 1) * there + DETOUR * back) / v + SETTLE + self.delay
                whole = time + (0 if at_home else DETOUR * back / v + SETTLE) + hop / fire
                out = max(out, worth(load, time, whole) if shared else worth(hop + load, whole, whole))
        self.sweeping = sweep * (SWITCH if self.sweeping else 1 / SWITCH) > stop
        # Gone out with next to nothing: turning back now would waste the whole trip.
        self.note["judge"] = {"home, then shoot": stop, "home, shooting meanwhile": sweep, "out": out}
        change = OUT_FOR if not at_home and not self.clearing and (hop < 0.3 * cap or not self.robot["turret"]) else SWITCH
        self.note["hurdle"] = 1 / SWITCH if self.clearing else change
        return max(stop, sweep) * (SWITCH if self.clearing else 1 / change) > out

    def one_way(self, lanes, out, z):
        """In auto with partners: the lanes to leave by (trenches; the first time the one it stands at) or to come home by (bumps)."""
        if not out and self.nearest in lanes:
            return [self.nearest]
        if not (self.auto and self.partners):
            return lanes
        if out and not self.gone_out:
            return [min(lanes, key=lambda n: abs(n - z))]
        right = [n for n in lanes if (abs(n) == TRENCH) == out] or lanes
        own = [n for n in right if n * self.begins > 0 and not any(abs(mz - n) < 1.1 and -S.HUB_X - 1.9 < mx < -S.HUB_X + 2.4 for mx, mz in self.partners)]
        return own or right                                    # a partner is in that one: any other of the kind will do

    # --- lanes ---------------------------------------------------------------------------------------------------
    def way_in(self, lanes):
        """Without those in which a partner stands and shoots, if there is another."""
        return [n for n in lanes if n not in self.blocked] or lanes

    def choose(self, x, z, tx, tz, hub, foes, f=None, stock=None):
        """The best lane past this hub line. f: fuel to push along on the way home. stock: fuel at home not to take out again."""
        side = math.copysign(1, x - hub)
        if stock is not None and x < hub < 0 and self.lane in self.open and self.lane not in self.avoid and self.lane not in self.coming:
            return self.lane                                   # on its way out: the stock it drives through must not turn it back

        # On its way out it takes in what lies in a trench and along the wall behind it.
        met = {n: min(self.space, along_trench(self.lying, n)) for n in LANES[2:]} if hub < 0 and x < hub and self.lying is not None else {}

        only = self.one_way(self.open, x < hub, z) if hub < 0 else self.open
        # An opponent that blocks a partner at one of our bumps or trenches: the other one of that pair is free. It cannot be at both, and if its
        # partner blocks that one, it is a blockade, 30 points for us.
        tied = self.holds(foes, hub)

        everyone = foes
        def cost(lane):
            foes = () if any(lane == -n for n in tied.values()) else everyone       # nobody may stand there: that would be a blockade
            way = ONE_WAY * (lane not in only) + math.dist((x, z), (hub, lane)) + math.dist((hub, lane), (tx, tz))
            shut = any(math.dist((ox, oz), (hub - side * STAND, lane)) < 1.3 or
                       (math.dist((ox, oz), (hub + side * 0.6, lane)) < 1.1 and math.dist((ox, oz), (x, z)) > 0.5) for ox, oz in foes)
            push = BALL * min(40 if abs(lane) == TRENCH and not self.firing else min(40, self.space), strip(f, lane, x)) if f is not None else 0
            near = max([0.0] + [1 - abs(oz - lane) / 3.5 for ox, oz in foes if abs(ox - hub) < 2.5 and not ((ox, oz) in tied and lane * tied[ox, oz] < 0)]) if self.delay else 0.0      # it will follow
            if stock is not None and hub < 0 and x < hub:
                push -= 2 * BALL * min(40, laid(stock, lane))
            # Who is there first? An opponent that moves along with us is late when we are already on our way.
            late = 0.0
            for ox, oz in foes:
                if (ox, oz) in tied and lane * tied[ox, oz] < 0:
                    continue
                if abs(ox - hub) < 3.0 and self.delay:
                    gate = hub + side * 0.9, lane
                    late = max(late, math.dist((x + LEADS * self.going[0], z + LEADS * self.going[1]), gate) - math.dist((ox, oz), gate) + LEAD)
            busy = PARTNER * any(abs(mz - lane) < 1.1 and abs(mx - hub) < 2.6 for mx, mz in self.partners)      # a partner drives or shoots there
            guarded = any(abs(ox - hub) < 3.0 for ox, oz in foes)       # with an opponent there any lane that is free is a good one
            if hub < 0:
                busy += GIVES_WAY * (lane in self.coming) if x < hub else IN_ITS_WAY * (lane in self.blocked)
            if abs(lane) == TRENCH and self.robot["label"] in FOLDS_HIGH:        # it would have to wait there until its intake is out
                pace = CRUISE * self.robot["speed"]
                busy += pace * max(0.0, FOLDS_HIGH[self.robot["label"]] - self.out_for - max(0.0, abs(x - hub) - AT_BAR) / pace)
            bumpy = 0.0 if guarded else BUMPY * (abs(lane) < TRENCH) - ON_THE_WAY * min(ENOUGH_THERE, met.get(lane, 0))
            other = OTHER_LANE * any(lane == -n for n in tied.values())
            return way - other + busy + bumpy + 4 * shut + 3 * near + RACE * min(4.0, late) + 30 * ((hub, lane) in self.banned) + 8 * (lane in self.avoid) - 0.8 * (lane == self.lane) - KEEPS_EXIT * (hub < 0 and x < hub and lane == self.exits[0]) - LOOPS * (lane == self.heading and hub < 0) + AGAINST * max(0.0, -self.going[1] * math.copysign(1.0, lane - z)) * (x > hub and abs(lane - z) > 0.5) - 4 * (lane == self.out and x < hub < 0) - push
        costs = {n: cost(n) for n in self.open}
        self.note["lanes"] = costs
        best = min(costs, key=costs.get)
        if hub < 0 and x < hub:
            self.exits = best, EXIT_FOR
        return best

    def holds(self, foes, hub):
        """Opponents that keep a partner from coming home: {where it is: the lane}."""
        tied = {}
        for ox, oz in foes if hub < 0 else ():
            n = min(LANES, key=lambda n: abs(oz - n))
            if abs(ox - hub) < TIED and abs(oz - n) < 1.0 and any(math.dist((ox, oz), q) < TIED and abs(q[1] - n) < 1.0 for q in self.partners):
                tied[ox, oz] = n
        return tied

    def route(self, x, z, tx, tz, foes, f=None, stock=None):
        """Where to steer now to end up at (tx, tz): through a lane whenever a hub line is in between."""
        self.routed = True
        if self.cut:
            hub = self.cut[0]
            if not self.retreat and not self.plowing and (tx - hub) * self.cut[1] < 0 and self.cuts(x, z, LANES):
                self.lane = min(LANES, key=lambda n: abs(n - self.cut[2][-1][1]))
                self.at_hub = hub
                return self.cut[2][-1]
            self.cut = None
        if self.retreat:                                       # held up in a lane, past the hub line already: out again the way it came
            hub, lane, back = self.retreat
            out, pace = (x - hub) * back, self.going[0] * back
            other = [n for n in self.open if n != lane and n not in self.avoid and (hub, n) not in self.banned]
            if other and (tx - hub) * back < 0 and out < BESIDE + 0.6 and abs(z - lane) < 0.9:
                to = min(other, key=lambda n: abs(z - n))
                if out + max(0.0, pace) * abs(pace) / (2 * BRAKES) > CLEARS_HUB - 0.12:            # it comes clear of it by itself: along the hub from here on
                    self.dodging, self.at_hub = (math.copysign(1.0, to - z), to, SETTLED), hub               # and to that one, whatever the opponent does meanwhile
                    self.lane, self.flow = to, (back * max(-1.5, min(1.5, 4 * (CLEARS_HUB - out))) if out > CLEARS_HUB - 0.3 else back * pace, math.copysign(PACE if out > CLEARS_HUB - 0.15 else 1.5, to - z))
                    return hub + back * CLEARS_HUB, to
                return hub + back * (BESIDE + 0.6), lane
            if (x - hub) * back < BESIDE + 0.2 and abs(z - lane) < 0.7:
                return hub + back * (BESIDE + 0.6), lane
            self.retreat = None
        gone = self.dodging and self.dodging[1]
        line = self.at_hub
        if gone and line is not None and foes and self.saw and min(math.dist(o, self.saw) for o in foes) < 1.5 and gone in self.open and gone not in self.avoid and not self.plowing \
                and CLEAR < abs(x - line) < BESIDE and (tx < line) != (x < line) and abs(z - gone) < 2.2:
            self.lane, self.flow = gone, self.sweep_in(x - line, z, gone)          # close along the hub, on its way into a lane: no backing off
            return line + math.copysign(BESIDE + 0.4, tx - line), gone
        for hub in (-S.HUB_X, S.HUB_X):
            off = x - hub
            if abs(off) < (MOUTH_HOME - 0.05 if x < hub < 0 and tx > hub else BESIDE):
                way = min(LANES, key=lambda w: abs(z - w))
                on = math.copysign(BESIDE + 0.4, tx - hub if abs(tx - hub) > 0.1 else off)
                if abs(z - way) > 0.45 or (way not in self.open and (abs(off) > 0.5 or self.barred)):
                    # Against the hub, the wall between the lanes, or under a bar that is too low: straight back out.
                    if abs(off) > 1.0 and abs(z - way) < 1.0 and way in self.open and way not in self.avoid and (x < hub) != (tx < hub):      # clear of it: into line right there
                        return hub + math.copysign(max(1.1, abs(off)), off), way
                    return (hub + math.copysign(BESIDE + 0.4, off), z) if abs(off) < BESIDE - 0.1 or (x < hub) != (tx < hub) else (tx, tz)
                if way in self.avoid and (x < hub) != (tx < hub):       # held up on it: back, and through another one
                    return hub + math.copysign(BESIDE + 0.4, off), z
                if (x < hub) != (tx < hub) or abs(off) < 0.9:
                    return hub + on, way
        between = sorted((h for h in (-S.HUB_X, S.HUB_X) if (x < h) != (tx < h)), key=lambda h: abs(h - x))
        if not between:
            self.lane = None
            return tx, tz
        hub = between[0]
        if self.at_hub != hub:                                 # that was at the other hub
            self.dodging, self.at_hub = None, hub
        # At their hub not on its way to defend: it would run from the very robot it has to stop.
        free = hub < 0 or self.target is None
        dash = self.dodge(x, z, hub, foes) if free and not self.plowing else None
        if not free:
            self.dodging = None
        if self.dodging and self.dodging[1] is not None and self.dodging[1] not in self.open:
            self.dodging = None                                # that was with less on board
        if dash:
            return dash
        self.lane = self.dodging[1] if self.dodging and self.dodging[1] is not None and not self.plowing else (self.plowing if self.plowing in self.open else None) or self.choose(x, z, tx, tz, hub, foes, f, stock)
        if self.dodging and self.dodging[1] is not None and self.lane == self.dodging[1] and self.saw:
            self.flow = self.sweep_in(x - hub, z, self.lane)
        out = (x - hub) * math.copysign(1, x - hub)
        if ARCS and not self.auto and not self.flow and not self.plowing and 0.9 < out < (4.0 if abs(x) < S.HUB_X else 2.6) and math.hypot(*self.going) > ROLLING \
                and self.going[0] * (tx - x) > -0.5 * abs(tx - x):
            self.flow = self.sweep_in(x - hub, z, self.lane)   # on an arc into the lane, instead of stopping beside it
        near = 0.2 if abs(self.lane) == TRENCH else 0.35
        if abs(z - self.lane) < near:
            return hub + math.copysign(BESIDE + 0.4, tx - hub), self.lane
        side = math.copysign(1, x - hub)
        mouth = MOUTH_HOME if x < hub < 0 and x > -S.HUB_X - MOUTH else MOUTH       # at home it stands closer to them: sideways into line, without backing off first
        if abs(z - self.lane) < MERGE and abs(x - hub) > mouth - 0.2 + SLANT * abs(z - self.lane):      # curve into line with it, without stopping
            return x - side * AHEAD, self.lane
        return hub + side * max(mouth, min(abs(x - hub), abs(z - self.lane) * 0.8 if mouth == MOUTH else mouth)), self.lane

    def sweep_in(self, dx, z, lane):
        """The speed at which to go on an arc into a lane without slowing down: sideways only as fast as it can still take off
        before the middle of the lane, all the rest towards our side; and not so fast that it meets the hub before it is in line."""
        off, out = z - lane, abs(dx)
        slant = abs(off) / max(0.01, math.hypot(off, max(0.0, out - MEETS)))         # straight at the mouth of the lane, then ever more along it
        across = min(PACE * slant, math.sqrt(2 * EASES * max(0.0, abs(off) - 0.05)))
        most = PACE
        if abs(off) > 0.4 and out > 0.9:
            most = max(0.0, out - 1.0) / max(0.1, (abs(off) - 0.3) / max(1.0, 0.7 * across))
        ahead = min(most, math.sqrt(max(0.0, PACE ** 2 - across ** 2)))
        return -math.copysign(ahead, dx), -math.copysign(across, off)

    def slices(self, x, z, hub, side, o, lanes):
        """The line on which it gets farthest beside a defender: (metres to spare, its points), or None.

        Straight over the middle of a bump gives the defender the time it takes to line up. So each bump is tried on both diagonals and
        straight, and each trench: both robots are carried on as they move now, the defender along with us, but only from REACTS on."""
        lines = []
        for n in lanes:
            ends = [(n, n)] if abs(n) == TRENCH else [(math.copysign(a, n), math.copysign(b, n)) for a, b in (CUT_ENDS, CUT_ENDS[::-1], (BUMP, BUMP))]
            lines += [(n, a, b) for a, b in ends]
        a_, b_ = np.array([q[1] for q in lines]), np.array([q[2] for q in lines])
        m, dt = len(lines), 1 / 20
        out, zz = np.full(m, (x - hub) * side), np.full(m, float(z))
        vo, vz = np.full(m, self.going[0] * side), np.full(m, self.going[1])
        do, dz, dv = np.full(m, (o[0] - hub) * side), np.full(m, float(o[1])), np.full(m, self.saw_v)
        into, room, done, took = np.zeros(m, bool), np.full(m, 9.0), np.zeros(m, bool), np.full(m, 9.0)
        trail, keep = [], math.exp(-dt / 0.34)
        for i in range(44):
            into |= (np.abs(zz - a_) < 0.25 + SWINGS_BY * np.abs(vz)) & (out < CUT_FROM + 0.35) | (out < CUT_FROM - 0.1)
            to, tz = np.where(into, -CUT_TO, CUT_FROM), np.where(into, b_, a_)
            eo, ez = to - out, tz - zz
            far = np.maximum(0.05, np.hypot(eo, ez))
            co, cz = PACE * eo / far * (1 + GRIPS) - GRIPS * vo, PACE * ez / far * (1 + GRIPS) - GRIPS * vz
            full = np.minimum(1.0, PACE / np.maximum(0.1, np.hypot(co, cz)))
            on = (np.abs(out) < 1.2) & (np.abs(zz) > 0.9) & (np.abs(zz) < 2.3)            # on a bump it is slower, most of all on its way up
            full = np.where(on, np.where(out > 0, CLIMBS[0], CLIMBS[1]) / PACE, 1.0) * full
            vo, vz = keep * vo + (1 - keep) * co * full, keep * vz + (1 - keep) * cz * full
            out, zz = out + vo * dt, zz + vz * dt
            shut = (out < 1.0) & ((np.abs(zz) < 0.93) | (out < 0.6) & (np.abs(zz) > 2.25) & (np.abs(zz) < 3.05))      # into the hub or the wall between the lanes
            room = np.where(shut & ~done, -9.0, room)
            trail.append(zz)
            seen = trail[max(0, i - round(REACTS / dt))] if i * dt >= REACTS else np.full(m, float(z) + self.going[1] * 0.0)
            want = np.clip(5.0 * (seen - dz) - 0.3 * dv, -1, 1) if i * dt >= REACTS else np.full(m, max(-1.0, min(1.0, self.saw_v / PACE)))
            dv = keep * dv + (1 - keep) * PACE * want
            dz = dz + dv * dt
            meets = ~done & (np.abs(out - do) < 0.95)
            room = np.where(meets, np.minimum(room, np.abs(zz - dz)), room)
            over = ~done & (out < do - 0.6) | (out < -1.0) & ~done
            took = np.where(over, i * dt, took)
            done |= over
            if done.all():
                break
        room = np.where(done, room, -9.0) - SLIDES_PAST
        best = int(np.argmax(np.minimum(room, 0.35) - 0.25 * took))
        n, a, b = lines[best]
        return float(room[best]), n, [(hub + side * CUT_FROM, a), (hub - side * CUT_TO, b)]

    def cuts(self, x, z, lanes):
        """On its line past a defender, at full speed and without a second thought. True while it is on it."""
        hub, side, points, left = self.cut
        if len(points) > 1 and (abs(z - points[0][1]) < 0.25 + SWINGS_BY * abs(self.going[1]) and (x - hub) * side < CUT_FROM + 0.35 or (x - hub) * side < CUT_FROM - 0.1):
            points = points[1:]
        self.cut = hub, side, points, left - self.b
        if left <= 0 or (x - hub) * side < -CUT_TO + 0.15 or min(LANES, key=lambda n: abs(n - points[0][1])) not in lanes or left < CUT_FOR - 6 and math.hypot(*self.going) < 0.5:
            self.cut = None
            return False
        px, pz = points[0]
        far = max(0.05, math.dist((x, z), (px, pz)))
        self.flow = PACE * (px - x) / far, PACE * (pz - z) / far
        return True

    def dodge(self, x, z, hub, foes):
        """Past an opponent that moves along with us: run from side to side at full speed, and cut in where it comes too late.

        Whoever stands at the exits has less far to go, but it reacts late. So it runs close along the hub, works out all the while where
        that would get it past (slices), and once there is room it goes, on a slant and at full speed (cuts), without a second thought.
        self.dodging: (side it runs to, lane it has settled on, decisions left for that)."""
        side = math.copysign(1, x - hub)
        tied = self.holds(foes, hub) if side > 0 else {}
        free_ = [-n for n in tied.values() if -n in self.open and (hub, -n) not in self.banned and -n not in self.avoid]
        if free_ and x - hub > 1.0:                            # its partner may not stand there, whatever it does now
            to = min(free_, key=lambda n: abs(z - n))
            self.dodging = math.copysign(1.0, to - z), to, SETTLED
            return None
        # Only one that guards the exits: not one that collects, shoots, or steals deep in our zone. For each of those it ran along the hub, to and fro.
        far = 4.5 if side > 0 else OUT_AT
        o = min((o for o in foes if o not in self.harmless and abs(o[0] - hub) < 2.6 and (o[0] - hub) * side > -GUARDS_IT and (x - o[0]) * side > -0.3 and abs(o[1] - z) < BESIDE_LINE), key=lambda o: math.dist(o, (x, z)), default=None)
        if o is None or (x - hub) * side > far or (x - hub) * side < 1.0:
            if o is None or (x - hub) * side > far:
                self.dodging, self.shuttles = None, 0
            return None
        # In line with a lane and nobody between it and the hub: that one, wherever the opponent is. It cannot get in front of it any more.
        here = min(self.open, key=lambda n: abs(z - n))
        if side > 0 and abs(z - here) < 0.45 and (x - hub) * side < 2.6 and (hub, here) not in self.banned and not any((x - q[0]) * side > NEARER and abs(q[1] - here) < BESIDE_US and abs(q[0] - hub) < 3.0 for q in foes):
            self.dodging = math.copysign(1.0, here - z), here, SETTLED
            self.avoid.pop(here, None)
            return None
        lanes = [n for n in self.open if (hub, n) not in self.banned] or list(self.open)       # also one it was held up in: the opponent may have left it
        near = self.saw and math.dist(self.saw, o) < 0.8
        if self.b or not near:
            self.saw, self.saw_v = o, (o[1] - self.saw[1]) / 0.1 if near else 0.0
        spare, n, points = self.slices(x, z, hub, side, o, lanes)
        self.note["spare"] = spare
        self.shuttles = min(60, self.shuttles + self.b)        # held up for long it takes a tighter gap
        if spare > SURE_OF - TIGHTER * max(0, self.shuttles - PATIENT) and (x - hub) * side < 3.2:
            self.cut = hub, side, points, CUT_FOR
            self.dodging = math.copysign(1.0, points[0][1] - z), n, SETTLED
            self.avoid.pop(n, None)
            self.lane = n
            self.cuts(x, z, LANES)
            self.note["by"].append("cuts past the defender: it comes too late")
            return points[-1]
        ends = ROUND_AT, -ROUND_AT
        way = self.dodging[0] if self.dodging else math.copysign(1, z - o[1]) if abs(z - o[1]) > 0.3 else -math.copysign(1, z)
        if (ends[0] - z if way > 0 else z - ends[1]) < 0.1 + max(0.0, self.going[1] * way) ** 2 / (2 * REVERSES):
            way = -way
        self.dodging, self.lane = (way, None, 0), None
        vx = max(-2.0, min(2.0, 3.0 * (SHOWS_AT - (x - hub) * side)))
        self.flow = side * vx, way * math.sqrt(PACE ** 2 - vx ** 2)
        if side < 0 and hub < 0:
            self.delay = min(3 * HOLD, self.delay + HELD_IN * self.t)
        return hub + side * SHOWS_AT, ends[0] if way > 0 else ends[1]

    def props(self, x, z, hop, foes, mates, shoots):
        """The side of the trench whose bar to lean on while it shoots, or 0. With its hood up it cannot be pushed out of there: 'A robot
        which is shooting can brace itself against the trench bar to avoid being bumped.'"""
        if not shoots or self.robot["label"] not in PROPS or hop <= 0 or not -7.0 < x < -S.HUB_X:
            return 0
        near = [o for o in foes if o["x"] < -S.HUB_X + 0.8 and math.dist((o["x"], o["z"]), (x, z)) < PROPS_AT * (2 if self.prop else 1)]
        if self.prop:
            return self.prop if near or abs(z) > 3.0 else 0
        if not near or hop < PROPS_FOR:
            return 0

        def free(k):
            px, pz = -S.HUB_X - PROP_X, k * TRENCH
            far = max(0.1, math.dist((x, z), (px, pz)))
            blocked = any(0 < (q := ((o["x"] - x) * (px - x) + (o["z"] - z) * (pz - z)) / far) < far + 0.8 and abs((o["x"] - x) * (pz - z) - (o["z"] - z) * (px - x)) / far < 0.8 for o in foes)
            return far < PROPS_FROM and not blocked and all(math.dist((m["x"], m["z"]), (px, pz)) > 1.3 for m in mates) and (-S.HUB_X, k * TRENCH) not in self.banned

        return min((k for k in (1, -1) if free(k)), key=lambda k: abs(k * TRENCH - z), default=0)

    # --- defence -------------------------------------------------------------------------------------------------
    def tells(self, x, z, tx, tz):
        """For our other drivers: where it will be in the next second, along its path if it has one."""
        if self.board is None:
            return
        v, path = CRUISE * self.robot["speed"], None
        if self.leg and self.leg.get("path") and self.leg["on"] and not self.firing:
            path = [q[:2] for q in self.leg["path"][self.leg.get("i", 0):]]
        places, far = [], max(0.01, math.dist((x, z), (tx, tz)))
        for t in LOOKS_ON:
            if path:
                places.append(tuple(path[min(len(path) - 1, int(v * t / STRIDE))]))
            else:
                gone = min(far, v * max(0.0, t - 0.15)) if not self.parked else 0.0
                places.append((x + gone * (tx - x) / far, z + gone * (tz - z) / far))
        self.board[self.id] = time.monotonic(), places, self.plowing

    def fell_for(self, o, drifts, side, ux, uz):
        """Whether an opponent in mid-field comes along to our side so fast that it takes longer to stop than we do."""
        _, _, ax, az = self.sways.get(o["id"], (0.0, 0.0, 0.0, 0.0))
        theirs = drifts + REACTS * side * (az * ux - ax * uz)          # its speed by the time it reacts
        ours = side * (self.going[1] * ux - self.going[0] * uz)
        return theirs > FOLLOWS_AT and REACTS + (theirs - max(0.0, ours)) / 5.0 > IN_HAND

    def evades(self, x, z, tx, tz, foes, auto=False):
        """Round an opponent that gets in the way in mid-field: the point to steer for, or None if the way is free.

        It picks a side at once and keeps to it. If the opponent comes along to that side, it cuts back behind it."""
        side, left, whom, spent = self.evade or (0, 0, None, 0)
        left -= self.b
        kept = (side, left, whom, spent) if left > 0 else None
        far = math.dist((tx, tz), (x, z))
        if far < 0.5 or abs(x) > OPEN_FIELD:
            self.evade = None
            return None
        ux, uz = (tx - x) / far, (tz - z) / far
        reach = SEES_AHEAD if self.leg and self.leg.get("path") else min(SEES_AHEAD, far + CONTACT)       # on a path that point is only the next bit
        ahead = []
        for o in foes:
            gap = math.dist((o["x"], o["z"]), (x, z))
            soon = min(0.5, max(0.0, gap - CONTACT) / PACE)
            ox, oz = o["x"] + soon * o["vx"], o["z"] + soon * o["vz"]
            along, beside = (ox - x) * ux + (oz - z) * uz, (oz - z) * ux - (ox - x) * uz
            if gap < SEES_AHEAD and 0 < along < reach and abs(beside) < ROOM_FOR:
                ahead.append((along, beside, gap, ox, oz, o))
        if not ahead:
            self.evade = kept
            return None
        _, beside, gap, ox, oz, o = min(ahead, key=lambda q: q[0])
        drifts = o["vz"] * ux - o["vx"] * uz
        most = min(self.limit, S.HUB_X - 0.75) if auto else S.HUB_X - 0.75       # in auto not over the line

        def room(k):
            px, pz = ox - k * ROUND_BY * uz, oz + k * ROUND_BY * ux
            return -S.HUB_X + 0.75 < px < most and abs(pz) < S.HALF_Z - 0.45

        if not kept or whom != o["id"]:
            lies = beside + 0.4 * drifts
            away = -math.copysign(1, lies) if abs(lies) > 0.1 else math.copysign(1, self.going[1] * ux - self.going[0] * uz)
            side, left = next((k for k in (away, -away) if room(k)), away), KEEPS_SIDE
        elif self.b and left <= KEEPS_SIDE - SEES_THROUGH and room(-side) and self.fell_for(o, drifts * side, side, ux, uz):
            side, left = -side, KEEPS_SIDE
            self.note["by"].append("cuts back behind the opponent that came along")
        self.evade = side, left, o["id"], spent + self.b
        if gap < CONTACT + 0.2:                                # touching it: off to the side, pushing gets it nowhere
            px, pz = x - 1.4 * side * uz - 0.35 * ux, z + 1.4 * side * ux - 0.35 * uz
        else:
            px, pz = ox - side * ROUND_BY * uz + 0.4 * ux, oz + side * ROUND_BY * ux + 0.4 * uz
        return px, max(-S.HALF_Z + 0.45, min(S.HALF_Z - 0.45, pz))

    def keep_clear(self, x, z, tx, tz, hop, cap, mates):
        """The way to (tx, tz) that keeps clear of partners: (tx, tz, share of its speed). Of many directions and speeds it takes the one
        that costs least, going by where everybody will be: our own drivers tell, a person's robot goes on as it moves now. One that
        brings a load home has the right of way, then one that shoots, then the lower number; it leaves the avoiding to the other."""
        far = math.dist((tx, tz), (x, z))
        near = [m for m in mates if math.dist((m["x"], m["z"]), (x, z)) < 5.0]
        if not near or far < 0.3:
            self.swerve = 0.0
            return tx, tz, 1.0
        v, (gx, gz) = CRUISE * self.robot["speed"] * min(1.0, far / 0.6), self.going
        ux, uz = (tx - x) / far, (tz - z) / far
        rank = lambda hop, cap, a, vx, shoots: 0 if hop >= BRINGS * cap and a > -S.HUB_X - 1.0 and vx < -0.5 else 1 if shoots else 2
        mine = rank(hop, cap, x, gx, self.firing and x < EDGE), self.id
        others = []
        for m in near:
            told = self.board.get(m["id"]) if self.board is not None else None
            if told and time.monotonic() - told[0] < 0.3:
                places = told[1]
            else:
                places = [(m["x"] + m["vx"] * min(t, 0.7), m["z"] + m["vz"] * min(t, 0.7)) for t in LOOKS_ON]
            # One that stands does not get out of the way, whoever has the right of it.
            first = m["speed"] > 0.6 and mine < (rank(m["hop"], m["cap"], m["x"], m["vx"], m["doing"] in ("shooting", "aiming")), m["id"])
            others.append((places, first))
        clear = min(CLEARANCE, max(TIGHTEST, CLEARANCE + 0.1 - SQUEEZES * self.behind)) if self.behind < GIVES_IN else 0.5
        lane = min(abs(x + S.HUB_X), abs(x - S.HUB_X)) < 1.1   # between the walls of a lane it can only be slower

        def cost(turn, part):
            c, w = math.cos(turn), math.sin(turn)
            wx, wz = v * part * (ux * c - uz * w), v * part * (uz * c + ux * w)
            total = TURNS_AT * abs(turn) + SLOWS_AT * (1 - part) + SIDE_KEPT * (turn * self.swerve < 0)
            for i, t in enumerate(LOOKS_ON):
                early = min(t, 0.25)                           # it takes so long to take up its new speed
                px, pz = x + gx * early / 2 + wx * (t - early / 2), z + gz * early / 2 + wz * (t - early / 2)
                if turn and t < 0.8 and (abs(px) > S.HALF_X - 0.45 or abs(pz) > S.HALF_Z - 0.45 or at_tower(px, pz) and not at_tower(x, z)
                                         or not lane and min(abs(px + S.HUB_X), abs(px - S.HUB_X)) < 1.0 and min(abs(pz - n) for n in LANES) > 0.3):
                    return 99.0
                for places, first in others:
                    if not first or t < INSISTS:
                        total += 4.0 * (1.3 - t) * max(0.0, clear - math.dist((px, pz), places[i])) / CLEARANCE
            return total

        if cost(0.0, 1.0) < 0.05:
            self.swerve, self.behind = 0.0, max(0, self.behind - 2 * self.b * (math.hypot(gx, gz) > 0.6))
            return tx, tz, 1.0
        turn, part = min(((a, b) for a in (SWERVES[:1] if lane else SWERVES) for b in (1.0, 0.5, 0.1)), key=lambda q: cost(*q))
        self.swerve, self.behind = turn, min(30, self.behind + self.b)
        if turn:
            c, w, on = math.cos(turn), math.sin(turn), min(1.5, max(0.8, far))
            tx, tz = x + on * (ux * c - uz * w), z + on * (uz * c + ux * w)
        return tx, tz, part

    def too_many(self, x, vx, mates):
        """Is a partner in their zone already, or on its way in before us? One of us is enough there: two were in each other's way, and nobody
        kept the others from getting out. Whoever is in there first stays; the lower number if both come at once."""
        for i, a, v in [(self.id, x, vx)] + [(m["id"], m["x"], m["vx"]) for m in mates]:
            self.inside[i] = self.inside.get(i, 0) + self.b if a > S.HUB_X or a > S.HUB_X - 1.6 and v > 1.0 else 0
        own, there = self.inside[self.id], [(self.inside[m["id"]], m["id"]) for m in mates if self.inside[m["id"]]]
        if not there:
            return False
        long, who = max(there)
        return self.second or not own or own < long - SAME_TIME or abs(own - long) <= SAME_TIME and who < self.id

    def lets_through(self, x, z, mates):
        """Where a defender steps to when a partner wants through the lane it stands in, on their side or ours; or None."""
        side = math.copysign(1.0, x - S.HUB_X)
        for m in mates:
            lane = min(LANES, key=lambda n: abs(m["z"] - n))
            if abs(m["x"] - S.HUB_X) < 1.9 and abs(m["z"] - lane) < 0.6 and abs(z - lane) < 0.95 and 0 < (x - m["x"]) * side < 2.4 \
                    and (m["vx"] * side > 0.3 or math.dist((x, z), (m["x"], m["z"])) < CONTACT + 0.15):
                return S.HUB_X + side * (STAND + 0.6), lane - math.copysign(1.45, lane)
        return None

    def cuts_off(self, o, x, z, reach, mates):
        """In mid-field: the place right ahead of an opponent, where it is going, if we can be there before it is; or None.
        With a partner there already the place beside that one: together they are a wall."""
        if o["speed"] > 0.8:
            ux, uz, vx, vz = o["vx"] / o["speed"], o["vz"] / o["speed"], o["vx"], o["vz"]
        else:                                                  # standing: to the lane it is nearest to
            n = min(o["lanes"], key=lambda n: math.dist((o["x"], o["z"]), (S.HUB_X, n)))
            far = max(0.1, math.dist((o["x"], o["z"]), (S.HUB_X, n)))
            ux, uz, vx, vz = (S.HUB_X - o["x"]) / far, (n - o["z"]) / far, 0.0, 0.0
        for t in MEETS_IN:
            px, pz = o["x"] + vx * t + AHEAD_OF_IT * ux, o["z"] + vz * t + AHEAD_OF_IT * uz
            if abs(px) > S.HUB_X - 0.7 or abs(pz) > 3.7:
                return None
            for m in mates:
                along = (m["x"] - px) * -uz + (m["z"] - pz) * ux
                if m["id"] < self.id and math.dist((m["x"], m["z"]), (px, pz)) < 1.2 and abs(along) < WALL:
                    on = along + math.copysign(WALL, (x - m["x"]) * -uz + (z - m["z"]) * ux)
                    px, pz = px - on * uz, pz + on * ux
                    break
            if math.dist((x, z), (px, pz)) <= reach * (t + 0.15):
                return px, max(-3.7, min(3.7, pz))
        return None

    def screens(self, x, z, hop, cap, mates, foes):
        """A loaded partner outside is kept out by an opponent in our zone: where to stand so that this one cannot go over to the other bump when
        the partner does. Turrets above all, they go on shooting from there. None: nothing to screen."""
        if not x < -S.HUB_X - 0.6 or not self.robot["turret"] and hop > 0.1 * cap:
            return None
        best = None
        for o in foes:
            if not -S.HUB_X - 2.4 < o["x"] < -S.HUB_X - 0.3 or abs(o["z"]) > 2.6:
                continue
            kept_out = [m for m in mates if m["hop"] >= BRINGS * m["cap"] and -S.HUB_X + 0.3 < m["x"] < -S.HUB_X + 3.2]
            if not kept_out:
                continue
            p = min(kept_out, key=lambda m: math.dist((m["x"], m["z"]), (o["x"], o["z"])))
            to = -math.copysign(1.0, o["z"]) if abs(o["z"]) > 0.4 else math.copysign(1.0, p["z"])            # the side it must not get to
            place = max(-S.HUB_X - 2.0, min(-S.HUB_X - 1.25, o["x"])), max(-SCREEN_Z, min(SCREEN_Z, o["z"] + to * SCREENS))
            far = math.dist((x, z), place)
            others = [(math.dist((m["x"], m["z"]), place), m["id"]) for m in mates if m["x"] < -S.HUB_X - 0.6 and (m["turret"] or m["hop"] <= 0.1 * m["cap"])]
            if far > (SCREEN_FAR if self.robot["turret"] else SCREEN_NEAR) or min(others, default=(99.0, 0)) < (far, self.id):
                continue
            if best is None or p["hop"] > best[0]:
                best = p["hop"], place, o
        if best is None:
            self.leant, self.screened = max(0, self.leant - self.b), max(0, self.screened - self.b / 3)
            return None
        self.screened += self.b * (hop <= 0.1 * cap)
        if hop <= 0.1 * cap and self.screened > SCREENS_EMPTY:
            return None
        o = best[2]
        gap = math.dist((x, z), (o["x"], o["z"]))
        self.leant = self.leant + self.b if self.leant >= 0 and gap < CONTACT and o["speed"] < 0.4 else min(0, self.leant + self.b) if self.leant < 0 else max(0, self.leant - 2 * self.b)
        if self.leant > PINNED:                                # held still for three seconds that is a pin
            self.leant = -BACK_OFF
        if self.leant < 0:
            return x + 0.7 * (x - o["x"]) / max(0.1, gap), z + 0.7 * (z - o["z"]) / max(0.1, gap)
        return best[1]

    def sees_through(self, o, z, hub, beyond, post):
        """Where to stand along a hub line against an opponent that may only pretend. post: the place for where it seems to go.

        For each lane: how long it needs to get there, having to stop first if it runs the other way, and how long we do. We go only as
        far towards the lane it shows us as we can still be back in time for the others. One that means it soon has no time left to turn
        round: then the others count for nothing, and this gives the lane it goes for."""
        out = (hub - o["x"]) * beyond                          # how far it is in front of the hub line
        if not 0.9 < out < CLOSE_BY:                           # far off yet, or in a lane already
            self.ready = None
            return post
        _, _, ax, az = self.sways.get(o["id"], (0.0, 0.0, 0.0, 0.0))
        quick = TRICKS * min(3, self.baits.get(o["id"], (0, 0, 0))[2])
        ax, az = max(-6.0, min(6.0, ax)), max(-6.0, min(6.0, az))
        ahead = takes(out - 0.6, beyond * (o["vx"] + 0.1 * ax))
        needs = {n: max(ahead, takes(abs(n - o["z"]) - 0.3, math.copysign(1.0, n - o["z"]) * (o["vz"] + 0.1 * az))) - quick * ((n - o["z"]) * o["vz"] < 0) for n in o["lanes"]}

        def risk(p):
            comes_to = max(0.0, abs(p - z) - 0.2) / PACE       # we have to get there first
            late = [max(0.0, ANSWERS_IN + takes(abs(n - p) - BLOCKS, 0.0) + 0.5 * comes_to - t) if abs(n - p) > BLOCKS else max(0.0, comes_to - t) for n, t in needs.items()]
            return max(late) + 0.3 * sum(late) + 0.08 * abs(p - post)

        best = min([post, *o["lanes"], *(0.2 * i for i in range(-15, 16))], key=risk)
        if self.ready is None or risk(self.ready) > risk(best) + CALM:           # no mirroring of every step
            self.ready = best
        if abs(self.ready - post) > 0.6:
            self.note["by"].append("does not fall for a bait")
        return self.ready

    def catches(self, x, z, clock, mates, foes):
        """In their shift an opponent takes fuel from our zone: the nearest of us stands in its way outside our hub line, and in mid-field after that.
        6328 waited with a full hopper beside one that drove in with one ball and out with 41."""
        was, self.thief_ = self.thief_, None
        # Squeezed against a trench it does better to be pinned there (the hood, in act).
        squeezed = abs(z) > 2.7 and 0 < -S.HUB_X - x < 1.5 and any(math.dist((o["x"], o["z"]), (x, z)) < CONTACT for o in foes)
        # Not let go for the start of our shift: 4946 and 498 left one alone with 60 balls just before it was out.
        if clock < EARLY + 1.0 and was is None or squeezed:
            return None
        best, reach = None, CRUISE * self.robot["speed"]
        for o in foes:
            loaded = o["hop"] >= CATCHES * o["cap"]
            inside = o["x"] < -S.HUB_X + 0.6 and (loaded or self.at_home_ >= SCRAPS + 4)
            if not inside and not (o["id"] == was and o["hop"] >= LADEN * o["cap"] and o["x"] < S.HUB_X - 0.7):
                continue
            place = -S.HUB_X + CATCH_OUT, max(-CATCH_Z, min(CATCH_Z, LEAN_TO * o["z"]))
            far = math.dist((x, z), place if inside else (o["x"], o["z"])) - 1.0 * (o["id"] == was)
            if far > CATCHES_FROM or any((math.dist((m["x"], m["z"]), place if inside else (o["x"], o["z"])), m["id"]) < (far, self.id) for m in mates):
                continue
            if best is None or o["hop"] > best[0]:
                best = o["hop"], o, inside, place
        if best is None:
            self.pin = 0
            return None
        _, o, inside, place = best
        self.thief_ = self.target = o["id"]
        self.ramming = self.pushing = False
        gap = math.dist((x, z), (o["x"], o["z"]))
        self.pin = min(0, self.pin + self.b) if self.pin < 0 else self.pin + self.b if gap < CONTACT and o["speed"] < 0.4 else max(0, self.pin - 2 * self.b)
        if self.pin > PINNED:                                  # held still for three seconds that is a pin
            self.pin = -BACK_OFF
        self.note["guard"] = "catch"
        if self.pin < 0:
            return x + 0.7 * (x - o["x"]) / max(0.1, gap), z + 0.7 * (z - o["z"]) / max(0.1, gap)
        if not inside:
            return self.cuts_off(o, x, z, reach, mates) or (min(S.HUB_X - 1.2, o["x"] + 1.5), max(-3.5, min(3.5, o["z"] + 0.5 * o["vz"])))
        # Where it will be when it gets to the hub line: there before it, not after it.
        az = o["z"] + o["vz"] * (min(0.8, max(0.2, (-S.HUB_X - 0.8 - o["x"]) / o["vx"])) if o["vx"] > 1.0 else 0.4)
        lane = min(o["lanes"], key=lambda n: abs(az - n))
        if o["x"] > -S.HUB_X - COMMITTED - 0.5 * max(0.0, o["vx"]) and abs(az - lane) < 0.7:                  # it comes out by this one
            if gap < CONTACT + 0.4 and x > o["x"] + 0.3:       # and pushes: push back, against its way
                self.pushing = True
                return x - 1.2, z + max(-0.8, min(0.8, 2 * (o["z"] - z)))
            return -S.HUB_X + max(CATCH_OUT - 0.2, o["x"] + S.HUB_X + 1.0), self.sees_through(o, z, -S.HUB_X, 1.0, lane)
        return place[0], self.sees_through(o, z, -S.HUB_X, 1.0, place[1])

    def watched(self, part, x, z, mates, foes):
        """Does a partner defend in this part of the field (0: mid-field, 1: their zone) already? Two are in each other's way there.
        The one nearer to an opponent stays, the lower number at the same distance."""
        near = lambda a, b: min((math.dist((a, b), (o["x"], o["z"])) for o in foes), default=99.0)
        mine = round(2 * near(x, z)), self.id
        for m in mates:
            if (m["x"] > S.HUB_X) != bool(part) or m["x"] < -S.HUB_X or m["doing"] in ("shooting", "aiming", "passing"):
                continue
            posted = abs(abs(m["x"] - S.HUB_X) - STAND) < 0.6 and abs(m["z"]) < 2.4 and m["speed"] < 1.0
            if (posted or near(m["x"], m["z"]) < DEFENDS) and (round(2 * near(m["x"], m["z"])), m["id"]) < mine:
                return True
        return False

    def defend(self, x, z, hop, cap, clock, phase, mates, foes, plenty, idle=False, stocked=True, hoard=False):
        """Where to go to keep an opponent from crossing their hub line, or to spoil their aim. None: nobody to defend."""
        self.off = max(0, self.off - self.b)
        for o in foes:
            o["ends"] = False
        thief = self.catches(x, z, clock, mates, foes) if not self.hold else None
        if thief:
            return thief
        # Once in the way of one it stays there, whatever that one does, until it gets through or our own shift begins.
        # Through means wholly in the other zone, off the bump.
        if self.hold and not any(o["id"] == self.hold[0] and (o["x"] - S.HUB_X) * (1 if self.hold[1] else -1) > -ACROSS
                                 and not (not self.hold[1] and o["x"] > SHOOTS_FROM and o["doing"] in ("shooting", "aiming")) for o in foes):
            self.hold = None
        if self.hold and not self.hold[1] and self.second:
            self.hold = None
        # One with a stockpile behind it does not need to get out, so standing at its exit stops nothing.
        if self.hold and self.hold[1]:
            # Nor does one that stands there and shoots, in its trench for example: 7769 pushed against one for a whole load of it.
            self.idles = self.idles + self.b if any(o["id"] == self.hold[0] and (plenty and o["x"] > S.HUB_X + 1.6 or abs(o["x"] - S.HUB_X - 0.4) < 0.7 and o["hop"] > SHOOTS_ON
                                                                                 and o["doing"] in ("shooting", "aiming") and o["speed"] < 1.0) for o in foes) else 0
            if self.idles > 8:
                self.hold, self.idles = None, 0
        reach = CRUISE * self.robot["speed"]
        # Being defended costs a robot that has to turn to shoot more than the fuel we could pass meanwhile brings us, and without a
        # turret we pass slowly: then this comes first. Except for one load at home (stocked): in a match without that our own shift was
        # lost, and the opponent, who had 200 balls beside it, shot as many as ever.
        press = not self.robot["turret"]
        home = (1.2 * max(0.0, x - EDGE) / (0.75 * self.robot["speed"]) + EARLY + 0.5) if press else DETOUR * max(0.0, x - EDGE) / reach + EARLY + 1       # be back when our hub opens
        threat = any(o["threat"] for o in foes)
        # Beyond the hub line it gets shut in: 1114 kept one in from there until our shift began, and was home 18 seconds late with 80 balls. From
        # mid-field it stays at its post to the last second, and also against one that wants in with a load: that one would still shoot it.
        if self.hold and self.hold[1] and x > S.HUB_X - 0.3 and clock < home:
            self.hold = None
        if not self.hold and clock < home + (max(0.0, HEAVY * cap - hop) / REFILL + 1 if threat and hop < HEAVY * cap and not (press and x > S.HUB_X) else 0):
            self.quit = phase                                  # once on the way home, or fetching a load for it, stay on it
        near = x > S.HUB_X + 0.3                               # in their zone already: then with any load, also in the middle of stealing
        seen = self.note["foes"] = {}
        if hop < HEAVY * cap and not threat and not self.hold and not near or self.quit == phase:
            self.note["idle"] = "our shift is close" if self.quit == phase else "too light to hold anybody up"
            self.target = self.hold = None
            return None
        # A turret passes far more than one that has to turn for it: with such a partner to defend, it leaves that to it.
        if self.robot["turret"]:
            if any(not m["turret"] for m in mates) and self.passes_ + hop >= WORTH_PASSING:
                self.note["idle"] = "a partner without a turret defends, and it passes"
                self.target = self.hold = None
                return None
        else:                                                  # and a turret that only passes by does not count as defending
            mates = [m for m in mates if not m["turret"] or self.passes_ + m["hop"] < WORTH_PASSING]
        able, ways = [], []
        self.knocks = (self.knocks[0], self.knocks[1] - self.b) if self.knocks[1] > self.b else (None, 0)
        for o in foes:
            loose = not propped(o["x"], o["z"], o["speed"])
            self.free_for[o["id"]] = self.free_for.get(o["id"], UNPROPPED) + self.b if loose else 0
            kept = self.hold is not None and self.hold[0] == o["id"]
            seen[o["id"]] = "too light to hold it up"
            if hop < HEAVY * cap and not o["threat"] and not kept and not near:
                continue
            seen[o["id"]] = "it is in our zone"
            if o["x"] < -S.HUB_X:                              # in our zone: nothing of theirs to stop there
                continue
            d = math.dist((x, z), (o["x"], o["z"])) - 1.0 * (o["id"] == self.target)
            # While it has fuel at home it does not want out, and standing at the exit would stop nothing.
            into = o["x"] > S.HUB_X
            leaves = o["x"] < S.HUB_X + 2.2 or o["vx"] < -0.8                                  # not busy clearing up in there
            busy = o["doing"] in ("shooting", "aiming") and o["hop"] > 0 and o["speed"] < 1.0     # it stays until it is done
            # Nearly done shooting: no use spoiling that any more. Go ahead, and be in its way before it leaves.
            post = math.dist((x, z), (S.HUB_X - STAND, math.copysign(BUMP, o["z"]))) * (DETOUR if x > S.HUB_X else 1) / reach
            # With a stockpile beside it, it fills up again while it shoots: then a low load does not mean that it is done.
            o["ends"] = into and not (plenty and o["hop"] > 2) and o["doing"] in ("shooting", "aiming") and (o["hop"] <= SPENT * o["cap"] or o["hop"] <= ENDING * o["cap"] and o["left"] < post)
            wants = (o["ends"] or o["hop"] < (CUT_OFF if o["turret"] else HEAVY) * o["cap"] and leaves and (o["turret"] or not busy)) and not plenty if into else o["hop"] >= (0 if (press or self.at_home_ >= ENOUGH_HOME) and hop >= HEAVY * cap else CARRIES if o["threat"] else LADEN) * o["cap"]
            trip = max(0.0, math.dist((x, z), (o["x"], o["z"])) - CONTACT) * (1 if near else DETOUR) / reach
            # From mid-field only if it gets there with a second of shooting left to spoil. Until then passing is worth more.
            # A turret goes on aiming while it is bumped: leave it, and only keep it from getting out.
            shoots = into and tempo(o["kind"]) <= SPOILED and not self.second and not o["turret"] and not o["ends"] and (near or hop >= HEAVY * cap and o["threat"] and (press and stocked and trip < o["left"] + 2 * REFILLS * plenty or trip + 1 < o["left"] + (REFILLS if plenty else 0))) and o["doing"] in ("shooting", "aiming") and (self.free_for[o["id"]] >= UNPROPPED or self.knocks[0] == o["id"])
            # With some fuel and nearly as close to its lanes as we are: go now, whatever lies here.
            now_ = not into and near and o["hop"] >= LADEN * o["cap"] and math.dist((x, z), (S.HUB_X + STAND, max(-LEANS, min(LEANS, o["z"])))) / reach + FIRST_BY \
                > min(math.dist((o["x"], o["z"]), (S.HUB_X, n)) for n in o["lanes"]) / THEIR_PACE
            wants = wants or now_
            if not into and not kept and x < S.HUB_X and o["vx"] > 1.5:          # both in mid-field: no use following it in, only being there first
                mine = math.dist((x, z), (S.HUB_X + STAND, math.copysign(BUMP, z))) * DETOUR / reach
                wants = wants and mine < min(math.dist((o["x"], o["z"]), (S.HUB_X, n)) for n in o["lanes"]) / THEIR_PACE + 1.0
            # In mid-field it can always be slowed down, also by two of us: no rule against that, as long as nobody holds it still.
            slows = self.cuts_off(o, x, z, reach, mates) if not into and not kept and o["hop"] >= LADEN * o["cap"] and d < NEARBY and (idle or hop >= HEAVY * cap) else None
            slows = slows and (o["hop"], o["kind"]["fire"], -d, o, slows)
            # A turret steals first, then passes, and defends when there is neither left; without one a robot defends first of all.
            seen[o["id"]] = "a partner is in their zone"
            if self.second and (shoots or not into):
                ways += [slows] if slows and (press or self.passes_ < WORTH_PASSING and not hoard) else []
                continue
            seen[o["id"]] = "its stock is worth more"
            if hoard and not press and not kept:
                continue
            seen[o["id"]] = "passing is worth more"
            if not press and not kept and self.at_home_ < ENOUGH_HOME and self.passes_ >= WORTH_PASSING:
                continue
            seen[o["id"]] = "too far away" if wants or shoots else "nothing to stop now"
            if not kept and (d > (FAR if o["threat"] or idle else NEARBY) or not (wants or shoots)):
                ways += [slows] if slows else []
                continue
            seen[o["id"]] = "a partner defends in that part of the field"
            if self.watched(1 if shoots or not into else 0, x, z, mates, foes):
                ways += [slows] if slows else []
                continue
            seen[o["id"]] = "a partner has it"
            # One defender for each opponent, the nearest with a load; the lower number at the same distance.
            if not kept and any(m["hop"] >= HEAVY * m["cap"] and (round(math.dist((m["x"], m["z"]), (o["x"], o["z"])) * 2), m["id"]) < (round(d * 2), self.id)
                   for m in mates):
                continue
            # Both on the same one: the partner that is clearly nearer keeps it, and this one is free for something else.
            mine_ = math.dist((x, z), (o["x"], o["z"]))
            if kept and any((q := math.dist((m["x"], m["z"]), (o["x"], o["z"]))) < SHARES and (q < mine_ - 0.4 or abs(q - mine_) <= 0.4 and m["id"] < self.id) for m in mates):
                continue
            seen[o["id"]] = "holding it" if kept else "spoil its shots" if shoots else "keep it in" if into else "keep it out"
            # Whoever is about to cross comes first, with however little: 2046 let one in with 49 balls for another that was still in mid-field.
            # Only from the side it wants to get to: one that comes out empty is stopped from mid-field, not from in there.
            to_ = -1.0 if into else 1.0
            o["soon"] = not shoots and o["vx"] * to_ > -0.5 and (x - S.HUB_X) * to_ > -0.3 and o["speed"] < 9 \
                and min(math.dist((o["x"], o["z"]), (S.HUB_X, n)) for n in o["lanes"]) / THEIR_PACE < (SOON_OVER_KEPT if kept else SOON_OVER)
            able.append((o["hop"] + KEEPS_ON * kept + SURELY * o["soon"], o["kind"]["fire"], -d, o))
        slowing = not able and ways
        if slowing:
            able = ways
        if not able:
            self.target, self.eager = None, 0
            return None
        # The one with the most balls on board first; among those with about as many, the one that gets rid of them fastest; then the nearest.
        # One it is pushing against it does not let go for another.
        most = max(q[0] for q in able)
        first = max((q for q in able if q[0] >= most - ALIKE), key=lambda q: q[1:3])
        o = first[3]
        if self.pushing and self.hold:
            o = next((q[3] for q in able if q[3]["id"] == self.hold[0]), o)
        if self.hold and self.hold[0] != o["id"]:
            self.hold = None
        for q in able:
            if q[3] is not o:
                seen[q[3]["id"]] = "another is about to cross" if o.get("soon") and not q[3].get("soon") else "another has more fuel" if q[0] < most - ALIKE else "another shoots faster" if q[1] < o["kind"]["fire"] else "another is nearer"
        # One reading can be wrong: of all its moves to defend, more than a quarter lasted less than half a second.
        self.eager += self.b
        if self.target is None and self.eager < SURE and math.dist((x, z), (o["x"], o["z"])) > 2.5:
            return None
        if self.target != o["id"]:
            self.heads, self.ready = (0.0, 0.0), None
        keep = 0.8 ** self.t
        self.heads = keep * self.heads[0] + (1 - keep) * o["vx"], keep * self.heads[1] + (1 - keep) * o["vz"]
        self.target, ox, oz = o["id"], o["x"], o["z"]
        self.ramming = self.pushing = False
        gap, inside = math.dist((x, z), (ox, oz)), self.hold[1] if self.hold and self.hold[0] == o["id"] else ox > S.HUB_X
        # Held still is what stays in its place: pushed against something, it shakes at up to 0.9 m/s without getting anywhere.
        self.spots = (self.spots + [(ox, oz)] * self.b)[-STILL:] if gap < CONTACT else []
        fixed = len(self.spots) == STILL and math.dist(self.spots[0], (ox, oz)) < 0.25
        self.touch = max(self.touch + self.b, STILL * fixed) if gap < CONTACT and (o["speed"] < 0.4 or fixed) else max(0, self.touch - 2 * self.b)
        if self.touch > PINNED:
            self.touch, self.off = 0, BACK_OFF
        self.note["guard"] = "stand" if not self.off else "let go"
        if self.off:                                           # let go, but stay in the way
            away = 0.7 / max(0.1, gap)
            return x + (x - ox) * away, max(-3.4, min(3.4, z + (z - oz) * away))
        if slowing:
            self.note["guard"], seen[o["id"]] = "slow", "get in its way"
            return first[4]
        if inside and tempo(o["kind"]) <= SPOILED and not self.second and not o["turret"] and not o["ends"] and (near or hop >= HEAVY * cap and o["threat"]) and (not self.hold or gap < HIT_FROM) and o["doing"] in ("shooting", "aiming") and (self.free_for[o["id"]] >= UNPROPPED or self.knocks[0] == o["id"]):
            # Beside a trench a shooter drifts in and out of where it is propped up: 2481 began to hit one 15 times in a shift, and let go each time.
            self.knocks = (o["id"], self.knocks[1]) if self.knocks[0] == o["id"] and not self.free_for[o["id"]] else (o["id"], KNOCKS)
            self.ram = self.ram + self.b if self.ram or gap < CONTACT else 0                        # leaning on it does nothing:
            if self.ram > RAM + RUN_UP:                                                        # back off and hit it again
                self.ram = 0
            back, self.ramming = -1.5 if self.ram > RAM else 1.0, True
            self.note["guard"] = "bump"
            if o["label"] in PUSHED:                           # lean on its side
                return x + back * (ox - x), z + back * (oz - z)
            # Hit the corner that is nearest, spinning: that turns it, and its shots go wide.
            c, w = math.cos(o["yaw"]), math.sin(o["yaw"])
            corner = min(((ox + HALF * (i * c + k * w), oz + HALF * (k * c - i * w)) for i in (-1, 1) for k in (-1, 1)), key=lambda q: math.dist(q, (x, z)))
            return x + back * (corner[0] - x), z + back * (corner[1] - z)
        # Hold the exit in the zone it wants to reach, not its every move: between the two lanes on its side of the hub, a
        # step from both, until it commits itself to one of them.
        beyond = -1.0 if inside else 1.0
        # One that gives up on this lane and backs away is not followed: back to the post, or the other lanes are open.
        gone = o["vx"] * beyond < -GIVES_UP and (ox - S.HUB_X) * beyond < 0.4 or (x - S.HUB_X) * beyond < STAND - SLACK and (ox - S.HUB_X) * beyond < 0
        if not gone and gap < CONTACT + 0.4 and ((x - S.HUB_X) * beyond > 0.2 or self.hold and (x - ox) * beyond > 0.3):                # it is pushing: push back
            # Against the way it tries to go, not at its middle, or it slides off or takes us along. Held up it hardly moves,
            # so what counts is where it wants to: across the hub line, and to the side it has been moving to lately.
            self.pushing, self.hold = True, (o["id"], inside)
            self.note["guard"] = "push"
            wx, wz = 1.5 * beyond + self.heads[0] * 0.5, self.heads[1]
            size = max(0.01, math.hypot(wx, wz))
            wx, wz = wx / size, wz / size
            aside = (x - ox) * -wz + (z - oz) * wx             # how far we are beside its path: get back in front of it
            # On the side of the corner it slips past sooner: on the other there is the hub.
            corner = (oz - z) * math.copysign(1.0, oz) > 0 and abs(oz) > 0.8
            across = (CORNER_PUSH if corner else 4) * math.copysign(max(0.0, abs(aside) - (CORNER if corner else PASSING_BY)), aside)       # only once it is getting past
            px, pz = -wx + across * wz, -wz - across * wx
            size = max(0.01, math.hypot(px, pz))
            return x + 1.2 * px / size, z + 1.2 * pz / size
        ax, az = ox + 0.4 * o["vx"], oz + 0.4 * o["vz"]
        lane = min(o["lanes"], key=lambda w: abs(az - w))
        neutral = NEUTRAL if len(o["lanes"]) == 4 else NEUTRAL_BUMPS
        off = abs(ax - S.HUB_X)
        comes = o["vx"] * beyond                               # towards the hub line, and where it will be there
        there = az + o["vz"] * min(1.0, max(0.0, off - 0.6) / max(1.0, comes))
        walls = any(n * az > 0 and abs(n) == TRENCH for n in o["lanes"]) and abs(az) > BY_WALL and (ox - S.HUB_X) * beyond < 0
        if off < COMMITTED and abs(az - lane) < 0.7:
            self.post = lane
        elif walls and off < SEES_TRENCH and (comes > HEADS_IN or self.post is not None and abs(self.post) >= AT_TRENCH and comes > -0.5) and abs(there) > BY_WALL and there * az > 0:
            self.post = math.copysign(AT_TRENCH, az)
        elif self.post in LANES and off < COMMITTED + 0.6 and abs(az - self.post) < 0.9:
            pass                                               # still at that lane
        elif off < CLOSE_BY:                                   # it left the lane: back beside the hub at once, leaning to where it goes
            lean = max(-LEANS, min(LEANS, LEAN_TO * az))
            self.post = lean if self.post is None or abs(lean - self.post) > 0.5 else self.post      # no mirroring of every step
        elif self.post is None or az * self.post < -0.6 or self.post != math.copysign(neutral, self.post) and off > CLOSE_BY + 0.3:
            self.post = math.copysign(neutral, az)
        if math.dist((x, z), (S.HUB_X + beyond * STAND, self.post)) < 2.0:
            self.hold = o["id"], inside
        # Right in front of a lane and driving into it, it means it: from there it would have to back out again first.
        means_it = self.post in LANES and off < COMMITTED and abs(oz - self.post) < 0.45 and comes > 0.4
        stand = self.post if means_it else self.sees_through(o, z, S.HUB_X, beyond, self.post)
        if CROSSES and abs(stand) < TRENCH - 0.5 and stand * oz > 0 and abs(stand) > 0.9 and off < CROSSES_FROM:
            # Not in the middle of the bump, but where it will cross it: beside the trench there is room for it to slip past.
            meets = min(CROSSES_BY, max(0.0, abs(ox - x) - 0.95) / max(1.5, comes))
            stand = math.copysign(min(CROSSES[1], max(CROSSES[0], (oz + o["vz"] * meets) * math.copysign(1.0, oz) + CROSSES_OUT)), oz)
        return S.HUB_X + beyond * max(STAND if abs(stand) > 1.2 else STAND_HUB, (ox - S.HUB_X) * beyond + 1.0), stand       # ahead of it, also when it is on the bump already

    def reached(self, leg, x, z, note=True):
        """How far along its line it is. Only ever forward: where a line crosses itself, the nearest point can be one it passed long ago."""
        path, was = leg["path"], leg.get("i", 0)
        i = min(range(was, min(len(path), was + WINDOW)), key=lambda n: math.dist(path[n][:2], (x, z)))
        if note:
            leg["i"] = i
        return i

    def follow(self, leg, x, z):
        """Along a bend: where to steer, and the speed to do it at. The intake points along it."""
        path = leg["path"]
        i = self.reached(leg, x, z, False)
        n = min(len(path) - 1, i + 1)
        (ax, az, _), (bx, bz, _) = path[max(0, n - 1)], path[n]
        if n == 0:
            ax, az = x, z
        size = max(0.01, math.dist((ax, az), (bx, bz)))
        ux, uz = (bx - ax) / size, (bz - az) / size
        off = (z - az) * ux - (x - ax) * uz                    # beside it: back to it on the way
        u = path[min(len(path) - 1, i + 2)][2]
        (cx, cz, _), (dx, dz, _) = path[max(0, min(len(path) - 2, i + 1))], path[max(1, min(len(path) - 1, i + 2))]
        leg["face"] = math.atan2(-(dz - cz), dx - cx)
        leg["flow"] = u * ux + ON_LINE_AGAIN * off * uz, u * uz - ON_LINE_AGAIN * off * ux
        if CHASES and leg.get("lane"):
            # As people drive: full stick at a point a little ahead on the line. The bend takes off the speed it has to by itself.
            (ex, ez), last = path[min(len(path) - 1, i + CHASES)][:2], len(path) - 1
            over = max(0, i + CHASES - last) * STRIDE
            ex, ez = ex + over * (dx - cx) / STRIDE, ez + over * (dz - cz) / STRIDE
            far = max(0.05, math.dist((ex, ez), (x, z)))
            leg["flow"] = PACE * (ex - x) / far, PACE * (ez - z) / far
        px, pz = path[min(len(path) - 1, i + 3)][:2]
        ahead = max(0, i + 3 - (len(path) - 1)) * STRIDE
        return px + ahead * (dx - cx) / STRIDE, pz + ahead * (dz - cz) / STRIDE

    def outward(self, g, x, z, room, trip, rate, job, hop, lanes=None, wait=0.0, slow=1.0):
        """At home: the lane out and the loop behind it that together make the best trip. A pass that begins at that lane, or None.
        wait: seconds it goes on shooting. Until then it moves at this part of its speed, slow, and what is left of the way costs time."""
        speed, best = CRUISE * self.robot["speed"], None
        if any(abs(q[0] + S.HUB_X) < FREE_LANE and q not in self.harmless for q in self.near_out):         # somebody guards our exits: that is choose()'s business
            self.out = None
            return None
        for n in self.one_way(lanes or self.open, True, z):
            if (-S.HUB_X, n) in self.banned or n in self.avoid:
                continue
            aside = max(0.0, math.dist((x, z), (-S.HUB_X - EXIT, n)) + ROUND_IT * (n * z < 0) - wait * SHOOTING_SPEED * slow)
            met = min(room, along_trench(self.lying, n)) if abs(n) == TRENCH and self.lying is not None else 0       # it takes that in on the way
            before = (BUMPY * (abs(n) < TRENCH) - ON_THE_WAY * min(ENOUGH_THERE, met)) / speed + wait + aside / (SIDESTEP * speed) + (EXIT + LOOP_START) / speed + 0.4 * (aside > 0.8) + 1.0 * any(abs(mz - n) < 0.8 and abs(mx + S.HUB_X) < 2.6 for mx, mz in self.partners)
            loop = loops(g, -S.HUB_X + LOOP_START, n, 0.0, room, speed, self.limit, (GOES_OUT * speed, 0.0), *self.back_by(trip), rate, before=before, fine_=False, corral=self.corral, fence=self.fence, left=self.left, low=LOW_IN_AUTO if self.auto else None, until=self.until)
            if loop and hop + met + loop[2] >= min(LOOP_LOAD, (A_LOOP_IN_AUTO if self.auto else A_LOOP) * self.robot["capacity"]):
                worth = loop[0] * (SAME_EXIT if n == self.out else 1.0) * (LIKES_TRENCH if abs(n) == TRENCH else 1.0)
                if best is None or worth > best[0]:
                    best = worth, n, loop
        if best is None:
            self.out = None
            return None
        self.out, path = best[1], best[2][1]
        start = -S.HUB_X + LOOP_START, self.out
        k = min(len(path) - 1, 8)
        to = path[k][:2]
        return {"from": start, "to": to, "face": math.atan2(-(to[1] - start[1]), to[0] - start[0]), "count": best[2][2], "had": hop, "job": job, "on": False, "age": 0, "still": 0,
                "at": (x, z), "way": math.dist((x, z), start), "under": False, "path": None, "begins": True}

    def back_by(self, trip):
        """The same trip, home only by the lanes for that."""
        if self.nearest is not None:
            return (*trip[:2], lambda n: [self.nearest])
        return (*trip[:2], lambda n: self.one_way(trip[2](n), False, 0.0)) if self.auto and self.partners else trip

    def homeward(self, g, x, z, yaw, hop, cap, vel, lanes, foes):
        """With enough on board: where to steer on one line into a lane, from the speed it has, or None: then lane by lane as ever."""
        leg = self.leg
        on_one = bool(leg and leg.get("path") and leg.get("lane") in lanes)
        if STRAIGHT_IN and self.looped and x < -S.HUB_X + LOOP_END + 0.6:
            return None
        if not DRIVES_LOOPS or not -S.HUB_X + (LOOP_END - 0.1 if on_one else MOUTH + 0.5) < x < LOOPS_FROM or self.avoid or self.banned \
                or any((o["x"], o["z"]) not in self.harmless and math.dist((o["x"], o["z"]), (-S.HUB_X + 1.0, n)) < FREE_LANE for o in foes for n in LANES):
            return None
        if leg and leg.get("lane") in lanes and not leg.get("home"):         # the loop it is on leads home as well: only a real detour is cut short
            path = leg["path"]
            i = self.reached(leg, x, z)
            if STRIDE * (len(path) - i) < 1.3 * math.dist((x, z), path[-1][:2]) + 0.3:
                leg["home"] = True
        if not (leg and leg.get("home") and leg["lane"] in lanes):
            falls = tuple(self.robot["label"] in OPEN_TOP and n > 0 for n in self.falling)
            loop = loops(g, x, z, yaw, max(0, cap - hop), CRUISE * self.robot["speed"], self.limit, vel, hop, max(1.0, self.robot["fire"]), lambda n: lanes, RATE * self.robot["intake"],
                         leg.get("lane") if leg else self.heading, falls, fence=self.fence, left=self.left, low=LOW_IN_AUTO if self.auto else None, until=self.until)
            if not loop:
                return None
            # Nearly full it has nothing left to collect: no round through mid-field, only a bend that is hardly longer than the way itself.
            line = [(x, z), *(q[:2] for q in loop[1])]
            if hop >= AS_GOOD_AS_FULL * cap and sum(math.dist(p, q) for p, q in zip(line, line[1:])) > ROUND_HOME * math.dist((x, z), line[-1]) + BENDS_FOR:
                return None
            leg = self.leg = {"from": (x, z), "to": loop[1][-1][:2], "face": yaw, "count": 0, "had": hop, "job": "home", "on": True, "age": 0, "still": 0, "at": (x, z), "way": 0.0,
                              "under": False, "path": loop[1], "lane": loop[3], "home": True}
        path = leg["path"]
        i = self.reached(leg, x, z)
        if self.b:
            leg["still"], leg["at"] = leg["still"] + 1 if math.dist(leg["at"], (x, z)) < 0.04 else 0, (x, z)
        self.heading = leg["lane"]
        if i >= len(path) - 1 or leg["still"] > 4 or math.dist(path[i][:2], (x, z)) > 0.6:
            self.leg = None
            return None
        return self.follow(leg, x + THEN * vel[0], z + THEN * vel[1])

    # --- collecting ----------------------------------------------------------------------------------------------
    def collect(self, g, near_by, x, z, yaw, hop, cap, job, only=None, trip=None, vel=(0.0, 0.0), turret=False, under=False):
        """Where to steer to collect: along the pass it is on, or else a new one."""
        leg, keep, was = self.leg, self.leg.get("lane") if self.leg else None, self.leg
        if leg and max(leg["from"][0], leg["to"][0], *(q[0] for q in (leg.get("path") or [])[leg.get("i", 0):])) > self.limit + (0.0 if leg.get("path") else 0.3):       # an opponent came near: not that far any more
            leg = self.leg = None
        if leg and leg.get("path"):                            # on a bend: to its end, or as far as there is fuel on it
            path = np.asarray(leg["path"])[:, :2]
            i = self.reached(leg, x, z)
            rest = np.hypot(path[i:, None, 0] - g[None, :, 0], path[i:, None, 1] - g[None, :, 1]).min(0) < SWATH + 0.1
            leg["next"] = int((np.hypot(path[i:i + SOON, None, 0] - g[None, :, 0], path[i:i + SOON, None, 1] - g[None, :, 1]).min(0) < SWATH + 0.1).sum())
            # An opponent takes fuel too: with much of what lay on the rest of its loop gone, it looks for a better one.
            gone = False
            if leg.get("lane") and self.b and not leg.get("home"):
                off = np.hypot(path[:, None, 0] - g[None, :, 0], path[:, None, 1] - g[None, :, 1])
                place = off.argmin(0)[off.min(0) < SWATH + 0.1]
                left = np.array([(place >= k).sum() for k in range(len(path))])
                leg.setdefault("lies", left)
                k = min(len(path) - 1, i + 3)
                gone = leg["lies"][k] >= 12 and left[k] < STILL_THERE * leg["lies"][k] and leg["age"] >= AGAIN
            leg["age"] += self.b
            if self.b:
                leg["still"] = leg["still"] + 1 if math.dist(leg["at"], (x, z)) < 0.04 else 0
                leg["at"] = x, z
            ends = 1 if leg.get("lane") else GOES_ON           # a loop goes right up to its lane
            if gone or i >= len(path) - ends or not rest.any() and not (leg.get("lane") and hop >= ENOUGH * cap) or leg["still"] > 4 or math.dist(path[i], (x, z)) > 0.6 or leg["job"] != job or leg["age"] >= (LOOP_AGAIN if leg.get("lane") else AGAIN if rest.sum() < SCRAPS + 2 else 3 * AGAIN) and hop < ENDS_IT * cap:
                if leg["still"] > 4:
                    self.skip += [(float(a), float(b), PAUSE) for a, b in g[rest][:12]]
                # At the end of a loop it is in front of a lane and faces home.
                self.looped = bool(leg.get("lane") and i >= len(path) - ends and hop >= ENOUGH * cap)
                lane, leg, self.leg = leg.get("lane"), None, None
                if self.looped and STRAIGHT_IN:                # straight in, and no new trip for an instant: that jerked it back out
                    self.heading = lane
                    return -S.HUB_X - EXIT, lane
            else:
                return self.follow(leg, x + THEN * vel[0], z + THEN * vel[1])
        if leg:
            (ax, az), (bx, bz) = leg["from"], leg["to"]
            size = max(0.01, math.dist(leg["from"], leg["to"]))
            ux, uz = (bx - ax) / size, (bz - az) / size
            along, across = (x - ax) * ux + (z - az) * uz, (z - az) * ux - (x - ax) * uz
            leg["age"] += self.b
            if not leg["on"] and (math.dist((x, z), leg["from"]) < 0.4 or (abs(across) < 0.25 and -0.5 < along < 0.8 * size)) and not (leg["under"] and (abs(across) > 0.2 or behind_tower(x, z))):
                leg["on"] = True
            missed = not leg["on"] and along > 0.6 * size and abs(across) < 1.0       # carried past it on the bend: plan again from here
            ahead = (g[:, 0] - x) * ux + (g[:, 1] - z) * uz, np.abs((g[:, 1] - az) * ux - (g[:, 0] - ax) * uz)
            rest = int(((ahead[0] > -0.1) & (ahead[0] < size - along + HALF + NOSE) & (ahead[1] < SWATH)).sum()) if leg["on"] else leg["count"]
            if self.b:
                leg["still"] = leg["still"] + 1 if leg["on"] and self.last and math.hypot(*self.last[:2]) > 0.3 and math.dist(leg["at"], (x, z)) < 0.04 else 0
                leg["at"] = x, z
            done = missed or leg["on"] and (along > size - 0.2 or not rest or leg["still"] > 4)
            if done or leg["age"] > 12 * (2 + size + leg["way"]) or leg["job"] != job:
                on = (np.abs((g[:, 1] - az) * ux - (g[:, 0] - ax) * uz) < SWATH) & (np.abs((g[:, 0] - ax) * ux + (g[:, 1] - az) * uz - size / 2) < size / 2 + HALF + NOSE)
                if leg["on"] and hop < cap and leg["job"] == job and on.sum() >= 0.5 * leg["count"]:       # out of reach: leave it for now
                    self.skip += [(float(a), float(b), PAUSE) for a, b in g[on][:12]]
                leg = self.leg = None
        # Under way to where a straight pass begins: from the speed it has by now a bend may do better.
        if leg and not leg.get("path") and not leg["on"] and not leg["under"] and leg["age"] % AGAIN == AGAIN - 1 and math.hypot(*vel) > ROLLING:
            leg = self.leg = None
        if leg and leg.get("begins") and x > -LOOPS_FROM:      # out of the lane: now the loop itself, from the speed it has
            leg = self.leg = None
        rate = RATE * self.robot["intake"]
        if DRIVES_LOOPS and leg is None and trip and only is None and x < -S.HUB_X:
            leg = self.leg = self.outward(g, x, z, cap - hop, trip, rate, job, hop)
        if DRIVES_LOOPS and leg is None and trip and only is None and abs(x) < LOOPS_FROM and self.limit > -1.0:
            falls = tuple(self.robot["label"] in OPEN_TOP and n > 0 for n in self.falling)
            loop = loops(g, x, z, yaw, cap - hop, CRUISE * self.robot["speed"], self.limit, vel, *self.back_by(trip), rate, keep, falls, corral=self.corral, fence=self.fence, left=self.left, low=LOW_IN_AUTO if self.auto else None, until=self.until)
            if loop and hop + loop[2] >= min(LOOP_LOAD, (A_LOOP_IN_AUTO if self.auto else A_LOOP) * cap):
                leg = self.leg = {"from": (x, z), "to": loop[1][-1][:2], "face": yaw, "count": loop[2], "had": hop, "job": job, "on": True, "age": 0, "still": 0,
                                  "at": (x, z), "way": 0.0, "under": False, "path": loop[1], "lane": loop[3]}
        if leg is None:
            found = plan(g, near_by, x, z, yaw, cap - hop, CRUISE * self.robot["speed"], only, self.limit, trip, vel, turret, under, tuple(self.robot["label"] in OPEN_TOP and n > 0 for n in self.falling),
                         FLOW_IN_AUTO if self.auto else None, rate, not self.auto and not self.passing and TRENCH in self.open, self.fence, (was["from"], was["to"]) if was and not was.get("path") else None)
            if found is None and only is not None:
                return x, z                                    # nothing that way: pass standing still
            if found is None:                                  # no way to drive through any of it: leave it for now
                self.skip += [(float(a), float(b), PAUSE) for a, b in g[:20]]
                return None
            start, end, face, count, whole, path = found
            leg = self.leg = {"from": start, "to": end, "face": face, "count": count, "had": hop, "job": job, "on": False, "age": 0, "still": 0, "at": (x, z), "way": math.dist((x, z), start), "under": whole, "path": path}
            if leg["way"] < 0.4 or path:
                leg["on"] = True
        if leg.get("path"):
            return self.follow(leg, x + THEN * vel[0], z + THEN * vel[1])
        if not leg["on"]:                                      # bend into the pass, instead of stopping at its start and turning
            (ax, az), (bx, bz) = leg["from"], leg["to"]
            size, near = max(0.01, math.dist(leg["from"], leg["to"])), math.dist((x, z), leg["from"])
            on = min(0.4 * size, max(0.0, LOOK - near)) if near < LOOK and not leg["under"] else 0.0
            # A pass along an end wall begins in the corner. With the intake against the wall it cannot turn: back off a little, turn, and go on.
            if abs(ax) > S.HALF_X - 0.7 and abs(bx - ax) < 0.2 and near < 1.2 and not leg.get("squared"):
                leg["held"] = leg.get("held", 0) + self.b if math.hypot(*vel) < 0.6 else 0
                leg["swings"] = leg.get("swings") or leg["held"] >= HELD       # it takes up its heading now, and keeps it
                if leg["swings"]:
                    leg["squared"] = abs((yaw - leg["face"] + math.pi) % (2 * math.pi) - math.pi) < SQUARED
                    return ax - math.copysign(SWINGS, ax), az + min(SWINGS, 0.4 * size) * (bz - az) / size
            return ax + on * (bx - ax) / size, az + on * (bz - az) / size
        (ax, az), (bx, bz) = leg["from"], leg["to"]
        size = max(0.01, math.dist(leg["from"], leg["to"]))
        ux, uz = (bx - ax) / size, (bz - az) / size
        t = min(size + 0.4, (x - ax) * ux + (z - az) * uz + 1.0)                          # a point on the line, a metre on
        return ax + t * ux, az + t * uz

    # --- the decision -------------------------------------------------------------------------------------------
    def act(self, view, me):
        self.beat()
        note = self.note = {"by": []}                          # by: what overruled the plan at the controls
        self.robot = self.robot or known(next((r for r in ALL if r["team"] == me["team"]), ALL[0]))
        side = -1.0 if me["alliance"] == "blue" else 1.0
        x, z = -side * me["pos"][0], -side * me["pos"][2]
        real, x = x, min(x, EDGE - 0.02) if self.prop and x < -S.HUB_X else x       # leaning on the bar it still shoots from our zone
        yaw = facing(me) + (math.pi if side > 0 else 0)
        label, self.id = self.robot["label"], me.get("id", 0)
        hop, cap = me["hopperFuel"] or 0, me["hopperCapacity"] or 47
        under = min(abs(x + S.HUB_X), abs(x - S.HUB_X)) < BESIDE and abs(z) > 2.4
        self.open = fits(self.robot, me.get("special"), hop + (0 if under else SPARE))
        self.barred = max(0, self.barred - self.b)
        if self.barred:
            self.open = LANES[:2]
        # A hopper can stop filling well before its size (1678 at 56): nothing comes in though it drives through fuel.
        fed = self.leg and self.leg["on"] and abs(x) < 3.3 and not self.passing and not self.firing and not self.hold and math.hypot(me["vel"][0], me["vel"][2]) > 0.5
        # Balls hop out and in again: only more than it ever had on this trip counts.
        small_ = 0.5 * min(cap, FOLDED.get(label, cap))
        self.dull = 0 if hop > self.peak or hop < small_ else self.dull + self.b * bool(fed)
        self.peak = 0 if hop < small_ else max(self.peak, hop)
        self.tops = None if hop < small_ else min(self.tops or hop, hop) if self.dull > DULL else self.tops
        # Against one that keeps us out: no more than still fits under a trench, or it has only two lanes left to watch.
        slimmer = NETS[label] - SPARE - 1 if (self.siege or self.waited > WAITED) and label in NETS else 999
        full = hop >= min(slimmer, 0.95 * min(cap, me.get("stops") or cap)) or self.tops is not None and hop >= self.tops
        active, clock, phase = view["hubs"][me["alliance"]]["active"], view["clock"] or 0, view["phase"]
        early = not active and phase.startswith("shift") and clock <= EARLY and not self.hold and self.thief_ is None      # holding one: until the shift changes
        # Whatever it can still shoot just after the hub has gone inactive counts as well.
        late = (not active and phase.startswith("shift") and clock > SHIFT - GRACE and hop > 0 and x < EDGE)
        active = active or early or late
        self.done_for = active and not early and not late and self.too_late_home(view, x, z, hop, cap, clock, phase, me["alliance"], side)
        if self.done_for:                                      # as if their shift had begun already
            active, clock, phase = False, clock + SHIFT, phase if phase.startswith("shift") else "shift0"
        mates, foes = [], []
        for r in view.get("robots", ()):
            if r["id"] == me["id"]:
                continue
            kind = known(next((k for k in ALL if k["team"] == r["team"]), self.robot))
            vx, vz = -side * r["vel"][0], -side * r["vel"][2]
            (mates if r["alliance"] == me["alliance"] else foes).append({
                "id": r["id"], "x": -side * r["pos"][0], "z": -side * r["pos"][2], "vx": vx, "vz": vz, "speed": math.hypot(vx, vz), "yaw": facing(r) + (math.pi if side > 0 else 0), "label": kind["label"],
                "hop": r["hopperFuel"] or 0, "cap": r["hopperCapacity"] or 47, "doing": doing(r.get("state")),
                "kind": kind, "left": (r["hopperFuel"] or 0) / max(1.0, kind["fire"]), "threat": kind["fire"] * kind["capacity"] >= THREAT, "turret": kind["turret"], "lanes": fits(kind, r.get("special"), r["hopperFuel"] or 0, doing(r.get("state")) in ("shooting", "aiming", "passing"))})
        against = [(o["x"], o["z"]) for o in foes]
        for o in foes:
            ox, oz, n = self.dozing.get(o["id"], (o["x"], o["z"], 0))
            moves = math.dist((ox, oz), (o["x"], o["z"])) > 0.5 or o["doing"] in ("shooting", "aiming", "passing")
            self.dozing[o["id"]] = (o["x"], o["z"], 0) if moves else (ox, oz, n + self.b)
            if self.b:
                lx, lz, ax, az = self.sways.get(o["id"], (o["vx"], o["vz"], 0.0, 0.0))
                self.sways[o["id"]] = o["vx"], o["vz"], 0.5 * ax + 5.0 * (o["vx"] - lx), 0.5 * az + 5.0 * (o["vz"] - lz)
                # Running along a hub and then back again at once: that was a bait, and it will do so again.
                way_, ago, often = self.baits.get(o["id"], (0, 0, 0))
                runs = math.copysign(1, o["vz"]) if abs(o["vz"]) > COMMITS and min(abs(o["x"] - S.HUB_X), abs(o["x"] + S.HUB_X)) < CLOSE_BY else 0
                self.baits[o["id"]] = (runs, 0, often + (way_ == -runs and ago < TRICKED)) if runs else (way_, ago + 1, often)
        # One that already stands at our exits while we are out for fuel is waiting for that.
        waiting = x > EDGE and view["hubs"][me["alliance"]]["active"] and any(-S.HUB_X - 2.6 < o["x"] < -S.HUB_X + 0.6 and o["doing"] not in ("shooting", "aiming") for o in foes)
        self.waited = min(20, self.waited + self.b) if waiting else max(0, self.waited - self.b)
        self.partners = [(m["x"], m["z"]) for m in mates]
        self.near_out = against
        self.harmless = []
        for o in foes:
            last = self.fills.get(o["id"], [o["hop"]])
            last = self.fills[o["id"]] = (last + [o["hop"]] * self.b)[-10:]
            # Speeding along with us it may still be guarding, so it has to be taking fuel in.
            if o["doing"] in ("shooting", "aiming", "passing") or o["hop"] - last[0] >= FILLING or self.dozing[o["id"]][2] >= ASLEEP:
                self.harmless.append((o["x"], o["z"]))
        self.coming, self.blocked = [], []
        for m in mates:
            near = lambda q: min(LANES, key=lambda n: abs(q - n))
            if m["hop"] >= BRINGS * m["cap"] and -0.6 < m["x"] + S.HUB_X < COMES_IN and m["vx"] < -0.5:
                there = m["z"] + m["vz"] * min(1.5, max(0.0, m["x"] + S.HUB_X - 0.6) / -m["vx"])
                if abs(there - near(there)) < 1.0:
                    self.coming.append(near(there))
            if m["doing"] in ("shooting", "aiming") and m["speed"] < 1.2 and -3.0 < m["x"] + S.HUB_X < 0.5 and abs(m["z"] - near(m["z"])) < 0.95 \
                    and m["left"] > max(0.0, x + S.HUB_X) / (CRUISE * self.robot["speed"]) - 1.0:
                self.blocked.append(near(m["z"]))
        self.second = self.too_many(x, -side * me["vel"][0], mates) if not active and phase.startswith("shift") else False
        self.banned = blockaded(x, z, self.id, mates, foes, phase.startswith("shift") and (not active or clock < SHIFT_OVER)) if phase != "auto" and mates else []
        turn = lambda a, b, i: (round(2 * math.dist((a, b), spot(a, b))), i)
        mine = turn(x, z, self.id)
        place = stand(label, x, z, [(m["x"], m["z"]) for m in mates if turn(m["x"], m["z"], m["id"]) < mine], APART if mine[0] else TOUCHING)

        # --- fuel worth going for: as in driver.py
        p = np.asarray(view["fuel"]["pos"], np.float32).reshape(-1, 3)
        w = np.asarray(view["fuel"]["where"])
        f = floor = -side * p[(w <= 1) & (p[:, 1] < 0.2)][:, [0, 2]]
        self.lying, self.space = floor, max(0, cap - hop)
        # Nets fill up on the last metres as well: what lies in a trench has to fit too.
        if label in NETS and not under:
            self.open = tuple(n for n in self.open if abs(n) != TRENCH or hop + strip(floor, n, x) * (x > -S.HUB_X) <= NETS[label])
        stocking = not active and phase.startswith("shift") and clock > TRIP + cap / FILL
        if not active and phase.startswith("shift") and not stocking and x > EDGE:
            # With time to spare a full hopper is no reason to go home and wait: pass on what can still be replaced.
            # The way home is counted from where the fuel is, or this would look better and better as it drives home.
            back = 1.2 * (max(x, -1.0) - EDGE + 1.5) / (0.75 * self.robot["speed"]) + EARLY + 0.5
            stocking = hop - (cap - REFILL * (clock - back)) > (0 if self.passing else TOP_UP)
            # A turret with a stock at home needs no full hopper for the opening: it shoots from that. So it passes until it has to go.
            # A person did so for 13 seconds of each shift and had 235 balls there, the driver for 5 and had 84.
            if self.robot["turret"] and (floor[:, 0] < EDGE).sum() >= 0.8 * min(TURRET_HOME[2], TURRET_HOME[0] * cap):
                stocking = clock > back + IN_TIME
        stock = f[f[:, 0] > -EDGE]
        pile = int((apart(stock, stock) < 1.5).sum(1).max()) if len(stock) else 0
        toward = np.where(f[:, 0] < 0, 1, -1)
        # up to the walls, except between those of a trench
        f = f[(np.abs(f[:, 1]) < np.where(np.abs(np.abs(f[:, 0]) - S.HUB_X) > 0.6, S.HALF_Z, 3.6))
              & ~((toward * f[:, 0] < TOWER[0]) & (toward * f[:, 0] > (-7.3 if label in UNDER else -99)) & (toward * f[:, 1] > TOWER[1] + 0.3) & (toward * f[:, 1] < TOWER[2] - 0.3))
              & ~((np.abs(f[:, 0]) > FACE + 0.05) & (np.abs(f[:, 0]) < S.HUB_X + 1.1) & (np.abs(f[:, 1]) < 2.9))]
        if len(self.open) < len(LANES):                        # nor fuel under a bar it does not fit under, or just behind it
            # What lies in front of it, between the bump and the wall, it can take: its bumpers stop short of the bar. Left out as well, 20
            # balls or more lay in one of these corners for a fifth of a match, and with 604 nearly all the time.
            f = f[~((np.abs(f[:, 0]) > FACE + 0.05) & (np.abs(f[:, 0]) < S.HUB_X + 1.5) & (np.abs(f[:, 1]) > 2.2))]
        self.skip = [(gx, gz, n - self.b) for gx, gz, n in self.skip if n > self.b]
        for hub, lane in self.banned:                          # no fuel in there either
            f = f[~((np.abs(f[:, 0] - hub) < CLEAR_OF) & (f[:, 1] * math.copysign(1.0, lane) > (BUMP_FLOOR if abs(lane) < TRENCH else TRENCH_FLOOR)[0]) & (f[:, 1] * math.copysign(1.0, lane) < (BUMP_FLOOR if abs(lane) < TRENCH else TRENCH_FLOOR)[1]))]
        for gx, gz, _ in self.skip:
            f = f[np.hypot(f[:, 0] - gx, f[:, 1] - gz) > 0.4]
        for i, team in enumerate((mates + [{"doing": doing(me.get("state")), "x": x}], foes)):
            busy = any(q["doing"] == "shooting" and (q["x"] < EDGE if i == 0 else q["x"] > -EDGE) for q in team)
            self.falling[i] = FALLING if busy else max(0, self.falling[i] - self.b)
        shower = lambda a, b: under_mouth(a, b) and self.falling[int(a > 0)] > 0
        if label in OPEN_TOP and any(self.falling):
            f = f[[not shower(a, b) for a, b in f]] if len(f) else f
            if self.leg and any(shower(*(p + (q - p) * k / 6 for p, q in zip(self.leg["from"], self.leg["to"]))) for k in range(7)):
                self.leg = None
        everything, was, self.limit, self.auto = f, self.limit, 9.0, phase == "auto"
        self.left = clock if active and phase in ("auto", "endgame") else None
        self.corral, self.fence = 0.0, None
        if phase == "auto":
            ux, uz = -side * me["vel"][0], -side * me["vel"][2]
            near = min((math.dist((x + t * ux, z + t * uz), (o["x"] + t * o["vx"], o["z"] + t * o["vz"])) for o in foes for t in LOOKS), default=99.0)
            self.close = near < TOUCHES
            self.limit = min(IN_REACH, ON_LINE + max(0.0, near - ALONE) / 2 - YIELDS * (near < BUMPS), was + 0.05 * self.t)      # back out only slowly
            self.swept = self.swept or hop >= 0.75 * cap
            self.corral = 0.0 if self.swept or mates else CORRAL   # with a partner four robots crowd there: 22 points less in auto (9 matches)
            # Unless one is about to run into it: then it would be pushed over entirely.
            about = min((math.dist((x + t * ux, z + t * uz), (o["x"] + t * o["vx"], o["z"] + t * o["vz"])) for o in foes for t in LOOKS[:3]), default=99.0)
            if (self.corral or clock < BELL + 1) and about > TOUCHES:
                self.limit = max(CUP, self.limit)
            elif mates and not self.swept and about > CUPS_AT:       # the nearer one is, the less far: 5000 was pushed over in a crowd, for 60 points
                self.limit = max(UP_TO_IT + (CUP - UP_TO_IT) * min(1.0, (about - CUPS_AT) / CUPS_ROOM), self.limit)
            elif mates and not self.swept:                     # they come to the line as well: up to it, with the intake over it
                self.limit = max(UP_TO_IT, self.limit)
            f = f[f[:, 0] < self.limit + HALF]                 # the intake reaches past its middle
            if not self.robot["turret"] and label not in AIMS_ITSELF:
                f = f[f[:, 0] > DEPOT]
        if phase == "auto" and mates and self.begins is None:  # each has its own strip of mid-field, in the order in which they stand
            row = sorted([(z, self.id)] + [(m["z"], m["id"]) for m in mates])
            wide, i = 2 * S.HALF_Z / len(row), row.index((z, self.id))
            self.begins, self.share = z, (-S.HALF_Z + i * wide, -S.HALF_Z + (i + 1) * wide)
        if phase == "auto" and self.opens is None:             # decided once, by everybody in the same way
            team = sorted([(self.id, self.robot)] + [(m["id"], m["kind"]) for m in mates], key=lambda q: (q[1]["label"], q[0]))
            first = depot_first([r for _, r in team])
            self.opens = first is not None and team[first][0] == self.id
        if self.opens:
            depot = f[f[:, 0] < DEPOT]
            self.opens = phase == "auto" and clock > OPENING and len(depot) > OPENS_WITH and hop < 0.9 * cap and x < -S.HUB_X
            f = depot if self.opens else f
        self.outings += x > -S.HUB_X + 0.5 and not self.outside_
        self.outside_ = x > (-S.HUB_X - 0.5 if self.outside_ else -S.HUB_X + 0.5)
        self.gone_out = self.gone_out or x > -S.HUB_X or bool(self.opens)
        theirs = f[:, 0] > -EDGE
        # Between turrets the stock is worth more: go in and pass it back out while collecting it.
        reach = max(IN_REACH, self.robot["feeds"] - HOME_FAR)
        # Taken out of their zone a ball counts twice: they do not score it, and we may.
        of_turret = any(o["turret"] for o in foes)
        # A pile whose owner stands at it and shoots from it is defended: nobody gets much of that.
        for o in foes:
            at_it = o["x"] > S.HUB_X and o["doing"] in ("shooting", "aiming") and o["speed"] < 2.0
            self.guarding[o["id"]] = GUARDS_FOR if at_it else max(0, self.guarding.get(o["id"], 0) - self.b)
        kept_ = np.zeros(len(f), bool)
        for o in foes:
            if self.guarding[o["id"]]:
                kept_ |= theirs & (np.hypot(f[:, 0] - o["x"], f[:, 1] - o["z"]) < GUARDS)
        loose_ = f[theirs & ~kept_]
        # It stays for the pile it is on, and for another that is worth it. Scattered balls are not while mid-field has more to pass.
        on_it = self.mound is not None and (np.hypot(loose_[:, 0] - self.mound[0], loose_[:, 1] - self.mound[1]) < MOUND).sum() >= max(SCRAPS, MOUND_LEFT * self.mound[2])
        thickest = int((apart(loose_, loose_) < MOUND).sum(1).max()) if len(loose_) else 0
        mid_ = f[np.abs(f[:, 0]) < S.HUB_X - 0.6]
        middle = int((apart(mid_, mid_) < MOUND).sum(1).max()) if len(mid_) else 0
        worth_it = bool(on_it) or thickest >= min(PILE_STAYS, max(THIN_PILE, middle)) if self.raiding else thickest >= min(PILE_ON, max(2 * THIN_PILE, AND_MORE * middle))
        note["thickest"], note["guarded"], note["middle"] = thickest, int(kept_.sum()), middle
        self.hoard = not self.second and bool(foes) and self.robot["feeds"] - HOME_FAR > -EDGE + 0.5 and worth_it and (self.raiding or len(loose_) >= TO_STEAL)
        steals = reach > -EDGE + 0.5 and bool(foes)            # its passes carry far enough to do so from in there
        enough, scraps = (TURRET_STOCK, TURRET_SCRAPS) if of_turret else (STEAL, STEAL_LEFT)
        nearer = sum(m["x"] > x for m in mates if m["hop"] < 0.75 * m["cap"])
        self.raiding = bool(theirs.any() and not active and phase.startswith("shift") and foes
                            and (steals or self.raiding or (not self.passing and hop < 0.75 * cap))
                            and (clock > GIVE_UP and worth_it and (pile >= scraps or self.hoard) if self.raiding else clock > SET_OUT and thickest // enough > nearer or self.hoard and clock > HOARD_BY and nearer < 1)) and not self.second
        f = f[theirs & ~kept_ if self.raiding else f[:, 0] < (TRENCH_FUEL if phase != "auto" else IN_REACH)]
        # What a partner is about to take, or an opponent has before we are there, is a way for nothing.
        gone = np.zeros(len(f), bool)
        for team, by in zip((mates, foes), THEIRS_BY):
            gone |= taken(f, x, z, CRUISE * self.robot["speed"], team, by)
        note["claimed"] = int(gone.sum())
        if note["claimed"] and len(f) - note["claimed"] >= SCRAPS:
            f = f[~gone]
        gaps = apart(f, f)

        # --- what to do
        ours, at_home = f[:, 0] < EDGE, x < EDGE
        ours_first = phase == "transition" and view.get("firstInactive") not in (None, me["alliance"])
        left = clock - SHIFT + GRACE if late else clock + (GRACE if phase == "transition" or phase.startswith("shift") and phase != "shift4" else 0) + (SHIFT if early or ours_first else 30 if phase == "shift4" else 0)
        home_in = math.dist(place, (x, z)) / (CRUISE * self.robot["speed"]) * (1 if at_home else DETOUR)
        # After auto our hub goes on counting: no hurrying home with half a load, it is worth as much ten seconds later.
        last_call = left + (SPELL if phase == "auto" else 0) < home_in + SETTLE + hop / max(1.0, self.robot["fire"]) + 1
        if phase == "gap" or phase == "transition" and clock > 9.0:      # the bell is no last call: that sent 581 home with 22 balls, and turned it on the spot
            last_call = False
            if self.firing and not at_home and hop < 0.7 * cap:
                self.firing = False
        self.pause = max(0, self.pause - self.b)
        # Counted with the fuel it may not fetch: a cloud is no thinner for reaching beyond the line.
        crowd = (apart(f, everything) < 1.5).sum(1)
        left_here = left + (SPELL if phase == "auto" else 0)
        gain = max(0, hop - self.had)                          # since the last beat
        # Inside already, with one that keeps us out: stay, and shoot everything there is. Getting back in costs more than thin fuel.
        # A robot without a turret only counts what lies close together (heaps): scattered fuel takes it longer than a trip out.
        dense = int((ours if self.robot["turret"] else ours & self.heaps(f, x, z, cap, left_here)).sum()) if active else 0
        # One that only drives past our exits does not shut it in: it has to stay there.
        there = any(abs(o["x"] + S.HUB_X) < 2.8 and o["speed"] < 2.0 and o["doing"] not in ("shooting", "aiming") for o in foes)
        self.shutters = min(20, self.shutters + self.b) if there else max(0, self.shutters - self.b)
        # One that only drives by does not shut it in, a turret neither: 1706 turned back for a few balls whenever an opponent came over the line.
        shutting = self.shutters > (3 if self.siege else 8)
        lying = int(ours.sum())
        ending = phase == "endgame" and left_here < self.last_trip(x, cap, lying)
        # With a turret beside it, one without leaves what lies at home to that. Only at the end of the shift, with no time left for a
        # trip out, does it take of what the turret will not get done.
        helps = [m for m in mates if m["turret"]] if not self.robot["turret"] and active else []
        spares = False
        if helps:
            done = sum(max(0.0, left_here - max(0.0, m["x"] - EDGE) / 3) * min(CLEARS_MOST, CLEARS * m["kind"]["fire"]) - m["hop"] for m in helps)
            # With next to nothing in mid-field there is no better place to be, and with more here than it can shoot the turret does not run dry.
            empty_out = int((~ours).sum()) < (0.8 if self.clearing else 0.5) * cap
            spares = not (lying > done and (left_here < self.last_trip(x, cap) or empty_out))
            if spares:
                dense = lying = self.fetch = 0
        # self.fetch: 1 to go for a dense load, 2 for whatever lies there.
        if active and phase.startswith("shift") and at_home and shutting and lying >= (STAYS if self.siege else 0.5) * 2 * cap and int((crowd * ours).max(initial=0)) >= HOME_PILE * cap:
            self.fetch = 2
        # A whole load lies at home already: shoot that before going out for another.
        elif active and phase != "auto" and at_home and not self.firing and not self.fetch and not self.robot["turret"]:
            self.fetch = 2 if ending and lying >= 0.75 * cap else 1 if dense >= 0.75 * cap else 0
        # Out there it gets next to nothing, whatever lies there (an opponent is at the same fuel), and a load lies at home: go for that.
        out_there = active and phase != "auto" and not at_home and self.leg and not self.lane and not self.passing
        self.yields = (self.yields + [gain] * self.b)[-POOR[0]:] if out_there else []
        if len(self.yields) == POOR[0] and sum(self.yields) < POOR[1] and hop < 0.5 * cap and not self.fetch and lying >= 0.5 * cap:
            self.fetch, self.yields, self.leg = 2 if dense < 0.5 * cap else 1, [], None
        # What it passed over an opponent it now goes in for, and stays until it has a load.
        if self.fetch and (not active or self.firing and at_home or (lying if self.fetch == 2 else dense) < SCRAPS + 4 or hop >= 0.6 * cap):
            self.fetch = 0
        fair = self.cleans(ours, x, hop, cap, left_here, np.hypot(f[:, 0] - x, f[:, 1] - z), phase) if self.robot["turret"] else ours if self.fetch == 2 else ours & self.heaps(f, x, z, cap, left_here)
        # 5460 shoots with its back to the hub, so its intake points at the depot meanwhile: in auto it takes that along.
        takes_depot = phase == "auto" and label in AIMS_ITSELF and self.swept and at_home
        if takes_depot:
            fair = fair | (f[:, 0] < DEPOT)
        if helps:
            fair = np.zeros(len(ours), bool) if spares else ours
        # Two of us at home: what lies nearer to the other is that one's. Both went into the same corner and got caught on each other.
        for m in mates:
            if m["x"] < EDGE and at_home and len(f):
                fair = fair & (np.hypot(f[:, 0] - x, f[:, 1] - z) < np.hypot(f[:, 0] - m["x"], f[:, 1] - m["z"]) + OURS_BY * (2 * self.clearing - 1))
                fair = fair if fair.sum() >= SCRAPS else np.zeros(len(f), bool)
        # Their shift is next: no more trips along the wall for what cannot be shot any more. What it has it shoots, and then it leaves.
        if active and (late or phase in ("shift1", "shift2", "shift3") and left_here < WRAPS_UP):
            far_ = np.hypot(f[:, 0] - x, f[:, 1] - z) / (max(0.4, pace(self.robot)) * self.robot["speed"])
            fair, self.fetch = fair & (far_ < left_here - SHOT_BY), 0
            fair = fair if fair.sum() >= SCRAPS + 4 else np.zeros(len(f), bool)
        # At the very end nothing it would fetch out there gets shot any more: then whatever lies at home.
        clears = active and not full and (self.judge(f, crowd, fair, x, z, hop, cap, left_here) or ending and at_home and fair.sum() >= FEW)
        # On its way to fuel at home it does not change its mind: turning round before the first ball wastes the whole way.
        self.dug = max(0, self.dug + self.b * (hop - self.had)) if self.clearing and at_home and not self.firing else 0 if not self.clearing else self.dug
        if self.clearing and at_home and self.dug < SCRAPS and active and not full and fair.any():
            clears = True
        clears = clears or self.fetch and not full
        # With its last ball gone it leaves: turned back then for thin fuel, 1833 and 971 spent the last 15 seconds picking up crumbs.
        self.leaves = max(0, self.leaves - self.b) if at_home and active else 0
        if self.leaves and not self.clearing and left_here > self.last_trip(x, cap, lying) and (~ours).sum() >= WORTH_LEAVING and dense < cap:
            clears, self.fetch = False, 0
        # One that has to face the hub finishes what it has once it is shooting: stopping halfway means turning twice.
        # Nor does it begin another pass with a good load on board: that is shot first, as soon as the pass it is on has ended.
        loading = self.clearing and self.leg and self.leg["on"] and not self.firing
        if active and at_home and not self.robot["turret"] and not takes_depot and hop > LAST_LOT and (self.firing and self.dry < UNJAM or hop >= A_LOAD * cap and not loading):
            clears, self.fetch = False, 0
        if phase == "auto" and (clock > OFF_FIRST or (~ours).sum() >= 0.5 * cap) and not full and hop < 0.3 * cap and not (FINISHES and (self.robot["turret"] or takes_depot) and self.clearing and self.leg and self.leg["on"]):
            clears = False                                     # the depot does not run away, the fuel in the middle does
        if phase == "auto" and clock < BELL:
            clears = False
        if self.opens:
            clears = True
        if active and not at_home and self.leg and self.leg.get("lane"):
            clears, self.fetch = False, 0                      # it finishes the loop it is on: that leads home anyway
        self.clearing = bool(clears) and not (spares and not self.opens)
        self.barren = max(0, self.barren - self.b)
        # Only on a pass, not on the way to one: that takes longer than WATCH while it shoots, and nothing lies there.
        # But its aim changes: 4946 went from one ball to the next for a whole shift, and was never on a pass for long.
        self.combing = self.combing + self.b if self.clearing and at_home else 0
        digging = self.leg is None or self.leg["on"] or self.combing > 2 * WATCH
        # Nor does an opponent in its way mean that there is nothing: 2481 stood against one for 3 seconds, and left 170 balls behind.
        stopped = any(math.dist((o["x"], o["z"]), (x, z)) < CONTACT + 0.3 for o in foes) and math.hypot(me["vel"][0], me["vel"][2]) < 0.6
        self.stopped = self.stopped + self.b if stopped and at_home else 0
        digging = digging and not stopped
        # While it shoots more goes out than comes in, so nothing shows: 604 gave up on 154 balls like that, and drove out for 60 others.
        hidden = hop > 5 and doing(me.get("state")) == "shooting"
        self.gains = (self.gains + [gain] * self.b * (digging and not hidden))[-WATCH:] if self.clearing and at_home and (self.sweeping or not self.firing) else []
        # Shooting at the same time hides what comes in, so then it counts only once the hopper is empty.
        if len(self.gains) == WATCH and sum(self.gains) < SCRAPS and (hop <= 5 or not self.firing and not self.sweeping):
            self.barren, self.gains = BARREN, []
        self.clearing = self.clearing and not self.barren
        self.fetch = 0 if self.barren else self.fetch            # it found next to nothing: do not turn back for that later on
        # In the other's shift there is nothing to do at home: until it is time to line up, defend, steal, pass or plow.
        gate = min(self.open, key=lambda n: math.dist((x, z), (-S.HUB_X + MOUTH, n)) + 30 * ((-S.HUB_X, n) in self.banned) + 8 * (n in self.avoid) - BALL * min(40, strip(floor, n, FARTHEST)) + (2 * BALL * min(40, laid(floor, n)) if at_home else 0))
        if at_home and self.lane in self.open and self.lane not in self.avoid:
            gate = self.lane
        way_home = (math.dist((x, z), (-S.HUB_X + MOUTH, gate)) + MOUTH + EXIT) / (GOING * self.robot["speed"]) + self.delay
        # From the exit at home it would take as long again to get out: not worth it at the very end.
        waits = not active and phase.startswith("shift") and clock > EARLY + (ON_TIME if self.robot["turret"] else ON_TIME + 0.5) + way_home + (2.0 if at_home else 0.0)
        self.passes_ = int((np.abs(floor[:, 0]) < -EDGE).sum())
        self.at_home_ = int((floor[:, 0] < EDGE).sum())
        guard = self.defend(x, z, hop, cap, clock, phase, mates, [o for o in foes if self.dozing[o["id"]][2] < ASLEEP], len(stock) >= PLENTY, waits and full, int((floor[:, 0] < EDGE).sum()) >= cap, self.hoard) if not active and phase.startswith("shift") else None
        if self.spent[0] != phase:
            self.spent = [phase, 0]
        if guard:                                              # holding one up is worth it; chasing one, or one that shoots, is not for long
            o = next(o for o in foes if o["id"] == self.target)
            held = self.thief_ is not None or (o["ends"] or o["doing"] not in ("shooting", "aiming")) and (
                math.dist((x, z), guard) < 0.8 or o["speed"] < 1.0 and math.dist((x, z), (o["x"], o["z"])) < CONTACT + 0.4)
            held = held or self.ramming and math.dist((x, z), (o["x"], o["z"])) < CONTACT + 0.9        # bumping it is not in vain
            self.spent[1] += self.b * (not held and not self.hold)
            if self.spent[1] > (IN_VAIN_THREAT if o["threat"] else IN_VAIN):
                guard = None
        if guard is None:
            self.target, self.touch, self.off, self.post, self.hold, self.thief_ = None, 0, 0, None, None, None
        else:
            self.raiding = False
        steps = self.lets_through(x, z, mates) if guard else None
        if steps:
            guard, self.hold = steps, None
            note["by"].append("lets a partner through")
        # Kept out with a load while our hub counts: pass it home over the opponent. That takes 3 seconds, the fuel is where it has to
        # be, and an empty robot fits through every lane. One at the exits keeps a full robot out for as long as it likes.
        # Also at their hub, while it is still in their zone: 1114 was kept in there for 16 seconds of our shift with 80 balls.
        gates = S.HUB_X if x > S.HUB_X - 0.3 else -S.HUB_X
        barring = active and self.firing and not at_home and any(abs(o["x"] - gates) < 2.8 and math.dist((o["x"], o["z"]), (x, z)) < 4.5 for o in foes)
        self.shut = 0 if at_home else self.shut + self.b if barring else max(0, self.shut - self.b)
        was_over = self.over
        self.kept_out += self.b * barring
        self.siege = self.siege or self.kept_out > KEPT_OUT        # for the rest of the match: they will do it again
        # Whoever kept it out is not at every lane now: in through the one it gets to well before them, and not passing on out here.
        # At their hub as well: 2481 stood in front of a free bump there with 93 balls and passed them for 6 seconds.
        free = self.over and any(math.dist((x, z), (gates, n)) + (FREE if gates < 0 else FREE_THERE) < min((math.dist((o["x"], o["z"]), (gates, n)) for o in foes), default=99.0)
                                 for n in self.open if (gates, n) not in self.banned)
        if free:
            self.over, self.shut = False, 0
            for n in self.open:
                self.avoid.pop(n, None)
        elif (self.over and x > S.HUB_X or x > S.HUB_X and x < max(IN_REACH, self.robot["feeds"] - HOME_FAR) and self.shut > SHUT_IN and clock > SHUT_LEFT) or PASSES_OVER and (self.over or self.shut > (SHUT_NETS if len(self.open) < len(LANES) else SHUT)):
            self.over, self.shut = active and not at_home and hop > (slimmer if label in NETS else OVER_LEFT) and not self.pause, 0
            if was_over and not self.over and active and hop < 0.4 * cap:
                self.fetch = 2
        # Too deep in there to pass, it comes back with a proper load and gets rid of all of it: 6328 started its pass five times at the
        # edge of its reach, each time went for more fuel instead, and had the same 40 balls on board for 11 seconds.
        was, self.carry = self.carry, bool(steals and not self.robot["turret"] and not active and guard is None and stocking and hop > CARRIED and (x > S.HUB_X and hop >= (CARRY if self.raiding else TURRET_LOT) * cap or self.carry and x > 0))
        if self.carry and not was:
            self.leg = None
        deep = False                                           # from anywhere in there: what counts is that they do not have it
        beyond_ = (self.raiding or steals and self.robot["turret"] and x > S.HUB_X) and not behind_tower(-x, -z)      # and on its way out
        loaded = self.over or guard is None and stocking and not at_home and not self.pause and hop > 0 and not deep and (self.passing or self.plowing or self.carry or hop >= (TURRET_LOT if self.robot["turret"] and reach > 0 else 0.75) * cap or (steals and (self.raiding or self.robot["turret"] and x > S.HUB_X) and x > 0 and hop > (5 if self.robot["turret"] else 0.5 * cap)))
        low = label not in FLAT and min(abs(x + S.HUB_X), abs(x - S.HUB_X)) < LOWER and abs(z) > 2.2      # hood down: a trench
        # Stealing, it passes from 1.5 m behind their hub line: with its hood down there it stood still for 11 seconds beside 270 balls.
        if low and self.raiding and x > S.HUB_X + LOWER_THERE and not (self.lane and abs(self.lane) == TRENCH):
            low = False
        # One without a turret would have to face home for it: first it pushes the fuel together, then it passes while it plows.
        self.passing = loaded and not (self.gather and not self.robot["turret"]) and (beyond_ or self.over and S.HUB_X < x < reach or x < (reach if self.raiding or self.passing else IN_REACH)) and not (low and (self.lane is None or abs(self.lane) == TRENCH or min(abs(x + S.HUB_X), abs(x - S.HUB_X)) < 1.7))
        if self.b or not self.passing:                         # whether balls come out shows only from one beat to the next
            self.stuck = self.stuck + 1 if self.passing and hop >= self.had else 0
        if self.stuck > PATIENCE:
            self.stuck, self.pause, self.passing = 0, PAUSE // 2, False
        aims = SHOOTS_ASIDE.get(label, {"back": math.pi, "front": 0.0}.get(self.robot["shoots"]))
        # Still aiming or spinning up is not being stuck.
        if self.b or not self.firing:
            was, self.dry = self.dry, self.dry + (doing(me.get("state")) != "aiming") if self.firing and hop >= self.had else 0
            # The last balls often do not come out with the hopper folded and the intake in.
            # So its intake goes out and in again: only while it really shoots, not while it spins up, and in for good once balls come, unless it jams again.
            self.flows = self.flows + 1 if self.dry == 0 else 0
            jammed = self.shot and doing(me.get("state")) == "shooting"
            toggles = jammed and self.dry > was and self.dry >= UNJAM and (self.dry - UNJAM) % STROKE == 0
            self.jams = self.jams + (toggles and not self.loose) if self.firing else 0
            self.loose = self.firing and (self.flows < 3 or self.jams > 1) and (not self.loose if toggles else self.loose)
        if self.b:
            # Lined up and far enough away it only spins up: that takes a while, and it has to stand still for it.
            off = aims is not None and not self.robot["turret"] and (math.dist((x, z), (-S.HUB_X, 0)) < TOO_CLOSE or abs((to_hub(x, z) + aims - yaw + math.pi) % (2 * math.pi) - math.pi) > WELL_OFF)
            still = off and self.firing and self.shot and hop >= self.had and math.hypot(me["vel"][0], me["vel"][2]) < 0.3 and doing(me.get("state")) == "aiming" and abs((yaw - self.faced + math.pi) % (2 * math.pi) - math.pi) < 0.04
            self.aimed, self.faced, self.clears = self.aimed + 1 if still else 0, yaw, max(0, self.clears - 1)
            if self.aimed > AIMS_FOR:
                self.aimed, self.clears = 0, GETS_CLEAR
            shooting = self.firing and doing(me.get("state")) == "shooting"
            self.pours = (self.pours + [max(0, self.had - hop)])[-10:] if shooting else []
        self.had = hop if self.b else self.had
        pick = fair if self.clearing else ~ours if stocking or spares or not ours.all() else ours
        g, near_by = f[pick], gaps[pick][:, pick]
        # A partner with a load comes home through a lane: leave it that lane, and the fuel in front of it. In a 2v2 one stood there with
        # a full hopper for 4 seconds, while the other picked up what lay around.
        self.taken = [min(LANES, key=lambda n: abs(m["z"] - n)) for m in mates if active and m["hop"] >= HEAVY * m["cap"] and m["hop"] > hop and -S.HUB_X - 0.5 < m["x"] < -0.8]
        if self.taken and not at_home and len(g):
            clear = np.ones(len(g), bool)
            for n in self.taken:
                clear &= (g[:, 0] > -1.4) | (np.abs(g[:, 1] - n) > 1.0)
            g, near_by = g[clear], near_by[clear][:, clear]
        # The second time in auto: home over the bump it is nearest to, if what lies in front of that fills it up, and no other fuel. The time
        # that saves is enough for the depot. 1706 drove past one with 43 balls and came in over the other 2 seconds later. Without that
        # fuel there it is no use: 6329 chose a bump, went to the other side for more, and had to come all the way back.
        if phase != "auto" or at_home or not self.swept:
            self.nearest = None
        elif not mates and len(g):
            n = self.nearest or math.copysign(BUMP, z)
            before_it = (g[:, 0] > -S.HUB_X + 0.4) & (g[:, 0] < 0.2) & (np.abs(g[:, 1] - n) < IN_FRONT)
            if self.nearest is None and self.outings > 1 and clock < NEAREST_FROM and hop >= NEAREST_LOAD * cap and x < 0.8 and before_it.sum() >= FILLS_IT * (cap - hop):
                self.nearest = n
                if self.leg and self.leg.get("lane") != n:
                    self.leg = None
            if self.nearest and before_it.any():
                g, near_by = g[before_it], near_by[before_it][:, before_it]
        # A turret takes along what lies within its reach while it passes the load, and nothing beyond that.
        stays = self.carry
        if self.carry and self.robot["turret"] and x < reach and reach > S.HUB_X + BESIDE + 0.4 and len(g):
            within = (g[:, 0] > S.HUB_X + 0.8) & (g[:, 0] < reach - 0.1)
            if within.sum() >= SCRAPS:
                g, near_by, stays = g[within], near_by[within][:, within], False
        # Stealing is emptying their zone: always the densest pile, until little of it is left, and then the next one.
        if self.raiding and guard is None and len(g):
            near = apart(g, g) < MOUND
            m = self.mound
            left_ = int((np.hypot(g[:, 0] - m[0], g[:, 1] - m[1]) < MOUND).sum()) if m else 0
            if not m or left_ < max(SCRAPS, MOUND_LEFT * m[2]):
                i = int(near.sum(1).argmax())
                m = self.mound = float(g[i, 0]), float(g[i, 1]), int(near[i].sum())
            of_it = np.hypot(g[:, 0] - m[0], g[:, 1] - m[1]) < MOUND
            g, near_by = g[of_it], near_by[of_it][:, of_it]
        else:
            self.mound = None
        if not active and phase.startswith("shift") and foes and guard is None and len(g) and not self.raiding:
            o = min(foes, key=lambda o: math.dist((o["x"], o["z"]), (x, z)))
            if o["x"] > -S.HUB_X:
                close = np.hypot(g[:, 0] - S.HUB_X + 1.5, g[:, 1] - 0.6 * o["z"]) < LOOSE
                if close.sum() >= LOOSE_LEFT and not close.all():
                    g, near_by = g[close], near_by[close][:, close]
        # What lies in front of the exits last, and around the bell first what lies beyond the line.
        if active and not self.clearing and not self.raiding and len(g) and hop < 0.4 * cap and not last_call and (not TAKES_NEAR or phase in ("transition", "gap") or phase == "auto"):
            deep = g[:, 0] > (min(DEEP_FROM, self.limit - 0.3) if phase in ("transition", "gap") or phase == "auto" and clock < BELL + 1 else AT_EXITS)
            if deep.sum() >= 0.6 * (cap - hop) and not deep.all():
                g, near_by = g[deep], near_by[deep][:, deep]
        # Nor what lies under a partner that stands there and shoots.
        for m in mates:
            if m["speed"] < 0.5 and len(g):
                free = np.hypot(g[:, 0] - m["x"], g[:, 1] - m["z"]) > 0.85
                if free.any() and not free.all():
                    g, near_by = g[free], near_by[free][:, free]
        if phase == "auto" and self.share and not self.clearing and len(g):
            mine_ = (g[:, 1] > self.share[0] - OVERLAPS) & (g[:, 1] < self.share[1] + OVERLAPS)
            self.fence = (self.share[0] + FENCE, self.share[1] - FENCE) if mine_.sum() >= ENOUGH_OF_IT * (cap - hop) else None
            if mine_.sum() >= ENOUGH_OF_IT * (cap - hop) and not mine_.all():
                g, near_by = g[mine_], near_by[mine_][:, mine_]
        slow = tempo(self.robot)
        moving = slow > 0                                      # shoots on the move
        # A robot that shoots on the move goes on collecting at home while it shoots.
        sweep = self.clearing and at_home and hop > 0 and (self.sweeping or (pace(self.robot) > 0 and self.firing))
        # With next to nothing to shoot it drives as if it were not shooting, until it has something again.
        self.saves = bool(sweep and self.robot["turret"] and not last_call and left_here > WRAPS_UP and hop <= (SAVES_TO * cap if self.saves else LAST_LOT + 1))
        cleared = at_home and not self.clearing and hop >= (min(0.3 * cap, max(SHOOTS_REST, DREGS * cap + 2)) if self.robot["turret"] else 0.3 * cap)
        # Nearly full on a bend: that was laid so that it comes round towards home, so finish it instead of reversing.
        rounding = not at_home and self.leg and self.leg.get("path") and hop < GOES_HOME * cap and not full and not last_call
        # It has enough as soon as staying brings in less a second than whole trips do: the last quarter of a load often took 2481
        # as long as all before it. The next bit of its way counts as well, or it would leave just before a pile.
        self.outside = 0 if at_home else self.outside + self.b
        self.looped = self.looped and not at_home
        self.heading = None if at_home else self.leg["lane"] if self.leg and self.leg.get("lane") else self.heading
        self.out = self.out if at_home else None
        self.ahead = self.ahead if at_home else 0
        self.takes = [] if at_home or not self.raced else (self.takes + [gain] * self.b)[-SLOW:]
        pays = hop / (self.outside / 10 + home_in + hop / max(1.0, self.robot["fire"]) + SETTLE + BACK_OUT)       # balls a second, for the whole trip
        ahead_ = 0.0
        if self.leg:
            long = 0.25 * len(self.leg["path"]) if self.leg.get("path") else math.dist(self.leg["from"], self.leg["to"]) + (0 if self.leg["on"] else math.dist((x, z), self.leg["from"]))
            ahead_ = self.leg["count"] / max(0.1 * SLOW, long / (CRUISE * self.robot["speed"]))
        nets = lambda n: n / (1 + n / max(1.0, self.robot["fire"]))                  # each of them has to be shot as well
        enough_ = active and not at_home and hop >= ENOUGH * cap and len(self.takes) == SLOW and max(nets(10 * sum(self.takes) / SLOW), nets(ahead_)) < pays
        note["pays"] = round(pays, 1)
        # The last trip of autonomous or of the match: it fills up as long as it gets all of it shot. 7558 came home with 38 of 59 balls and 8 seconds left.
        over_ = self.left - LEFT_OVER - (home_in + hop / max(1.0, self.robot["fire"]) + SETTLE) if self.left else 0.0
        fills_ = FILLS_UP < over_ < NEXT_TRIP + 1.0
        enough_ = enough_ and not fills_
        if active and not at_home and self.leg and self.raced and hop >= (GOES_WITH_IN_AUTO if self.auto else GOES_WITH) * cap and not enough_ and not last_call:
            leg_, by_ = self.leg, CRUISE * self.robot["speed"]
            rest_ = 1 - leg_.get("i", 0) / max(1, len(leg_["path"])) if leg_.get("path") else 1.0
            real_ = DELIVERS[2 if leg_.get("lane") else 1 if leg_.get("path") else 0] * rest_ * min(leg_["count"], cap - hop)
            # A loop ends at our lane, so only what it takes longer than going there right away counts.
            longer_ = long * rest_ / by_ + (0 if leg_.get("lane") else DETOUR * max(0.0, leg_["to"][0] - EDGE) / by_) - DETOUR * max(0.0, x - EDGE) / by_
            brings_ = real_ / (max(0.3, longer_) + real_ / max(1.0, self.robot["fire"]))
            coming_ = nets(10 * sum(self.takes[-5:]) / len(self.takes[-5:])) if self.takes else 0.0       # in the middle of a pile it stays
            note["brings"] = round(brings_, 1)
            enough_ = max(brings_, coming_) < (MORE_BY_FULL if hop >= 0.5 * cap else MORE_BY) * pays and not fills_
        was_firing = self.firing
        self.firing = active and hop > 0 and not self.over and not (sweep and self.sweeping) and (
            self.firing or enough_ or self.looped or hop >= 0.75 * cap and not rounding or full and (self.tops is not None or self.siege or self.waited > WAITED) or cleared or (last_call and hop > (min(5, 0.2 * cap) if at_home or phase == "endgame" else WORTH_IT * cap)))
        if self.dry > (LAST_FEW if hop <= 0.1 * cap else GIVE_UP_ON) and hop < 0.3 * cap:
            self.firing = False
        # The last few come out one by one: another trip brings more than waiting for them. Not when there is no time for one.
        if (self.firing and at_home and not self.clearing and not last_call and left_here > self.last_trip(x, cap) and hop <= max(6, DREGS * cap)
                and len(self.pours) >= 6 and sum(self.pours[-6:]) < 0.6 * TRICKLE * self.robot["fire"]):
            self.firing = False
        if was_firing and not self.firing and at_home and not self.clearing and hop <= max(6, DREGS * cap):
            self.leaves = LEAVES_FOR
        few = self.firing and at_home and not self.clearing and not last_call and left_here > self.last_trip(x, cap) and phase != "auto" and (~ours).sum() >= WORTH_LEAVING
        if few and hop <= max(FEW, FEW_LEFT * cap):
            self.firing, self.leaves = False, LEAVES_FOR
        self.leaving = bool(few and self.firing and moving and hop <= DRIVES_OFF * self.robot["fire"]) or self.leaving and self.firing and hop <= DRIVES_OFF * self.robot["fire"]
        if self.leaving and x > EDGE - 0.3:                    # out with the rest of them
            self.firing = self.leaving = False
        leaves_ = phase == "auto" and clock < BELL and at_home and hop <= max(3, BELL_LEFT * cap)
        if leaves_:                                            # those few it shoots after the next trip
            self.firing = False
        home = (self.firing and not sweep) or (full and hop >= 1 and not sweep and not stocking and not waits and not self.over)

        # --- the fuel in front of our tower: sideways along it, with the intake towards it
        self.front_rest = max(0, self.front_rest - self.b)
        there_ = floor[(floor[:, 0] > -7.2) & (floor[:, 0] < -5.9) & (np.abs(floor[:, 1] - 0.2) < 1.2)]
        may = active and at_home and phase != "auto" and not self.opens and cap - hop >= 0.5 * AT_FRONT and not spares and not last_call
        if self.front and self.stopped > 5:                    # somebody stands there: the rest of the stock first
            self.front, self.front_rest = None, FRONT_REST
        if self.front:
            m, me_speed = self.front, math.hypot(me["vel"][0], me["vel"][2])
            m["age"] += self.b
            m["on"] = m["on"] or math.dist((x, z), m["from"]) < 0.3 and me_speed < 1.2
            if not may or m["age"] > 45 or m["on"] and (m["to"][1] - z) * (m["to"][1] - m["from"][1]) < 0.15 or any(math.dist((q["x"], q["z"]), (FRONT_AT, max(-1.0, min(1.4, q["z"])))) < 0.7 for q in mates):
                self.front, self.front_rest = None, FRONT_REST
        elif may and len(there_) >= AT_FRONT and not self.front_rest and (self.robot["turret"] or self.clearing) and not (self.leg and self.leg["on"]) \
                and not any(math.dist((q["x"], q["z"]), (FRONT_AT, 0.2)) < min(1.9, math.dist((x, z), (FRONT_AT, 0.2))) for q in mates):
            low, high = max(FRONT_ENDS[0], float(there_[:, 1].min()) - 0.35), min(FRONT_ENDS[1], float(there_[:, 1].max()) + 0.35)
            ends = sorted(((FRONT_AT, low), (FRONT_AT, high)), key=lambda q: math.dist(q, (x, z)))
            self.front = {"from": ends[0], "to": ends[1], "on": False, "age": 0}
        if self.front:
            home = self.firing

        # --- where to stop and shoot: if it can, with a pile right in front of the intake
        self.creep = None
        near_pile = False
        ways = lambda n: math.dist((x, z), (-S.HUB_X - EXIT, n))
        by_exit = min(map(ways, self.open)) < AT_EXIT          # it can leave from here: no going elsewhere for a few balls
        if home and moving and aims is not None and active:
            yard = f[fair]
            good = lambda q: q[0] > -7.4 and abs(q[1]) < SIDE and not beside_tower(*q)
            if not (at_home and math.dist(place, (x, z)) < 0.4):                   # not there yet
                def cost(q):
                    n = ahead(yard, *q, to_hub(*q) + aims)
                    return math.dist(q, (x, z)) - 0.1 * (min(n, 25) if n >= PILE and not by_exit else 0) - 0.4 * (self.stand is not None and math.dist(q, self.stand) < 0.3)
                spots = [(-S.HUB_X - d * math.cos(WIDEST * i / 5), d * math.sin(WIDEST * i / 5)) for i in range(-5, 6) for d in ((NEAR + 0.1,) if label in CLOSE else (NEAR + 0.1, 2.7))]
                spots = [q for q in spots if good(q) and all(math.dist(q, (m["x"], m["z"])) > APART for m in mates)]
                place = self.stand = min(spots + [place], key=cost)
                near_pile = not by_exit and ahead(yard, *place, to_hub(*place) + aims) >= PILE
            way = to_hub(x, z) + aims
            step = x + 0.6 * math.cos(way), z - 0.6 * math.sin(way)
            if at_home and x < -S.HUB_X - 1.2 and (moving or math.dist(place, (x, z)) < 0.6) or self.crept:
                n = ahead(yard, x, z, way)
                if n >= (2 if self.crept else 2 * PILE if by_exit else PILE) and good(step) and step[0] < -S.HUB_X - 1.4 and math.dist(step, (-S.HUB_X, 0)) < CREEP_FAR:
                    self.creep = step
        # It came in where it can shoot from, such as out of a trench: stay there, instead of driving to the middle first.
        if not home or not at_home:
            self.stay = None
        elif not moving and (self.stay or x < -S.HUB_X - EXIT and math.dist((x, z), (-S.HUB_X, 0)) < SHORTER.get(label, FARTHEST_SHOT) - 0.1 and not (at_tower if self.robot["turret"] else beside_tower)(x, z)
                             and label not in CLOSE and all(math.dist((x, z), (m["x"], m["z"])) > TOUCHING for m in mates)):
            place = self.stay = self.stay or (x, z)
        # An opponent comes for the stock: shoot from right in front of it, in its way, and take it in next.
        yard = floor[floor[:, 0] < EDGE - 0.3]
        thief = active and at_home and len(yard) >= THIEF * cap and any(o["hop"] < 0.75 * o["cap"] and (o["x"] < EDGE or o["x"] < 1.5 and o["vx"] < -1.0) for o in foes)
        if not home or not active or label in CLOSE or not (thief or self.nest):
            self.nest = None
        elif self.nest is None and (moving or not self.firing or self.dry > 0 or math.dist(place, (x, z)) > 0.6):
            crowded = (apart(yard, yard) < 1.2).sum(1)
            if not moving:                                     # it cannot shoot on the way, so only what lies close by
                crowded = crowded * (np.hypot(yard[:, 0] - x, yard[:, 1] - z) < NEST_NEAR)
            if crowded.max() >= NEST * cap:
                qx, qz = yard[crowded.argmax()]
                far = max(0.1, math.hypot(qx + S.HUB_X, qz))
                part = min(1.0, max(0.0, far - 0.9) / far, (5.0 if self.robot["turret"] else NESTS) / far)      # short of it, on the hub's side
                nx, nz = -S.HUB_X + part * (qx + S.HUB_X), part * qz
                if -7.4 < nx < EDGE - 0.8 and abs(nz) < SIDE and not (at_tower if self.robot["turret"] else beside_tower)(nx, nz):
                    self.nest = float(nx), float(nz)
        if self.nest:
            place, near_pile = self.nest, True
            if math.dist(place, (x, z)) > 0.6:
                self.creep = None
        # Right beside the tower it cannot turn to the hub, and goes on aiming for ever: straight out to the side first.
        tight = not self.robot["turret"] and beside_tower(x, z)
        if tight and home and not at_tower(x, z):
            place, self.stay, self.nest, self.creep = (x, TOWER[1] - ROOM - 0.3 if z < 0 else TOWER[2] + ROOM + 0.3), None, None, None
        if not home:
            self.stand = self.exit = None
        self.crept = self.creep is not None

        pushes = max(0.0, side * me["vel"][0])                 # how fast it drives towards our side
        # --- plowing: with a load to pass, or nothing better to do, push a strip of fuel home
        # It stops outside: at speed the balls roll on through the trench by themselves. So it need not fit through, whatever it holds.
        self.plowed = max(0, self.plowed - self.b)
        if self.plowing and (active or guard or not stocking or self.plowing in self.avoid or (-S.HUB_X, self.plowing) in self.banned):
            self.plowing = None
        elif self.plowing and self.lined and x + S.HUB_X < OUTSIDE_IT + pushes * pushes / (2 * STOPS_AT) + 0.1 * pushes:
            self.plowing, self.plowed, self.halting = None, PLOWED, True
        if self.plowing is None and not self.plowed and stocking and clock > TRIP + cap / FILL + LAST_PLOW and guard is None and not at_home and OUTSIDE_IT - S.HUB_X < x < S.HUB_X - 0.6 \
                and not self.raiding and (loaded or len(g) == 0 or full):
            told = [self.board[m["id"]][2] for m in mates if m["id"] in self.board] if self.board is not None else []
            theirs_ = told + [n for m in mates for n in LANES[2:] if m["doing"] == "passing" and abs(m["z"] - n) < 1.2 and abs(m["x"]) < S.HUB_X and m["x"] < x]
            can = [n for n in LANES[2:] if n not in self.avoid and (-S.HUB_X, n) not in self.banned and n not in theirs_]
            best = max(can, default=None, key=lambda n: strip(floor, n, FARTHEST) - 2 * abs(z - n))
            if best and strip(floor, best, FARTHEST) >= PLOW:
                self.plowing = best
        if self.gather and (active or guard or stocking or at_home or self.raiding or self.gather["lane"] in self.avoid or hop < 0.6 * cap):
            self.gather = None
        if self.gather:
            m = self.gather
            m["age"] += self.b
            m["on"] = m["on"] or math.dist((x, z), m["from"]) < 0.45
            if m["on"] and abs(z) > abs(m["to"][1]) - 0.2 and z * m["to"][1] > 0 or m["age"] > 35:
                self.gather = None
        # As a job of its own that brought less a second than plowing what lies there already (43 plows: 4 against 6 balls). But at the end of
        # the other's shift it is full, and drives home anyway: then it pushes fuel together first, and takes it along through the trench.
        if waits and not stocking and guard is None and not self.gather and not at_home and not self.raiding and self.b and hop >= FULL_ENOUGH * cap and x > OUTSIDE_IT - S.HUB_X:
            self.gather = self.stroke(floor, x, z, [n for n in LANES[2:] if n not in self.avoid and (-S.HUB_X, n) not in self.banned], clock - EARLY - 0.1)
        if self.gather:
            self.plowing, self.lined = None, False
        behind = None
        if self.plowing is not None:
            far = FARTHEST if TRENCH in self.open else HIGH       # too tall for a trench: not under the bar of theirs either
            row = floor[(np.abs(floor[:, 1] - self.plowing) < STRIP) & (floor[:, 0] > -S.HUB_X + 0.6) & (floor[:, 0] < max(x, far))]
            behind = min(max(x, far), float(row[:, 0].max()) + BEHIND) if len(row) else x
            # Behind it and lined up: from here on straight home. Not from halfway along the strip, just because it is in line there.
            self.lined = abs(z - self.plowing) < 0.35 and (self.lined or x > behind - 0.5)
            if self.lined:
                behind = None
        else:
            self.lined = False

        row = floor[(np.abs(floor[:, 1] - gate) < STRIP) & (floor[:, 0] > -S.HUB_X + 0.6) & (floor[:, 0] < 0.5)]
        lineup = (max(-S.HUB_X + MOUTH, float(row[:, 0].max()) + BEHIND) if len(row) >= PLOW and abs(gate) == TRENCH else -S.HUB_X + MOUTH), gate

        # --- where to go
        self.screen = self.screens(x, z, hop, cap, mates, foes) if mates and phase != "auto" and not guard and not self.raiding else None
        beside = any(m["z"] * z > 0 and abs(m["z"]) > abs(z) + 0.8 for m in mates)
        self.rounds = self.rounds or phase == "auto" and not self.raced and label not in SLOW_IN and (abs(z) > RACES_AT or not beside)       # from a trench, or from a bump with nobody of ours outside it
        self.raced = self.raced or phase != "auto" or not self.rounds or hop >= 0.6 * cap or (abs(z) < (MATE_IN if mates else RACES_IN) if self.rounds else x > min(CUP, self.limit) - RACES_TO) or clock < RACES_FOR or bool(self.opens) or not foes or self.stopped > 3
        races = not self.raced
        shot = at_home and x < -S.HUB_X - SHOOT_IN and (self.robot["turret"] or math.dist((x, z), (-S.HUB_X, 0)) < SHORTER.get(label, FARTHEST_SHOT) + 0.4 * self.shot)
        self.shot = shot and self.firing
        collecting = lining = False
        job = "under the tower"
        through = self.leg if self.leg and self.leg["under"] and self.leg["on"] and behind_tower(x, z) else None
        if through:                                            # under a tower: out at the other side first, whatever comes up
            if self.b:
                through["still"] = through["still"] + 1 if math.dist(through["at"], (x, z)) < 0.04 else 0
                through["at"] = x, z
            self.leg = through if through["still"] <= 4 else None
            collecting = self.leg is not None
            tx, tz = through["from"][0], z + math.copysign(1.0, through["to"][1] - through["from"][1])
        elif guard:
            job = "defend"
            tx, tz = guard
        elif self.front:
            job = "sweep the tower"
            tx, tz = self.front["from"]
            if self.front["on"]:                               # a step on along the line, and back onto it from beside it
                tx, tz = FRONT_AT - 0.35 * -side * me["vel"][0], z + math.copysign(0.7, self.front["to"][1] - tz)
        elif races:
            job = "race to the line"
            lane = min(self.open, key=lambda n: abs(z - n))
            slants = x > -S.HUB_X + 0.9 and (abs(z) > RACES_AT or self.rounds)
            tx, tz = CUP, math.copysign(RACES_AT, z) if slants else z if x > -S.HUB_X + 0.9 else lane
            if slants:                                         # on through that point, not to a stop there
                far_ = 2.0 / max(0.3, math.dist((x, z), (tx, tz)))
                tx, tz = x + far_ * (tx - x), z + far_ * (tz - z)
            vx_ = -side * me["vel"][0]
            on_ = (min(RACES_X, max(0.0, self.limit)) - x - 0.15 * vx_) / RACES_ROUND
            if self.rounds and x > -S.HUB_X + 0.9 and on_ < 0.95:
                back_, in_ = (MATE_BACK, MATE_IN) if mates else (RACES_BACK, RACES_IN)
                on_ = max(-0.6, min(on_, RACES_HOME * (abs(z) - back_) / (back_ - in_) if abs(z) < back_ else 1.0))
                tx, tz = x + 2.0 * on_, z - math.copysign(2.0 * math.sqrt(1 - on_ * on_), z)
        elif self.screen:
            job = "screen"
            tx, tz = self.screen
        elif self.gather:
            job = "gather"
            tx, tz = self.gather["to"] if self.gather["on"] else self.gather["from"]
        elif self.plowing is not None:
            job = "plow"
            tx, tz = (behind, self.plowing) if behind is not None else (-S.HUB_X + OUTSIDE_IT - 0.5, self.plowing)
        elif self.creep:
            job = "creep"
            tx, tz = self.creep
        elif (home and not at_home and
              (round_ := self.homeward(f, x, z, yaw, hop, cap, (-side * me["vel"][0], -side * me["vel"][2]), self.way_in(self.one_way([n for n in self.open if n in (LANES[:2] if self.barred else LANES)], False, z)), foes))):
            job = "loop home"
            tx, tz = round_
            collecting = True
        elif home and moving and not near_pile:                # shoot on the way to the nearest exit
            job = "shoot and leave"
            foes_in = any(o["x"] < -S.HUB_X + FREE_LANE for o in foes)              # with an opponent near its lanes it goes by who stands where
            busy = lambda n: any(math.dist((m["x"], m["z"]), (-S.HUB_X - EXIT, n)) < APART for m in mates)
            outside = lambda n: int(((floor[:, 0] > -S.HUB_X + 0.6) & (floor[:, 0] < -S.HUB_X + 3.2) & (np.abs(floor[:, 1] - n) < 1.0)).sum())
            closed = lambda n: n not in self.open or busy(n) or (-S.HUB_X, n) in self.banned or n in self.avoid
            # One it has chosen it keeps, and the one it is at comes first; with fewer balls left another may have opened.
            # The exit its next trip begins at, planned for the empty robot it will be by then: with its net full 254 does not fit under a
            # trench, so it shot at the bump, and then drove over to the trench after all. Planned again as balls come out of the hub.
            if at_home and active and not foes_in and self.b:
                self.ahead += 1
                # Planned anew with half of it shot, it had turned towards one bump, went to the trench, and left by the other bump.
                if self.out is None or self.ahead % REPLANS == 1 and (hop >= 0.5 * cap or closed(self.out)):
                    empty = fits(self.robot, me.get("special"), 0) if not self.barred else LANES[:2]
                    there_ = f[f[:, 0] > -S.HUB_X + 0.5]
                    if len(there_):
                        self.outward(there_, x, z, cap, (0, max(1.0, self.robot["fire"]), lambda n: empty), RATE * self.robot["intake"], "ahead", 0,
                                     [n for n in empty if not busy(n)], hop / max(1.0, self.robot["fire"]), slow)
            # Beside the exit it chose with its last balls it leaves there: a plan made anew sent it to the trench, and then back to the bump.
            stays = SETTLES and at_home and self.exit is not None and not closed(self.exit) and ways(self.exit) < ALMOST and hop < 0.3 * cap
            if at_home and self.out is not None and not foes_in and not stays:
                self.exit, self.choice = self.out, len(self.open)
            elif not at_home and self.heading is not None and not closed(self.heading):
                self.exit = self.heading                       # in by the lane its line led to: 118 went for the trench from in front of the bump
            elif self.exit is None or closed(self.exit) or not by_exit and ways(self.exit) > ALMOST and len(self.open) > self.choice:
                self.exit = min(self.open, key=lambda n: ways(n) + ONE_WAY * (n not in self.one_way(self.open, True, z)) + 2 * busy(n) + 30 * ((-S.HUB_X, n) in self.banned) + 8 * (n in self.avoid)
                                - (0 if by_exit else OUTSIDE * min(50 if at_home else self.space, outside(n)) + BUMPY / 2 * (abs(n) == TRENCH and not foes)))
            gate, self.choice = self.exit, len(self.open)
            if at_home and active:
                self.exits = gate, EXIT_FOR
            tx, tz = -S.HUB_X - EXIT, gate
            # Farther in while a loaded partner is still out: right behind a lane it stands in its way.
            if at_home and active and hop >= DEEP_LOAD * cap and any(m["hop"] >= BRINGS * m["cap"] and m["x"] > -S.HUB_X for m in mates):
                tx -= SHOOTS_DEEP
        elif waits and (len(g) == 0 or full and not self.passing) and not self.raiding:
            job = "line up"
            lining, (tx, tz) = True, lineup                    # in front of a lane, behind fuel to push along
            if full and clock < GOES_IN and not self.raiding:       # its opening is near: in, to where it will shoot, not standing about outside
                lining, (tx, tz) = False, place if at_home else (-S.HUB_X - EXIT, gate)
            if loaded and low and x < 0:                        # in front of a trench the hood stays down: out to where it can pass
                job, lining, (tx, tz) = "pass", False, (-S.HUB_X + LOWER + 0.4, z)
            # With an opponent still in its zone, rather where that one has to come out: then it is in the way at once.
            there = [o for o in foes if o["x"] > S.HUB_X and not any(math.dist((m["x"], m["z"]), (S.HUB_X - STAND, o["z"])) < math.dist((x, z), (S.HUB_X - STAND, o["z"])) for m in mates)]
            if full and there and x < S.HUB_X and clock > EARLY + ON_TIME + way_home + max(0.0, S.HUB_X - 1.6 - x) / (GOING * self.robot["speed"]) + 1.5:
                job = "wait for them"
                tx, tz = S.HUB_X - STAND - 0.2, max(-LEANS, min(LEANS, LEAN_TO * min(there, key=lambda o: o["x"])["z"]))
        elif self.over and self.passing:                       # not collecting, or it never gets empty: over to the side the other is not on
            job = "pass over"
            o = min(foes, key=lambda o: math.dist((o["x"], o["z"]), (-S.HUB_X, z)), default=None)
            tx, tz = (x, z) if x > S.HUB_X else (-S.HUB_X + LOWER + 0.5, -math.copysign(TRENCH, o["z"] if o else z))
        elif home or len(g) == 0:
            job = "shoot" if home else "wait"
            tx, tz = place
        elif loaded and (not self.passing or stays) and not (self.raiding and low and hop < 0.75 * cap and x > S.HUB_X - LOWER - 0.6):      # on its way in: not back out for a few balls
            job = "pass"
            tx, tz = (reach - 0.4, math.copysign(min(abs(z), 2.0), z)) if self.raiding and x > S.HUB_X + 0.8 and reach > S.HUB_X + BESIDE + 0.4 else (IN_REACH - 1.0, z)          # from inside their zone if it carries home from there
        else:
            # A robot without a turret is turned towards home while it passes, so it collects only what lies the other way.
            facing_home = self.passing and not self.robot["turret"] and aims is not None
            only = math.pi + aims if facing_home else None
            # Behind the tower a turret cannot shoot: with more than a second's worth on board that costs more than a few balls there bring in.
            under = label in UNDER and not (self.robot["turret"] and active and at_home and hop > self.robot["fire"]
                                            and not self.saves and ((g[:, 0] < TOWER[0]) & (g[:, 1] > TOWER[1]) & (g[:, 1] < TOWER[2])).sum() < IN_THERE)
            if self.leg and self.leg["under"] and not self.leg["on"] and not under:
                self.leg = None
            in_there = {q: strip(floor, q, min(x, -1.5)) for q in LANES[2:]} if label in NETS else {}
            # The load for our opening: that trip leads home too, on one line.
            opening = phase.startswith("shift") and not stocking and not self.passing and not self.raiding and clock < OPENS_IN and abs(x) < LOOPS_FROM
            self.until = max(0.0, clock - EARLY) if opening and UNTIL else None
            aim = self.collect(g, near_by, x, z, yaw, hop, min(cap, max(hop, slimmer)), (self.clearing, self.raiding, facing_home), only,
                               (hop, max(1.0, self.robot["fire"]), lambda n: [q for q in (LANES[:2] if self.barred else fits(self.robot, me.get("special"), n)) if q not in self.taken and q not in self.blocked
                                                                              and (abs(q) != TRENCH or label not in NETS or n + in_there[q] <= NETS[label])] or LANES[:2])
                               if (active or opening) and not self.clearing else None,
                               (-side * me["vel"][0], -side * me["vel"][2]), bool(self.robot["turret"] and sweep), under)
            tx, tz = aim or (lineup if waits else place)
            lining = aim is None and waits
            collecting = aim is not None
            job = "collect" if collecting else "line up" if waits else "wait"
        if not collecting:
            self.leg = None
        # A sweep under a tower: along the wall and nothing else, and no shots from in there, because the tower is in their way.
        sweeping = bool(self.leg and self.leg["under"] and self.leg["on"])
        if behind_tower(x, z) or tight or sweeping and not self.robot["turret"]:
            shot = self.shot = False
        # The game slows a robot that shoots. For its last few balls that is not worth it with a way to go to the next fuel.
        if self.saves and collecting:
            shot = self.shot = False
        if self.robot["turret"] and collecting and at_home and hop <= LAST_LOT + 1 and self.leg and not self.leg["on"] and math.dist((x, z), self.leg["from"]) > DASH:
            shot = self.shot = False
        if job == "shoot and leave" and at_home and self.firing:
            tx, tz = round_hub(x, z, tx, tz)
        there = self.creep is not None or math.hypot(tx - x, tz - z) < 0.6

        if phase == "auto" and not races:
            tx = min(tx, self.limit)

        note.update(job=job, goal=(tx, tz), at_home=at_home, active=active, early=early, late=late, full=full, home=home, waits=waits, stocking=stocking, loaded=loaded,
                    last_call=last_call, cleared=cleared, left=left, home_in=home_in, way_home=way_home, gate=gate, shot=shot, sweep=sweep, thief=thief, moving=moving, siege=self.siege,
                    ours=int(ours.sum()), out=int((~ours).sum()), wanted=len(g), pile=pile, stock=len(stock), slimmer=slimmer, fill=hop / max(1, cap))

        # --- how to get there
        self.going, self.flow = (-side * me["vel"][0], -side * me["vel"][2]), None
        # Fuel behind an opponent that stands still: leaning on it for 3 seconds is a foul. Leave that fuel for now.
        block = next((o for o in foes if math.dist((o["x"], o["z"]), (x, z)) < CONTACT + 0.2 and (o["x"] - x) * (tx - x) + (o["z"] - z) * (tz - z) > 0), None)
        # Its own track: the other one stops at a stick below 0.3, and at the end of a pass it goes slower than that.
        if self.b:
            self.track = (self.track + [(x, z)])[-1 - BLOCKED:]
        slowed = len(self.track) > BLOCKED and math.dist(self.track[0], (x, z)) < SLIDES * BLOCKED
        self.leaning = self.leaning + self.b if block and slowed and not guard else max(0, self.leaning - self.b)
        if block and self.leaning > LEAN and collecting:
            self.skip += [(float(a), float(b), PAUSE) for a, b in g[np.hypot(g[:, 0] - block["x"], g[:, 1] - block["z"]) < 1.6][:60]]
            self.leg, self.leaning, self.hist = None, 0, []
            tx, tz = x + 1.5 * (x - block["x"]), z + 1.5 * (z - block["z"])
            note["by"].append("backs off an opponent it leaned on")
        self.avoid = {n: t - self.b for n, t in self.avoid.items() if t > self.b}
        self.exits = (self.exits[0], self.exits[1] - self.b) if self.exits[1] > self.b and self.exits[0] not in self.avoid else (None, 0)
        # Only while it tries to drive: standing still to shoot is not being stuck, nor is going there and back.
        if self.b:
            self.hist = (self.hist + [(x, z)])[-15:] if math.hypot(*self.last[:2]) > 0.3 else []
        self.delay = max(0.0, self.delay - FADES * self.t)
        still = len(self.hist) > 10 and max(math.dist(h, (x, z)) for h in self.hist[-11:]) < 0.2
        line = math.copysign(S.HUB_X, x)
        beside = min(LANES, key=lambda n: abs(z - n))
        # On the bump itself no lane is set any more, but that is where an opponent holds it.
        using = self.lane or (beside if abs(x - line) < BESIDE + 0.5 and abs(z - beside) < 0.6 and (x < line) != (tx < line) else None)
        # Past the hub line but still between the walls of the lane, with an opponent in front of it.
        # Only if it came through: 9496, held up in front of their bump, backed out of it into their zone.
        self.came = x if abs(x - line) > BESIDE + 0.3 or not self.came else self.came
        if using is None and abs(x - line) < BESIDE + 0.3 and abs(z - beside) < 0.6 and abs(tx - line) > abs(x - line) and (self.came < line) != (x < line):
            using = beside
        if using and abs(x - line) < BESIDE and abs(z - beside) < 0.6:
            using = beside                                     # the lane it is really in, whatever it was heading for
        ahead_of = lambda o: (o[0] - x) * (1 if tx > x else -1) > NEARER and (using is None or abs(o[1] - using) < BESIDE_US)
        halted = len(self.hist) > BLOCKED and math.dist(self.hist[-1 - BLOCKED], (x, z)) < 0.35
        self.slipped = max(0, self.slipped - self.b)
        blocker = min((o for o in against if math.dist(o, (x, z)) < CONTACT + 0.25 and ahead_of(o)), key=lambda o: math.dist(o, (x, z)), default=None)
        if self.slip and (guard or not using and abs(x - line) > ACROSS or self.slip[2] <= 0 or (x - line) * self.slip[1] > ACROSS):
            self.slip = None
        nearly = (x - line) * math.copysign(1.0, tx - x) > 0.3 and self.slips < SLIPS_MOST       # over it already: no going back for that
        self.slips = 0 if abs(x - line) > BESIDE + 0.6 else self.slips
        if using and abs(using) < TRENCH and not guard and halted and not self.slip and (nearly or not self.slipped) and self.retreat is None and blocker and abs(x - line) < BESIDE + 0.4 \
                and (nearly or max(abs(abs(blocker[1]) - q) for q in SLIP_Z) > SLIP_ROOM and blocker[1] * using > 0):
            s_ = math.copysign(1.0, using)
            ends_ = SLIP_Z if abs(blocker[1]) > sum(SLIP_Z) / 2 else SLIP_Z[::-1]                    # the roomier side first
            ends_ = ends_[::-1] if nearly and self.slips % 2 else ends_                              # and then the other one
            self.slips += nearly
            self.slip, self.slipped, self.hist = (s_ * ends_[0], math.copysign(1.0, tx - x), SLIPS), SLIPS + SLIPS_AGAIN, []
        elif not self.slip and using and not guard and halted and self.retreat is None and blocker:
            # Pushing a robot that stands still gets nowhere, however hard: back off, and come through another lane at full speed.
            self.avoid = {n: t for n, t in self.avoid.items() if t > AVOID / 2} if len(self.avoid) > 1 else self.avoid
            self.avoid[using] = AVOID
            if abs(x - line) < BESIDE + 0.3 and abs(z - using) < 0.7:
                # Too tall for this trench it can only go back to the side it is on, also when something was behind it.
                self.retreat = line, using, -math.copysign(1.0, tx - x) if using in self.open else math.copysign(1.0, x - line)
            self.delay = min(3 * HOLD, self.delay + HOLD)
            note["by"].append("held up in this lane: takes another one")
            self.lane = self.plowing = self.leg = None
            self.hist = []
        elif still and under and not self.barred and not any(math.dist(m, (x, z)) < CONTACT + 0.25 for m in self.partners):              # stuck at a bar: back out, and over a bump instead
            self.barred, self.lane, self.plowing, self.retreat, self.open = BARRED, None, None, None, LANES[:2]
            note["by"].append("stuck at a trench's bar: only bumps for a while")
        if guard:
            self.retreat = None
        push = floor if tx < x and (full or home) else None    # on the way home, prefer the lane with fuel to push along
        bound = tx                                             # where it wants to end up, whatever it steers at on the way
        # In front of the hub from one post to the next nothing is in the way: the way round it cost half a metre back and a stop in mid-switch.
        self.routed = False
        along_ = guard and not self.ramming and min((abs(q) - S.HUB_X) * (1 if abs(x) > S.HUB_X else -1) for q in (x, tx)) > SLIDES_BY and x * tx > 0 and abs(abs(x) - S.HUB_X) < 2.2
        if along_:
            self.lane = None
        elif collecting and self.leg and self.leg.get("path") and self.leg.get("lane") and -S.HUB_X + LOOP_START - 0.1 < x < S.HUB_X - BESIDE and tx > -S.HUB_X + 0.4 and not self.retreat:
            self.lane = None                                   # its line begins and ends at a lane, and keeps clear of our hub by itself
        elif not (guard and self.pushing):
            tx, tz = self.route(x, z, tx, tz, against, push, floor if stocking and at_home else None)
        if not self.routed:                                    # it goes somewhere else now: nothing left of that cut
            self.cut = None
        if self.slip:                                          # sideways first, and on as soon as there is room
            side_, on_, n_ = self.slip
            self.slip = side_, on_, n_ - self.b
            clear_ = not any(abs(o[1] - z) < 0.95 and (o[0] - x) * on_ > 0 and math.dist(o, (x, z)) < 1.6 for o in against)
            tx, tz = x + (1.6 if clear_ else 0.7) * on_, side_ if not clear_ else z + 0.3 * (side_ - z)
            self.lane = self.flow = None
            note["by"].append("slips past an opponent on the bump")
        if sweeping:
            pass
        elif x < 0:
            tx, tz = round_tower(x, z, tx, tz)
        else:
            tx, tz = (-q for q in round_tower(-x, -z, -tx, -tz))

        # Never into a blockade, and out of it if it is in one: wait beside it, towards the middle.
        for hub, lane in self.banned:
            mid = math.copysign(1.0, x - hub)
            inner = (BUMP_FLOOR if abs(lane) < TRENCH else TRENCH_FLOOR)[0]
            # Does the way there lead through it? A pass across mid-field in front of a hub does.
            through = [(x + q * (tx - x), z + q * (tz - z)) for q in (0.2, 0.4, 0.6, 0.8)]
            if abs(x - hub) < CLEAR_OF and off_floor(z, lane) < 0.1:
                # Out by the shortest way: back, or towards the middle in front of the hub.
                if abs(x - hub) > 1.2 and abs(z) - inner < CLEAR_OF - abs(x - hub) and abs(lane) < TRENCH:
                    tx, tz = x, 0.0
                else:
                    tx, tz = hub + mid * (CLEAR_OF + 0.6), z
                note["by"].append("leaves a lane: it would be a blockade")
                self.lane = self.flow = None
            elif abs(x - hub) < CLEAR_OF + 1.2 and abs(tx - hub) < CLEAR_OF + 0.1 and off_floor(tz, lane) < 0.2:
                tx, tz = hub + mid * (CLEAR_OF + 0.4), lane
                note["by"].append("waits outside a lane: it would be a blockade")
                self.lane = self.flow = None
            elif abs(x - hub) < CLEAR_OF + 1.2 and (tx - hub) * mid > 0 and any(abs(a - hub) < CLEAR_OF and off_floor(b, lane) < 0.1 for a, b in through):
                tx, tz = hub + mid * (CLEAR_OF + 0.4), z if abs(x - hub) < CLEAR_OF + 0.2 else tz
                note["by"].append("drives round a lane: it would be a blockade")

        # A loaded partner comes in by the lane it wants to leave by: beside it until that one is through.
        beside_ = min(LANES, key=lambda n: abs(z - n))
        wants_ = self.lane if self.lane is not None else beside_
        self.gave = self.gave + self.b if self.coming else 0
        self.aside = None
        if x < -S.HUB_X - 0.4 and bound > -S.HUB_X and wants_ in self.coming and self.gave <= WAITS_FOR and x > -S.HUB_X - 4.0 and not (self.firing and at_home):
            step = wants_ + math.copysign(1.35, z - wants_ if abs(z - wants_) > 0.2 else -wants_)
            step = step if abs(step) < 3.45 else wants_ - math.copysign(1.35, wants_)
            tx, tz, self.flow = min(x, -S.HUB_X - 2.2), step, None
            note["by"].append("lets a loaded partner in first")
        elif MAKES_WAY and moving and at_home and shot and self.firing and beside_ in self.coming and abs(z - beside_) < 0.95 and x > -S.HUB_X - 3.2 and self.gave <= WAITS_FOR:
            on_to = self.exit if self.exit is not None and self.exit != beside_ else 0.0          # towards the exit it wants, or the middle
            step = beside_ + math.copysign(1.1, on_to - beside_)
            step = step if abs(step) < 3.45 else beside_ - math.copysign(1.1, beside_)
            tx, tz, self.flow, self.aside = x, step, None, (x, step)
            if slow < 0.4:                                     # so slow while it shoots that it would never be out of the way
                shot = self.shot = False
            note["by"].append("makes way for a loaded partner")

        # Clear of partners, whether they stand or drive.
        slower = 1.0
        if mates and not guard:
            tx, tz, slower = self.keep_clear(x, z, tx, tz, hop, cap, mates)
            if slower < 1.0 or self.swerve:
                self.flow = None
                note["by"].append("goes round a partner" if self.swerve else "lets a partner pass")

        # An opponent in the way in mid-field: round it, at speed. Pushing on against it cost up to three seconds each time.
        busy_ = bool(self.dodging and (self.lane or self.flow))    # dodging at a hub line right now, not some time ago
        # An opponent between it and the middle of the bump, and room beside that one: straight in where it is. 254 pushed against one's side
        # for 3 seconds to get to the middle, with half the bump free ahead of it.
        beside_ = None
        if not (guard or self.slip or self.retreat or self.passing or self.plowing) and SLIP_Z[0] <= abs(z) <= SLIP_Z[1] + 0.05:
            line_ = min((-S.HUB_X, S.HUB_X), key=lambda q: abs(x - q))
            aim_ = note["goal"][0]                              # where it is bound for: the way there backs out when it is this far off the middle
            on_, mid_ = math.copysign(1.0, aim_ - x), math.copysign(BUMP, z)
            if -0.3 < (line_ - x) * on_ < BESIDE + 0.4 and (aim_ - line_) * on_ > 0 and mid_ in self.open and (line_, mid_) not in self.banned \
                    and any(GOES_BY <= (o["z"] - z) * math.copysign(1.0, mid_ - z) < 1.6 and abs(o["x"] - x) < 1.2 for o in foes) \
                    and not any(-0.3 < (o["x"] - x) * on_ < 2.2 and abs(o["z"] - z) < GOES_BY for o in foes):
                beside_ = on_, math.copysign(1.0, mid_ - z)
        past = self.evades(x, z, tx, tz, foes, phase == "auto") if not (beside_ or guard or self.passing or lining or busy_ or self.plowing or self.slip or self.retreat or races or self.escape[0]) else None
        if past:
            if self.evade[3] > OTHER_FUEL and collecting:      # it does not let us through: other fuel
                self.skip += [(float(a), float(b), PAUSE) for a, b in g[np.hypot(g[:, 0] - tx, g[:, 1] - tz) < 1.6][:60]]
                self.leg, self.evade = None, (*self.evade[:3], 0)
                note["by"].append("leaves that fuel: an opponent keeps it from it")
            tx, tz = past
            size = max(0.01, math.dist((tx, tz), (x, z)))
            self.flow = PACE * (tx - x) / size, PACE * (tz - z) / size
            note["by"].append("goes round an opponent")
        elif guard or busy_ or self.plowing:
            self.evade = None

        if label in OPEN_TOP and not guard:                    # go round the fuel that falls out of a hub
            size = max(0.01, math.dist((tx, tz), (x, z)))
            if any(shower(x + q * (tx - x) / size, z + q * (tz - z) / size) for q in (0.0, 0.5, 1.0) if q <= size):
                tz = math.copysign(MOUTH_WIDE + 0.4, z)
                tx = tx if abs(z) > MOUTH_WIDE else x
        elif label in OPEN_TOP and shower(tx, tz) and not any(math.dist((o["x"], o["z"]), (x, z)) < 1.8 for o in foes):
            tz = math.copysign(MOUTH_WIDE + 0.3, z)            # waiting for one to come out: beside it

        # The game slows a robot that aims, so whoever pushes it takes it along: 2481 aimed for 5 seconds like that and then shot 57 balls
        # past the hub. Let go, drive clear of it at full speed to one place, and aim there.
        pusher = min(foes, key=lambda o: math.dist((o["x"], o["z"]), (x, z)), default=None) if active and at_home else None
        pushed = pusher is not None and math.dist((pusher["x"], pusher["z"]), (x, z)) < CONTACT + 0.2
        self.shoved = self.shoved + self.b if pushed and self.firing and shot and hop >= self.had and doing(me.get("state")) == "aiming" else max(0, self.shoved - self.b)
        if self.shoved > SHOVED and not self.clear:
            ox, oz = pusher["x"], pusher["z"]
            spots = [(x + far * math.cos(q * math.pi / 8), z + far * math.sin(q * math.pi / 8)) for q in range(16) for far in (BREAKS, 0.8 * BREAKS, 0.6 * BREAKS)]
            spots = [q for q in spots if -6.6 < q[0] < EDGE - 0.6 and abs(q[1]) < 3.1 and not at_tower(*q) and not behind_tower(*q) and not propped(*q) and not at_tower((x + q[0]) / 2, (z + q[1]) / 2)
                     and (q[0] - x) * (ox - x) + (q[1] - z) * (oz - z) < 0.5 * math.dist(q, (x, z)) * math.dist((ox, oz), (x, z))]
            self.shoved = 0
            if spots:                                          # the farther from the hub's side walls and from whoever pushes, the better
                self.clear = (*max(spots, key=lambda q: math.dist(q, (ox, oz)) - 0.4 * abs(q[1])), DASHES)
        if self.clear:
            tx, tz, left_ = self.clear
            left_ = min(left_, 0) if math.dist((x, z), (tx, tz)) < 0.4 else left_
            if left_ > 0:                                      # on its way there; and then it shoots from there, not from beside the pusher again
                shot = self.shot = False
            else:
                tx, tz = (x, z) if left_ == 0 and math.dist((x, z), (tx, tz)) > 0.4 else (tx, tz)
            self.clear = (tx, tz, left_ - self.b) if left_ > -STAYS_CLEAR and self.firing and active and at_home and self.shoved <= SHOVED else None
            note["by"].append("gets clear of one that pushes")

        # --- the controls
        note["steer"] = tx, tz
        self.tells(x, z, tx, tz)
        dx, dz = tx - x, tz - z
        dist = max(1e-3, math.hypot(dx, dz))
        shoot = (self.firing and shot and (there or moving)) or (sweep and shot)
        k = min(slow if (sweep and shot and at_home and not self.saves) or (shoot and moving) else 1.0, dist / 0.4)          # full speed while passing
        self.parked = (shoot or home and at_home and not active) and not guard and not sweep and not self.creep and dist < (0.6 if self.parked else 0.3)
        if self.front:
            k = min(k, SWEEPS_AT if self.front["on"] else max(0.25, dist / 1.2))
        elif shoot and not sweep and not self.creep and not self.parked and not self.aside:
            # As slowly as it can be there with the last ball: a turret loses the hub twice as often at 1.5 m/s as standing still.
            k = min(k, max(CRAWL, dist / max(0.3, hop / max(1.0, self.robot["fire"])) / SHOOTING_SPEED))
        # Its folded intake hits a trench's bar: out while it shoots the last balls, and no sooner there than that takes.
        self.out_for = 0.0 if self.stow else self.out_for + 0.1 * self.t
        self.unfolds = False
        if label in FOLDS_HIGH:
            wait_, pace_ = FOLDS_HIGH[label], CRUISE * self.robot["speed"]
            to_bar = min(abs(x + S.HUB_X), abs(x - S.HUB_X)) - AT_BAR
            next_ = self.lane if self.lane is not None else gate if job == "shoot and leave" else None
            to_trench = next_ is not None and abs(next_) == TRENCH
            # Where it leaves by may change with the last ball, so for those it is out anyway.
            self.unfolds = hop / max(1.0, self.robot["fire"]) <= (wait_ - max(0.0, to_bar) / pace_ if to_trench else LAST_OUT)
            if to_trench:
                if to_bar > -0.1 and not shoot and (bound > x) == (x < line) and self.out_for < wait_ and abs(z - next_) < 1.0:
                    k = min(k, max(0.0, to_bar) / max(0.1, wait_ - self.out_for) / pace_)
                    note["by"].append("slows down until its intake is out")
        if self.leaving and shoot and job == "shoot and leave" and abs(gate) < TRENCH and abs(z - gate) < 0.5 and x > -S.HUB_X - EXIT - 0.5 and slower == 1.0:
            self.parked, dx, dz, dist, k = False, 1.0, 2 * (gate - z), math.hypot(1.0, 2 * (gate - z)), 1.0
        k *= slower
        if self.parked:                                        # stand still there, instead of correcting to and fro
            k = 0.0
        if self.creep and shoot:
            k = min(k, slow)
        if shoot and not moving and not sweep:                 # close enough: stand still
            k = 0.0
        # Which way to face. On a pass: along it, all the way. Through a lane: straight. Otherwise where it is going.
        # A robot that has to turn to shoot does so on the way home, squarely while it is between the walls of a trench.
        gap = min(abs(x + S.HUB_X), abs(x - S.HUB_X))
        slim = gap < 1.2 and abs(z) > 2.4
        # Diagonal it is wider than a trench, and a corner catches on its wall: turn before it goes in, and go on once it is square.
        nearing = not guard and not shoot and abs(z) > 2.4 and gap < SQUARE and (gap < 1.2 or self.lane is not None and abs(self.lane) == TRENCH and (line - x) * (tx - x) > 0)
        # Out through our trench with the intake ahead: fuel gathers in there and along the wall. Between its walls it is too late to turn.
        # Lining up it steers a little backwards, so what counts is where it wants to end up.
        leads = line < 0 and self.lane is not None and abs(self.lane) == TRENCH and (bound > line and gap > 1.2 or x > line and tx > x)
        posted = guard and not self.ramming and abs(abs(x) - S.HUB_X) < 2.2 and math.dist(guard, (x, z)) < 1.5
        if posted and not self.pushing and not self.off:       # its middle is not the middle of its length: put that in the way
            front, back = ENDS
            if abs(math.sin(yaw)) > 0.7:
                tz += math.copysign((front - back) / 2, math.sin(yaw))
                dx, dz = tx - x, tz - z
                dist = max(1e-3, math.hypot(dx, dz))
        # A turret shoots whichever way it faces. So it turns its intake to the exit while it shoots, not after its last ball: 3 of 4 trips
        # began with a turn on the spot.
        turns_out = self.robot["turret"] and label not in AIMS_ITSELF and shoot and at_home and not sweep and not self.clearing and not slim and not posted and not self.creep and not self.front
        if posted or along_:                                   # on the way to the next post too: turning halves its speed. Broadside, with the intake out: that is its longest side
            face = math.copysign(math.pi / 2, math.sin(yaw)) if label not in BROAD else 0.0 if math.cos(yaw) > 0 else math.pi
        elif self.cut:                                         # square: askew it catches on the corner of the hub
            face = round(yaw / (math.pi / 2)) * math.pi / 2
        elif turns_out:
            face = yaw + outwards(yaw, to_hub(x, z), ARC.get(label))
        elif self.robot["turret"] and shoot and not sweep and not (label in ARC) and not slim:
            # Do not turn at all, unless the hub is where the turret has to turn all the way round.
            behind_it = (to_hub(x, z) + math.pi - yaw + math.pi) % (2 * math.pi) - math.pi
            face = yaw if abs(behind_it) < math.pi - UNWIND else to_hub(x, z) + math.pi
        elif self.leg and not (self.leg.get("home") and aims is not None) and not (self.lane and not self.leg["on"]):
            face, way = self.leg["face"], math.atan2(-dz, dx)
            if not self.leg["on"] and not self.leg.get("swings") and dist > 1.0 and abs((way - face + math.pi) % (2 * math.pi) - math.pi) > 1.0:
                face = way                                     # still on the way there: the intake leads
        elif self.front:
            face = math.pi
        elif home and aims is not None and self.plowing is None:
            px, pz = (tx, tz) if x < EDGE else place
            face = to_hub(px, pz) + aims
            if slim:
                face = round(face / (math.pi / 2)) * math.pi / 2
        elif self.lane or dist < 0.5:
            face = (math.pi if tx < x and not leads else 0.0) if self.lane else yaw
            if self.lane and abs(self.lane) == TRENCH and label not in FOLDED and not leads:      # either end first, whichever is nearer
                face = 0.0 if math.cos(yaw) > 0 else math.pi
        else:
            face = math.atan2(-dz, dx)
        # Past a defender over a bump with its thin side first.
        met_ = label in SLENDER and not guard and not shoot and not sweeping and self.lane is not None and abs(self.lane) < TRENCH and gap < 2.6 \
            and any(math.dist(o, (x, z)) < IN_OUR_WAY and (o[0] - x) * (line - x if gap > 0.3 else tx - x) > 0 for o in against)
        self.thin = STAYS_THIN if met_ else max(0, self.thin - self.b) if self.lane is not None and not shoot and not guard else 0
        if self.thin:
            face = math.copysign(math.pi / 2, math.sin(yaw))
        if nearing and self.plowing is None:
            face = 0.0 if math.cos(yaw) > 0 or leads or races else math.pi
        if races and x < -S.HUB_X + 0.9:                       # started askew, 1833 drove out backwards and pushed the fuel away
            face = 0.0
        arc = ARC.get(label)
        if arc and (shoot or self.passing or home) and not slim and not (nearing and not shoot) and not sweeping:
            behind_it = (to_hub(x, z) if home or shoot else math.pi) + math.pi
            off = (face - behind_it + math.pi) % (2 * math.pi) - math.pi
            face = behind_it + max(-arc, min(arc, off))
        if sweeping:
            # Pressed flat against the wall, with the intake a little towards it: a ball in between holds it off, and then it catches
            # an upright. Not there yet in front of the tower: slowly, until it is.
            face += math.copysign(TILT, x * math.sin(face))
            flush = abs(x) > FLUSH or behind_tower(x, z)
            k = min(k, CAREFUL if label in TIGHT else 1.0 if flush else 0.5)
            dx = math.copysign((0.3 if flush else 0.8) * dist, x)
        err = (face - yaw + math.pi) % (2 * math.pi) - math.pi
        crossed, fast_ = abs(err), math.hypot(*self.going)
        if COMING and abs(err) < 2.5:
            err += 2 * COMING * self.late * self.sent(2, 0.0, 2.0 * self.late)        # what the last two sticks will still turn it
        err = 0.0 if abs(err) < (0.25 if posted else 0.05) else err
        aiming = not turns_out and not arc and ((shoot or self.passing) and not self.robot["turret"] and not (nearing and not shoot) or (shoot and there and not sweep))
        if self.leg and self.leg["on"] and (crossed if fast_ < ROLLING else abs(err)) > 0.8 and not self.passing:     # turn first, or it goes into the fuel with the wrong side
            k = min(k, EASE if (crossed if fast_ < ROLLING else abs(err)) < 1.4 else 0.25)
        crooked = nearing and abs((yaw + math.pi / 2) % math.pi - math.pi / 2) > CROOKED
        if crooked and gap > 1.2:
            k = min(k, max(0.0, gap - HALT) / (SQUARE - HALT) + 0.1)
        out = [k * dx / dist, k * dz / dist, 0.0 if aiming else max(-1, min(1, -1.5 * err)), 1.0,
               float(shoot or self.passing), 0.0, 0.0, 0.0]    # the 0.0 at 6 is Climb: never
        if fast_ > TURNS_FAST and not guard and not shoot and not nearing and not sweeping and not self.thin and not (abs(err) > 0.8 and self.leg and self.leg["on"] and self.leg.get("next", 9) >= 3):
            out[2] = max(-TURNS_BY, min(TURNS_BY, out[2]))
        if turns_out:                                          # no faster than it has to: done when the last ball is out
            most = min(TURNS_OUT[1], max(TURNS_OUT[0], abs(err) / (TURN_A_BEAT * 10 * max(0.3, hop / max(1.0, self.robot["fire"]) - 0.3))))
            out[2] = max(-most, min(most, out[2]))
        if guard and self.ramming and any(math.dist((o["x"], o["z"]), (x, z)) < 2 and o["label"] not in PUSHED for o in foes if o["id"] == self.target):
            out[2] = 1.0                                       # spinning, it knocks them round
        # In only at home: while it shoots without collecting, and to slip out past a defender with nothing on board. Anywhere else it
        # stays out: in mid-field, on defence, and past a defender with a load. Pulled in, the hopper holds less, and the robot is smaller.
        self.stow = bool(shoot and not sweep and not self.creep and not self.front)
        small = bool(hop <= SLIM and not guard and not shoot and abs(z) < 2.4 and -S.HUB_X - 2.0 < x < -S.HUB_X and tx > x
                     and any(math.dist(o, (x, z)) < 2.5 and (o[0] - x) * (tx - x) > 0 for o in against))
        self.stow = (self.stow or small) and x < -S.HUB_X or bool(self.thin)
        # An extended hopper: start shooting, lower it, and only then pull the intake in.
        if label in FOLDED and shoot and (me.get("special") or self.since < LOWERED):
            self.stow = False
        if label in KEEPS_OUT and shoot:                       # in only for a moment, when nothing comes out
            self.stow = bool(self.loose and self.dry)
        elif self.unfolds and shoot or self.loose and shoot or label in CLOGS and me.get("special") and (shoot or self.passing):
            self.stow = False
        if self.lane and abs(self.lane) == TRENCH and self.plowing is None and not shoot and min(abs(x + S.HUB_X), abs(x - S.HUB_X)) < (1.6 if stocking and at_home and laid(floor, self.lane) >= PLOW else READY):
            self.stow = False
        if self.stow:
            out[3] = 0.0

        # --- the special: fold the hopper to shoot what fits, extend it to collect; or swap the intake in use
        self.since += self.b
        clear_of_bar = min(abs(x + S.HUB_X), abs(x - S.HUB_X)) > 1.3 or abs(z) < 2.4
        if self.since > 15:
            swap = label in TWO_SIDED and not aiming and dist > 0.4 and abs(err) > SWAP
            if label in FOLDED:
                fold = shoot and not sweep and hop <= FOLDED[label] and doing(me.get("state")) == "shooting" or small
                # Extended it is bulky, and does not fit through a trench: only once it is nearly full, and there is more to take in.
                fold = fold or not shoot and not guard and hop < FOLDED[label] - 2 * NEARLY
                more = hop >= FOLDED[label] - NEARLY and not shoot and not small and not home and not last_call
                swap = fold if me.get("special") else clear_of_bar and more and (self.clearing if at_home else not self.passing)
            if label in FOLDED and me.get("special") and self.dull > DULL and hop < FOLDED[label] + 5 and not shoot:
                swap, self.dull, self.tops, self.peak = True, 0, None, 0            # it is folded after all: a press got lost
                self.since = -45
                out[7] = 1.0
            elif swap and phase != "gap" and me.get("state") != "DISABLED":         # switched off, the game does not take a press
                out[7], self.since = 1.0, 0

        if phase == "gap" or me.get("state") == "DISABLED":    # switched off: that is not being stuck
            self.hist, self.escape, self.leg, self.held_up = [], (0, 0.0, 0.0, 0.0), None, 0
            self.last, self.sticks = [0.0, 0.0, 0.0], []
        elif self.escape[0] > 0:
            n, ax, az, spin = self.escape
            self.escape = (n - self.b, ax, az, spin)
            out[:3] = ax, az, spin
            note["by"].append("stuck: drives a random way for a moment")
        elif not self.noting and not guard and len(self.hist) == 15 and not shoot and max(math.dist(h, (x, z)) for h in self.hist) < 0.15:
            t = random.uniform(0, 2 * math.pi)
            if len(self.open) < len(LANES) and abs(z) > 1.5:   # never by way of a bar it does not fit under
                t = math.copysign(math.pi / 2, -z)
            if self.banned:                                    # nor through a lane that would make a blockade with a partner's: that cost 30 points
                crosses = lambda t: any(abs(x + q * math.cos(t) - hub) < CLEAR_OF and off_floor(z + q * math.sin(t), lane) < 0.1 for hub, lane in self.banned for q in (0.6, 1.2, 1.8, 2.4))
                t = next((q for q in [t] + [random.uniform(0, 2 * math.pi) for _ in range(30)] if not crosses(q)), 0.0 if x > min(self.banned, key=lambda q: abs(x - q[0]))[0] else math.pi)
            self.tries, self.free = min(4, self.tries + 1), 0
            self.escape, self.hist = (8 * self.tries, math.cos(t), math.sin(t), random.choice((-1.0, 0.0, 1.0))), []
        else:
            self.free += self.b
            if self.free > 30:
                self.tries = 0
        if shoot:
            out[:3] = limit(self.robot, self.last, out[:3], self.t)
        # Coming home with a load: brake against the motion, which stops a robot in half the way that coasting takes.
        vx, vz = -side * me["vel"][0], -side * me["vel"][2]
        fast = math.hypot(vx, vz)
        if posted and not self.pushing and not self.off or lining and not self.lane and dist < 2 and self.escape[0] == 0:      # come to a stop right there, and then keep still
            if dist < 0.25 and fast < 0.4:
                out[0] = out[1] = 0.0
            else:
                most = min(4.0, math.sqrt(2 * (0.9 if guard else 0.5) * BRAKE * max(0.0, dist - 0.1)))
                bx, bz = (most * dx / dist - vx) / STEP, (most * dz / dist - vz) / STEP
                size = max(1.0, math.hypot(bx, bz))
                out[0], out[1] = bx / size, bz / size
        if home and not sweeping and x < -S.HUB_X + 0.4 and self.plowing is None and not guard and not self.lane and self.escape[0] == 0:
            most = math.sqrt(2 * BRAKE * max(0.0, dist - 0.15))
            if shoot:
                most = min(most, slow * SHOOTING_SPEED)
            # In small steps near the end, or it rocks to and fro. While it shoots, the game slows it down itself.
            if fast > max(most + 0.5, 1.5 if shoot else 0.0):
                bx, bz = (most * dx / dist - vx) / STEP, (most * dz / dist - vz) / STEP
                size = max(1.0, math.hypot(bx, bz))
                out[0], out[1] = bx / size, bz / size
        if not self.firing:
            self.shaking = 0
        elif shoot and (self.dry > HOPELESS or self.shaking):     # stuck balls come loose when it drives: away from the hub, and back
            self.shaking = max(1, self.shaking + self.b)       # until it is empty
            gait = min(0.6, max(0.3, slow))                    # no faster than it can aim; 0.35 was enough
            way = -gait if (self.shaking - 1) // 10 % 2 == 0 and x > -7.0 else gait if x < EDGE - 0.6 else 0.0
            gap = max(0.1, math.hypot(x + S.HUB_X, z))
            out[0], out[1] = -way * (x + S.HUB_X) / gap, -way * z / gap
            note["by"].append("drives to and fro to free stuck balls")
        if self.clears and self.firing and at_home:
            gap = max(0.1, math.hypot(x + S.HUB_X, z))
            wx, wz = ((x + S.HUB_X) / gap, z / gap) if gap < TOO_CLOSE else (-5.6 - x, 0.6 * z - z)      # back from the hub, or off the wall
            gap = max(0.1, math.hypot(wx, wz))
            out[0], out[1], out[2], out[4] = 0.8 * wx / gap, 0.8 * wz / gap, max(-1.0, min(1.0, 1.5 * err)), 0.0
            note["by"].append("drives clear: it could not turn far enough to aim")
        # In a corner there is no room to turn with the intake out: 1360 pushed against both walls there for 3 seconds. Out of it, then turn.
        tight = abs(x) > S.HALF_X - IN_CORNER and abs(z) > S.HALF_Z - IN_CORNER and not guard
        self.jam = self.jam + self.b if tight and (self.jam >= JAMMED or fast < 0.3 and abs(err) > 0.5 and math.hypot(out[0], out[1]) > 0.1) else 0
        if self.jam >= JAMMED:
            out[0], out[1] = -0.7 * math.copysign(1.0, x), -0.7 * math.copysign(1.0, z)
            self.hist, self.escape = [], (0, 0.0, 0.0, 0.0)
            note["by"].append("backs out of the corner to turn")
        # A tower: stop before it. Once inside, line up with the wall and leave the way it came in; turning there jams it.
        if in_tower(x, z) and not sweeping:
            n, self.wedged = self.wedged // 12 % 4, self.wedged + self.b
            along = math.pi / 2 if math.sin(yaw) > 0 else -math.pi / 2
            off = (along - yaw + math.pi) % (2 * math.pi) - math.pi
            out[0], out[1] = 0.0, self.beside * (-1.0 if n == 2 else 1.0)      # stuck all the same: with the intake in, then the other way
            out[2] = max(-1.0, min(1.0, -2.5 * off)) if n < 3 else (-1.0 if self.wedged % 12 < 6 else 1.0)
            out[4], self.stow = 0.0, n in (1, 3)
            out[3] = float(not self.stow)
            self.hist, self.escape, self.leg = [], (0, 0.0, 0.0, 0.0), None
            note["by"].append("gets out from inside a tower")
        else:
            self.wedged, self.beside = 0, math.copysign(1.0, z - math.copysign(0.2, -x))
            far = fast / (2 * BRAKE) + 0.1                     # it stops this many times its speed farther on, and a decision late
            if fast > 1.0 and not shoot and not sweeping:
                ex, ez = x + far * vx, z + far * vz
                mine = -1 if x > 0 else 1
                if at_tower(mine * ex, mine * ez) and not at_tower(mine * x, mine * z):
                    out[0], out[1] = -vx / fast, -vz / fast
                    note["by"].append("brakes before a tower")
        if self.leg and self.leg.get("path") and self.leg.get("flow") and collecting and not self.flow and not self.lane and not self.swerve and not shoot and not self.passing and self.escape[0] == 0 \
                and not (block and slowed):
            slower = 1.0 if crossed < 0.8 or fast > ROLLING or self.leg.get("next", 9) < 3 else EASE if crossed < 1.4 else 0.25              # turn first: the intake has to lead
            self.flow = tuple(slower * q for q in self.leg["flow"])
        if self.flow and self.escape[0] == 0 and not guard:    # past an opponent: turn the speed it has, instead of stopping
            if crooked:
                self.flow = self.flow[0] * k, self.flow[1]
            # The game carries out a stick one to two decisions later: correct the speed it will have by then.
            keeps = KEEPS ** self.late
            soon = [keeps * v + (1 - keeps) * PACE * self.sent(i, *(self.late * q for q in ANSWERS)) for i, v in enumerate((vx, vz))] if FORESEES else (vx, vz)
            wx, wz = (self.flow[i] + GRIPS * (self.flow[i] - v) for i, v in enumerate(soon))
            size = math.hypot(wx, wz)
            if size > 0.3:
                k = min(1.0, size / PACE) / size
                out[0], out[1] = wx * k, wz * k
        # Coming to a lane from the side: stop in line with it, instead of sliding past it into the hub or a wall.
        elif self.lane and not self.swerve and self.escape[0] == 0 and not guard and (z + vz * abs(vz) / (2 * BRAKE) - self.lane) * vz > OVERSHOOT * abs(vz) and abs(vz) > 1.0:
            out[0], out[1] = 0.5 * out[0], -math.copysign(1.0, vz)
            note["by"].append("brakes to stop in line with the lane")
        if beside_ and self.escape[0] == 0:
            out[0], out[1] = beside_[0], 0.1 * beside_[1]
            self.hist = []
            note["by"].append("straight in beside an opponent")
        # Along a side wall: lean on it while fuel lies against it ahead.
        ways = 1.0 if out[0] > 0 else -1.0
        if abs(z) > LEANS_FROM and not guard and not self.swerve and not self.escape[0] and abs(out[0]) > max(0.3, abs(out[1])) and abs(math.cos(yaw)) > 0.8 and (abs(x) < LEANS_TO or x * ways < 0 and abs(x) < 2.8):
            if ((floor[:, 1] * math.copysign(1.0, z) > AGAINST_IT) & ((floor[:, 0] - x) * ways > 0.1) & ((floor[:, 0] - x) * ways < 1.4)).sum() >= 2:
                out[1] = math.copysign(LEANS_BY, z)
                note["by"].append("leans on the wall for the fuel there")
        # Stop at the line, not beyond it. Too far over it already, as an opponent came nearer: straight back, before that one is there.
        # The later braking of the race only with nobody close: touching an opponent wholly beyond the line costs 30 points.
        if phase == "auto" and clock > FRESH and not self.swept and not self.close:
            if x + 0.1 * vx + vx * abs(vx) / (2 * STOPS_AT) > max(RACES_OVER, self.limit) and vx > 0:
                out[0] = -1.0
                note["by"].append("brakes at the centre line")
        elif phase == "auto" and (vx > 0 and x + (LAG if self.close else 0.1) * vx + vx * vx / (2 * BRAKE) > self.limit + 0.1 or x > max(self.limit, 0.0) + 0.3):
            out[0] = -1.0
            note["by"].append("brakes at the centre line")
        # Collecting in front of a bar it does not fit under: its bumpers stop short of it.
        if TRENCH not in self.open and abs(x) < S.HUB_X and abs(z) > 2.75 and vx * x > 0 and not guard and self.escape[0] == 0 and abs(x) + 0.1 * abs(vx) + vx * vx / (2 * BRAKE) > FACE - HALF - 0.05:
            out[0] = -math.copysign(min(1.0, 0.3 + abs(vx)), x)
            note["by"].append("brakes in front of the bar")
        if self.halting and vx < -0.6 and 0 < x + S.HUB_X < 3.5 and self.escape[0] == 0:
            out[0], out[1] = 1.0, 0.0
            note["by"].append("lets the fuel roll on through the trench")
        else:
            self.halting = False
        self.prop = self.props(real, z, hop, foes, mates, shoot and active and not self.passing and phase not in ("auto", "gap") and not (self.robot["turret"] and not pushed) or bool(self.prop) and self.firing and active)
        if self.prop:
            in_line = abs(z - self.prop * TRENCH) < 0.3
            px, pz = -S.HUB_X - PROP_X, self.prop * TRENCH
            far = max(0.05, math.dist((real, z), (px, pz)))
            out[0], out[1] = (1.0, max(-1.0, min(1.0, 2.5 * (pz - z)))) if in_line else ((px - real) / far, (pz - z) / far)
            out[4] = float(in_line or far < 0.9)               # aiming slows it down on the way
            self.stow, self.flow, self.lane, self.clear = in_line, None, None, None
            self.hist, self.escape, self.retreat, self.leg = [], (0, 0.0, 0.0, 0.0), None, None
            note["by"].append("leans on the trench's bar while it shoots: nobody pushes it away there")
        # Squeezed against a trench with the hood up it cannot get away: after 3 seconds that is a pin, 15 points for us and 30 more
        # for every 3 seconds after that. Tried in live matches: it counts at home with the opponent behind us, not with one beyond the bar, nor on the way home.
        into = math.copysign(1.0, line - x)
        leans = next((o for o in foes if math.dist((o["x"], o["z"]), (x, z)) < CONTACT and (o["x"] - x) * into < 0.25), None)
        mouth = line < 0 and 0.0 < line - x < 1.5 and abs(z) > 2.7 and (self.hood or into * (tx - x) > 0.5)             # the bar still ahead of it; once up, the hood stays up: it drops the plan to back out
        if leans and mouth and not self.prop and not guard and not shoot and label not in UNSNAGGED and phase not in ("auto", "gap") and (fast < 1.0 or self.hood) and self.snag < SNAG:
            self.snag, self.hood = self.snag + self.b, self.snag >= 2                    # not at the first touch
            if self.hood:
                self.hist, self.escape, self.retreat, self.lane = [], (0, 0.0, 0.0, 0.0), None, None
                off = ((0.0 if math.cos(yaw) > 0 else math.pi) - yaw + math.pi) % (2 * math.pi) - math.pi
                out[:3] = into, max(-1.0, min(1.0, 2.0 * (math.copysign(TRENCH, z) - z))), max(-1.0, min(1.0, -1.5 * off))
                out[4] = 0.0
                note["by"].append("hood up against the trench, to be pinned")
        else:
            self.snag, self.hood = max(0, self.snag - self.b) if not leans else self.snag, False
        note.update(shooting=shoot, face=face, turn_left=err, push=k, posted=bool(posted), speed=fast, sweeping_wall=sweeping, crooked=bool(crooked), flow=self.flow)
        self.last, self.sticks = out[:3], self.sticks[-20:] + [(self.t, out[:3])]
        return out


def stand(label, x, z, mates=(), apart=APART):
    """Where to stop and shoot: as in driver.py, or nearer, just off the bump. Every metre less is one less both ways."""
    p = spot(x, z, mates, apart)
    if label in CLOSE:
        return p
    q = min(((-S.HUB_X - EXIT, side * w) for side in (-1, 1) for w in (1.8, 2.1)), key=lambda q: math.dist(q, (x, z)))
    return q if math.dist(q, (x, z)) < math.dist(p, (x, z)) and all(math.dist(q, m) >= apart for m in mates) else p


def strip(f, lane, x):
    """Balls a robot would push home along this lane, coming from x."""
    if f is None or not len(f) or abs(lane) != TRENCH:         # over a bump most of it stays behind
        return 0
    return int(((np.abs(f[:, 1] - lane) < STRIP) & (f[:, 0] < x) & (f[:, 0] > -S.HUB_X + 0.6)).sum())


def along_trench(f, lane):
    """Balls a robot takes in on its way out through this trench, less those along the wall behind it: it would push them to the opponents.
    They are for the way back, from the middle of the field."""
    row, inside = np.abs(f[:, 1]) * np.sign(f[:, 1] * lane) > WALL_FUEL, (np.abs(f[:, 1] - lane) < HALF + 0.1) & (f[:, 0] > -S.HUB_X - 1.2) & (f[:, 0] < -S.HUB_X + 1.0)
    return int(inside.sum()) - int((row & (f[:, 0] >= -S.HUB_X + 1.0) & (f[:, 0] < 1.0)).sum())


def laid(f, lane):
    """Balls lying at home behind this lane, such as those it has just plowed in."""
    return int(((np.abs(f[:, 1] - lane) < STRIP + 0.2) & (f[:, 0] < -S.HUB_X) & (f[:, 0] > -S.HUB_X - 3)).sum()) if len(f) else 0
