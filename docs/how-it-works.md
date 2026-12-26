# How it works

```
Chrome window on frsim.com
   |  hook.js finds the game's live state
   v
live.py + model.py   state -> observation -> network -> action    (10 times a second)
   |  browser.py puts the action into the game's own input
   v
train.py             three rounds of matches -> rewards -> PPO update -> next round
```

## What it sees

The network always sees the field as the blue alliance; red robots get a view rotated by 180 degrees.

- **Itself (67 numbers):** position, heading, speed, fuel held, direction to the hub, which hubs are active, score difference, clock and match phase; its robot's stats and type (turret or dumper, shooting direction, height, lanes, feeding range, climb level); whether its special is on; what it is doing, its shooter, and how much it has scored and passed; whether its intake is pulled in; what its special does; and what the hand-written driver would do now
- **Every other robot (50 numbers each), teammate or opponent:**
  - *Place:* position on the field, and relative to itself both as seen on the field and in front of or beside it; heading; distance; whether they are touching
  - *Motion:* speed, relative velocity, and how fast it is closing in
  - *Load:* fuel held, how full it is, whether it is full
  - *Action:* shooting, aiming, passing or outtaking, intaking, climbing, idle or disabled; whether its shooter is firing now; flywheel speed
  - *Scoring:* balls scored and passed so far, whether it is in its own scoring zone, distance to its hub, whether its hub is active
  - *Type:* the same stats and type it knows about itself, what its special does and whether it is on
- **Fuel on the floor:** two 32x16 maps, one of the whole field and one close-up in front of and around the robot

Other robots go through an attention layer, so one model handles any number of them.

## What it does

Three axes (forward, right, turn) from -1 to 1, and seven buttons: intake, score, outtake, climb, robot special, still and stow. The special is a toggle: each new press switches it. What it does depends on the robot. Measured in live matches (`robots.py`):

| Robot | Special |
|---|---|
| 1678, 498, 5460, 5940 | Extends the hopper: from 55, 42, 48 and 58 balls to 85, 75, 75 and 70. The game always reports one size, so the AI is given these instead. In live matches the extended hoppers stopped filling at 77, 67 and 69, so the AI treats them as full there |
| 5000 (and 2910 V1, which the AI only meets as somebody else's robot) | Swaps the intake in use from the left side to the right. "Heading" and the close-up fuel map follow that intake |
| 1323 | Raises a panel that blocks shots. It folds while the intake is down, so a press also lets go of Intake for three seconds |

The driver keeps an extendable hopper extended and picks the side to use. When to raise the blocker is left to training. For other robots the special does nothing the AI knows of. Opponents' specials are read from their moving parts, or for a hopper from how much it holds.

**Stow** is the game's "Intake in" key: the intake goes in, pushing the fuel in front of it into the robot, and stays in until Intake is pressed. Because the AI holds Intake nearly all the time, each press keeps the intake in for at least a second. Replay files do not show this key, so the AI finds out by trying it now and then.

**Still** lets go of all three axes. While training, the axes are shaken a little to try things out, so without this button a robot could never stand still to shoot. In recordings it counts as pressed when nobody touched the axes.

## What it is rewarded for

`reward()` in `frs_ai/train.py`, for each decision, in points:

- **+1** for each point its alliance scores
- **-1** for each point the opponents score. This is zero-sum: only the lead matters, and preventing a point is worth making one
- **Moving fuel to better places**, see below
- **Up to -1.3** for moving while shooting, see below

At the end of a finished room match there is also a **win bonus**: plus a fifth of the robot's usual score for a win, minus the same for a loss, nothing for a tie. Solo matches have none, as there is nobody to beat. It counts for less the further away the end is; early on, the lead does the work.

### Fuel in better places

Each ball has a worth, and the AI is paid when the total goes up and charged when it goes down (`worth()` and `shaped()` in `train.py`):

| Where the ball is | Worth, in points |
|---|---|
| In a robot of its alliance | 0.15 |
| On the floor of its own zone | 0.10 |
| Anywhere else | 0 |

So plowing a ball home earns 0.10 at once and passing it home costs only 0.05, instead of paying off much later when it is scored. That makes it worth stocking up while the hub is inactive. Nothing here can be farmed: moving a ball back takes the pay away, and the end of the match takes back what is left, so over a whole match it adds up to the same for every way of playing. Only points win.

### Moving while shooting

Each decision with the score button held, in its own zone and with fuel, costs `weight x (speed + roughness)` (`unsteady()` in `train.py`):

- **Speed:** up to 1 point, in proportion to the robot's top speed.
- **Roughness:** up to 0.3 points, for how suddenly the movement changed since the last decision (full at 1 m/s). Speeding up, swerving and shaking count. Braking does not, so stopping to shoot is never punished.
- **Weight:** 1 for a robot rated 0% at shooting on the move, falling to 0.1 for a perfect one, so even the best pay a little.

Standing still is always free.

### Planning ahead

A reward 46 seconds away counts half as much as one now (`GAMMA`), so an inactive shift is judged by what the next active one brings. `LAM` sets how far back a surprise is credited directly.

There is no penalty per step. Matches have a fixed length, so it would take the same amount from every match and teach nothing.

### Every robot counts equally

Some robots usually score ten times as much as others. Rewards are divided by the robot's own usual score (a running average, kept in the model file), so a good match with a weak robot teaches as much as a good match with a strong one. Robots with little history lean on the average of the others.

## How it trains

1. **The driver suggests.** At every decision a hand-written driver (`driver.py`) works out what it would do. The network sees that and adds its own output to it. A new model adds nothing, so it starts out playing like the driver. While its hub is active, the driver estimates the balls a second it would score by clearing its own zone and by fetching a load from the densest pile outside, and does the better one. The estimate uses the robot's fire rate, intake, speed, hopper room and shoot-on-the-move rating, and the time left. At home it can also shoot while it collects, and the lower a robot's shoot-on-the-move rating, the slower it drives while doing so; if collecting first and then stopping to shoot is quicker, it does that. Robots rated under about 17% always stop. While the hub is inactive it passes fuel home as a stock, and keeps the last load to shoot. If a tight pile of at least 80 balls (within 3 by 3 metres) then lies in the opponents' zone, one robot for every 80 goes to take a load of it, because opponents score mostly from such a stock. It goes for the tightest part, leaves the scattered rest, and passes the load home from mid-field. To stop and shoot it takes the nearest spot 2.1 to 3 m from the hub and up to 50 degrees round to its side, keeping clear of teammates who are there first. It starts two seconds before its hub opens, because the balls are that long in the air. It extends extendable hoppers at once, and robots with two intakes use the one nearer to facing the fuel.
2. **The network learns when to do better.** While training, the actions vary a little around what the model intends (the sticks only a quarter as much while the driver shoots, because turrets lose their aim otherwise), and PPO strengthens the variations that turned out well. A pull back towards the driver, halved every 100 updates, keeps chance from leading the model astray early on. The first two updates of a new model only teach it to predict rewards; how it plays does not change yet.
3. **Three rounds per update.** `both` alternates between three solo rounds and three private-room rounds. Updates used to follow every round, and tested on matches they had not learned from, they brought no gain: one round holds too few independent matches to tell good decisions from lucky ones.

Before this, models learned to copy the driver from recordings and then trained without it. In matches they had not seen they drove in roughly the driver's direction only about half the time, and after 135 updates scored less than half as much.

Each model goes through every robot in the pool in a random order before any comes back, so all get equal practice. The order is saved with the model, so restarting does not disturb it. Room matches take one turn each. In room matches between bots everyone drives the same robot (a mirror), so results reflect driving and not the robot. Room rounds go through 1v1, 2v1, 2v2, 3v2 and 3v3 in turn, as far as there are windows, so the uneven ones are intended: the model has to cope with any number of robots.

Every window plays in every round. In a room round the windows left over play another room match, and a single one plays a solo match: with six windows 1v1 + 2v2, 2v1 + 2v1, 2v2 + 1v1, 3v2 + solo, or 3v3. That solo match is played by the solo model and counts in its next update (with `--mode unified` the unified model plays it). If a room does not open, its windows play solo instead.

One round takes about 3 minutes, because matches run in real time. Expect improvement over hours and days, not minutes.


## The advanced driver

`--model advanced` plays `advanced.py`, a second hand-written driver. **Training does not use it**: the models build on `driver.py`, and should find these behaviours by themselves. A test checks that nothing in training refers to it. It plans like `driver.py`, and differs in this:

- **Home or out:** while its hub is active it compares the extra balls for each extra second: clearing its own zone against a trip to mid-field, with the way there and back. At home with a load to shoot, what it holds counts for neither; once it is shooting, collecting more at home costs a dumper a second stop. With an empty hopper whole trips are compared, up to the last shot: stopping to shoot takes a dumper as long for a few balls as for a full load, so it leaves a small pile such as the depot for a full hopper from mid-field. Driving from one small pile to the next counts too, and it makes no trip for less than about an eighth of a load. Balls that would only be shot after the hub has closed count for half. It does not go home from mid-field with less than 30% of a load as the hub closes, except at the end of the match. If clearing up brings in fewer than 6 balls in 3 seconds, it shoots what it has and goes out. With a whole load lying at home, a robot without a turret shoots that before it goes out again, and it does not stop halfway through a volley to collect.
- **Poor mid-field:** fewer than 14 balls in 4 seconds out there, because an opponent is at the same fuel: then it goes for a load that lies at home, if there is one it may take.
- **Planned loops:** it plans a whole trip as one line through the fuel and into a lane home (`loops`), and drives it without a stop. An earlier version of this lost to straight passes; since it keeps clear of the hub while it shoots (`round_hub`: nearer than 1.75 m robots hardly get a shot off), it is part of a version that scores 58±14 more than the one before in 20 solo pairs. `DRIVES_LOOPS` turns it off.
- **Collecting:** in straight passes of up to 3.5 m through the densest fuel, instead of steering at one ball after another. It picks the pass with the most balls for its time, turns before it starts and keeps its heading, so that the intake leads. Fuel against a wall, at home and in mid-field, it takes by driving along the wall, into the corner. Passes keep off the tower. Every pass costs 1.2 seconds in the comparison, so it does not turn aside for a handful. On a trip the way home from the end of the pass counts as well, by the lanes a loaded robot fits through, and so does the time it takes to turn back at speed; it bends into a pass instead of stopping at its start. Robots brake at 9.5 metres a second squared but speed up at only 2.4 (measured in 31 matches), so the time of a pass is worked out from how fast it moves now and what a corner costs. Bends (`curves`) compete with the straight passes and usually win once it is moving: ways of one or two arcs that start in the direction it already goes, worked out with the speed it can keep in each arc. It drives them without stopping, looks for a better one every 0.6 seconds, and also takes the way into a lane as an arc. A turn it has begun but the game has not carried out yet is counted, because the game answers about two decisions late, and so does the speed it will have by then. In auto a bend has to be better by 2 seconds and the way into a lane is not an arc, because there the fuel lies in straight rows. If its intake is held in a corner so that it cannot turn, it backs off a little first.
- **Braking:** coming home with a load it steers against its motion, which stops a robot in about half the way that coasting takes, so that it is slow or stopped when it starts to shoot.
- **Shooting:** the intake goes in while it shoots without collecting, except on 3006 (`KEEPS_OUT`): with it in, two of three of its shots missed. An extendable hopper (1678, 498, 5460, 5940) goes out only while collecting, once no more than 14 more balls fit in without: extended it is bulky and does not fit through a trench. With it out it starts shooting, then lowers the hopper once the load fits, and then pulls the intake in. Robots without a turret turn to the hub on the way home. It shoots from 0.8 m past the hub line, just off the bump, instead of driving farther in; robots that hit only from close up still go to their spot. The sticks ease in, for driving and for turning; the worse the robot's shoot-on-the-move rating, the more gently. Braking is not limited. It goes on shooting for 2 seconds after its hub went inactive. If it is shooting and nothing comes out for 0.8 seconds, it moves its intake out and in again, 1.2 seconds each, because the parts take that long to follow. Only after 4.5 seconds does it drive to and fro. The last few balls that do not come out it leaves. Whenever it does not shoot, plow or squeeze past a defender, the intake stays out. It pulls the intake in only in its own zone. In mid-field, on defence and past a defender it stays out: pulled in, the hopper holds less and the robot is smaller. When 15% of a load or less is left and comes out at less than 40% of its rate, it leaves with the rest, unless there is no time for another trip.
- **Shoots at once:** a load comes before the way to an exit. Robots without a turret shoot from anywhere in their zone, such as the end of a pass along the back wall: seven of eight hit as well from beyond 3.8 m as from nearby (254 only 70%, so it drives closer first: `SHORTER`). Only right beside the tower they have no room to turn to the hub, and get clear of it first. One that has to stand still to shoot does not cross its zone to shoot beside its stock either, when a thief comes: only if that lies within 2.5 m. A robot within 1 m of an exit stays there while it shoots, and none changes to another exit on the way.
- **Shooting on the move:** it drives towards the exit its next trip begins at while it shoots, unless there is fuel in its own zone worth collecting. It chooses that exit by the best loop behind it (`outward`), for the empty robot it will be by then, and again every half a second as balls come out of the hub; going to another exit counts with the time that costs. With an opponent near its exits it takes the nearest free one. A dumper that is not at an exit yet looks for a place with a pile right in front of its intake, and drives into that while it shoots. How fast a dumper may go was measured (`SAFE`): the farthest it can push the stick and still hit about 90%. The game's shoot-on-the-move rating does not tell: 7558 and 7769 (20%) hit at full stick, 254 (7%) nearly at half, 2481 only at 0.15, and 2910 V2 has to stand still. 9496 hits less than that at any speed, so it shoots from close up. A trench is as good an exit as a bump, and a pile right outside one counts in its favour. A robot that comes home through a trench shoots right there, instead of driving to the middle first. Turrets go by their rating, but only as fast as it takes to be at the exit with the last ball: in 30 matches a turret lost the hub 1.5 times a second standing still and 2.8 times at 1 to 2 m/s. Once there it stands still, and does not turn either, unless the hub is nearly straight ahead, where a turret has to turn all the way round.
- **Shooters with limits:** 971 reaches 90 degrees to either side of straight behind it, 118 about 115, 604 about 140, and 5460 only 18, so it is played as a dumper (`ARC`). The game does not turn these to the hub; the driver keeps it within their reach.
- **1678 and 5940:** with the hopper extended nothing comes out while the intake is in, so it leaves the intake out until the hopper is folded.
- **Passing:** always at full speed. With time to spare before its hub opens, it passes on as much of a full load as it can replace, instead of waiting at home.
- **Plowing:** while its hub is inactive and it has a load to pass, it looks for a trench (over a bump most of the fuel stays behind) with at least 8 balls in line with it, gets behind them and pushes them at full speed with the intake out. It lets go and brakes in front of the trench: the balls roll on through it by themselves. So robots that do not fit through can do it as well. On the way home with a full hopper it prefers the lane with more fuel to push. At home it keeps the intake in until its hub opens, so as not to eat the stock.
- **Bump or trench:** a trench takes half a second less than a bump (measured in 270 crossings). With no opponent near a hub line a bump therefore counts as 1.2 m farther, and each ball in or behind the trench along the wall as 12 cm nearer. It goes out through a trench with the intake ahead, to take those in, and turns for that before it drives in. With an opponent there, the lane that is free counts.
- **Trenches:** it puts the intake out well before a trench, because 9785 got stuck at the bar without. If a robot does get stuck there, it backs out and uses the bumps for the next 6 seconds. Some robots do not fit under the bar and take the bumps: tall ones, 604 and 4946, whose cards do not say so, those three while extended, and 19 whose nets bulge when full (`NETS` holds the most balls each got through with, measured in live matches). Shooting and passing raise the hood, on all robots but 9785 and 9496, so it stops 2 m before a trench or takes a bump. It turns square before it goes in: diagonally a corner catches on the wall. Robots whose nets overfill count the fuel lying in the trench as well.
- **Stealing:** robots whose passes carry far enough pass from inside the opponents' zone, and go on collecting there while they do. One without a turret has to face home for that, so it collects only what lies the other way. It goes in for 55 balls that lie together, or 40 with a turret among the opponents, unless there are 100 or more in mid-field. It goes in for a stock of 100 balls also with more in mid-field than that, and from a turret already for 70. A turret does so only against another turret.
- **Fuel along the hub and bumps:** it piles up at their foot, 2.5 to 3.05 m from the middle, about 90 balls on the opponents' side on average, and more in their trenches. It drives along that face with its side nearly touching it (`FACE`), and robots that fit under the bar reach into the mouth of a trench as far as a plow starts (`INTO_TRENCH`), but not while they pass, because the hood is up. In auto the rule for the centre line comes first. A robot that does not fit under a bar still takes what lies in front of it, in the corner between the bump and the wall, and brakes so that its bumpers stop short of the bar.
- **Gathering before a plow:** at the end of the other's shift, full and on its way home anyway, it first pushes fuel to the wall in front of a trench (`stroke`) and takes it along. As a job of its own that brought less a second than plowing what lies there already (4 against 6 balls, 55 plows).
- **Passing until the last moment:** a turret with a good stock at home goes on passing until it has to leave to be home when its hub opens (`IN_TIME`).
- **Fuel at home (robots without a turret):** left alone (`heaps`), unless it is a dense pile that fills the hopper (within 2.2 by 2.2 m), three quarters of a load along the back wall, or there is no time left for a trip out, also because an opponent stands at its exits. How much lies scattered about does not count: collecting that took longer than a trip to mid-field. With almost half a load on board it shoots that before it collects more. Any robot that has set off for fuel at home gets there before it reconsiders.
- **Fuel at home (turrets):** left alone below two loads (at most 150 balls), and once it cleans up it stops at one load (`cleans`). With nothing much outside, or less time than a trip takes, it takes whatever lies there.
- **The last trip:** it begins one as long as there is time for it: 7 to 10 seconds, by the robot's speed, load and fire rate (`last_trip`).
- **Defence:** (it starts only once there has been a reason for 3 decisions) while its hub is inactive, and with its hopper at least half full, the nearest robot to an opponent holds that one up, if it is within 5 m and wants through: on its way home with a load, or on its way out with little fuel left in its zone. It stands in the zone the opponent wants to reach, never in the same one, and does not follow one home that is there first. Its neutral place is beside the hub, from where every lane is near; it moves to a lane once the opponent does, and back beside the hub as soon as that one leaves it, leaning to the side it goes to. On contact it pushes at full stick against the way the opponent is trying to go (across the hub line, and to the side it has been moving to), and steps across only once that one is getting past. At a bump it steps across sooner on the side of the corner: robots slipped past there, while the hub closes the other one. There it stands still, broadside and with the intake out, which is its longest side. A robot that scores fast (its load times its balls a second at least 1000, such as 254) it holds up from farther away and even with an empty hopper. With its hopper at least half full it hits an opponent who is shooting on the nearest corner while spinning, with a run-up, or pushes a 2910 from the side. A shooter that is nearly empty it no longer hits: it goes ahead to the exit in mid-field, and is in the way before that one leaves. From mid-field it only goes there for that if it arrives with a second of shooting left to spoil; otherwise it goes on passing. In the opponent's zone it does so with any load, also in the middle of stealing, and also when the shooter is nearly empty but has a stockpile to refill from. Stealing is only what it does there while there is nobody to bump or block. It does not hit one that is propped up on a trench, the tower or, standing still, a wall. On a pass it does not lean on an opponent in its way: that is a pin as well. Once in the way of a robot it stays there, whatever that one does, until it gets through or our own shift is near: it does not leave to pass, plow, steal or go home early. Through means wholly in the other zone, off the bump, or shooting from 0.5 m past the hub line (people shoot from 0.6 m); otherwise it stays until the shift has changed. The exception is an opponent in its own zone with at least 40 balls there: that one does not need to get out, so it leaves it after a second. After 2.4 seconds of holding a robot still it gives it a little room for a second, because 3 is a pin, but stays in the way. What counts is whether that robot leaves its place: one that is pushed against something shakes, and the game gives it a speed of up to 0.9 m/s. It does not wait for an opponent that is still shooting. Once it is time to go home it does not turn back. After 5 seconds in a shift in which it held nobody up, it leaves defence for the rest of that shift. Without a turret, defending comes before passing once a whole load lies at home: then it also goes for a shooter from mid-field, and stays until just before its own shift. When the opponent gives up on a lane and backs off, it does not follow over the bump but goes back to its post near the hub. It does not bump a turret to spoil its shots: that one goes on aiming while it is pushed around. It still keeps turrets from getting out.
- **Enough on a trip:** without waiting for a full hopper it goes home once collecting on brings in fewer balls a second than the whole trip does, with the way home and the shooting counted. It needs 45% of a load for that, and looks at the last 1.2 seconds as well as at the next bit of its way, so it does not leave just before a pile. 2481 spent 6 seconds on the last quarter of a load.
- **Turrets at home:** one that is on its way to fuel at home does not call its zone empty before it gets there. With only a second's worth of shots left and the next fuel more than a metre away, it stops shooting and drives there at full speed. While one shoots without collecting, it turns its intake to the exit (`outwards`), just fast enough to be done with its last ball, so it need not turn on the spot before it leaves. It turns so that the hub stays within its turret's reach; 971, 118 and 604, which cannot turn all the way round, only as far as that allows.
- **A hopper that stops filling:** some take fewer balls than their size (1678 stopped at 56). If nothing comes in during 3 seconds of collecting with at least half a load, it counts as full; balls that hop out and in again do not start the count anew. If 498, 1678, 5460 or 5940 stops at what it holds folded, a key press got lost: then it presses again. While robots are switched off it does not press.
- **Nearest last:** on the way out the fuel right in front of the exits counts for less (`AT_EXITS`), because it is taken on the way home. With a load it keeps the lane it has chosen unless another is clearly better, and turning against its own speed costs extra (`KEEPS_LANE`, `AGAINST`).
- **Loose guard:** while it collects or passes in the others' shift it prefers fuel within 4 m of where the opponent will go home (`LOOSE`), and starts to block when that one would otherwise be at a lane first.
- **Thin side first:** 2481, 6329, 1833, 4414 and 3006 are much shorter with the intake in than they are wide. Past a defender on a bump they pull it in and go over sideways, so there is less to hit (`SLENDER`).
- **67 V1:** takes fuel in on its right and shoots with that side square to the hub (`SHOOTS_ASIDE`).
- **Lanes:** coming from the side it brakes in line with a lane, instead of sliding past it into the hub.
- **Under the tower:** 37 of the 38 robots fit between a tower's uprights and the wall (all but 2481; `UNDER`, measured live with the intake out and in, both ways). 4414 and 4946 only just: they go slower, and turned a little so that they press flat against the wall (`TIGHT`). They can sweep along the whole back wall in one line. They do not shoot from in there, because the tower is in the way. So a turret whose hub is open, with more than a second's worth of shots on board, goes in only for 20 balls or more.
- **The others' shift:** it stays out of its own zone until it is time to line up. With nothing to defend, steal, pass or plow it waits in mid-field in front of a lane, behind fuel it can push home. With a full hopper in front of a trench it moves out to where it can raise its hood and pass. Once full with nothing else to do it waits at the opponent's exit. Robots with an open hopper wait beside the fuel that falls from the hub.
- **Tower:** it brakes before a tower. Between the uprights and the wall a robot fits only in line with the wall; if it does end up there, it lines up without driving about and leaves the way it came in.
- **Against defence:** it avoids lanes an opponent stands in. With one in front of it that moves along with it, it runs from side to side at full speed and cuts into the first lane where that one comes too late, and then sticks to it for a second, because changing its mind halfway is what kept it out (`dodge`). It keeps its speed all the while: at the end of a run it goes round in a loop through mid-field, and into the lane on an arc (`sweep_in`), because every stop gives the defender time to get there. Held up for half a second it backs out of the lane, also when it is past the hub line already, and comes through another one, and for a while it counts crossings as slower, so that it rather uses its own stock; being kept in adds to that. With at most 3 balls it pulls in its intake and hopper to slip past. Kept out with a load for 4 seconds (2.5 if only the bumps are open to it), it passes that home over the opponent and goes in empty. After 2.5 seconds of that in all it counts on it for the rest of the match (`siege`): a robot with bulging nets then takes no more than fits under a trench, which leaves it four ways in. While an opponent waits at its exits and there is fuel at home, it stays in and shoots that, also a robot without a turret; and for the rest of the match in every shift of its own, once it has been kept out. If an opponent comes for its stock, it shoots from right in front of it.
- **Hood up:** squeezed against a trench by an opponent behind it, it raises its hood (the game's "Hood up" key) and pushes into the bar. It cannot move then, so after 3 seconds the opponent is pinning it: 15 points, and 30 more for every 3 seconds after that (tried in live matches). It lowers the hood and goes on as soon as the opponent backs off. An opponent beyond the bar gets no foul for it, so there it goes on looking for a way past. 9785 and 9496 do not do this, because they fit under a trench with the hood up.
- **Blockades:** two robots of an alliance at both bumps, or at both trenches, of the same side of the field while an opponent is near are a foul of 30 points. When a partner is at one, the driver keeps out of the other of that kind on that side, waits beside it if it was going there, and leaves it if it is in it (`blockaded`); whoever is clearly nearer to the middle of its lane keeps it, otherwise the one with the lower number. Online each sees the other a moment late, so the rule is made so that sometimes both give way, but never neither. It leaves by the shortest way, and does not drive through the other lane on its way across mid-field either. The floor that belongs to a bump begins about 0.4 m from the middle of the hub, ends 2.9 m from it, and reaches 1.7 m out (from the ten fouls of the 2v2 matches). A bump and a trench together are fine, and so is the other side of the field. The basic driver does not know this rule, because it is what the models learn from.
- **Fuel others are after:** it leaves out the balls that a robot which is collecting will drive through in the next 1.8 seconds, going by its present motion (`taken`): a partner's always, an opponent's only if that one gets there first. If the driver is nearer, it takes them.
- **Partners:** two of them do not hold up the same opponent: the one clearly nearer keeps it. Each takes a lane without the other in it if that is not much farther. A partner on its way home with a load gets its lane, and the fuel in front of it is left alone.
- **4946, 9999 and 3006:** fuel that falls into their open hoppers from a hub is a foul, so they keep away from the front of a hub while balls come out.
- **Autonomous:** touching an opponent is a foul then for a robot entirely beyond the centre line. With an opponent within 2.5 m its middle goes no more than 10 cm beyond, so that a part stays over the line even when it is pushed; for each two metres they are farther away it goes a metre farther, and it turns back as they come closer, at full stick. It looks a second ahead for that. With one within 1.8 m it brakes earlier before the line, because the stick works 0.2 seconds late. When one is about to run into it there, it stays 0.4 m back, because being pushed over the line counts too. With an opponent waiting at its exits in auto it takes no more than fits under a trench. A load that is only shot after auto counts in full, because its hub stays active in the transition. The 3 seconds in which robots are switched off after auto do not count as being stuck. The first sweep takes the fuel at the line, so that the rest stays on its own side, and robots without a turret leave the depot alone. It goes for the middle first: fuel at home does not run away. That first sweep goes round: just past the line at the end it comes from, and back through the pile, so that what it does not take in is pushed home and not to the opponents (`corral`). With a partner it does not: four robots crowd the middle then, and it brought less. Just before the bell it leaves its last few balls and drives to mid-field, to stand in front of the fuel farthest out when the robots are switched on again (`BELL`). It does not hurry home with part of a load before auto ends, because the hub goes on counting for another ten seconds.
- **Climbing:** never. Neither hand-written driver can: `hardcoded.py` always sends Climb as off.

### How often it decides

The advanced driver decides 60 times a second, or as often as `--rate` says. That is the most that makes sense: the game itself moves 60 times a second and shows nothing new in between. One window reached 59 to 60 on a laptop (i7-13650HX, RTX 4060), and so did four at once. At rates above 10 the window draws every frame, instead of 30 a second, because the page shows a new state only when it draws. The robot then answers a stick after about 80 ms, instead of 140 ms.

Steering is worked out at every decision. Everything the driver counts (how long it has been stuck, a pin, a lane to avoid) goes by a beat of a tenth of a second (`beat()`), so it means the same at any rate, and at 10 it decides exactly as before. The special key is held until the game has moved on by a tenth of a second, because it can stall for longer than that and miss the press.

What it brings, measured in single matches, which differ by 50 points and more from one to the next: head to head, 60 against 10, the points were even (4776 to 4742 over 8 matches with 4 robots). Alone on the field most robots scored more at 60, but there are too few matches to say how much. There were no fouls at any rate.

The basic driver and the models stay at 10: the models learned at that rate.

### What it thinks

At each decision the driver leaves notes on what it compared and chose (`note`). `thoughts.py` puts them into words and writes them to a log with everything else it remembers, for `frs-ai watch`. Nothing in the driver reads those notes, so watching changes nothing about how it plays. Writing takes about 0.3 ms a decision.

## Matches by people

**Training does not use these at the moment.** Models now build on the driver's suggestions, and matches converted or recorded before that do not hold them. New ones do: `frs-ai replays` and `frs-ai record` save what the driver would have done beside what the person did. To get that into older ones, convert the replay files again; matches saved with `record` cannot be converted.

A replay file holds where everything was 30 times a second, but not what the driver pressed. That is worked out from the motion:

| Input | How |
|---|---|
| Driving direction, turning | From the motion; in open field this comes back almost exactly |
| How far the stick was pushed | Roughly, from the speed |
| Score button | From the shooter opening, starting 0.3 s earlier |
| Climb | The 3 seconds before tower points. Not yet checked on a match with a climb |
| Intake | Taken as always held |
| Outtake, robot special | Not visible. An extendable hopper counts as extended if it held more than fits when folded, and an intake that changes sides as a press |

A robot pushing without moving, for example when pinned, looks as if nothing was pressed. Recorded matches have none of these gaps.

## Files it writes (`runs/`)

| File | Contents |
|---|---|
| `solo.pt`, `unified.pt` | Latest models, with what is needed to resume |
| `solo-254.pt`, `unified-254.pt` | Specialists for one robot, if you trained any |
| `solo_best.pt` | Solo model with the best running average, kept from the 6th update on |
| `matches.jsonl` | Detailed stats, one line per robot per match, for `frs-ai dashboard` |
| `dashboard.html` | The last dashboard made |
| `log.jsonl` | One line per update or error |

In an update line, each entry in `scores` is robot, alliance, score, average speed while shooting (m/s) and number of special presses. `hz` is the slowest window's decisions per second. The target is 10 (`HZ` in `train.py`); on a laptop with an i7-13650HX and an RTX 4060, short tests gave 10 with six solo matches and 8 in a 3v3. If yours is much lower, close other programs or use fewer windows.

## Limits

- The unified model learns against copies of itself, so it may not be ready for human tactics.
- The driver never climbs or raises 1323's blocker, so those are learned by trial.
- "Best" is only tracked for solo; a room score depends on the opponent.
