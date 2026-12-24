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
| 1678, 498, 5460 | Extends the hopper: from 55, 42 and 48 balls to 85, 75 and 75. The game always reports one size, so the AI is given these instead. In live matches the extended hoppers stopped filling at 77, 67 and 69, so the AI treats them as full there |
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
