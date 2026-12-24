# How it works

```
Chrome window on frsim.com
   |  hook.js finds the game's live state
   v
live.py + model.py   state -> observation -> network -> action    (10 times a second)
   |  browser.py puts the action into the game's own input
   v
train.py             a round of matches -> rewards -> PPO update -> next round
```

## What it sees

The network always sees the field as the blue alliance; red robots get a view rotated by 180 degrees.

- **Itself (57 numbers):** position, heading, speed, fuel held, direction to the hub, which hubs are active, score difference, clock and match phase; its robot's stats and type (turret or dumper, shooting direction, height, lanes, feeding range, climb level); whether its special is on; what it is doing, its shooter, and how much it has scored and passed; whether its intake is pulled in; what its special does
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
| 1678, 498, 5460 | Extends the hopper: from 55, 42 and 48 balls to 77, 67 and 69. The game always gives the larger number, so the AI is given the real one |
| 5000 (and 2910 V1, which the AI only meets as somebody else's robot) | Swaps the intake in use from the left side to the right. "Heading" and the close-up fuel map follow that intake |
| 1323 | Raises a panel that blocks shots. It folds while the intake is down, so a press also lets go of Intake for three seconds |

New models are taught to keep an extendable hopper extended, and copy the driver on which side to use. When to raise the blocker is left to training. For other robots the special does nothing the AI knows of. Opponents' specials are read from their moving parts, or for a hopper from how much it holds.

**Stow** is the game's "Intake in" key: the intake goes in, pushing the fuel in front of it into the robot, and stays in until Intake is pressed. Because the AI holds Intake nearly all the time, each press keeps the intake in for at least a second. Replay files do not show this key, so the AI finds out by trying it now and then, or from matches saved with `frs-ai record` when a new model is made.

**Still** lets go of all three axes. While training, the axes are shaken a little to try things out, so without this button a robot could never stand still to shoot. In recordings it counts as pressed when nobody touched the axes. Models from before it was added are taught it from the saved recordings when training starts; the rest of what they know stays the same.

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

1. **Demonstrations.** A simple hand-written driver (`driver.py`) plays, and each new model learns to copy it, so it starts out able to play. While its hub is active, the driver estimates the balls a second it would score by clearing its own zone and by fetching a load from the densest pile outside, and does the better one. The estimate uses the robot's fire rate, intake, speed, hopper room and shoot-on-the-move rating, and the time left. At home it can also shoot while it collects, and the lower a robot's shoot-on-the-move rating, the slower it drives while doing so; if collecting first and then stopping to shoot is quicker, it does that. Robots rated under about 17% always stop. While the hub is inactive it passes fuel home as a stock, and keeps the last load to shoot. It extends extendable hoppers at once, and robots with two intakes use the one nearer to facing the fuel. New models pick up its habits, bad ones too, so it is worth improving. The solo model copies solo matches. The unified model copies those and private-room matches; without the second kind it froze as soon as another robot was on the field.
2. **Corrections.** A copy of the driver alone gets lost where the driver never goes: test models spent 35% of their decisions pushing against the hub's walls or the tower without moving. So each new model plays 6 rounds in which the driver notes what it would have done at every decision; after each round the model starts over from all recordings with those notes added.
3. **PPO.** The network plays, and updates after every round. Solo rounds and private-room rounds alternate. The first two updates of each model train only its score prediction.

Each model goes through every robot in the pool in a random order before any comes back, so all get equal practice. The order is saved with the model, so restarting does not disturb it. Room matches take one turn each. In room matches between bots everyone drives the same robot (a mirror), so results reflect driving and not the robot. Room rounds go through 1v1, 2v1, 2v2, 3v2 and 3v3 in turn, as far as there are windows, so the uneven ones are intended: the model has to cope with any number of robots.

Every window plays in every round. In a room round the windows left over play another room match, and a single one plays a solo match: with six windows 1v1 + 2v2, 2v1 + 2v1, 2v2 + 1v1, 3v2 + solo, or 3v3. That solo match is played by the solo model and counts in its next update (with `--mode unified` the unified model plays it). If a room does not open, its windows play solo instead.

One round takes about 3 minutes, because matches run in real time. Expect improvement over hours and days, not minutes.


## Matches by people

Replay files and recorded matches (`frs-ai replays`, `frs-ai record`) are used in two ways:

- **A new model** copies them along with the hand-written driver's matches. People's matches make up three quarters of the lessons, repeated up to 10 times if there are few.
- **During training** every update also pulls the model a little towards what people did. The pull halves every 100 updates, so later the AI's own results decide.

The solo model learns from solo matches. The unified model copies both, and is pulled towards room matches if there are any. A specialist uses only matches with its own robot.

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
| `demos.pt`, `room_demos.pt` | Recorded solo and room demonstrations, and the corrections |
| `matches.jsonl` | Detailed stats, one line per robot per match, for `frs-ai dashboard` |
| `dashboard.html` | The last dashboard made |
| `log.jsonl` | One line per update or error |

In an update line, each entry in `scores` is robot, alliance, score, average speed while shooting (m/s) and number of special presses. `hz` is the slowest window's decisions per second. The target is 10 (`HZ` in `train.py`); on a laptop with an i7-13650HX and an RTX 4060, short tests gave 10 with six solo matches and 8 in a 3v3. If yours is much lower, close other programs or use fewer windows.

## Limits

- The unified model learns against copies of itself, so it may not be ready for human tactics.
- The demonstrations never climb or raise 1323's blocker, so those are learned by trial.
- "Best" is only tracked for solo; a room score depends on the opponent.
