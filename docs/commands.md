# Commands

Run these from the project folder as `.\frs-ai <command>`. Add `--help` to any of them.

## train

Trains until stopped, continuing from the models in `runs/`. Only one training can run at a time.

| Option | Default | Meaning |
|---|---|---|
| `--mode both\|solo\|unified` | `both` | Which model to train. `both` alternates between them. |
| `--robot NAME` | all robots | Train a specialist: a copy of the shared model that only plays this robot. See below. |
| `--windows N` | 4 | Chrome windows, 2-6. All of them play in every round. Room rounds cycle through matches of 2 up to N robots, so 6 includes 3v3; the windows left over play another room match, or a solo match if it is only one. |
| `--demos N` | 3 for a new model with no recordings | First play N new rounds of each kind with the hand-written driver and copy it. Correction rounds already saved are used again. **Restarts both models.** |
| `--imitate` | off | Restart both models from the saved demonstrations and corrections. Correction rounds that are missing (6 for each model) are played first |
| `--rounds N` | no limit | Stop after N rounds |
| `--seconds S` | 175 | Longest match |

`--demos` and `--imitate` replace `solo.pt` and `unified.pt`. To restart just one model, move its file out of `runs/` and run `train`. Copy them somewhere first if you want to keep them.

### Specialists

`train --robot 254` copies `solo.pt` and `unified.pt` to `solo-254.pt` and `unified-254.pt` the first time, then trains only those, on that robot only. The shared models are not changed. Run the same command again to continue. Add `--mode solo` or `--mode unified` to train just one.

`play` and `join` use a robot's specialist automatically when there is one. Train the shared model first and for longer: a specialist starts from what it knows and does not receive its later improvements. To make a fresh copy, move the specialist's files out of `runs/`.

## status

Shows whether training is running, the number of updates and matches, the average score of the last 10 updates against the 10 before, and recent errors. Scores vary a lot between robots, so judge by averages, not single matches.

Below each shared model, one line for turrets and one for dumpers compares every robot's later matches with its own earlier ones. If one type keeps falling behind the other, the shared model is not serving it well. `--robots` lists every robot. Robots need 4 matches before they are compared, and small numbers still swing a lot.

## dashboard

Writes `runs/dashboard.html` and opens it in your browser (`--no-open` only writes it). It is one self-contained file, works offline, and can be made while training runs. Run the command again for newer data.

- **Filters** at the top apply to everything below: latest matches, robot (all, all turrets, all dumpers, or one), model, and where the matches came from.
- **Points in each period:** own alliance and opponents in auto, transition, shifts 1-4 and endgame; and how the match time was spent.
- **Robots compared:** pick any stat to rank the robots by it. Click a robot to filter to it.
- **Every stat over time:** with one robot chosen, it is drawn against all robots.
- **All numbers by robot:** every stat for every robot; click a heading to sort.

| Stat | How it is measured |
|---|---|
| Accuracy | Balls that reached the hub, out of balls the robot fired from its own alliance zone. Found by following each ball about 9 times a second, so it can be off by a few percent. Averages pool all shots. |
| Balls scored, balls passed | The game's own count for each robot |
| Fouls | Times the opponents' foul points went up. The game reports foul points, not each foul, so two at once count as one. They belong to the whole alliance. |
| Foul points given away | Foul points listed under the opponents, taken to be the ones our alliance caused |
| Points in a period | The alliance's points. Balls landing in the pause after auto count as auto. |
| Win rate, opponent stats | Room matches only; a tie counts as half |

A room match counts once for every bot in it. Matches from before this feature have only score, speed while shooting and special presses, and show "not recorded" elsewhere. The raw data is `runs/matches.jsonl`, one line per robot per match.

## stop

Asks training to finish its current matches (up to 3 minutes), save and exit, and waits until it has. This works during demonstrations too; the next `train` records the rounds that are left. While a new model is learning from recordings, which takes minutes and plays no matches, it stops within seconds; the next `train` (without `--imitate`) does that learning again. Run it in the folder training was started from. The bot windows stay open; close them if you like. Ctrl+C in the training window stops at once and loses only the matches being played. Closing every bot window also ends training; if only some are closed, they are reopened.

## wipe

Clears all models (specialists too), demonstrations, logs and match stats, so the next `train` starts from zero, beginning with new demonstrations. Matches by people (the `replays` folder) are kept. Use it after changing rewards or anything else that makes earlier training misleading.

Files are moved to `runs/old/<date and time>`; move them back to undo it. `--delete` erases them for good instead, after you type `delete` to confirm; earlier copies in `runs/old` are left alone. It refuses to run while any training is running on the computer.

## replays

Turns replays saved from frsim.com (`.frcreplay`, any number of robots) into matches the AI learns from. Put the files in the `replays` folder, or name files or folders:

```
frs-ai replays "C:\Users\you\Downloads"
```

| Option | Default | Meaning |
|---|---|---|
| `--driver NAME` | everyone | Learn only from this driver; repeat for more. Otherwise every robot in a room match counts, opponents too |

It takes 2-10 seconds a file and prints what it did with each robot. Skipped: matches under a minute, robots that were idle for over half the match, and robots the bots never use. Converting a file twice does not count it twice. To forget a match, delete its file in `replays/ready`.

The next `train` uses them by itself (see [How it works](how-it-works.md#matches-by-people)). `train --imitate` also restarts the models from all demonstrations, which gives people's matches the most influence.

Ask the drivers before using their matches. The `replays` folder is never committed: replay files hold driver names. The converted ones do not.

## record

Opens a Chrome window for you to play in: singleplayer or any room, from the main menu. Every finished match is saved for training. Close the window or press Ctrl+C to stop; `--matches N` stops after N.

This is better than a replay, because your real inputs are saved, not worked out. Field-relative driving must be on. Ranked matches, matches left early and matches spent mostly idle are not saved.

## play

Plays one singleplayer match.

| Option | Default | Meaning |
|---|---|---|
| `--robot NAME` | random | For example `254` or `"2910 V2"` |
| `--model NAME` | the robot's specialist, then `solo_best`, then `solo` | Use exactly `solo_best`, `solo` or `unified` |
| `--seconds S` | 175 | Longest match |

## join CODE

Brings bots into a private room you created. They ready up and wait; you start the match. The bots play one match and then stop driving; run it again for another.

| Option | Default | Meaning |
|---|---|---|
| `--bots N` | 1 | 1-5 |
| `--robot NAME ...` | one random robot | One name for every bot, or one per bot: `--bots 2 --robot 254 1690` |
| `--model NAME` | the robot's specialist, then `unified`, then `solo` | Use exactly `unified`, `solo` or `solo_best` |
| `--wait S` | 900 | How long to wait for you to start |

The game decides which alliance each bot joins.

## robots

Lists the robots the bots may use, with speed (m/s), fuel fired per second, capacity, how well they shoot on the move, and type.

## check

Checks Python, PyTorch, the GPU, Chrome and saved models. It does not open the site.
