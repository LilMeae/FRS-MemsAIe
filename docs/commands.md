# Commands

Run these from the project folder as `.\frs-ai <command>`. Add `--help` to any of them.

## train

Trains until stopped, continuing from the models in `runs/`. Only one training can run at a time.

| Option | Default | Meaning |
|---|---|---|
| `--mode both\|solo\|unified` | `both` | Which model to train. `both` alternates between them. |
| `--windows N` | 4 | Chrome windows, 2-6. Solo rounds use all of them; room matches cycle through 2 up to N robots, so 6 includes 3v3. |
| `--demos N` | 3 for a new model with no recordings | First play N new rounds of each kind with the hand-written driver and copy it. **Restarts both models.** |
| `--imitate` | off | Restart both models from the saved demonstrations, without playing new ones |
| `--rounds N` | no limit | Stop after N rounds |
| `--seconds S` | 175 | Longest match |

`--demos` and `--imitate` replace `solo.pt` and `unified.pt`. To restart just one model, move its file out of `runs/` and run `train`. Copy them somewhere first if you want to keep them.

## status

Shows whether training is running, the number of updates and matches, the average score of the last 10 updates against the 10 before, and recent errors. Scores vary a lot between robots, so judge by averages, not single matches.

## stop

Asks training to finish its current matches (up to 3 minutes), save and exit. Ctrl+C in the training window stops at once and loses only the matches being played.

## play

Plays one singleplayer match.

| Option | Default | Meaning |
|---|---|---|
| `--robot NAME` | random | For example `254` or `"2910 V2"` |
| `--model NAME` | `solo_best`, or `solo` until it exists | `solo_best`, `solo` or `unified` |
| `--seconds S` | 175 | Longest match |

## join CODE

Brings bots into a private room you created. They ready up and wait; you start the match. The bots play one match and then stop driving; run it again for another.

| Option | Default | Meaning |
|---|---|---|
| `--bots N` | 1 | 1-5 |
| `--robot NAME ...` | one random robot | One name for every bot, or one per bot: `--bots 2 --robot 254 1690` |
| `--model NAME` | `unified`, or `solo` until it exists | `unified`, `solo` or `solo_best` |
| `--wait S` | 900 | How long to wait for you to start |

The game decides which alliance each bot joins.

## robots

Lists the robots the bots may use, with speed (m/s), fuel fired per second, capacity, and how well they shoot on the move.

## check

Checks Python, PyTorch, the GPU, Chrome and saved models. It does not open the site.
