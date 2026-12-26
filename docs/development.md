# Development

## Layout

| File | Role |
|---|---|
| `frs_ai/cli.py` | The `frs-ai` command |
| `frs_ai/train.py` | Rewards, playing a match, PPO, the training loop |
| `frs_ai/play.py` | Using a trained model: `play` and `join` |
| `frs_ai/browser.py` | Chrome windows, menus, reading state, sending input |
| `frs_ai/hook.js` | Finds the game's state inside the page |
| `frs_ai/live.py` | Game state to observation, action to game input; refuses ranked |
| `frs_ai/model.py` | Observation layout and the network |
| `frs_ai/stats.py` | What each robot is doing, and match statistics (accuracy, fouls, points per period) |
| `frs_ai/dashboard.html` | The stats page; `frs-ai dashboard` fills in the data |
| `frs_ai/replay.py` | Reads `.frcreplay` files and works out the drivers' inputs |
| `frs_ai/human.py` | Matches by people: converting, recording, loading |
| `frs_ai/driver.py` | Hand-written driver whose suggestion the models build on |
| `frs_ai/advanced.py` | A stronger hand-written driver, only for `--model advanced`. Training must not use it |
| `frs_ai/starts.py` | Where the robots of an alliance start, for the advanced driver: the rules, and placing them in the lobby |
| `frs_ai/thoughts.py` | Puts what the advanced driver thinks into words and into logs. It only reads the driver's `note` and variables; a new variable needs a line in `WORDS` (a test checks) |
| `frs_ai/watch.py`, `watch.html` | The dashboard for those logs, `frs-ai watch` |
| `frs_ai/hardcoded.py` | Plays either driver alone, without a model; must not import PyTorch |
| `frs_ai/robots.py`, `robots.json` | Robot list, stats and the banned robot |
| `frs_ai/field.py` | Field measurements, match phases, list of actions |
| `frs_ai/paths.py` | Folders and finding Chrome |

## Tests

```powershell
& "$HOME\.frs-venv\Scripts\python.exe" -m pytest -q
```

They never contact the site, and GitHub runs them on every push. Menus, input and live state can only be checked in the real game: after changing `browser.py`, `hook.js` or `live.py`, run `.\frs-ai play --seconds 30`.

A running training keeps the code it started with. Stop and start it to use your changes.

## Common changes

- **Ban a robot:** add its label to `BANNED` in `robots.py`. To leave it out of training only, use `BENCHED` (now 5460 and 67 V1).
- **Add a robot the game gained:** add it to `robots.json`. `label` is the text after "DRIVE" on its button, `card` the exact name-and-place line on its card, and `team` the id the game reports in a match. A match with the wrong `team` id is rejected. `type`, `shoots`, `tall`, `lanes`, `feeds` (metres) and `hang` come from the robot picker.
- **Change the rewards:** edit `reward()`, `HOLD`, `ZONE`, `MOVE_COST`, `ROUGH_COST` or `WIN_BONUS` in `train.py`. `HOLD` and `ZONE` apply to old recordings too. If rewards change much, raise `SCHEME`, so saved models first spend two updates learning to predict the new rewards. Existing models adapt as they keep training.
- **Add a button:** add it to the end of `BUTTONS` in `field.py` and map it in `action_to_input` in `live.py`.
- **Add an input:** change `EGO` or `OTHER` in `model.py` and fill it in `build_obs`.

Adding a button or an input changes the network's shape. For inputs, extend `upgrade_net()` and `upgrade_ego()` in `model.py` so older models and recordings keep working: new inputs start with zero weight, so a model plays exactly as before until it learns to use them. `suggested()` in `model.py` turns the driver's suggestion into the network's starting point; a new button also needs a value in `Driver.advise()`.

## Rules to keep

- Never ranked. `check_mode` guards every input sent and `FORBIDDEN` guards menu clicks; both have tests.
- Rooms are created only after confirming that Private is selected.
- Do not add ways around the site's block page.
- Never commit `state/` or `runs/`.
