# FRS AI

AI drivers for the [FRS Simulator](https://rebuilt.frsim.com/) (REBUILT), trained by reinforcement learning on real matches on the site. Game data goes in; joystick axes and buttons come out.

It trains two models:

| Model | Plays | File |
|---|---|---|
| **solo** | one robot alone, for the highest score | `runs/solo.pt` |
| **unified** | any number of teammates and opponents | `runs/unified.pt` |

## Before you use it

- **Get permission.** frsim.com does not allow automated play by default. This project was made under a permission its developers gave directly: bots are fine in singleplayer, multiplayer and leaderboards, **never in ranked**. That permission does not automatically cover you. Ask them first.
- **Ranked is blocked in the code**, and rooms the bots create are always private. Please keep it that way.
- If the site shows its block page, the bots stop. Nothing here works around it.

## Quick start (Windows)

You need [Python 3.11+](https://www.python.org/downloads/) and Google Chrome. An NVIDIA GPU helps but is optional.

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```
```powershell
.\frs-ai train
```

Four Chrome windows open and start playing. New models start out playing like the hand-written driver and learn when to do something better. To see progress or stop, use another terminal in the same folder:

```powershell
.\frs-ai status
```
```powershell
.\frs-ai stop
```

Training resumes from the saved models next time.

## Play with the bots

Create a private room on frsim.com, then bring bots in with its code:

```powershell
.\frs-ai join ABCD --bots 3
```

They pick a robot, ready up and wait for you to start. This works while training is running.

## Play without AI

Two hand-written drivers play by fixed rules, with no network and nothing to train first: `--model driver`, the one the models build on, and `--model advanced`, which also plows, defends and shoots on its way out. Training never sees the advanced one. See [How it works](docs/how-it-works.md#the-advanced-driver).

```powershell
.\frs-ai play --model advanced --robot 254
```
```powershell
.\frs-ai join ABCD --bots 3 --model advanced
```

To see what the advanced driver is doing and why, live or in the log each match leaves behind:

```powershell
.\frs-ai play --model advanced --watch
```
```powershell
.\frs-ai watch
```

If that is all you want, `setup.ps1 -DriverOnly` skips the PyTorch download.

## Commands

| Command | What it does |
|---|---|
| `check` | Checks Python, the GPU, Chrome and saved models |
| `train` | Trains until stopped |
| `train --robot 254` | Trains a specialist copy for one robot |
| `replays` | Turns frsim replay files into training matches |
| `record` | Records matches you play yourself, for the AI to learn from |
| `status` | Shows progress and recent errors; add `--robots` for every robot |
| `dashboard` | Opens charts of every stat, for all robots or one |
| `watch` | Shows what the advanced driver thinks, live or in the logs of past matches |
| `stop` | Finishes the current matches, saves and exits |
| `wipe` | Moves all models and training data aside, to start from zero |
| `play` | Plays one singleplayer match |
| `join CODE` | Brings 1-5 bots into your private room |
| `robots` | Lists the robots and their stats |

Every option is in [docs/commands.md](docs/commands.md).

## Documentation

- [Setup](docs/setup.md): installing, other systems, moving models between computers
- [Commands](docs/commands.md): every command and option
- [How it works](docs/how-it-works.md): what the AI sees, does and is rewarded for
- [Troubleshooting](docs/troubleshooting.md)
- [Development](docs/development.md): code layout, tests, common changes

## Credits and licence

`frs_ai/hook.js`, which finds the game's state in the page, comes from another FRS bot builder's shared work. Robot names and stats in `frs_ai/robots.json` belong to FRS Simulator, whose site notice restricts copying its data. For those reasons there is no open-source licence here: **keep the repository private** unless both have agreed to it being public. Not affiliated with FRS Simulator or *FIRST*.
