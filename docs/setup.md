# Setup

## Requirements

- Windows 10 or 11 (tested on 11)
- Python 3.11 or newer
- Google Chrome
- About 8 GB of free disk space with GPU support, 2 GB without
- Optional: an NVIDIA GPU. Four windows use about 3 GB of its memory, mostly for drawing the game.

## Install

From the project folder:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

This creates a Python environment in `~\.frs-venv`, installs PyTorch (with GPU support if there is an NVIDIA GPU), and runs `frs-ai check`. It is safe to run again.

| Option | Use |
|---|---|
| `-Cpu` | Install the smaller PyTorch without GPU support |
| `-Venv C:\frs-env` | Put the environment elsewhere. Then set the `FRS_VENV` environment variable to the same path. Keep it short: PyTorch fails to load from very long paths. |

If Chrome is in an unusual place, set `FRS_CHROME` to the full path of `chrome.exe`.

## macOS and Linux

Untested. The Python code has no Windows-only parts that we know of, so this should work:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e .[dev]
frs-ai check
```

## Copying a trained model to another computer

Models are not in the repository. Copy `runs/solo.pt`, `runs/solo_best.pt` and `runs/unified.pt` into `runs/` on the other computer, or attach them to a GitHub release. `play` and `join` need nothing else, and `train` continues from them.

## The bots' Chrome windows

They draw on the GPU, preferring the faster one if there are two, CSS animations are turned off, and they draw at most 30 frames a second (`FPS` in `browser.py`; not in `record`, where you play). Without that limit six windows overloaded a laptop: in a 3v3, inputs went missing about 30% of the time and alliances scored around 300 instead of 700. Your normal Chrome is unaffected. Each training start logs the GPU of every window (`window_gpus`).

Each window has its own profile in `state/`, separate from your normal Chrome. While one is open, other programs on your computer can control it, so do not sign in to personal accounts there. `state/` can hold cookies; it is ignored by git and must never be shared.
