"""Folders and the Chrome program. Everything the bots write stays inside the project folder."""
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS, STATE = ROOT / "runs", ROOT / "state"
REPLAYS = ROOT / "replays"               # matches by people; the converted ones are in replays/ready


def chrome():
    """Chrome's path: FRS_CHROME if set, otherwise the usual places. None if not found."""
    places = [os.environ.get("FRS_CHROME", "")]
    for base in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        if os.environ.get(base):
            places.append(os.path.join(os.environ[base], "Google", "Chrome", "Application", "chrome.exe"))
    places.append("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    places += [shutil.which(n) or "" for n in ("google-chrome", "google-chrome-stable", "chromium")]
    return next((p for p in places if p and Path(p).is_file()), None)
