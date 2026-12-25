"""The `frs-ai` command. Every command is described by `frs-ai --help`."""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import socket
import sys
import time
import webbrowser
from pathlib import Path

from .paths import REPLAYS, ROOT, RUNS, chrome
from .robots import ALL, BANNED, BENCHED, POOL, pick

HARDCODED = ("driver", "advanced")        # played by hardcoded.py, without a model

RATE, SHARED = 60, 120                  # decisions a second of the advanced driver unless --rate is given: the game itself moves 60 times; and of all bots together
LOCK_PORT = 9332                        # held while training runs; the system frees it even after a crash


def take_lock(port=LOCK_PORT):
    s = socket.socket()
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        s.bind(("127.0.0.1", port))
        s.listen(1)
        return s
    except OSError:
        s.close()
        return None


def is_training(port=LOCK_PORT):
    s = take_lock(port)
    if s:
        s.close()
    return s is None


def robot(label):
    for r in ALL:
        if r["label"] not in BANNED and r["label"].lower() == label.strip().lower():
            return r
    raise argparse.ArgumentTypeError(f"no robot {label!r}; `frs-ai robots` lists them")


def room_code(text):
    if not re.fullmatch(r"[A-Za-z0-9]{4}", text):
        raise argparse.ArgumentTypeError("room codes are 4 letters or digits")
    return text.upper()


def count(low, high):
    def parse(text):
        n = int(text)
        if not low <= n <= high:
            raise argparse.ArgumentTypeError(f"must be {low} to {high}")
        return n
    return parse


def rows(name="log.jsonl"):
    log = RUNS / name
    out = []
    for line in log.read_text(encoding="utf8").splitlines() if log.exists() else []:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass                        # a line still being written
    return out


def updates(rs):
    """{model: its update rows}, counting only since that model last started over."""
    out = {"solo": [], "unified": []}
    for r in rs:
        if "imitation" in r or "copied_from" in r or "new" in r:
            out[r.get("model", "solo")] = []
        elif "update" in r:
            out.setdefault(r["model"], []).append(r)
    return out


def summary(rs, last=10):
    """One line per model: how much it has trained and how its scores are moving."""
    out = []
    for m, ups in updates(rs).items():
        if not ups:
            out.append(f"{m:12} no updates yet")
            continue
        mean = lambda xs: sum(r["mean"] for r in xs) / len(xs)
        line = f"{m:12} update {ups[-1]['update']}, {ups[-1]['matches']} matches, last {len(ups[-last:])} updates average {mean(ups[-last:]):.0f}"
        if len(ups) >= 2 * last:
            line += f" (the {last} before: {mean(ups[-2 * last:-last]):.0f})"
        out.append(line)
    return out


def progress(ups):
    """{robot: (matches, average of the earlier half, of the later half)}; halves are None below 4 matches."""
    seen = {}
    for u in ups:
        for name, *rest in {s[0]: s for s in u["scores"]}.values() if "teams" in u else u["scores"]:
            seen.setdefault(name, []).append(rest[1])
    out = {}
    for name, xs in seen.items():
        h = len(xs) // 2
        out[name] = (len(xs), sum(xs[:h]) / h, sum(xs[h:]) / (len(xs) - h)) if len(xs) >= 4 else (len(xs), None, None)
    return out


def by_type(ups):
    """One line per robot type. Each robot is compared only with itself, so strong ones don't hide weak ones."""
    seen, kinds = progress(ups), {r["label"]: r["type"] for r in ALL}
    out = []
    for kind in ("turret", "dumper"):
        mine = {k: v for k, v in seen.items() if kinds.get(k) == kind}
        ready = [(late - early) / max(early, 10) for _, early, late in mine.values() if early is not None]
        text = f"{sum(ready) / len(ready):+.0%} from earlier to later matches, over {len(ready)} robots" if ready else "too few matches per robot to judge"
        out.append(f"  {kind:7} {sum(v[0] for v in mine.values())} matches, {text}")
    return out


def cmd_train(a):
    if a.imitate:
        raise SystemExit("--imitate is no longer needed: a new model starts out playing like the hand-written driver.\n"
                         "Leave it out to continue training. To start over, use `frs-ai wipe` first.")
    lock = take_lock()
    if not lock:
        raise SystemExit("Training is already running. `frs-ai status` shows it, `frs-ai stop` ends it.")
    from .train import main as train
    RUNS.mkdir(exist_ok=True)
    (RUNS / "STOP").unlink(missing_ok=True)
    (RUNS / "TRAINING").touch()         # tells `stop` that it is this copy of the project that is training
    print("Training. Stop it from another terminal with `frs-ai stop`.", flush=True)
    try:
        asyncio.run(train(a))
    finally:
        (RUNS / "TRAINING").unlink(missing_ok=True)
        lock.close()


def cmd_stop(a):
    if not is_training():
        print("Training is not running.")
        return
    RUNS.mkdir(exist_ok=True)
    (RUNS / "STOP").touch()
    if not (RUNS / "TRAINING").exists():
        print(f"Asked, but the training that is running was not started from {ROOT}, or it is an older version.\n"
              "If it does not end within 5 minutes, use `frs-ai stop` in the folder it was started from, or Ctrl+C in its terminal.")
        return
    print("Training will finish its current matches (up to 3 minutes; seconds if a model is learning), save, and exit. Waiting for that;\n"
          "Ctrl+C here only stops the waiting.", flush=True)
    try:
        while is_training():
            time.sleep(1)
    except KeyboardInterrupt:
        print("Not waiting any longer. Training still stops when its matches are over.")
        return
    print("Training has stopped. You can close the bot windows.")


def cmd_wipe(a):
    """Clear everything learned and recorded. Moves it aside unless --delete is given and confirmed."""
    lock = take_lock()                  # held throughout, so training cannot start halfway
    if not lock:
        raise SystemExit("Training is running. Use `frs-ai stop` and wait for it to finish first.")
    try:
        (RUNS / "STOP").unlink(missing_ok=True)
        files = sorted(p for p in RUNS.glob("*") if p.is_file())
        if not files:
            print("Nothing to wipe; the next training starts from zero.")
            return
        print(f"In {RUNS}:")
        for p in files:
            print(f"  {p.name:24}{p.stat().st_size / 1e6:8.1f} MB")
        if a.delete:
            try:
                answer = input("This cannot be undone. Type delete to erase these files: ")
            except EOFError:
                answer = ""
            if answer.strip().lower() != "delete":
                raise SystemExit("Nothing was deleted.")
            for p in files:
                p.unlink()
            print("Deleted. The next training starts from zero.")
            return
        old = RUNS / "old" / time.strftime("%Y-%m-%d-%H%M%S")
        old.mkdir(parents=True)
        for p in files:
            p.rename(old / p.name)
        print(f"Moved to {old}\nThe next training starts from zero. To undo, move the files back.")
    finally:
        lock.close()


def cmd_status(a):
    log = RUNS / "log.jsonl"
    state = "running" if is_training() else "not running"
    if log.exists():
        state += f", last result {(time.time() - log.stat().st_mtime) / 60:.0f} min ago"
    print("Training:", state)
    rs = rows()
    ups = updates(rs)
    for line, m in zip(summary(rs), ups):
        print(line)
        if m in ("solo", "unified") and ups[m]:
            print(*by_type(ups[m]), sep="\n")
    if a.robots:
        for m in ups:
            if ups[m]:
                print(f"\n{m}\n{'robot':10}{'type':8}{'matches':>8}{'earlier':>9}{'later':>7}")
                kinds, show = {r["label"]: r["type"] for r in ALL}, lambda x: "-" if x is None else f"{x:.0f}"
                for name, (n, early, late) in sorted(progress(ups[m]).items(), key=lambda x: -x[1][0]):
                    print(f"{name:10}{kinds.get(name, '?'):8}{n:8}{show(early):>9}{show(late):>7}")
        print()
    if rs and "stopped" in rs[-1]:
        print("It ended because", rs[-1]["stopped"] + ".")
    errors = [r for r in rs[-20:] if "error" in r]
    if errors:
        print(f"{len(errors)} errors in the last {len(rs[-20:])} log lines; latest: {errors[-1]['error'][:160]}")


def thinking(a, bots=1):
    """The options only the advanced driver has: how often it decides, and what is kept of its thoughts."""
    if a.model != "advanced":
        if a.rate or a.watch or a.keep_logs is not None:
            raise SystemExit("--rate, --watch and --keep-logs are only for `--model advanced`.")
        return {}
    if a.watch:
        if a.keep_logs == 0:
            raise SystemExit("--watch needs the log: leave out --keep-logs 0.")
        from .watch import beside
        beside()
    return {"hz": a.rate or min(RATE, SHARED // bots), "keep_logs": a.keep_logs}


def cmd_watch(a):
    from .watch import IDLE, serve
    serve(a.port, not a.no_open, IDLE if a.until_idle else None)


def cmd_play(a):
    if a.model in HARDCODED:
        from . import hardcoded                              # not play.py: this one needs no PyTorch
        return asyncio.run(hardcoded.solo(a.robot or pick(), a.seconds, a.model, **thinking(a)))
    thinking(a)
    from .play import solo
    asyncio.run(solo([a.model] if a.model else ["solo_best", "solo"], a.robot or pick(), a.seconds, bool(a.model)))


def cmd_join(a):
    # Bots brought together are mirrors, like in training, unless you name each robot.
    names = a.robot or [pick()]
    if len(names) not in (1, a.bots):
        raise SystemExit(f"Name one robot for everyone, or exactly {a.bots}.")
    bots = names * a.bots if len(names) == 1 else names
    if a.model in HARDCODED:
        from . import hardcoded
        return asyncio.run(hardcoded.join(a.code, bots, a.wait, a.model, **thinking(a, a.bots)))
    thinking(a)
    from .play import join
    asyncio.run(join([a.model] if a.model else ["unified", "solo"], a.code, bots, a.wait, bool(a.model)))


def cmd_record(a):
    from .human import record
    asyncio.run(record(a.matches))


def cmd_replays(a):
    """Turn replay files into demonstrations. Files already converted are quick to do again and never count twice."""
    from .human import convert
    from .replay import BadReplay
    REPLAYS.mkdir(exist_ok=True)
    files = []
    for p in a.paths or [REPLAYS]:
        if not p.exists():
            raise SystemExit(f"{p} does not exist.")
        files += sorted(p.glob("*.frcreplay")) if p.is_dir() else [p]
    if not files:
        raise SystemExit(f"No .frcreplay files. Put them in {REPLAYS}, or name files or folders.")
    drivers, used = {d.lower() for d in a.driver or []}, 0
    for p in files:
        print(p.name)
        try:
            for r in convert(p, drivers):
                used += "skipped" not in r
                what = "skipped: " + r["skipped"] if "skipped" in r else f"{r['scored']} balls scored, {r['passed']} passed, alliance score {r['score']}"
                print(f"  {r['teams']:5}{r['alliance']:5}{r['robot']:9}{r['driver'][:20]:21}{what}")
        except BadReplay as e:
            print(f"  not used: {e}")
    ready = len(list((REPLAYS / "ready").glob("*.pt")))
    print(f"{used} robot matches converted; {ready} by people are saved. Training does not use them at the moment.")


def history():
    """Every robot's every match, oldest first. Updates from before stats were recorded still give scores."""
    old = []
    for r in rows():
        if r.get("kept") or not ("update" in r or "demo_scores" in r):
            continue
        shown = r["scores"] if "update" in r else r["demo_scores"]
        if isinstance(shown, dict):                 # the very first format: {"254#0": score}
            shown = [[k.split("#")[0], "blue", v] for k, v in shown.items()]
        model = r.get("model", "solo")
        for name, side, score, *more in shown:
            foes = [s for _, al, s, *_ in shown if al != side] if model.startswith("unified") else []
            old.append({"kind": "training" if "update" in r else "demonstration", "model": model, "robot": name, "alliance": side,
                        "score": score, "opp": foes[0] if foes else 0, "foes": len(foes), "hz": r["hz"] if "update" in r else None,
                        "fire_speed": more[0] if more else None, "special": more[1] if len(more) > 1 else None})
    return old + rows("matches.jsonl")


def dashboard_page():
    data = {"rows": history(), "types": {r["label"]: r["type"] for r in ALL}, "made": time.strftime("%Y-%m-%d %H:%M")}
    page = (Path(__file__).parent / "dashboard.html").read_text(encoding="utf8")
    return page.replace("/*DATA*/", json.dumps(data).replace("<", "\\u003c"))


def cmd_dashboard(a):
    RUNS.mkdir(exist_ok=True)
    out = RUNS / "dashboard.html"
    out.write_text(dashboard_page(), encoding="utf8")
    print("Dashboard:", out)
    if not a.no_open:
        webbrowser.open(out.as_uri())


def kind(r):
    if r["type"] == "turret":
        return "turret"
    return f"{'tall' if r['tall'] else 'short'} {r['type']}, shoots out the {r['shoots']}"


def cmd_robots(a):
    print(f"{'robot':10}{'speed':>7}{'fire/s':>8}{'capacity':>10}{'on the move':>13}  type")
    for r in POOL:
        print(f"{r['label']:10}{r['speed']:7.1f}{r['fire']:8.0f}{r['capacity']:10.0f}{r['shoot_on_move']:13.0%}  {kind(r)}")
    print("Only when chosen by name:", ", ".join(sorted(BENCHED)))
    print("Never used:", ", ".join(sorted(BANNED)))


def cmd_check(a):
    try:
        import torch
    except ImportError:
        torch = None
    exe, gpu = chrome(), torch and torch.cuda.is_available()
    print("Python  ", sys.version.split()[0])
    print("PyTorch ", torch.__version__ if torch else "not installed: only `--model driver` and `--model advanced` work")
    if torch:
        print("GPU     ", torch.cuda.get_device_name() if gpu else "none (training works, updates are slower)")
    print("Chrome  ", exe or "NOT FOUND: install Google Chrome, or set FRS_CHROME to its path")
    print("Models  ", ", ".join(sorted(p.name for p in RUNS.glob("*.pt") if not p.name.endswith("demos.pt"))) or "none yet; `frs-ai train` makes them")
    print("Folder  ", ROOT)
    if not exe:
        raise SystemExit(1)


def parser():
    p = argparse.ArgumentParser(prog="frs-ai", description="Train and run AI drivers on frsim.com (never ranked).")
    sub = p.add_subparsers(required=True, metavar="command")

    def add(name, fn, text):
        s = sub.add_parser(name, help=text, description=text)
        s.set_defaults(fn=fn)
        return s
    add("check", cmd_check, "check that this computer is ready")
    s = add("train", cmd_train, "train until stopped, resuming saved models")
    s.add_argument("--mode", choices=("both", "solo", "unified"), default="both", help="which model to train (default: both, in turn)")
    s.add_argument("--robot", type=robot, help="train a copy of the shared model on this robot only, for example 254")
    s.add_argument("--windows", type=count(2, 6), default=4, help="Chrome windows, 2-6 (default 4; 6 allows 3v3)")
    s.add_argument("--imitate", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--rounds", type=int, default=-1, help="stop after this many rounds (default: never)")
    s.add_argument("--seconds", type=float, default=175, help="longest match, in seconds")
    add("stop", cmd_stop, "stop training after the current matches")
    s = add("wipe", cmd_wipe, "clear all models and training data, to start from zero")
    s.add_argument("--delete", action="store_true", help="erase the files for good instead of moving them to runs/old (asks first)")
    s = add("record", cmd_record, "record matches you play yourself, for the AI to learn from")
    s.add_argument("--matches", type=count(1, 1000), help="stop after this many (default: when you close the window)")
    s = add("replays", cmd_replays, "turn frsim replay files into training matches")
    s.add_argument("paths", type=Path, nargs="*", help="files or folders (default: the replays folder)")
    s.add_argument("--driver", action="append", help="learn only from this driver name; repeat for more (default: everyone)")
    s = add("status", cmd_status, "show training progress")
    s.add_argument("--robots", action="store_true", help="also list every robot")
    s = add("dashboard", cmd_dashboard, "open charts of every stat, for all robots or one")
    s.add_argument("--no-open", action="store_true", help="only write runs/dashboard.html")
    s = add("watch", cmd_watch, "see what the advanced driver thinks, live or in the logs of past matches")
    s.add_argument("--port", type=count(1024, 65535), default=9330, help="where the page is served, on this computer only (default 9330)")
    s.add_argument("--no-open", action="store_true", help="do not open the page in your browser")
    s.add_argument("--until-idle", action="store_true", help=argparse.SUPPRESS)

    def add_thinking(s):
        s.add_argument("--rate", type=count(10, 60), help=f"advanced only: decisions a second, 10 to 60 (default {RATE}; with more than two bots {SHARED} shared between them)")
        s.add_argument("--watch", action="store_true", help="advanced only: open the dashboard of what it thinks")
        s.add_argument("--keep-logs", type=count(0, 1000), help="advanced only: how many logs of its thoughts to keep; older ones are deleted (default 30; 0: no log)")
    s = add("play", cmd_play, "watch the AI play one singleplayer match")
    s.add_argument("--robot", type=robot, help='for example 254 or "2910 V2" (default: random)')
    s.add_argument("--model", choices=("solo_best", "solo", "unified", *HARDCODED), help="driver or advanced: a hand-written driver alone, no AI. Default: this robot's own model, then solo_best, then solo")
    s.add_argument("--seconds", type=float, default=175, help="longest match, in seconds")
    add_thinking(s)
    s = add("join", cmd_join, "bring AI bots into your private room")
    s.add_argument("code", type=room_code, help="the room's 4-character code")
    s.add_argument("--bots", type=count(1, 5), default=1, help="how many bots, 1-5 (default 1)")
    s.add_argument("--robot", type=robot, nargs="+", help="one robot for every bot, or one per bot (default: one random robot)")
    s.add_argument("--model", choices=("unified", "solo_best", "solo", *HARDCODED), help="driver or advanced: a hand-written driver alone, no AI. Default: each robot's own model, then unified")
    s.add_argument("--wait", type=float, default=900, help="seconds to wait for you to start (default 900)")
    add_thinking(s)
    add("robots", cmd_robots, "list the robots and their stats")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        a.fn(a)
    except KeyboardInterrupt:
        print("Stopped.")
