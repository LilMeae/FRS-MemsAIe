"""The hand-written driver playing alone."""
import asyncio
import json
import subprocess
import sys

import pytest

from frs_ai import cli, hardcoded, live
from frs_ai.driver import Driver
from frs_ai.paths import ROOT

from test_frs import view


class Win:
    def __init__(self, n_red=0, last=4):
        self.n_red, self.last, self.ticks, self.sent, self.released, self.started = n_red, last, 0, [], False, False

    async def start_solo(self, robot): self.started = True
    async def wait_match(self, *a): self.started = True
    async def release(self): self.released = True
    async def send(self, inp, mode): self.sent.append((inp, mode))

    async def state(self):
        self.ticks += 1
        return dict(view(1, self.n_red), phase="over" if self.ticks > self.last else "shift2")


def bot():
    return cli.robot("2910 V2")


def test_it_runs_without_pytorch():
    """In a fresh Python where importing torch fails."""
    code = ("import sys; sys.modules['torch'] = None\n"
            "from frs_ai import cli, hardcoded\n"
            "async def solo(robot, seconds, name): print('drives', robot['label'])\n"
            "hardcoded.solo = solo\n"
            "cli.main(['play', '--model', 'driver', '--robot', '254'])\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "drives 254" in r.stdout, r.stderr


@pytest.mark.parametrize("mode, n_red", [("singleplayer", 0), ("private_room", 1)])
def test_a_match_sends_what_the_driver_decides(mode, n_red):
    robot, win = next(r for r in live.ALL if r["team"] == view()["robots"][0]["team"]), Win(n_red)
    info = asyncio.run(hardcoded.drive(win, robot, 5, mode))
    v, special, twin = view(1, n_red), live.Special(), Driver(robot)
    v["phase"] = "shift2"
    special.see(v, 0)
    first = live.Intake().apply(live.action_to_input(twin.advise(v, v["robots"][0])))
    assert win.started and win.released and len(win.sent) == 4
    assert win.sent[0] == (first, mode)
    assert (info["score"], info["opp"], info["alliance"], info["steps"]) == (9, 4, "blue", 4)


def test_ranked_is_refused_before_anything_starts():
    win = Win()
    with pytest.raises(live.RankedRefused):
        asyncio.run(hardcoded.drive(win, bot(), 5, "ranked"))
    assert not win.started and not win.sent


def test_controls_are_let_go_after_an_error():
    win = Win()
    with pytest.raises(RuntimeError, match="expected 254"):
        asyncio.run(hardcoded.drive(win, cli.robot("254"), 5))
    assert win.released and not win.sent


def test_join_names_robots_like_the_models_do(monkeypatch):
    seen = []

    async def fake(code, robots, wait, name): seen.append((code, [r["label"] for r in robots]))
    monkeypatch.setattr(hardcoded, "join", fake)
    cli.main(["join", "abcd", "--bots", "2", "--robot", "254", "1690", "--model", "driver"])
    cli.main(["join", "abcd", "--bots", "3", "--model", "driver"])
    assert seen[0] == ("ABCD", ["254", "1690"]) and len(seen[1][1]) == 3 and len(set(seen[1][1])) == 1


def test_matches_are_kept_for_the_dashboard(monkeypatch, tmp_path):
    monkeypatch.setattr(hardcoded, "RUNS", tmp_path)
    hardcoded.keep({"robot": "254", "alliance": "blue", "score": 9.0, "hz": 10.0, "stats": {"opp": 4}}, "driver", True)
    row = json.loads((tmp_path / "matches.jsonl").read_text())
    assert (row["kind"], row["model"], row["room"], row["score"], row["opp"]) == ("play", "driver", True, 9.0, 4)
