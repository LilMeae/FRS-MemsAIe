"""Matches by people: replay files, recordings, and how training uses them. All data here is made up."""
import asyncio
import json
import math
import struct

import numpy as np
import pytest
import torch

from frs_ai import cli, human, live, replay, train
from frs_ai.model import Policy
from test_frs import view

TOP = 4.39                                               # 254's speed


def match(n=2100, robots=((254, "blue"),), drive=lambda t: (0.0, 0.0), fire=lambda i: False):
    """A made-up replay as bytes: robots move as `drive` says (m/s, blue's side) and shoot when `fire` says."""
    heads = [{"id": 10 + k, "team": t, "alliance": a, "name": f"driver{k}", "partsLen": 7, "netLen": k} for k, (t, a) in enumerate(robots)]
    score = lambda p: {a: {"total": p if a == "blue" else 0, "towerTele": 0, "towerAuto": 0} for a in ("blue", "red")}
    info = lambda ph, p: {"phase": ph, "score": score(p), "hubs": {a: {"active": True} for a in ("blue", "red")}, "firstInactive": None,
                          "drivers": [{"robot": h["id"], "fuel": p, "fed": 0} for h in heads]}
    header = json.dumps({"meta": {"v": 1}, "start": {"robots": heads}, "metas": [[0, info("countdown", 0)], [30, info("auto", 0)], [300, info("shift1", 7)], [n - 3, info("done", 9)]]}).encode()
    frames, old, at = [], None, [np.array([-5.0, -1.0 + 2 * k]) for k in range(len(robots))]
    balls = np.array([[100 * i, 150, -50 * i] for i in range(6)])
    for i in range(n):
        nums = []
        for k, h in enumerate(heads):
            side = 1 if h["alliance"] == "blue" else -1
            v = side * np.array(drive(i / 30))
            at[k] = at[k] + v / 30
            nums += [int(at[k][0] * 2000), 0, int(at[k][1] * 2000), 0, 0, 0, 32767, int(v[0] * 1000), 0, int(v[1] * 1000), 0, 128 | fire(i), 1500, 20, 72] + [0] * (7 + k)
        nums = np.array(nums + [0] * 10, "<i2")
        head = struct.pack("<HHIfff", 3 if i % 40 == 0 else 4, 3, 2 * i, 20.0, 20.0, 0.0)
        b = balls + [i % 5, 0, 0]
        if i % 40 == 0:
            body = struct.pack("<HH", 1, 0) + struct.pack("<H", len(nums)) + nums.tobytes() + struct.pack("<H", 6)
            body += b"".join(struct.pack("<H3h4b", j | (2 << 12 if j == 5 else 0), *map(int, b[j]), 0, 0, 0, 127) for j in range(6)) + bytes(24)
        else:
            runs, last, count = b"", 0, 0
            ch = np.flatnonzero(nums != old)
            for j in ch:
                gap = int(j) - last
                while gap > 255:
                    runs, gap, count = runs + bytes([255, 0]), gap - 255, count + 1
                runs, last, count = runs + bytes([gap, 1]) + nums[j:j + 1].tobytes(), int(j) + 1, count + 1
            step = b - before
            body = struct.pack("<H", count) + runs
            body += struct.pack("<H", 1) + struct.pack("<H3h4b", 0, *map(int, b[0]), 0, 0, 0, 127)              # one ball in each of the four forms
            body += struct.pack("<H", 1) + struct.pack("<H3b4b", 1, *map(int, step[1]), 0, 0, 0, 127)
            body += struct.pack("<H", 1) + struct.pack("<H3h2b", 2, *map(int, b[2]), 0, 0)
            body += struct.pack("<H", 3) + b"".join(struct.pack("<H3b2b", j | (2 << 12 if j == 5 else 0), *map(int, step[j]), 0, 0) for j in (3, 4, 5))
        frames.append(head + body)
        old, before = nums, b
    return b"RBRP\x02" + struct.pack("<I", len(header)) + header + struct.pack("<I", n) + b"".join(struct.pack("<I", len(f)) + f for f in frames)


def circle(t):
    return 0.6 * TOP * math.cos(t), 0.6 * TOP * math.sin(t)


def test_every_kind_of_change_is_read(tmp_path):
    p = tmp_path / "a.frcreplay"
    p.write_bytes(match(130, drive=circle))
    _, frames = replay.read(p)
    for i, (clock, nums, balls, where) in enumerate(replay.decode(frames)):
        assert balls.tolist() == [[100 * j + i % 5, 150, -50 * j] for j in range(6)] and where.tolist() == [0] * 5 + [2]
        assert abs(nums[7] / 1000 - circle(i / 30)[0]) < 0.002 and clock == 20


@pytest.mark.parametrize("damage, says", [(lambda b: b"PNG" + b, "not a frsim"), (lambda b: b[:4] + b"\x03" + b[5:], "version 3"),
                                          (lambda b: b[:-50], "damaged"), (lambda b: b + b"x", "damaged")])
def test_damaged_files_are_refused(tmp_path, damage, says):
    p = tmp_path / "a.frcreplay"
    p.write_bytes(damage(match(50)))
    with pytest.raises(replay.BadReplay, match=says):
        human.convert(p)


def test_controls_come_back_from_the_motion(tmp_path):
    p = tmp_path / "a.frcreplay"
    p.write_bytes(match(600, ((254, "blue"), (254, "red")), circle, lambda i: 300 <= i < 330 or 340 <= i < 360))
    vs, acts, robots = replay.views(p)
    assert len(vs) == 200 and vs[0]["phase"] == "countdown" and vs[-1]["phase"] == "done" and vs[150]["score"]["blue"]["total"] == 7
    for r in robots:                                         # both alliances steer from their own side
        a = acts[r["id"]]
        want = np.array([math.atan2(*circle((3 * i + 2) / 30)[::-1]) for i in range(10, 190)])
        got = np.arctan2(a[10:190, 1], a[10:190, 0])
        assert np.abs(np.angle(np.exp(1j * (got - want)))).max() < 0.2
        on = np.flatnonzero(a[:, 4])                         # one press, from a little before the first ball to the last
        assert on[0] == 97 and on[-1] == 119 and len(on) == 23
        assert a[:, 3].all() and not a[:, 5:].any()


def test_turning_uses_the_sign_the_game_expects():
    yaw = np.linspace(0, 20, 300)                            # turning up at 2 rad/s
    a = replay.controls(np.zeros((300, 2)), np.zeros((300, 2)), yaw, np.zeros(300, bool), np.zeros(300), TOP, 1)
    assert (a[5:290, 2] < -0.3).all() and live.action_to_input(a[100])["turn"] > 0


def test_a_replay_becomes_one_match_per_robot_without_names(tmp_path):
    p = tmp_path / "a.frcreplay"
    p.write_bytes(match(robots=((254, "blue"), (74152, "blue"), (1690, "red"), (4242, "red")), drive=circle))
    got = human.convert(p)
    assert [r.get("skipped") for r in got] == [None, "excluded robot", None, "unknown robot"] and got[0]["teams"] == "2v2"
    human.convert(p)                                         # again: not counted twice
    files = list((human.REPLAYS / "ready").glob("*.pt"))
    assert len(files) == 2 and not any(b"driver0" in f.read_bytes() for f in files)
    a, b = human.load(room=True)
    assert sorted([float(a["win"]), float(b["win"])]) == [-1, 1] and {float(a["score"]), float(b["score"])} == {9, 0}
    assert not human.load(room=False) and len(human.load(label="1690")) == 1
    net = Policy()                                           # the same shapes as the AI's own matches
    assert net(a["ego"][:4], a["oth"][:4], a["grid"][:4])[0].shape[0] == 4 and len(a["rew"]) == len(a["act"]) == 689


def test_idle_short_and_other_drivers_are_left_out(tmp_path):
    p = tmp_path / "a.frcreplay"
    p.write_bytes(match())
    assert "idle" in human.convert(p)[0]["skipped"]
    p.write_bytes(match(900, drive=circle))
    assert "minute" in human.convert(p)[0]["skipped"]
    p.write_bytes(match(drive=circle))
    assert "driver" in human.convert(p, {"somebody else"})[0]["skipped"] and "skipped" not in human.convert(p, {"driver0"})[0]


def test_the_replays_command_reports_and_survives_bad_files(tmp_path, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "a.frcreplay").write_bytes(b"nonsense")
    (folder / "b.frcreplay").write_bytes(match(drive=circle))
    cli.main(["replays", str(folder)])
    out = capsys.readouterr().out
    assert "not used: not a frsim replay" in out and "1 robot matches converted; 1 by people" in out
    with pytest.raises(SystemExit, match="does not exist"):
        cli.main(["replays", str(tmp_path / "nowhere")])


def test_inputs_and_actions_are_opposites():
    a = [0.5, -0.25, 0.75, 1, 0, 0, 1, 0]
    assert human.input_to_action(live.action_to_input(a)) == a


@pytest.mark.parametrize("mode, field, end, says", [("singleplayer", True, "done", "Saved"), ("multiplayer", True, "done", "Saved"), ("ranked", True, "done", "ranked"),
                                                    (None, True, "done", "mode"), ("singleplayer", False, "done", "field-relative"), ("singleplayer", True, "shift2", "left early")])
def test_recording_a_person(monkeypatch, mode, field, end, says):
    """The person's inputs are saved with what they saw just before them. Ranked is never saved."""
    async def no_wait(self): pass
    monkeypatch.setattr(train.Pace, "wait", no_wait)
    n = 700

    class Page:
        i = 0
        async def evaluate(self, js):
            self.i += 1
            return {**live.action_to_input([1, self.i / 1000, 0, 1, 0, 0, 0, 0]), "mode": mode, "field": field}

    class Win:
        page = Page()
        async def state(self):
            i = self.page.i
            v = view(1, 1)
            return dict(v, phase="countdown" if i < 5 else "auto" if i < 100 else "shift1" if i < n else end, robots=v["robots"] if i < n or end == "done" else [])
    steps, me, m, f = asyncio.run(human.watch(Win()))
    assert me == 0 and steps[0][0]["phase"] == "auto"
    assert abs(steps[0][1][1] - 0.006) < 1e-6                # look 5 saw the start; look 6 brings the inputs made after it
    assert says in human.judge(steps, me, m, f)
    assert len(human.load()) == (says == "Saved")


def batch(n, push):
    return {"ego": torch.randn(n, train.STATE + train.STATS + 12), "oth": torch.zeros(n, 5, train.OTHER), "grid": torch.zeros(n, 2, 16, 32, dtype=torch.uint8),
            "act": torch.tensor([[push, 0, 0, 1, 0, 0, 0, 0, 0.0]]).repeat(n, 1), "rew": torch.zeros(n)}


def test_people_outweigh_the_simple_driver():
    torch.manual_seed(0)
    net = Policy().to(train.DEV)
    train.imitate(net, [batch(2000, -0.8)], epochs=6, people=[batch(400, 0.8)])
    x = batch(200, 0)
    out = torch.tanh(net(*(x[k].to(train.DEV) for k in ("ego", "oth", "grid")))[0][:, 0]).mean()
    assert out > 0.1                                         # 0.14 to 0.30 depending on the seed; it would be below zero if they did not


def test_training_is_pulled_towards_people_but_not_about_the_special():
    torch.manual_seed(0)
    net = Policy().to(train.DEV)
    people = train.stack([batch(500, 0.8)])
    before = train.unlike(net, people).item()
    x = batch(300, 0)
    with torch.no_grad():
        a, lp, v = net.act(*(x[k].to(train.DEV) for k in ("ego", "oth", "grid")))
    tr = {**x, "act": a.cpu(), "logp": lp.cpu(), "val": v.cpu()}
    train.ppo(net, torch.optim.Adam(net.parameters(), lr=1e-4), [tr], people=people, pull=1.0)
    assert train.unlike(net, people).item() < before
    net.zero_grad()
    train.unlike(net, people).backward()
    assert net.pi.weight.grad[7].abs().sum() == 0 and train.stack([]) is None


def test_wiping_keeps_matches_by_people(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "RUNS", tmp_path / "runs")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "solo.pt").write_text("x")
    human.keep({"act": torch.zeros(1)}, "a")
    monkeypatch.setattr(cli, "take_lock", lambda: type("Lock", (), {"close": lambda self: None})())    # real training may be running
    cli.main(["wipe"])
    assert (human.REPLAYS / "ready" / "a.pt").exists() and not (tmp_path / "runs" / "solo.pt").exists()
