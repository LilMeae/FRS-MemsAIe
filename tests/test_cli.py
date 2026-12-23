import argparse

import pytest

from frs_ai import cli
from frs_ai.robots import BANNED


def test_only_one_training_at_a_time():
    s = cli.take_lock(0)
    port = s.getsockname()[1]
    assert cli.is_training(port) and cli.take_lock(port) is None
    s.close()
    assert not cli.is_training(port)


def test_names_and_codes_are_checked():
    assert cli.robot("2910 v2")["label"] == "2910 V2"
    assert cli.room_code("ab12") == "AB12"
    for bad in BANNED | {"nope"}:
        with pytest.raises(argparse.ArgumentTypeError):
            cli.robot(bad)
    for bad in ("ABC", "ABCDE", "AB-1"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli.room_code(bad)


def test_summary_compares_recent_scores_with_earlier_ones():
    rs = [{"model": "solo", "update": i + 1, "matches": 4 * (i + 1), "mean": 10.0 if i < 10 else 30.0} for i in range(20)]
    solo, unified = cli.summary(rs + [{"model": "unified", "error": "x"}])
    assert "80 matches" in solo and "average 30" in solo and "before: 10" in solo
    assert "no updates" in unified


def test_joining_bots_are_mirrors_unless_named(monkeypatch):
    seen = []

    async def fake(names, code, robots, wait):
        seen.append([r["label"] for r in robots])
    monkeypatch.setattr("frs_ai.play.join", fake)
    cli.main(["join", "abcd", "--bots", "3"])
    cli.main(["join", "abcd", "--bots", "2", "--robot", "254", "1690"])
    assert len(seen[0]) == 3 and len(set(seen[0])) == 1
    assert seen[1] == ["254", "1690"]
    with pytest.raises(SystemExit):
        cli.main(["join", "abcd", "--bots", "3", "--robot", "254", "1690"])


def test_train_refuses_to_run_twice_and_clears_an_old_stop(monkeypatch, tmp_path):
    got = []

    async def fake(a):
        got.append(a.demos)
    monkeypatch.setattr("frs_ai.train.main", fake)
    monkeypatch.setattr(cli, "RUNS", tmp_path)
    monkeypatch.setattr(cli, "take_lock", lambda: None)
    with pytest.raises(SystemExit, match="already running"):
        cli.main(["train"])

    class Lock:
        def close(self): pass
    monkeypatch.setattr(cli, "take_lock", lambda: Lock())
    (tmp_path / "STOP").touch()
    cli.main(["train"])
    assert got == [None] and not (tmp_path / "STOP").exists()


def test_new_models_learn_from_the_right_demonstrations(monkeypatch, tmp_path):
    """solo copies solo matches; unified also copies room matches; a saved model is left alone."""
    import asyncio
    import torch
    from frs_ai import train

    calls, copied = [], {}

    class Win:
        def __init__(self, pw, index): self.index, self.gpu = index, "test"
        async def connect(self): return self
        async def host_room(self, r): return "ABCD"
        async def join_room(self, code, r): pass
        async def start_room(self, n): pass

    async def play(w, net, robot, seconds, driver=None, mode="singleplayer"):
        calls.append((mode, driver is not None))
        return ({"rew": torch.full((200,), float(mode == "private_room")), "ego": torch.zeros(200, train.EGO), "act": torch.zeros(200, train.live.S.ACT_DIM)},
                {"robot": "254", "alliance": "blue", "score": 1.0, "hz": 9})

    def imitate(net, demos):
        kinds = {bool(d["rew"][0]) for d in demos}
        copied["unified" if True in kinds else "solo"] = kinds
        return {}
    monkeypatch.setattr(train, "Window", Win)
    monkeypatch.setattr(train, "play", play)
    monkeypatch.setattr(train, "imitate", imitate)
    monkeypatch.setattr(train, "RUNS", tmp_path)
    args = cli.parser().parse_args(["train", "--windows", "2", "--rounds", "0"])
    asyncio.run(train.main(args))
    assert copied == {"solo": {False}, "unified": {False, True}}
    assert calls.count(("singleplayer", True)) == 6 and calls.count(("private_room", True)) == 6
    calls.clear()
    asyncio.run(train.main(args))                        # both saved now: nothing to copy
    (tmp_path / "unified.pt").unlink()
    asyncio.run(train.main(args))                        # recordings exist: copy them, play none
    assert not calls
