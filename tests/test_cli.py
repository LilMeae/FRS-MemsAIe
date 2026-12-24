import json
import argparse

import pytest

from frs_ai import cli
from frs_ai.model import EGO, OTHER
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

    async def fake(names, code, robots, wait, exact):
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
        got.append(a.rounds)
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
    assert got == [-1] and not (tmp_path / "STOP").exists()


def test_stop_waits_for_the_end_and_notices_another_copy(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "RUNS", tmp_path)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    left = [True, True, True, False]
    monkeypatch.setattr(cli, "is_training", lambda: left.pop(0))
    (tmp_path / "TRAINING").touch()
    cli.main(["stop"])
    assert not left and (tmp_path / "STOP").exists() and "has stopped" in capsys.readouterr().out
    (tmp_path / "TRAINING").unlink()
    monkeypatch.setattr(cli, "is_training", lambda: True)
    cli.main(["stop"])
    assert "was not started from" in capsys.readouterr().out


def test_progress_compares_each_robot_with_itself():
    row = lambda i, a, b: {"model": "solo", "update": i, "matches": i, "mean": 1, "scores": [["254", "blue", a, 0, 0], ["1690", "blue", b, 0, 0]]}
    old = [row(1, 9999.0, 9999.0), {"model": "solo", "imitation": {}}]          # before a restart: ignored
    ups = cli.updates(old + [row(i, 400.0 if i < 3 else 200.0, 20.0 if i < 3 else 40.0) for i in range(1, 5)])["solo"]
    assert cli.progress(ups) == {"254": (4, 400, 200), "1690": (4, 20, 40)}
    turret, dumper = cli.by_type(ups)
    assert "+100%" in turret and "-50%" in dumper                               # 1690 turret, 254 dumper
    assert "too few" in cli.by_type(ups[:2])[0]


def test_a_room_match_counts_once_per_robot():
    ups = [{"update": 1, "teams": "1v1", "scores": [["254", "blue", 10.0, 0, 0], ["254", "red", 30.0, 0, 0]]}]
    assert cli.progress(ups)["254"][0] == 1


def test_specialists_copy_the_shared_model_and_leave_it_alone(monkeypatch, tmp_path):
    import asyncio
    import torch
    from frs_ai import play, train

    class Win:
        def __init__(self, pw, index): self.index, self.gpu, self.closed = index, "test", False
        async def connect(self): return self
    used = []

    async def match(w, net, robot, seconds, mode="singleplayer"):
        used.append(robot["label"])
        n = 128
        return ({"ego": torch.randn(n, EGO), "oth": torch.zeros(n, 5, OTHER), "grid": torch.zeros(n, 2, 16, 32, dtype=torch.uint8),
                 "act": torch.zeros(n, train.live.S.ACT_DIM), "logp": torch.zeros(n), "val": torch.zeros(n), "rew": torch.rand(n)},
                {"robot": robot["label"], "alliance": "blue", "score": 50.0, "hz": 9, "fire_speed": None, "special": 0})
    for m in (train, play):
        monkeypatch.setattr(m, "RUNS", tmp_path)
    monkeypatch.setattr(train, "Window", Win)
    monkeypatch.setattr(train, "play", match)
    args = cli.parser().parse_args(["train", "--robot", "2910 V2", "--mode", "solo", "--windows", "2", "--rounds", "1"])
    with pytest.raises(SystemExit, match="specialise"):
        asyncio.run(train.main(args))
    shared = train.Learner("solo")
    shared.save()
    before = (tmp_path / "solo.pt").read_bytes()
    asyncio.run(train.main(args))
    assert used == ["2910 V2"] * 2 and (tmp_path / "solo.pt").read_bytes() == before
    assert play.load(["solo_best", "solo"], cli.robot("2910 V2"))[1] == "solo-2910-V2.pt"
    assert play.load(["solo_best", "solo"], cli.robot("254"))[1] == "solo.pt"
    assert play.load(["solo"], cli.robot("2910 V2"), exact=True)[1] == "solo.pt"
    with pytest.raises(SystemExit):
        cli.main(["train", "--robot", "254", "--imitate"])


def test_closed_windows_are_reopened_unless_all_are_closed(monkeypatch, tmp_path):
    import asyncio
    from frs_ai import train
    opened, played = [], []

    class Win:
        def __init__(self, pw, index): self.index, self.gpu, self.closed = index, "test", True
        async def connect(self):
            opened.append(self.index)
            self.closed = False
            return self

    async def match(w, net, robot, seconds, mode="singleplayer"):
        played.append(w.index)
        w.closed = w.index == 1 or len(played) > 2                  # one window closes, then both
        raise RuntimeError("closed")
    monkeypatch.setattr(train, "Window", Win)
    monkeypatch.setattr(train, "play", match)
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr(train.asyncio, "sleep", lambda s, real=asyncio.sleep: real(0))
    train.Learner("solo").save()
    asyncio.run(asyncio.wait_for(train.main(cli.parser().parse_args(["train", "--mode", "solo", "--windows", "2"])), 60))
    assert opened == [0, 1, 1] and played == [0, 1, 0, 1]
    assert "every bot window was closed" in (tmp_path / "log.jsonl").read_text()


def test_dashboard_holds_old_and_new_matches(monkeypatch, tmp_path):
    import json
    from frs_ai.stats import record
    monkeypatch.setattr(cli, "RUNS", tmp_path)
    old = [{"demo_scores": {"254#0": 50.0}, "hz": [8]},
           {"model": "unified", "update": 1, "matches": 1, "mean": 15, "hz": 8, "teams": "1v1", "scores": [["254", "blue", 10.0, 0.5, 3], ["254", "red", 20.0, None, 1]]},
           {"model": "solo", "update": 9, "matches": 1, "mean": 1, "hz": 8, "kept": True, "scores": [["254", "blue", 1.0, 0, 0]]}, {"window": 0, "error": "x"}]
    (tmp_path / "log.jsonl").write_text("\n".join(map(json.dumps, old)))
    record(tmp_path / "matches.jsonl", {"kind": "training", "model": "</script>", "robot": "1690", "score": 5})
    h = cli.history()
    assert [(r["robot"], r["score"]) for r in h] == [("254", 50), ("254", 10), ("254", 20), ("1690", 5)]     # no match twice
    assert (h[1]["opp"], h[1]["foes"], h[0]["foes"]) == (20, 1, 0)
    page = cli.dashboard_page()
    data = page.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(data)["rows"] == h and json.loads(data)["types"]["1690"] == "turret"


def test_wipe_moves_or_deletes_only_after_checks(monkeypatch, tmp_path):
    class Lock:
        def close(self): pass
    monkeypatch.setattr(cli, "RUNS", tmp_path)
    fill = lambda: [(tmp_path / n).write_text(n) for n in ("solo.pt", "solo-254.pt", "demos.pt", "log.jsonl")]
    left = lambda: sorted(p.name for p in tmp_path.iterdir() if p.is_file())
    fill()
    monkeypatch.setattr(cli, "take_lock", lambda: None)
    with pytest.raises(SystemExit, match="running"):
        cli.main(["wipe"])
    assert len(left()) == 4
    monkeypatch.setattr(cli, "take_lock", lambda: Lock())
    cli.main(["wipe"])
    kept, = (tmp_path / "old").iterdir()
    assert not left() and (kept / "solo-254.pt").read_text() == "solo-254.pt"
    cli.main(["wipe"])                                   # nothing left: harmless
    fill()
    monkeypatch.setattr("builtins.input", lambda _: "no")
    with pytest.raises(SystemExit, match="Nothing was deleted"):
        cli.main(["wipe", "--delete"])
    assert len(left()) == 4
    monkeypatch.setattr("builtins.input", lambda _: "delete")
    cli.main(["wipe", "--delete"])
    assert not left() and len(list(kept.iterdir())) == 4  # earlier archives survive


def test_stop_between_rounds_still_learns_from_those_played(monkeypatch, tmp_path):
    import asyncio
    import torch
    from frs_ai import train
    learned = []

    class Win:
        def __init__(self, pw, index): self.index, self.gpu, self.closed = index, "test", False
        async def connect(self): return self

    async def play(w, net, robot, seconds, mode="singleplayer"):
        (tmp_path / "STOP").touch()
        return {"rew": torch.zeros(200)}, {"robot": "254", "alliance": "blue", "score": 1.0, "hz": 9, "fire_speed": 0, "special": 0}
    for name, value in (("Window", Win), ("play", play), ("ppo", lambda net, opt, trs, **k: learned.append((len(trs), k["critic_only"])) or {}), ("RUNS", tmp_path), ("rescale", lambda t, u, r: t)):
        monkeypatch.setattr(train, name, value)
    asyncio.run(train.main(cli.parser().parse_args(["train", "--windows", "2"])))
    assert learned == [(2, True)] and train.Learner("solo").st["updates"] == 1    # a new model first only learns to predict


def test_models_from_before_the_suggestions_are_kept_and_still_play(monkeypatch, tmp_path):
    import torch
    from frs_ai import play, train
    for m in (train, play):
        monkeypatch.setattr(m, "RUNS", tmp_path)
    train.Learner("solo").save()
    assert train.set_aside() is None
    old = torch.load(tmp_path / "solo.pt", weights_only=True)
    old["net"] = {k: v for k, v in old["net"].items() if k != "follows"}
    old["net"]["ego.0.weight"] = old["net"]["ego.0.weight"][:, :-train.live.S.ACT_DIM]
    torch.save(old, tmp_path / "solo.pt")
    for f in ("matches.jsonl", "demos.pt", "TRAINING"):
        (tmp_path / f).touch()
    net = play.load(["solo"], cli.robot("254"))[0]
    x = torch.randn(3, EGO), torch.zeros(3, 5, OTHER), torch.zeros(3, 2, 16, 32)
    same = (torch.cat([x[0][:, :-10], torch.randn(3, 10)], 1), *x[1:])
    assert not net.follows and torch.equal(net(*x)[0], net(*same)[0])             # it takes no notice of suggestions
    folder = train.set_aside()
    assert {p.name for p in folder.iterdir()} == {"solo.pt", "matches.jsonl", "demos.pt"}
    assert (tmp_path / "TRAINING").exists() and not train.Learner("solo").loaded


def test_every_robot_has_a_turn_before_any_repeats():
    from frs_ai.robots import POOL, deal

    names, left = sorted(r["label"] for r in POOL), []
    first, second = ([deal(left)["label"] for _ in POOL] for _ in range(2))
    assert sorted(first) == sorted(second) == names and first != second
    left[:] = ["2056 V1", "254"]                             # saved before a robot was left out of the pool
    assert deal(left)["label"] == "254" and deal(left)["label"] in names and len(left) == len(names) - 1


def test_every_window_plays_in_every_round(monkeypatch, tmp_path):
    """Windows left over from a room match play another one, or a solo match for the solo model."""
    import asyncio
    import torch
    from frs_ai import train
    from frs_ai.robots import POOL

    assert [train.share(n, 6) for n in range(2, 7)] == [[2, 4], [3, 3], [4, 2], [5, 1], [6]]
    assert train.share(2, 2) == [2] and train.share(3, 4) == [3, 1] and train.share(2, 5) == [2, 3]
    played, rooms, learned, broken = [], [], [], set()

    class Win:
        def __init__(self, pw, index): self.index, self.gpu, self.closed = index, "test", False
        async def connect(self): return self
        async def host_room(self, r):
            if self.index in broken:
                raise RuntimeError("no private room code appeared")
            rooms.append([self.index]); return str(len(rooms) - 1)
        async def join_room(self, code, r): rooms[int(code)].append(self.index)
        async def start_room(self, n): assert n == len(rooms[-1])

    async def play(w, net, robot, seconds, mode="singleplayer"):
        played.append((w.index, mode, net.pi.bias[0].item()))
        side = "red" if mode == "private_room" and any(w.index in r[1::2] for r in rooms[-2:]) else "blue"
        return ({"rew": torch.zeros(200), "ego": torch.zeros(200, EGO), "act": torch.zeros(200, train.live.S.ACT_DIM), "solo": torch.tensor(mode == "singleplayer")},
                {"robot": "254", "alliance": side, "score": 1.0, "hz": 9, "fire_speed": 0, "special": 0})

    def ppo(net, opt, trs, **k):
        learned.append([bool(t["solo"]) for t in trs])
        return {}
    for name, value in (("Window", Win), ("play", play), ("ppo", ppo), ("RUNS", tmp_path), ("rescale", lambda t, u, r: t)):
        monkeypatch.setattr(train, name, value)
    for name, mark in (("solo", 1.0), ("unified", 2.0)):     # saved models, told apart by one number
        L = train.Learner(name)
        L.net.pi.bias.data[0] = mark
        L.st["rounds"] = 3                                   # the next room round is 3v2
        L.st["warm"] = 0
        L.save()
    asyncio.run(train.main(cli.parser().parse_args(["train", "--windows", "6", "--rounds", "9"])))
    rounds = [sorted(played[i:i + 6]) for i in range(0, 54, 6)]
    assert len(played) == 54 and all([p[0] for p in r] == list(range(6)) for r in rounds)
    assert rounds[3] == [(i, "private_room", 2.0) for i in range(5)] + [(5, "singleplayer", 1.0)]
    assert learned == [[True] * 18, [False] * 17, [True] * 19]     # three rounds each; the extra solo match went to the solo model
    log = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [x["teams"] for x in log if "teams" in x] == ["3v2 + solo + 3v3 + 1v1 + 2v2"]
    for name, turns in (("solo", 37 % len(POOL)), ("unified", 4)):       # a room takes one turn; the turns are saved with the model
        assert len(train.Learner(name).st["robots"]) == len(POOL) - turns
    history = [json.loads(x) for x in (tmp_path / "matches.jsonl").read_text().splitlines()]
    assert len(history) == 54 and {(h["model"], h["update"]) for h in history} == {("solo", 1), ("unified", 1), ("solo", 2)}

    played.clear(); learned.clear(); rooms.clear()
    broken.add(0)                                            # the first room does not open: its windows play solo
    asyncio.run(train.main(cli.parser().parse_args(["train", "--windows", "6", "--rounds", "1", "--mode", "unified"])))
    assert sorted(p[0] for p in played) == list(range(6)) and learned[0].count(True) >= 2
    broken.clear(); played.clear(); learned.clear(); rooms.clear()
    asyncio.run(train.main(cli.parser().parse_args(["train", "--windows", "6", "--rounds", "1", "--mode", "unified"])))
    assert sum(len(r) for r in rooms) == 6 and learned == [[False] * 6]
