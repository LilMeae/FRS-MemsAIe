"""What the advanced driver thinks, its logs and the dashboard that shows them; and deciding more often than 10 times a second."""
import asyncio
import gzip
import json
import math
import random
import threading
import urllib.error
import urllib.request

import pytest

from frs_ai import cli, hardcoded, live, thoughts, watch
from frs_ai.advanced import AdvancedDriver
from frs_ai.paths import ROOT

from test_advanced import bot, match, moved
from test_frs import robot, view


def game(d, seconds, hz, foes=(), fuel=None, phase="shift2", active=True, log=None, start=(-1.0, 0.5), hop=10):
    """Let it play on the small field, deciding hz times a second. Returns the sticks of every tenth of a second."""
    rng = random.Random(3)
    v = match([bot(0, "254", *start, hop=hop), *foes], fuel or [(rng.uniform(-2, 2), rng.uniform(-3, 3)) for _ in range(150)], active=active, phase=phase)
    d.t, me, out = 10 / hz, v["robots"][0], []
    for i in range(int(seconds * hz)):
        a = d.advise(v, me)
        if log:
            log.add(v, me, d, live.action_to_input(a), (1, 1))
        if d.b:
            (x, _, z), (nx, nz) = me["pos"], moved(me, a)
            me["pos"], me["vel"] = [nx, 0, nz], [(nx - x) * 10, 0, (nz - z) * 10]
            v["clock"] -= 0.1
            out.append(a)
    return out


@pytest.mark.parametrize("hz", [10, 20, 30, 60])
def test_a_beat_is_a_tenth_of_a_second_at_any_rate(hz):
    d, beats = AdvancedDriver(robot("254"), hz), 0
    for _ in range(3 * hz):
        d.beat()
        beats += d.b
    assert abs(beats - 30) <= 1


def test_beats_keep_up_with_an_uneven_rate():
    d, rng, total, beats = AdvancedDriver(robot("254")), random.Random(1), 0.0, 0
    for _ in range(2000):
        d.t = rng.uniform(0.1, 0.8)
        d.beat()
        total, beats = total + d.t, beats + d.b
    assert abs(beats - total) < 1.5


def test_what_it_sent_counts_by_time_not_by_decisions():
    slow, fast = AdvancedDriver(robot("254")), AdvancedDriver(robot("254"), 50)
    slow.sticks = [(1.0, [0.2, 0, 0]), (1.0, [1.0, 0, 0])]
    fast.sticks = [(0.2, [0.2, 0, 0])] * 5 + [(0.2, [1.0, 0, 0])] * 5
    assert slow.sent(0, 0.34, 1.34) == pytest.approx(fast.sent(0, 0.34, 1.34)) == pytest.approx(0.66 * 1.0 + 0.34 * 0.2)
    assert slow.sent(0, 0.0, 2.0) == pytest.approx(0.6)


@pytest.mark.parametrize("hz", [10, 60])
def test_stick_pressure_and_waiting_last_as_long_at_any_rate(hz):
    """It barely moves for a second and a half: then it is stuck, whatever the rate."""
    d = AdvancedDriver(robot("254"), hz)
    v = match([bot(0, "254", -1.0, 0.5, hop=10, yaw=math.pi)], [(1.5, 0.5)] * 30, active=True)
    ticks = 0
    while not d.escape[0] and ticks < 10 * hz:
        d.advise(v, v["robots"][0])
        ticks += 1
    assert 1.2 < ticks / hz < 2.5


def test_the_basic_driver_and_models_keep_their_rate():
    class Win:
        started = False
        async def start_solo(self, r): self.started = True
    w = Win()
    with pytest.raises(ValueError):
        asyncio.run(hardcoded.drive(w, robot("254"), 1, name="driver", hz=30))
    with pytest.raises(ValueError):
        asyncio.run(hardcoded.drive(w, robot("254"), 1, name="advanced", hz=61))
    assert not w.started
    with pytest.raises(SystemExit):
        cli.main(["play", "--model", "driver", "--rate", "30"])
    with pytest.raises(SystemExit):
        cli.main(["play", "--rate", "30"])


class Win:
    """A match of so many views, with the special pressed at the 30th decision."""
    def __init__(self, n, stall=()): self.left, self.sent, self.stall, self.clock = n, [], stall, 100.0
    async def start_solo(self, r): pass
    async def release(self): pass
    async def send(self, inp, mode): self.sent.append(inp)

    async def state(self):
        self.left -= 1
        if len(self.sent) not in self.stall:
            self.clock -= 0.02
        return dict(view(1, 0), phase="over" if self.left < 0 else "shift2", clock=self.clock)


@pytest.mark.parametrize("stall", [(), range(30, 40)])
def test_a_press_lasts_until_the_game_saw_it_and_the_rate_is_kept(monkeypatch, stall):
    """Live, the game once stalled for 0.14 seconds during a press and missed it: a 1678 played auto with its hopper folded."""
    class Presses(AdvancedDriver):
        n = 0
        def advise(self, v, me):
            self.n += 1
            a = super().advise(v, me)
            a[7] = float(self.n == 30)
            return a
    monkeypatch.setitem(hardcoded.DRIVERS, "advanced", Presses)
    r, w = next(q for q in live.ALL if q["team"] == view()["robots"][0]["team"]), Win(90, stall)
    info = asyncio.run(hardcoded.drive(w, r, 20, name="advanced", hz=50, keep_logs=0))
    held = [i for i, s in enumerate(w.sent) if s["block"]]
    assert held[0] == 29 and 3 <= len(held) - len(stall) <= 7 and held == list(range(29, 29 + len(held))) and info["special"] == 1
    assert info["steps"] == 90 and 35 < info["hz"] <= 55


def test_a_match_leaves_a_log(monkeypatch, tmp_path):
    r, w = next(q for q in live.ALL if q["team"] == view()["robots"][0]["team"]), Win(12)
    asyncio.run(hardcoded.drive(w, r, 5, name="advanced"))
    (path,) = thoughts.logs()
    lines = [json.loads(x) for x in gzip.open(path, "rt")]
    assert lines[0]["about"]["robot"] == r["label"] and len(lines) == 14 and lines[-1]["end"]["steps"] == 12
    assert not list(thoughts.LOGS.glob("*.jsonl"))


def test_a_mistake_in_the_log_does_not_end_the_match(monkeypatch, capsys):
    monkeypatch.setattr(thoughts, "headline", lambda *a: 1 / 0)
    r, w = next(q for q in live.ALL if q["team"] == view()["robots"][0]["team"]), Win(12)
    assert asyncio.run(hardcoded.drive(w, r, 5, name="advanced"))["steps"] == 12
    assert capsys.readouterr().out.count("No log") == 1


def test_no_log_if_not_wanted_nor_of_the_basic_driver():
    r = next(q for q in live.ALL if q["team"] == view()["robots"][0]["team"])
    asyncio.run(hardcoded.drive(Win(3), r, 5, name="advanced", keep_logs=0))
    asyncio.run(hardcoded.drive(Win(3), r, 5, name="driver"))
    assert thoughts.logs() == []


@pytest.mark.parametrize("phase, active, foe, start, hop", [("shift2", True, None, (-1.0, 0.5), 10), ("shift2", False, (1.6, 1.0), (2.0, 1.0), 60), ("auto", True, (3.0, 2.0), (-3.4, 3.4), 8),
                                                            ("shift3", False, (6.0, 0.0), (0.0, 1.5), 70), ("endgame", True, (-2.0, 1.5), (-1.0, 1.5), 74)])
def test_everything_it_thinks_has_words(phase, active, foe, start, hop):
    """Every variable in a log is explained in the dashboard, and each decision has a reason."""
    foes = [bot(1, "1678", *foe, alliance="red", hop=60)] if foe else []
    log = thoughts.Log(robot("254"), "private_room", 10)
    game(AdvancedDriver(robot("254")), 4, 10, foes, phase=phase, active=active, log=log, start=start, hop=hop)
    rows = [json.loads(x) for x in gzip.open(log.close({"score": 1}), "rt")][1:-1]
    assert {k for r in rows for k in r["vars"]} <= set(thoughts.WORDS)
    assert all(r["say"] and r["why"] and len(r["goal"]) == 2 and len(r["robots"]) == 1 + len(foes) for r in rows)
    assert sum("fuel" in r for r in rows) >= 1 and "vars" in rows[-1] and len(rows[-1]["vars"]) < len(rows[0]["vars"])


def test_every_word_belongs_to_a_variable():
    d = AdvancedDriver(robot("254"))
    game(d, 0.1, 10)
    source = (ROOT / "frs_ai" / "advanced.py").read_text(encoding="utf8")
    for k in thoughts.WORDS:
        where, name = k.split(".")
        assert name in vars(d) if where == "self" else f'"{name}"' in source or f"{name}=" in source, k


def test_only_changes_are_written():
    log = thoughts.Log(robot("254"), "singleplayer", 10)
    d = AdvancedDriver(robot("254"))
    v = match([bot(0, "254", -1.0, 0.5, hop=10)], [(1.5, 0.5)] * 30, active=True)
    for _ in range(3):
        log.add(v, v["robots"][0], d, live.action_to_input(d.advise(v, v["robots"][0])), (1, 1))
    d.note = {"job": "wait", "goal": (0, 0), "steer": (0, 0), **{k: 0 for k in ("left", "active", "early", "late", "stocking", "home", "waits", "at_home", "fill")}}
    log.add(v, v["robots"][0], d, live.action_to_input([0.0] * 10), (1, 1))
    rows = [json.loads(x) for x in gzip.open(log.close(), "rt")]
    assert rows[4]["vars"]["note.speed"] is None                                        # gone, and the page is told so


def test_old_logs_go_and_other_files_stay():
    thoughts.LOGS.mkdir(parents=True)
    for i in range(1, 8):
        (thoughts.LOGS / f"2026-01-0{i}_120000_254.jsonl.gz").write_bytes(b"x")
    (thoughts.LOGS / "mine.jsonl.gz").write_bytes(b"x")
    (thoughts.LOGS / "2025-01-01_120000_254.jsonl").write_text("{}")                    # being written right now
    thoughts.tidy_up(3)
    left = sorted(p.name for p in thoughts.LOGS.iterdir())
    assert left == ["2025-01-01_120000_254.jsonl", "2026-01-05_120000_254.jsonl.gz", "2026-01-06_120000_254.jsonl.gz", "2026-01-07_120000_254.jsonl.gz", "mine.jsonl.gz"]


def test_two_of_the_same_robot_get_a_log_each():
    a, b = (thoughts.Log(robot("2910 V2"), "private_room", 10) for _ in range(2))
    assert a.path != b.path and all(thoughts.NAME.fullmatch(x.path.name) for x in (a, b))
    a.close(), b.close()
    assert not list(thoughts.LOGS.iterdir())                                            # neither match began


@pytest.fixture
def server():
    s = watch.Server(("127.0.0.1", 0), watch.Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()
    s.server_close()


def get(url, **headers):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=10) as r:
        body = r.read()
        return (gzip.decompress(body) if r.headers.get("Content-Encoding") == "gzip" else body).decode(), r.headers


def test_the_dashboard_follows_a_match_and_shows_it_afterwards(server):
    log, d = thoughts.Log(robot("254"), "singleplayer", 10), AdvancedDriver(robot("254"))
    game(d, 1, 10, log=log)
    text, head = get(f"{server}/log/{log.path.name}")
    assert text.count("\n") == 11 and head["X-Live"] == "1"
    game(d, 0.5, 10, log=log)
    more, head = get(f"{server}/log/{log.path.name}?from={head['X-Next']}")
    assert more.count("\n") == 5
    log.close({"score": 7, "opp": 3})
    rest, head = get(f"{server}/log/{log.path.name}?from={head['X-Next']}")             # the last lines, from the packed log
    assert json.loads(rest)["end"]["score"] == 7 and head["X-Live"] == "0"
    whole, _ = get(f"{server}/log/{log.path.name}")
    assert whole == text + more + rest
    (row,) = json.loads(get(f"{server}/logs")[0])
    assert (row["about"]["robot"], row["score"], row["opp"], row["live"]) == ("254", 7, 3, False)


def test_the_dashboard_gives_away_nothing_else(server, tmp_path):
    (tmp_path / "secret.jsonl").write_text("secret")
    thoughts.LOGS.mkdir(parents=True, exist_ok=True)
    for path in ("/log/..%2Fsecret.jsonl", "/log/secret.jsonl", "/../secret.jsonl", "/log/2026-01-01_120000_254.jsonl", "/nothing"):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(server + path)
        assert e.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server + "/logs", Host="evil.example")
    assert e.value.code == 403
    page, _ = get(server + "/")
    assert "/*FIELD*/" not in page and "/*WORDS*/" not in page and "note.judge" in page


def test_a_dashboard_opened_by_a_match_ends_by_itself():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    t = threading.Thread(target=watch.serve, args=(port, False, 0.8), daemon=True)
    t.start()
    t.join(0.3)
    assert t.is_alive()
    t.join(10)
    assert not t.is_alive()


@pytest.mark.parametrize("home, out, hurdle, clearing, barren, said", [
    (7.6, 4.2, 1.1, True, 0, "it stays."), (4.2, 7.6, 1.1, False, 0, "it goes out."),
    (7.6, 4.2, 2.0, False, 0, "takes 2 times as much"), (5.0, 4.8, 1.1, False, 0, "clearly better"),
    (4.6, 4.8, 1 / 1.1, True, 0, "clearly better"), (2.0, 4.8, 1.1, True, 0, "it stays all the same"),
    (7.6, 4.2, 1.1, False, 30, "home brought in too little")])
def test_the_reason_agrees_with_the_numbers(home, out, hurdle, clearing, barren, said):
    """It once read "home is worth 7.6, a trip out 4.2: it goes out"."""
    d = AdvancedDriver(robot("254"))
    game(d, 1, 10)
    d.clearing, d.barren = clearing, barren
    d.note.update(judge={"home, then shoot": home, "home, shooting meanwhile": 0.0, "out": out}, hurdle=hurdle, active=True, job="collect",
                  leg={"count": 20, "under": False, "on": True})
    d.leg = d.note.pop("leg")
    assert any(said in q for q in thoughts.reasons(d, {}))


def test_options_reach_the_match(monkeypatch):
    seen, opened = [], []

    async def solo(robot, seconds, name, **more): seen.append((robot["label"], name, more))
    monkeypatch.setattr(hardcoded, "solo", solo)
    monkeypatch.setattr(watch, "beside", lambda: opened.append(1))
    cli.main(["play", "--robot", "254", "--model", "advanced"])
    cli.main(["play", "--robot", "254", "--model", "advanced", "--rate", "30", "--watch", "--keep-logs", "5"])
    assert seen == [("254", "advanced", {"hz": cli.RATE, "keep_logs": None}), ("254", "advanced", {"hz": 30, "keep_logs": 5})] and opened == [1]
    with pytest.raises(SystemExit):
        cli.main(["play", "--robot", "254", "--model", "advanced", "--watch", "--keep-logs", "0"])

    async def join(code, bots, wait, name, **more): seen.append((len(bots), more["hz"]))
    monkeypatch.setattr(hardcoded, "join", join)
    for n in (1, 2, 4):
        cli.main(["join", "ABCD", "--bots", str(n), "--robot", "254", "--model", "advanced"])
    assert seen[2:] == [(1, 60), (2, 60), (4, 30)]
