"""Use a trained model without training it: a solo match, or bots that join your room."""
import asyncio

import torch
from playwright.async_api import async_playwright

from .browser import Window
from .model import Policy, upgrade_net
from .paths import RUNS
from .stats import record
from .train import play, special_name

FIRST_WINDOW = 10                       # well clear of the training windows, so both can run at once


def load(names, robot, exact=False):
    """The first of these models that exists, ready to play. This robot's own model comes first."""
    if not exact:
        kind = names[0].split("_")[0]
        names = [n.replace(kind, kind + special_name(robot), 1) for n in names if n.startswith(kind)] + names
    path = next((RUNS / f"{n}.pt" for n in names if (RUNS / f"{n}.pt").exists()), None)
    if path is None:
        raise SystemExit(f"No trained model in {RUNS} ({', '.join(names)}). Run `frs-ai train` first, or copy one in.")
    net = Policy()
    net.load_state_dict(upgrade_net(torch.load(path, map_location="cpu", weights_only=True)["net"]))
    return net.eval(), path.name


def keep(i, model, room):
    record(RUNS / "matches.jsonl", {"kind": "play", "model": model.removesuffix(".pt"), "room": room,
                                    **{k: i.get(k) for k in ("robot", "alliance", "score", "fire_speed", "fire_rough", "special", "stow", "hz")}, **i.get("stats", {})})


async def solo(names, robot, seconds, exact=False):
    torch.set_num_threads(1)
    net, name = load(names, robot, exact)
    async with async_playwright() as pw:
        w = await Window(pw, FIRST_WINDOW).connect()
        print(f"{name} is playing {robot['label']} in singleplayer", flush=True)
        _, info = await play(w, net, robot, seconds, greedy=True)
    keep(info, name, False)
    print(f"{robot['label']} scored {info['score']:.0f} ({info['hz']} decisions a second)")


async def join(names, code, robots, wait, exact=False):
    torch.set_num_threads(1)
    models = [load(names, r, exact) for r in robots]
    async with async_playwright() as pw:
        wins = [await Window(pw, FIRST_WINDOW + i).connect() for i in range(len(robots))]
        for w, r, (_, name) in zip(wins, robots, models):
            await w.join_room(code, r)
            print(f"{r['label']} joined {code} and is ready ({name})", flush=True)
        print("Start the match whenever you like.", flush=True)

        async def one(w, r, net):
            await w.wait_match(wait)
            return (await play(w, net, r, greedy=True, mode="private_room"))[1]
        for i in await asyncio.gather(*(one(w, r, m[0]) for w, r, m in zip(wins, robots, models))):
            keep(i, name, True)
            print(f"{i['robot']} ({i['alliance']}): {i['score']:.0f} for, {i['opp']:.0f} against")
