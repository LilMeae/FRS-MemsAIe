"""Dedicated Chrome windows playing on the real site. Unranked only.

Each window has its own profile in state/chrome_<n>; your normal Chrome is never touched.
If the site shows a block or a human check we stop and say so; nothing here works around it.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import subprocess
import urllib.request
from pathlib import Path

from .live import check_mode
from .paths import STATE, chrome
from .robots import BANNED

URL = "https://rebuilt.frsim.com/"
HOOK = (Path(__file__).parent / "hook.js").read_text(encoding="utf8")
# CSS animations and transitions jump straight to their end, so nothing is left half faded in.
NO_ANIMATION = """(() => {
  const sheet = new CSSStyleSheet();
  sheet.replaceSync(`*, *::before, *::after, ::view-transition-group(*), ::view-transition-old(*), ::view-transition-new(*) {
    animation-duration: 0s !important; animation-delay: 0s !important; animation-iteration-count: 1 !important;
    transition-duration: 0s !important; transition-delay: 0s !important; scroll-behavior: auto !important; }`);
  document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet];
})()"""
FPS = 30
# The game draws as often as the screen allows. Six windows doing that overload the computer: in a 3v3 the bots'
# inputs then went missing for 30% of the time, and alliances scored about 300 instead of 700.
FEWER_FRAMES = """(() => {
  const real = window.requestAnimationFrame.bind(window), drop = window.cancelAnimationFrame.bind(window), gap = 1000 / FPS;
  let queue = new Map(), id = 2 ** 30, last = -gap, waiting = false;
  const frame = t => {
    if (t - last < gap - 2) return real(frame);
    last = t; waiting = false;
    const now = queue; queue = new Map();
    for (const f of now.values()) try { f(t); } catch (e) { setTimeout(() => { throw e; }); }
  };
  window.requestAnimationFrame = f => { queue.set(++id, f); if (!waiting) { waiting = true; real(frame); } return id; };
  window.cancelAnimationFrame = i => { if (!queue.delete(i)) drop(i); };
})()""".replace("FPS", str(FPS))
GPU_JS = """() => {
  const gl = document.createElement('canvas').getContext('webgl2');
  const info = gl && gl.getExtension('WEBGL_debug_renderer_info');
  const name = gl ? gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER) : 'no WebGL';
  if (gl && gl.getExtension('WEBGL_lose_context')) gl.getExtension('WEBGL_lose_context').loseContext();
  return name;
}"""
SOFTWARE = re.compile(r"swiftshader|llvmpipe|basic render|software|no webgl", re.I)
FORBIDDEN = re.compile(r"ranked|save replay|sign in|buy|pass", re.I)

# The state is sent as one JSON string: Playwright copies an object value by value, which took most of
# each decision with 500 balls on the field. JSON has no undefined or NaN, hence `?? null` and `place`.
STATE_JS = """() => {
  const ARMS = {29101: [94, 129], 5000: [115, 157]};        // tilt of the left and the right intake; the same in replay.py
  const place = x => Number.isFinite(x) ? Math.round(x * 1e4) / 1e4 : -99;
  const g = window.__frsHook && window.__frsHook.findGame();
  if (!g || !g.view) return null;
  const v = g.view, f = v.fuel;
  return JSON.stringify({localId: g.localId ?? null, phase: v.phase ?? null, clock: v.clock, score: v.score, firstInactive: v.firstInactive ?? null,
    hubs: v.hubs && {blue: {active: v.hubs.blue.active}, red: {active: v.hubs.red.active}},
    robots: (v.robots || []).map(r => ({id: r.id, team: r.team, alliance: r.alliance, local: !!r.local,
      pos: Array.from(r.pos), quat: Array.from(r.quat), vel: Array.from(r.vel), state: r.state ?? null,
      hopperFuel: r.hopperFuel ?? null, hopperCapacity: r.hopperCapacity ?? null, rpm: r.drumRpm ?? null, firing: !!(r.gate && r.gate.open),
      blocker: r.team === 1323 && r.parts ? Array.from(r.parts.slice(91, 98)) : null,
      arms: r.parts && ARMS[r.team] ? ARMS[r.team].map(i => r.parts[i]) : null})),
    fuel: f && {count: f.count, pos: Array.from(f.pos, place), where: f.where ? Array.from(f.where) : null},
    drivers: (v.drivers || []).map(d => ({robot: d.robot, fuel: d.fuel ?? null, fed: d.fed ?? null}))});
}"""

# The lobby's field map. It is drawn in metres; every robot is a mark on it, and a driver may drag its own along the starting strip.
MARKS_JS = """() => {
  const map = document.querySelector("svg[aria-label^='Field map']");
  if (!map) return null;
  const out = {own: null, blue: [], red: []};
  for (const g of map.querySelectorAll('g[transform*="translate"]')) {
    const at = (g.getAttribute('transform').match(/translate\\(([-\\d.e]+)[ ,]+([-\\d.e]+)/) || []).slice(1).map(Number), box = g.querySelector('rect');
    if (at.length < 2 || !box) continue;
    const look = box.getAttribute('stroke') || '';
    if (look.includes('blue')) out.blue.push(at); else if (look.includes('red')) out.red.push(at); else out.own = at;
  }
  return out;
}"""
DRAG_JS = """([x, z]) => {
  const map = document.querySelector("svg[aria-label^='Field map']");
  const own = map && [...map.querySelectorAll('g.cursor-grab')].find(g => !/blue|red/.test((g.querySelector('rect') || g).getAttribute('stroke') || ''));
  if (!own) return false;
  const m = map.getScreenCTM(), r = own.getBoundingClientRect(), a = [r.x + r.width / 2, r.y + r.height / 2], b = [m.a * x + m.e, m.d * z + m.f];
  const send = (to, kind, k, buttons) => to.dispatchEvent(new PointerEvent(kind, {bubbles: true, cancelable: true, composed: true, pointerId: 1, pointerType: 'mouse',
    isPrimary: true, button: 0, buttons, clientX: a[0] + (b[0] - a[0]) * k, clientY: a[1] + (b[1] - a[1]) * k}));
  send(own, 'pointerdown', 0, 1);
  for (let i = 1; i <= 5; i++) send(map, 'pointermove', i / 5, 1);
  send(map, 'pointerup', 1, 0);
  return true;
}"""
INPUT_JS = """(a) => {
  window.__bot = a;
  const g = window.__frsHook && window.__frsHook.findGame();
  if (!g) return false;
  if (!g.__botHooked) {
    let cur = g.input;
    Object.defineProperty(g, 'input', {configurable: true, enumerable: true, get() { return cur; },
      set(v) { if (window.__bot && v && typeof v === 'object') Object.assign(v, window.__bot); cur = v; }});
    g.__botHooked = true;
  }
  return true;
}"""


class SiteBlocked(RuntimeError):
    pass


class Window:
    def __init__(self, pw, index=0, size=(1024, 720), person=False, every_frame=False):
        self.pw, self.index, self.port, self.size = pw, index, 9333 + index, size
        self.person = person                                 # somebody plays in it, so draw every frame
        # The page shows a new state only when it draws, so a driver that decides more often than usual gets every frame too.
        self.every_frame = every_frame or person

    async def connect(self):
        profile = STATE / f"chrome_{self.index}"
        profile.mkdir(parents=True, exist_ok=True)
        if not self._up():
            exe = chrome()
            if not exe:
                raise RuntimeError("Google Chrome was not found; install it or set FRS_CHROME to its path")
            subprocess.Popen([exe, f"--remote-debugging-port={self.port}", "--remote-debugging-address=127.0.0.1",
                              f"--user-data-dir={profile}", f"--window-size={self.size[0]},{self.size[1]}",
                              f"--window-position={40 + 60 * self.index},{40 + 60 * self.index}",
                              "--no-first-run", "--no-default-browser-check", "--mute-audio",
                              "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                              "--disable-backgrounding-occluded-windows",
                              "--ignore-gpu-blocklist", "--enable-gpu-rasterization", "--force_high_performance_gpu", "about:blank"])
            for _ in range(60):
                if self._up():
                    break
                await asyncio.sleep(0.25)
        self.browser = await self.pw.chromium.connect_over_cdp(f"http://127.0.0.1:{self.port}")
        ctx = self.browser.contexts[0]
        await ctx.add_init_script(HOOK)
        await ctx.add_init_script(NO_ANIMATION)
        if not self.every_frame:
            await ctx.add_init_script(FEWER_FRAMES)
        self.page = ctx.pages[0] if ctx.pages else await ctx.new_page()
        await self.page.emulate_media(reduced_motion="reduce")   # for animations the page runs by script
        self.gpu = await self.page.evaluate(GPU_JS)
        if SOFTWARE.search(self.gpu):
            print(f"WARNING: window {self.index} is not using the GPU ({self.gpu}); see docs/troubleshooting.md", flush=True)
        return self

    def _up(self):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/version", timeout=1).read()
            return True
        except OSError:
            return False

    @property
    def closed(self):
        return self.page.is_closed() or not self.browser.is_connected()

    async def open(self):
        await self.page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        t = ""
        for _ in range(80):
            t = await self.text()
            if "NO SCRAPING, NO COPYING" in t:
                raise SiteBlocked("frsim.com served its automated-access block page")
            if re.search(r"\bSINGLEPLAYER\b", t):
                return
            await asyncio.sleep(0.4)
        raise SiteBlocked("menu never appeared; page says: " + t[:300])

    async def choose(self, robot):
        """On the robot picker: select a card, check the game agrees, and confirm."""
        if robot["label"] in BANNED:
            raise PermissionError(f"{robot['label']} is excluded")
        card = self.page.locator("button").filter(has=self.page.get_by_text(robot["card"], exact=True)).first
        await card.wait_for(state="attached", timeout=10000)
        if await card.get_attribute("aria-pressed") != "true":   # pressing the selected card closes the picker
            await self._press(card)
        await self.click("DRIVE " + robot["label"])

    async def start_solo(self, robot):
        for attempt in range(2):                             # a page occasionally loads blank; reload once
            try:
                await self.open()
                await self.click("SINGLEPLAYER")
                await self.click("Choose your robot")
                await self.choose(robot)
                await self.click("START MATCH")
                return await self.wait_match(20)
            except SiteBlocked:
                raise
            except Exception:
                if attempt:
                    raise

    async def multiplayer(self):
        """Open the multiplayer menu. The page can ignore a click while it is still loading, so check and repeat."""
        await self.open()
        for _ in range(4):
            await self.click("MULTIPLAYER")
            try:
                return await self.page.get_by_role("radio", name=re.compile(r"^\s*Private\s*$", re.I)).first.wait_for(state="attached", timeout=4000)
            except Exception:
                if not re.search(r"\bSINGLEPLAYER\b", await self.text()):
                    raise
        raise RuntimeError("the multiplayer menu did not open")

    async def host_room(self, robot):
        """Create a private room (checked before creating) and return its code."""
        await self.multiplayer()
        await self.click("Private", role="radio")
        private = self.page.get_by_role("radio", name=re.compile(r"^\s*Private\s*$", re.I)).first
        if await private.get_attribute("aria-checked") != "true":
            raise RuntimeError("room is not set to Private; not creating it")
        await self.click("CREATE ROOM")
        for _ in range(40):
            m = re.search(r"Private room code\s*([A-Z0-9]{4})\b", await self.text())
            if m:
                await self.room_robot(robot)
                return m.group(1)
            await asyncio.sleep(0.25)
        raise RuntimeError("no private room code appeared")

    async def room_robot(self, robot):
        await self._press(self.page.locator("button[title='Change robot']").first)
        await self.choose(robot)

    async def join_room(self, code, robot):
        if not re.fullmatch(r"[A-Z0-9]{4}", code):
            raise ValueError("room codes are 4 letters or digits")
        await self.multiplayer()
        await self.page.locator("input[placeholder*='code' i]").first.fill(code)
        await self.click("JOIN")
        await self.room_robot(robot)
        await self.click("READY UP", timeout=15000)

    async def lobby(self, tab):
        """In the lobby: what the SEATS tab says, or the marks on the FIELD tab: {"own": (x, z), "blue": [...], "red": [...]}."""
        if await self.page.get_by_role("tab", name=re.compile(rf"^\s*{tab}\s*$", re.I)).count():      # a wide window shows the seats all the time
            await self.click(tab, timeout=2000, role="tab")
        if tab == "SEATS":
            return await self.text()
        for _ in range(10):
            marks = await self.page.evaluate(MARKS_JS)
            if marks and marks["own"]:
                return marks
            await asyncio.sleep(0.1)
        return None

    async def move_mark(self, x, z):
        """On the FIELD tab: drag the mark of our own robot to where it is to start. The game keeps it on the starting strip."""
        return await self.page.evaluate(DRAG_JS, [x, z])

    async def start_room(self, players):
        """Host only: wait until everyone is seated and ready, then start (never FORCE START)."""
        for _ in range(80):
            t = await self.text()
            seats = sum(int(n) for n in re.findall(r"ALLIANCE\s*(\d)/3", t))
            if seats >= players and "FORCE START" not in t:
                return await self.click("START MATCH")
            await asyncio.sleep(0.25)
        raise RuntimeError(f"room never became ready ({seats}/{players} seated)")

    ready = None                                               # the sticks to hold until the match begins

    async def wait_match(self, seconds=30.0):
        """Until the match has begun. People hold their stick through the countdown and are off at once: with `ready` set, so do we."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            s = await self.state()
            if s and s["phase"] == "auto" and s["robots"]:
                return
            if s and self.ready:
                await self.page.evaluate(INPUT_JS, self.ready)
            await asyncio.sleep(0.02 if s and self.ready else 0.1)
        raise RuntimeError("match did not start")

    async def text(self):
        return await self.page.evaluate("() => document.body ? document.body.innerText : ''")

    async def click(self, label, timeout=10000, role="button"):
        if FORBIDDEN.search(label):
            raise PermissionError(f"refusing to click {label!r}")
        await self._press(self.page.get_by_role(role, name=re.compile(rf"^\s*{re.escape(label)}\s*$", re.I)).first, timeout)

    async def _press(self, button, timeout=10000):
        """Press the button itself, not a screen position, so small or tiled windows work."""
        await button.wait_for(state="attached", timeout=timeout)
        for _ in range(int(timeout / 100)):
            if await button.is_enabled():
                return await button.dispatch_event("click")
            await asyncio.sleep(0.1)
        raise RuntimeError("button stayed disabled")

    async def state(self):
        s = await self.page.evaluate(STATE_JS)
        return json.loads(s) if s else None

    async def send(self, inp, mode):
        check_mode(mode)
        return await self.page.evaluate(INPUT_JS, inp)

    async def release(self):
        try:
            await self.page.evaluate("() => { window.__bot = null; }")
        except Exception:
            pass
