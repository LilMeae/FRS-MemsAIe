"""The dashboard of what the advanced driver thinks: `frs-ai watch`. A small web server for this computer only.

It never talks to the driver. It sends on the log a match is writing, line by line, or a whole old one; see thoughts.py.
"""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import thoughts
from .field import HALF_X, HALF_Z, HUB_X

PORT = 9330                             # next to the ports of the training lock and the game windows
PAGE = Path(__file__).parent / "watch.html"
IDLE = 600                              # seconds after the page was closed until a dashboard that a match opened ends by itself
STILL = 5.0                             # seconds without a new line after which a log is not live any more


def first(path):
    """What a log says about its match, from its first line; None while that is not there yet."""
    try:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as f:
            return json.loads(f.readline()).get("about")
    except (OSError, ValueError, EOFError):
        return None


def last(path):
    """The result, from the last line of a packed log. A log is read for this once."""
    try:
        with gzip.open(path, "rt", encoding="utf8") as f:
            line = ""
            for line in f:
                pass
        return json.loads(line).get("end")
    except (OSError, ValueError, EOFError):
        return None


KNOWN = {}


def listing():
    out = []
    for p in thoughts.logs():
        try:
            stat = p.stat()
        except OSError:
            continue
        if p.suffix == ".gz":
            if p.name not in KNOWN:
                about, end = first(p), last(p) or {}
                KNOWN[p.name] = {"name": p.name.removesuffix(".gz"), "about": about, "score": end.get("score"), "opp": end.get("opp"), "live": False, "size": stat.st_size}
            row = KNOWN[p.name]
        else:
            row = {"name": p.name, "about": first(p), "score": None, "opp": None, "live": time.time() - stat.st_mtime < STILL, "size": stat.st_size}
        if row["about"]:
            out.append(row)
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version, asked = "HTTP/1.1", time.time()          # asked: when the page last wanted something

    def log_message(self, *a):
        pass

    def reply(self, body, kind="application/json", code=200, **headers):
        self.send_response(code)
        for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store", **{k.replace("_", "-"): v for k, v in headers.items()}}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        Handler.asked = time.time()
        if (self.headers.get("Host") or "").split(":")[0] not in ("127.0.0.1", "localhost"):       # no other site may read this
            return self.reply(b"", code=403)
        url = urlparse(self.path)
        try:
            if url.path == "/":
                field = json.dumps({"x": HALF_X, "z": HALF_Z, "hub": HUB_X})
                page = PAGE.read_text(encoding="utf8").replace("/*FIELD*/", field).replace("/*WORDS*/", json.dumps(thoughts.WORDS))
                return self.reply(page.encode(), "text/html; charset=utf-8")
            if url.path == "/logs":
                return self.reply(json.dumps(listing()).encode())
            if url.path.startswith("/log/"):
                name = unquote(url.path[5:])
                if thoughts.NAME.fullmatch(name) and not name.endswith(".gz"):                     # never any other file
                    return self.send_log(name, int(parse_qs(url.query).get("from", ["0"])[0]))
            self.reply(b"", code=404)
        except ConnectionError:                                # the page was closed
            pass
        except (OSError, ValueError):
            self.close_connection = True

    def send_log(self, name, start):
        """All of a packed log, or what was added to a live one since byte `start`."""
        plain, packed = thoughts.LOGS / name, thoughts.LOGS / f"{name}.gz"
        if packed.exists():
            if not start:
                return self.reply(packed.read_bytes(), "application/x-ndjson", Content_Encoding="gzip", X_Live="0")
            data, live = gzip.decompress(packed.read_bytes())[start:], False
        else:
            if not plain.exists():
                return self.reply(b"", code=404)
            until, data = time.time() + 1.0, b""
            while True:                                        # wait a moment for the next decision, instead of having to be asked again
                with open(plain, "rb") as f:
                    f.seek(start)
                    data = f.read(8_000_000)
                data = data[:data.rfind(b"\n") + 1]            # whole lines only
                if data or time.time() > until or packed.exists():
                    break
                time.sleep(0.01)
            live = not packed.exists() and time.time() - plain.stat().st_mtime < STILL
        self.reply(data, "application/x-ndjson", X_Live=str(int(live)), X_Next=str(start + len(data)))


def running(port=PORT):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/logs", timeout=2) as r:
            return isinstance(json.loads(r.read()), list)
    except (OSError, ValueError):
        return False


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False         # on Windows this would let two of them share the port


def serve(port=PORT, open_page=True, idle=None):
    url = f"http://127.0.0.1:{port}/"
    if running(port):
        print("The dashboard is running already:", url)
        if open_page:
            webbrowser.open(url)
        return
    try:
        server = Server(("127.0.0.1", port), Handler)
    except OSError:
        raise SystemExit(f"Port {port} is taken by another program. Choose one with --port.")
    print(f"Dashboard: {url}\nIt shows matches of the advanced driver, live and from {thoughts.LOGS}. Ctrl+C ends it.", flush=True)
    if open_page:
        webbrowser.open(url)
    if idle:
        Handler.asked = time.time()

        def end():
            while time.time() - Handler.asked < idle:
                time.sleep(min(5, idle / 4))
            server.shutdown()
        threading.Thread(target=end, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()


def beside(port=PORT):
    """Open the dashboard next to a match: in a process of its own, so that it takes no time from the driver."""
    if not running(port):
        quiet = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {"start_new_session": True}
        subprocess.Popen([sys.executable, "-m", "frs_ai", "watch", "--no-open", "--until-idle", "--port", str(port)], cwd=Path(__file__).parent.parent,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **quiet)
        for _ in range(40):
            if running(port):
                break
            time.sleep(0.1)
    webbrowser.open(f"http://127.0.0.1:{port}/#live")
