"""Loopback-only V4 server. No audio or recognition history written to disk."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading
import time
from urllib.parse import urlsplit
import webbrowser

import numpy as np
import torch

from local_app import HERE, PROJECT, ApiError, LocalHandler, WEB_FILES, json_digest
from dataset import COMMANDS
from far_field import FarPredictor
from hey_nova import WakeDetector
from streaming import Session

STATIC = {key: value for key, value in WEB_FILES.items()
          if key.startswith("/fonts/") or key == "/capture.js"}
STATIC.update({
    "/": ("assistant.html", "text/html; charset=utf-8"),
    "/assistant.js": ("assistant.js", "text/javascript; charset=utf-8"),
    "/assistant.css": ("assistant.css", "text/css; charset=utf-8"),
    "/sonocommand-icon.png": ("sonocommand-icon.png", "image/png"),
})


class Runtime:
    def __init__(self):
        packaged = (HERE / "engine").is_dir()
        if packaged:
            manifest = json.loads((HERE / "v4.json").read_text())
            for name, digest in manifest["hashes"].items():
                if json_digest(HERE / name) != digest:
                    raise ValueError(f"V4 package checksum mismatch: {name}")
        path = HERE / "hey_nova_model.pth"
        if path.is_file():
            self.wake_name = "custom"
            self.wake_threshold = .70
        else:
            folder = HERE / "wake" if packaged else PROJECT / "outputs/hey_nova_v4_1"
            choice = json.loads((folder / "selected.json").read_text(encoding="utf-8"))
            self.wake_name = choice["model"]
            if self.wake_name not in ("original", "mixed"):
                raise ValueError("Unknown wake model")
            self.wake_threshold = choice["threshold"]
            path = folder / (self.wake_name + ".pth")
            if json_digest(path) != choice["sha256"]:
                raise ValueError("Wake checkpoint and calibration do not match")
        self.wake_id = json_digest(path)[:16]
        self.wake = WakeDetector(path)
        self.model = FarPredictor(HERE / "v32" if packaged else
                                  PROJECT / "outputs/temporal_commands_v3_2/model")
        self.sessions = {}
        self.lock = threading.Lock()

    def expire(self):
        now = time.monotonic()
        for key, (last, session) in list(self.sessions.items()):
            if now - last > 30:
                del self.sessions[key]

    def process(self, path, key, seq, body):
        with self.lock:
            self.expire()
            if path == "/api/start":
                if len(self.sessions) >= 8:
                    raise ApiError(429, "جلسه‌های باز را متوقف کن.")
                options = json.loads(body)
                if not isinstance(options, dict) or set(options) - {"mode","wake","command","timeout"}:
                    raise ValueError("Invalid options")
                options.setdefault("wake", self.wake_threshold)
                key = secrets.token_urlsafe(24)
                self.sessions[key] = time.monotonic(), Session(self.wake, self.model, **options)
                return dict(key=key)
            if path == "/api/stop":
                self.sessions.pop(key, None)
                return dict(stopped=True)
            if key not in self.sessions:
                raise ApiError(410, "جلسه بسته شد. دوباره شروع کن.")
            _, session = self.sessions[key]
            if str(session.seq) != seq:
                raise ApiError(409, "ترتیب بسته‌های صوتی به هم خورد.")
            try:
                result = session.feed(body)
            except Exception:
                del self.sessions[key]
                raise
            self.sessions[key] = time.monotonic(), session
            return result


class Handler(LocalHandler):
    def __init__(self, *args, **kwargs):
        BaseHTTPRequestHandler.__init__(self, *args, **kwargs)

    def log_request(self, *args):
        pass

    def do_GET(self):
        try:
            self.check_origin()
            path = urlsplit(self.path).path
            if path == "/api/info":
                runtime = self.server.runtime
                return self.send_json(dict(wake_model=runtime.wake_name, wake_id=runtime.wake_id,
                                           wake_threshold=runtime.wake_threshold, commands=COMMANDS))
            if path not in STATIC:
                raise ApiError(404, "یافت نشد.")
            name, mime = STATIC[path]
            self.send(200, (HERE / name).read_bytes(), mime)
        except ApiError as exc:
            self.send_json(dict(error=str(exc)), exc.status)

    def do_POST(self):
        try:
            self.check_origin(post=True)
            path = urlsplit(self.path).path
            if path == "/api/start":
                body = self.body("application/json", 1024)
            elif path == "/api/audio":
                body = self.body("application/octet-stream", 64000)
            elif path == "/api/stop":
                body = None
            else:
                raise ApiError(404, "یافت نشد.")
            self.send_json(self.server.runtime.process(path, self.headers.get("X-Session"),
                                                       self.headers.get("X-Sequence"), body))
        except ApiError as exc:
            self.send_json(dict(error=str(exc)), exc.status)
        except (ValueError, TypeError):
            self.send_json(dict(error="صدا یا تنظیمات معتبر نیست."), 400)
        except RuntimeError as exc:
            self.log_error("%s", exc)
            self.send_json(dict(error="خطا در اجرای شبکه."), 500)


class Server(ThreadingHTTPServer):
    def service_actions(self):
        with self.runtime.lock:
            self.runtime.expire()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    runtime = Runtime()
    print(f"V4.1 | Hey Nova {runtime.wake_name} {runtime.wake_threshold:.0%} | V3.2")
    if args.self_test:
        for name, _ in STATIC.values():
            assert (HERE / name).stat().st_size
        assert np.isfinite(runtime.wake.score(np.zeros(24000)))
        assert Session(runtime.wake, runtime.model).feed(bytes(32000))["events"] == []
        rng = np.random.default_rng(42)
        for gain, route in [(1, "far"), (6, "noisy"), (25, "clean")]:
            x = rng.normal(0, 250, 32000)
            x[:16000] *= gain
            out = runtime.model.predict(x.astype("<i2").tobytes())
            assert out["route"] == route and np.isfinite(out["confidence"])
        print("Checked wake, silence, V3.2 clean/noisy/far and web assets.")
        return
    with Server(("127.0.0.1", args.port), Handler) as server:
        server.runtime = runtime
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Open {url} | Stop: Ctrl+C", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
