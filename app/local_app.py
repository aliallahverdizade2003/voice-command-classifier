"""Local microphone test bench for the project's selected CNN."""
import argparse
import base64
from contextlib import closing, contextmanager
import csv
from datetime import datetime, timezone
from functools import partial
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
from urllib.parse import urlsplit
import webbrowser

import numpy as np
from scipy import signal
import torch
import torchaudio

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PACKAGED = (HERE / "model/network.py").is_file()
MODEL_DIR = HERE / "model" if PACKAGED else PROJECT / "outputs/current_network_v2/model"
MODULE_DIR = MODEL_DIR if PACKAGED else PROJECT / "methods/current-network"
PAIRED_OUTPUT = PROJECT / "outputs/paired_commands_v1"
TEMPORAL_OUTPUT = PROJECT / "outputs/temporal_commands_v1/model"
COMPARISON_PATHS = {
    "paired": (PAIRED_OUTPUT / "training/experiments/paired_commands/best.pth",
               PAIRED_OUTPUT / "evaluation/app_comparison_config.json"),
    "temporal": (TEMPORAL_OUTPUT / "best_model.pth", TEMPORAL_OUTPUT / "best_config.json"),
}
COMPARISON_LABELS = {"paired": "مدل ریزآموزی جفت‌ها", "temporal": "شبکهٔ کانولوشن زمانی"}
sys.path.insert(0, str(MODULE_DIR))
from dataset import LABELS, NEGATIVE, RATE
from network import Experiment, fixed_waveform, mel_transform
from classifiers import LEGACY_ARCH, create_model


MAX_SECONDS = 60
MAX_RATE = 96000
MIC_HIGHPASS = signal.butter(2, 20, fs=RATE, btype="highpass", output="sos")
MIC_HIGHPASS_PAD = 9
MIC_LOW_FREQUENCY_FRACTION = .15
WEB_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/ui.js": ("ui.js", "text/javascript; charset=utf-8"),
    "/capture.js": ("capture.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/fonts/Vazir-Regular.woff2": ("fonts/Vazir-Regular.woff2", "font/woff2"),
    "/fonts/Vazir-Bold.woff2": ("fonts/Vazir-Bold.woff2", "font/woff2"),
}


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def json_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data_path():
    if path := os.environ.get("VOICE_APP_DATA_DIR"):
        return Path(path)
    if sys.platform == "win32" and (local_data := os.environ.get("LOCALAPPDATA")):
        return Path(local_data) / "VoiceCommandLab"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/VoiceCommandLab"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "voice-command-lab"


def clean_microphone(x):
    if len(x) <= MIC_HIGHPASS_PAD:
        return x
    samples = x.numpy().astype(np.float64)
    energy = np.mean(np.square(samples))
    if not energy:
        return x
    filtered = signal.sosfiltfilt(MIC_HIGHPASS, samples, padlen=MIC_HIGHPASS_PAD)
    removed = np.mean(np.square(samples - filtered))
    # Keep clean captures untouched. The comparison uses the power of the removed component.
    if removed < MIC_LOW_FREQUENCY_FRACTION * energy:
        return x
    pcm = np.rint(np.clip(filtered * 32768, -32768, 32767))
    return torch.from_numpy(pcm.astype(np.float32) / 32768)


class Predictor:
    def __init__(self, directory, comparison=False, *, comparison_profile="paired"):
        checkpoint, settings = directory / "best_model.pth", directory / "best_config.json"
        self.label = "مدل فعلی"
        if comparison:
            self.label = COMPARISON_LABELS[comparison_profile]
            checkpoint, settings = COMPARISON_PATHS[comparison_profile]
            if PACKAGED:
                group = HERE / "comparison" / comparison_profile
                checkpoint, settings = group / "best_model.pth", group / "best_config.json"
        if not checkpoint.is_file() or not settings.is_file():
            raise FileNotFoundError("best_model.pth and best_config.json are required.")
        self.checkpoint_hash = json_digest(checkpoint)
        self.settings_hash = json_digest(settings)
        meta = HERE / "release.json"
        self.version = "source"
        model_digest = self.checkpoint_hash + self.settings_hash
        for filename in ("network.py", "dataset.py"):
            model_digest += json_digest(MODULE_DIR / filename)
        classifier_hash = json_digest(MODULE_DIR / "classifiers.py")
        if PACKAGED:
            heading = json.loads(meta.read_text(encoding="utf-8"))
            actual = {
                "checkpoint_sha256": self.checkpoint_hash, "settings_sha256": self.settings_hash,
                "source_sha256": {name: json_digest(MODULE_DIR / name) for name in ("dataset.py", "network.py")},
            }
            expected = ({"source_sha256": heading["source_sha256"], **heading["comparisons"][comparison_profile]}
                        if comparison else heading)
            if heading["classifier_sha256"] != classifier_hash or any(
                expected[key] != value for key, value in actual.items()
            ):
                raise ValueError("The installed model files failed their package checksum.")
            self.version = heading["version"]
        model_state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        self.architecture = model_state.get("architecture", LEGACY_ARCH)
        if self.architecture != LEGACY_ARCH:
            model_digest += classifier_hash
        self.model_id = hashlib.sha256(model_digest.encode()).hexdigest()[:16]
        if tuple(model_state["class_names"]) != LABELS or model_state["sample_rate"] != RATE:
            raise ValueError("The checkpoint format or class order differs from the app.")
        config_doc = json.loads(settings.read_text(encoding="utf-8"))
        checkpoint_config = model_state["config"]
        saved_config = config_doc["architecture_and_training"]
        self.config = Experiment(**{**checkpoint_config, "channels": tuple(checkpoint_config["channels"])})
        configured = Experiment(**{**saved_config, "channels": tuple(saved_config["channels"])})
        if self.config != configured:
            raise ValueError("The selected checkpoint and configuration refer to different experiments.")
        if model_state["duration"] != 3.0:
            raise ValueError("The app expects the model's three-second waveform preprocessing.")
        policy = config_doc["calibration"]
        self.temperature, self.threshold = float(policy["temperature"]), float(policy["threshold"])
        if not np.isfinite(self.temperature) or self.temperature <= 0 or not 0 <= self.threshold <= 1:
            raise ValueError("The calibration settings are invalid.")
        self.net = create_model(self.config, self.architecture)
        self.net.load_state_dict(model_state["model_state_dict"], strict=True)
        self.net.eval()
        self.mel = mel_transform(self.config)
        self._lock = threading.Lock()

    @torch.inference_mode()
    def predict(self, pcm, samples_per_second, *, microphone=False):
        x = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768)
        duration = len(x) / samples_per_second
        if samples_per_second != RATE:
            x = torchaudio.functional.resample(x, samples_per_second, RATE)
        if microphone:
            x = clean_microphone(x)
        if x.abs().max().item() < .005:
            return dict(command=None, candidate=None, confidence=None, uncertain=True,
                        reason="quiet", duration=duration)
        with self._lock:
            segment = fixed_waveform(x, self.config.crop)
            probabilities = (self.net(self.mel(segment)[None])[0] / self.temperature).softmax(0)
            score, candidate = probabilities.max(0)
        confidence = float(score)
        if not np.isfinite(confidence):
            raise ValueError("The model returned a non-finite probability.")
        label = LABELS[int(candidate)]
        uncertain = label == NEGATIVE or confidence < self.threshold
        return dict(command=None if uncertain else label, candidate=label, confidence=confidence,
                    uncertain=uncertain, reason="low_confidence" if uncertain else None, duration=duration)


@contextmanager
def open_stats(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.row_factory = sqlite3.Row
        yield db


def initialize_stats(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_stats(path) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS trials (
            id INTEGER PRIMARY KEY,
            time TEXT NOT NULL,
            model TEXT NOT NULL,
            release TEXT NOT NULL,
            prediction TEXT NOT NULL,
            correct INTEGER,
            actual TEXT
        )""")
        db.execute("CREATE INDEX IF NOT EXISTS trials_model_idx ON trials(model, id)")


def state(path, predictor, comparison=None):
    with open_stats(path) as db:
        stats = dict(db.execute("""SELECT count(*) AS total,
            count(correct) AS answered,
            coalesce(sum(correct), 0) AS correct
            FROM trials WHERE model = ?""", (predictor.model_id,)).fetchone())
        recents = db.execute("""SELECT id, time, prediction, correct, actual, release
            FROM trials WHERE model = ? ORDER BY id DESC LIMIT 12""", (predictor.model_id,)).fetchall()

    history = []
    for row in recents:
        prediction = json.loads(row["prediction"])
        history.append({**dict(row), "mode": prediction.pop("mode", "free"), "prediction": prediction})
    stats["incorrect"] = stats["answered"] - stats["correct"]
    stats["accuracy"] = stats["correct"] / stats["answered"] if stats["answered"] else None
    pending = next((r for r in history if r["correct"] is None), None)
    return dict(model=predictor.config.name, model_id=predictor.model_id, version=predictor.version,
                labels=LABELS, stats=stats, history=history, pending=pending,
                comparison_available=comparison is not None,
                comparison_label=comparison.label if comparison is not None else None)


def comparison_csv(path, predictor, comparison):
    with open_stats(path) as db:
        rows = db.execute("""SELECT time, actual, correct, prediction FROM trials
            WHERE model = ? AND json_extract(prediction, '$.comparison.model_id') = ?
            ORDER BY id""", (predictor.model_id, comparison.model_id)).fetchall()
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(("time_utc", "participant", "expected", "baseline", "baseline_correct",
                     "experimental", "experimental_correct", "baseline_model", "experimental_model", "source",
                     "experimental_name"))
    for row in rows:
        result = json.loads(row["prediction"])
        paired = result["comparison"]
        writer.writerow((row["time"], result.get("participant", ""), row["actual"],
                         result["command"] or NEGATIVE, row["correct"], paired["command"] or NEGATIVE,
                         int(paired["correct"]), predictor.model_id, paired["model_id"], result.get("source", ""),
                         paired.get("label", comparison.label)))
    return output.getvalue().encode("utf-8-sig")


def add_prediction(path, predictor, result, expected=None):
    correct = None if expected is None else int((result["command"] or NEGATIVE) == expected)
    if expected is not None:
        result = {**result, "mode": "targeted"}
    with open_stats(path) as db:
        db.execute("BEGIN IMMEDIATE")
        pending = db.execute("SELECT id FROM trials WHERE model = ? AND correct IS NULL",
                             (predictor.model_id,)).fetchone()
        if pending:
            raise ApiError(HTTPStatus.CONFLICT, "ابتدا بازخورد آزمون قبلی را ثبت کن.")
        trial = db.execute("""INSERT INTO trials (time, model, release, prediction, correct, actual)
            VALUES (?, ?, ?, ?, ?, ?)""",
                           (datetime.now(timezone.utc).isoformat(), predictor.model_id,
                            predictor.version, json.dumps(result), correct, expected))
        return trial.lastrowid


def reset_history(path, predictor, payload):
    if not isinstance(payload, dict) or payload.get("confirm") is not True:
        raise ApiError(HTTPStatus.BAD_REQUEST, "پاک کردن سابقه باید تأیید شود.")
    with open_stats(path) as db:
        db.execute("DELETE FROM trials WHERE model = ?", (predictor.model_id,))


def record_feedback(path, predictor, payload):
    if not isinstance(payload, dict):
        raise ApiError(HTTPStatus.BAD_REQUEST, "اطلاعات بازخورد معتبر نیست.")
    trial, correct, actual = payload.get("id"), payload.get("correct"), payload.get("actual")
    trial_time = payload.get("time")
    if (type(trial) is not int or not isinstance(trial_time, str) or type(correct) is not bool
            or (actual is not None and actual not in LABELS)):
        raise ApiError(HTTPStatus.BAD_REQUEST, "اطلاعات بازخورد معتبر نیست.")
    with open_stats(path) as db:
        saved = db.execute("""UPDATE trials SET correct = ?, actual = ?
            WHERE id = ? AND model = ? AND time = ? AND correct IS NULL""",
                           (int(correct), actual if not correct else None, trial, predictor.model_id, trial_time))
        if not saved.rowcount:
            raise ApiError(HTTPStatus.CONFLICT, "این آزمون قبلاً بررسی شده یا پیدا نشد.")


def lab_analysis(pcm, filters, models):
    """Compare the same mono PCM before and after the selected offline filters."""
    if len(pcm) % 2 or not filters <= {"hp", "trim", "rms"}:
        raise ApiError(HTTPStatus.BAD_REQUEST, "ورودی آزمایش معتبر نیست.")
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
    if "hp" in filters and len(x) > 15:
        x = signal.sosfiltfilt(signal.butter(2, 70, fs=RATE, btype="highpass", output="sos"), x)
    if "trim" in filters:
        # Keep 300 ms of context around the first and last active 20 ms frames.
        frames = np.pad(x, (0, -len(x) % 320)).reshape(-1, 320)
        levels = np.sqrt(np.mean(frames**2, axis=1))
        active = np.flatnonzero(levels > max(.001, levels.max() * .04))
        if active.size:
            x = x[max(0, active[0]*320-4800):(active[-1]+1)*320+4800]
    if "rms" in filters and np.max(np.abs(x)) >= .005:
        x = x * min(10, .9 / np.max(np.abs(x)), 10**(-30/20) / np.sqrt(np.mean(x*x)))
    processed = np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2").tobytes()

    def evaluate(data):
        return [dict(name=m.label, **m.predict(data, RATE)) for m in models if m is not None]

    return dict(audio=base64.b64encode(processed).decode("ascii"),
                before=evaluate(pcm), after=evaluate(processed))


class LocalHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, predictor, database, comparison=None, **kwargs):
        self.predictor, self.database, self.comparison = predictor, database, comparison
        super().__init__(*args, **kwargs)

    def send(self, code, payload, kind="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, payload, status=HTTPStatus.OK):
        self.send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def check_origin(self, post=False):
        hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if self.headers.get("Host") not in hosts:
            raise ApiError(HTTPStatus.FORBIDDEN, "اپ را از آدرس محلی خودش باز کن.")
        origin = self.headers.get("Origin")
        if post and origin != "http://" + self.headers["Host"]:
            raise ApiError(HTTPStatus.FORBIDDEN, "درخواست باید از صفحهٔ همین اپ باشد.")

    def body(self, kind, maximum):
        if self.headers.get_content_type() != kind:
            raise ApiError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "فرمت درخواست پشتیبانی نمی‌شود.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ApiError(HTTPStatus.BAD_REQUEST, "حجم درخواست معتبر نیست.") from exc
        if length <= 0 or length > maximum:
            raise ApiError(HTTPStatus.BAD_REQUEST, "حجم درخواست معتبر نیست.")
        body = self.rfile.read(length)
        if len(body) != length:
            raise ApiError(HTTPStatus.BAD_REQUEST, "ورودی کامل دریافت نشد.")
        return body

    def do_GET(self):
        try:
            self.check_origin()
            path = urlsplit(self.path).path
            if path == "/api/state":
                self.send_json(state(self.database, self.predictor, self.comparison))
            elif path == "/api/comparison.csv" and self.comparison is not None:
                self.send(HTTPStatus.OK, comparison_csv(self.database, self.predictor, self.comparison),
                          "text/csv; charset=utf-8")
            elif path in WEB_FILES:
                name, kind = WEB_FILES[path]
                self.send(HTTPStatus.OK, (HERE / name).read_bytes(), kind)
            else:
                raise ApiError(HTTPStatus.NOT_FOUND, "صفحه پیدا نشد.")
        except ApiError as exc:
            self.send_json({"error": str(exc)}, exc.status)

    def do_POST(self):
        try:
            self.check_origin(post=True)
            match urlsplit(self.path).path:
                case "/api/lab":
                    pcm = self.body("application/octet-stream", MAX_SECONDS * RATE * 2)
                    filters = set(self.headers.get("X-Filters", "").split())
                    self.send_json(lab_analysis(pcm, filters, (self.predictor, self.comparison)))
                    return
                case "/api/predict":
                    try:
                        rate = int(self.headers.get("X-Sample-Rate", "0"))
                    except ValueError:
                        rate = 0
                    if not 8000 <= rate <= MAX_RATE:
                        raise ApiError(HTTPStatus.BAD_REQUEST, "نرخ نمونه‌برداری میکروفون معتبر نیست.")
                    pcm = self.body("application/octet-stream", MAX_SECONDS * rate * 2)
                    if len(pcm) % 2:
                        raise ApiError(HTTPStatus.BAD_REQUEST, "دادهٔ صوتی ناقص است.")
                    expected = self.headers.get("X-Expected-Command")
                    if expected is not None and expected not in LABELS:
                        raise ApiError(HTTPStatus.BAD_REQUEST, "فرمان انتخاب‌شده معتبر نیست.")
                    participant = self.headers.get("X-Study-Participant", "")
                    if participant and participant not in {"1", "2", "3", "4", "5"}:
                        raise ApiError(HTTPStatus.BAD_REQUEST, "شمارهٔ شرکت‌کننده معتبر نیست.")
                    source = self.headers.get("X-Audio-Source")
                    if source is not None and source not in {"microphone", "wav"}:
                        raise ApiError(HTTPStatus.BAD_REQUEST, "نوع ورودی معتبر نیست.")
                    microphone = source == "microphone"
                    result = self.predictor.predict(pcm, rate, microphone=microphone)
                    if source is not None:
                        result["source"] = source
                    if expected is not None and self.comparison is not None:
                        paired = self.comparison.predict(pcm, rate, microphone=microphone)
                        result["comparison"] = {
                            **paired, "model_id": self.comparison.model_id, "label": self.comparison.label,
                            "correct": (paired["command"] or NEGATIVE) == expected,
                        }
                        result["participant"] = participant
                    add_prediction(self.database, self.predictor, result, expected)
                case "/api/feedback" | "/api/reset-history":
                    try:
                        payload = json.loads(self.body("application/json", 4096))
                    except (UnicodeError, json.JSONDecodeError) as exc:
                        raise ApiError(HTTPStatus.BAD_REQUEST, "بازخورد نامعتبر است.") from exc
                    if urlsplit(self.path).path == "/api/reset-history":
                        reset_history(self.database, self.predictor, payload)
                    else:
                        record_feedback(self.database, self.predictor, payload)
                case _:
                    raise ApiError(HTTPStatus.NOT_FOUND, "صفحه پیدا نشد.")
            self.send_json(state(self.database, self.predictor, self.comparison))
        except ApiError as exc:
            self.send_json({"error": str(exc)}, exc.status)
        except (RuntimeError, ValueError, sqlite3.Error) as exc:
            self.log_error("%s", exc)
            self.send_json({"error": "خطا در تشخیص یا ثبت نتیجه. دوباره تلاش کن."},
                           HTTPStatus.INTERNAL_SERVER_ERROR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765, help="Local port, or 0 for a free port")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--comparison", choices=tuple(COMPARISON_PATHS), default="temporal",
                        help="Model to compare with the current CNN in guided tests")
    args = parser.parse_args()
    torch.set_num_threads(2)
    predictor = Predictor(MODEL_DIR)
    comparison = Predictor(MODEL_DIR, comparison=True, comparison_profile=args.comparison)
    if args.self_test:
        n = np.arange(24000)
        test_audio = (2000 * np.sin(2 * np.pi * 500 * n / 24000)).astype("<i2").tobytes()
        output = predictor.predict(test_audio, 24000)
        assert output["candidate"] in LABELS and np.isfinite(output["confidence"])
        assert predictor.predict(bytes(RATE * 2), RATE)["uncertain"]
        assert comparison.predict(test_audio, 24000)["candidate"] in LABELS
        assert comparison.predict(bytes(RATE * 2), RATE)["uncertain"]
        print("Loaded and exercised models", predictor.model_id, comparison.model_id, predictor.version)
        return
    database = data_path() / "trials.sqlite3"
    initialize_stats(database)
    handler = partial(LocalHandler, predictor=predictor, database=database, comparison=comparison)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Open {url} | Stop: Ctrl+C", flush=True)
        if not args.no_browser:
            threading.Timer(.25, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
