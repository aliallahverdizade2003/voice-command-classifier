"""Local microphone test bench for three command classifiers."""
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
from urllib.parse import parse_qs, urlsplit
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
if (HERE / "engine").is_dir():
    MODULE_DIR = HERE / "engine"
PAIRED_OUTPUT = PROJECT / "outputs/paired_commands_v1"
TEMPORAL_OUTPUT = PROJECT / "outputs/temporal_commands_v2/model"
COMPARISON_PATHS = {
    "paired": (PAIRED_OUTPUT / "training/experiments/paired_commands/best.pth",
               PAIRED_OUTPUT / "evaluation/app_comparison_config.json"),
    "temporal": (TEMPORAL_OUTPUT / "best_model.pth", TEMPORAL_OUTPUT / "best_config.json"),
}
COMPARISON_LABELS = {"paired": "ریزآموزی جفت‌ها", "temporal": "کانولوشن زمانی ۲"}
sys.path.insert(0, str(MODULE_DIR))
from dataset import LABELS, NEGATIVE, RATE
from network import Experiment, fixed_waveform, mel_transform
from classifiers import LEGACY_ARCH, TEMPORAL_ARCH, create_model
from temporal_views import OFFSETS, view_logits
import bench
import personal
import speech


MAX_SECONDS = 60
MAX_RATE = 96000
MIC_HIGHPASS = signal.butter(2, 20, fs=RATE, btype="highpass", output="sos")
MIC_HIGHPASS_PAD = 9
MIC_LOW_FREQUENCY_FRACTION = .15
WEB_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/ui.js": ("ui.js", "text/javascript; charset=utf-8"),
    "/batch.js": ("batch.js", "text/javascript; charset=utf-8"),
    "/reports.js": ("reports.js", "text/javascript; charset=utf-8"),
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
        self.label = "مدل اصلی"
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
        self.offsets = None
        config_doc = json.loads(settings.read_text(encoding="utf-8"))
        if self.architecture == TEMPORAL_ARCH and "mel_offsets" in config_doc:
            self.offsets = tuple(config_doc["mel_offsets"])
            if not self.offsets or self.offsets != OFFSETS[:len(self.offsets)]:
                raise ValueError("Invalid temporal inference offsets.")
            views_hash = json_digest(MODULE_DIR / "temporal_views.py")
            if PACKAGED and heading["temporal_views_sha256"] != views_hash:
                raise ValueError("The installed temporal inference code failed its checksum.")
            model_digest += views_hash
        self.model_id = hashlib.sha256(model_digest.encode()).hexdigest()[:16]
        # Git may expand LF to CRLF on Windows. Keep historical IDs and raw package checks.
        sources = [settings, MODULE_DIR / "network.py", MODULE_DIR / "dataset.py"]
        if self.architecture != LEGACY_ARCH:
            sources.append(MODULE_DIR / "classifiers.py")
        if self.offsets:
            sources.append(MODULE_DIR / "temporal_views.py")
        canonical = self.checkpoint_hash + "".join(
            hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for path in sources)
        self.reference_id = hashlib.sha256(canonical.encode()).hexdigest()[:16]
        if tuple(model_state["class_names"]) != LABELS or model_state["sample_rate"] != RATE:
            raise ValueError("The checkpoint format or class order differs from the app.")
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
            mel = self.mel(segment)[None]
            logits = (view_logits(self.net, mel, self.offsets).mean(0) if self.offsets else self.net(mel))
            probabilities = (logits[0] / self.temperature).softmax(0)
            scores, candidates = probabilities.topk(2)
            score, candidate = scores[0], candidates[0]
        confidence = float(score)
        if not np.isfinite(confidence):
            raise ValueError("The model returned a non-finite probability.")
        label = LABELS[int(candidate)]
        uncertain = label == NEGATIVE or confidence < self.threshold
        return dict(command=None if uncertain else label, candidate=label, confidence=confidence,
                    uncertain=uncertain, duration=duration, runner_up=LABELS[int(candidates[1])],
                    runner_confidence=float(scores[1]),
                    reason="negative" if label == NEGATIVE else "low_confidence" if uncertain else None)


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


def model_info(models):
    return {k: dict(name=m.label, id=m.model_id, threshold=m.threshold) for k, m in models.items()}


def history_rows(path, models):
    """Read old trials without fabricating a prediction for a model that never ran."""
    with open_stats(path) as db:
        records = db.execute("""SELECT id, time, prediction, correct, actual, release
            FROM trials WHERE model = ? ORDER BY id DESC""", (models["baseline"].model_id,))
        for record in records:
            row = dict(record)
            result = json.loads(row["prediction"])
            if "outputs" not in result:
                outputs = {"baseline": {**result, "model_id": models["baseline"].model_id}}
                old = result.get("comparison")
                if old:
                    for key in bench.KEYS[1:]:
                        if old.get("model_id") == models[key].model_id:
                            outputs[key] = old
                result["outputs"] = outputs
            if row["correct"] and not row["actual"]:
                row["actual"] = result["outputs"]["baseline"]["command"] or NEGATIVE
            row["mode"] = result.get("mode", "free")
            row["prediction"] = result
            yield row


def comparable(row, models):
    return row["actual"] in LABELS and all(
        row["prediction"]["outputs"].get(k, {}).get("model_id") == m.model_id
        for k, m in models.items()
    )


def state(path, models):
    rows = list(history_rows(path, models))
    matched = [r for r in rows if comparable(r, models)]
    pending = next((r for r in rows if r["correct"] is None), None)
    return dict(models=model_info(models), labels=LABELS, version=models["baseline"].version,
                temporal_default_id=getattr(models["temporal"], "base", models["temporal"]).model_id,
                personal=getattr(models["temporal"], "summary", None),
                history=rows[:12], pending=pending, total=len(rows),
                stats=bench.report(matched)["stats"],
                profiles=sorted({r["prediction"]["profile"] for r in matched if r["prediction"].get("profile")}))


def select_trials(path, models, query):
    choices = {"source": ("microphone", "wav"), "device": bench.DEVICES,
               "participant": ("1", "2", "3", "4", "5"), "profile": bench.PROFILES}
    if any(k not in choices or len(v) != 1 or v[0] not in choices[k] for k, v in query.items()):
        raise ApiError(HTTPStatus.BAD_REQUEST, "فیلتر گزارش معتبر نیست.")
    return [r for r in history_rows(path, models) if comparable(r, models) and
            all(r["prediction"].get(k) == v[0] for k, v in query.items())]


def archive_csv(path, models):
    # Include partial historical comparisons and pending tests, even when they cannot be scored.
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(("time_utc", "release", "participant", "device", "source", "expected",
                     "baseline_correct", "prediction_json"))
    for row in history_rows(path, models):
        result = row["prediction"]
        writer.writerow((row["time"], row["release"], result.get("participant"), result.get("device"),
                         result.get("source"), row["actual"], row["correct"], json.dumps(result, ensure_ascii=False)))
    return output.getvalue().encode("utf-8-sig")


def add_prediction(path, predictor, result, expected=None):
    baseline = result["outputs"]["baseline"]["command"] or NEGATIVE
    correct = None if expected is None else int(baseline == expected)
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
    trial, timestamp = payload.get("id"), payload.get("time")
    actual = payload.get("actual")
    if type(trial) is not int or not isinstance(timestamp, str) or actual not in LABELS:
        raise ApiError(HTTPStatus.BAD_REQUEST, "فرمان واقعی را انتخاب کن.")
    with open_stats(path) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("""SELECT prediction FROM trials
            WHERE id = ? AND model = ? AND time = ? AND correct IS NULL""",
                         (trial, predictor.model_id, timestamp)).fetchone()
        if row is None:
            raise ApiError(HTTPStatus.CONFLICT, "این آزمون قبلاً بررسی شده یا پیدا نشد.")
        result = json.loads(row["prediction"])
        decision = result["outputs"]["baseline"] if "outputs" in result else result
        correct = (decision["command"] or NEGATIVE) == actual
        db.execute("UPDATE trials SET correct = ?, actual = ? WHERE id = ?", (int(correct), actual, trial))


def load_models():
    return {"baseline": Predictor(MODEL_DIR),
            **{k: Predictor(MODEL_DIR, True, comparison_profile=k) for k in COMPARISON_PATHS}}


def predict_all(models, pcm, rate=RATE, microphone=False):
    return {k: dict(model_id=m.model_id, **m.predict(pcm, rate, microphone=microphone))
            for k, m in models.items()}


def filter_pcm(pcm, filters):
    """Fixed order, one final PCM quantization. No change to the original recording."""
    if not pcm or len(pcm) % 2 or (filters != {"speech"} and not filters.issubset(bench.FILTERS)):
        raise ApiError(HTTPStatus.BAD_REQUEST, "ورودی آزمایش معتبر نیست.")
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
    if filters == {"speech"}:
        x, _ = speech.condition(x)
    if "hp" in filters and len(x) > 15:
        x = signal.sosfiltfilt(speech.HIGH_PASS, x)
    if "trim" in filters:
        # Keep 300 ms of context around the first and last active 20 ms frames.
        frames = np.pad(x, (0, -len(x) % 320)).reshape(-1, 320)
        levels = np.sqrt(np.mean(frames**2, axis=1))
        active = np.flatnonzero(levels > max(.001, levels.max() * .04))
        if active.size:
            x = x[max(0, active[0]*320-4800):(active[-1]+1)*320+4800]
    if "rms" in filters and np.max(np.abs(x)) >= .005:
        x = x * min(10, .9 / np.max(np.abs(x)), 10**(-30/20) / np.sqrt(np.mean(x*x)))
    return np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2").tobytes()


def signal_levels(pcm):
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float64)

    def db(value):
        return round(float(20*np.log10(value / 32768)), 2) if value > 0 else None

    return dict(rms=db(np.sqrt(np.mean(x*x))), peak=db(np.max(np.abs(x))),
                clips=int(np.sum((x == -32768) | (x == 32767))))


def spectrum(pcm):
    """A fixed dB scale allows visual comparison across filters. Pool long recordings in time."""
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    if len(x) < 400:
        x = np.pad(x, (0, 400 - len(x)))
    _, _, z = signal.stft(x, fs=RATE, nperseg=400, noverlap=240, nfft=512, boundary=None)
    magnitude = np.abs(z[:-1]).reshape(64, 4, -1).max(axis=1)
    if magnitude.shape[1] > 480:
        starts = np.linspace(0, magnitude.shape[1], 480, endpoint=False, dtype=int)
        magnitude = np.maximum.reduceat(magnitude, starts, axis=1)
    db = 20 * np.log10(np.maximum(magnitude, 1e-5))
    pixels = np.clip((db + 90) * 255 / 90, 0, 255).astype(np.uint8)
    return base64.b64encode(pixels[::-1].tobytes()).decode("ascii")


def lab_analysis(pcm, filters, models, *, batch=False, templates=False):
    processed = filter_pcm(pcm, filters)
    before = predict_all(models, pcm)
    after = predict_all(models, processed) if processed != pcm else before
    result = dict(before=before, after=after, diagnostics=speech.diagnostics(pcm))
    if batch:
        result.update(levels=signal_levels(pcm), processed_levels=signal_levels(processed))
        if templates:
            result["frames"] = speech.cepstra(pcm)
    else:
        result.update(audio=base64.b64encode(processed).decode("ascii"),
                      spectra=[spectrum(pcm), spectrum(processed)])
    return result


def reference_report(models):
    path = HERE / "reference.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    ids = {k: getattr(m, "reference_id", m.model_id) for k, m in models.items()}
    if data["ids"] not in (ids, {k: m.model_id for k, m in models.items()}) or tuple(data["labels"]) != LABELS:
        return None
    return data["profiles"]


class ModelSession:
    """Replace the third model atomically. Each request keeps a consistent snapshot."""
    def __init__(self, defaults):
        self.defaults = self.active = defaults
        self.lock = threading.Lock()

    def customize(self, payload):
        with self.lock:
            if isinstance(payload, dict) and len(payload) == 1 and payload.get("clear") is True:
                self.active = self.defaults
            elif isinstance(payload, dict) and "examples" in payload:
                model = personal.PersonalTemporal(self.defaults["temporal"], payload["examples"])
                self.active = {**self.defaults, "temporal": model}
            else:
                raise personal.ProfileError("درخواست شخصی‌سازی معتبر نیست.")
            return self.active


class LocalHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, session, database, **kwargs):
        self.session, self.database = session, database
        self.models = session.active
        self.predictor = self.models["baseline"]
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
            if path == "/favicon.ico":
                self.send(HTTPStatus.NO_CONTENT, b"", "image/x-icon")
            elif path == "/api/state":
                self.send_json(state(self.database, self.models))
            elif path in ("/api/report", "/api/comparison.csv"):
                query = parse_qs(urlsplit(self.path).query)
                rows = select_trials(self.database, self.models, query)
                profile = query.get("profile", [""])[0]
                if path == "/api/report":
                    self.send_json(bench.report(rows, profile))
                else:
                    self.send(HTTPStatus.OK, bench.trial_csv(reversed(rows), profile), "text/csv; charset=utf-8")
            elif path == "/api/reference":
                self.send_json(reference_report(self.session.defaults))
            elif path == "/api/archive.csv":
                self.send(HTTPStatus.OK, archive_csv(self.database, self.models), "text/csv; charset=utf-8")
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
                case "/api/personal":
                    try:
                        payload = json.loads(self.body("application/json", 8 * 1024 * 1024))
                    except (UnicodeError, json.JSONDecodeError) as exc:
                        raise ApiError(HTTPStatus.BAD_REQUEST, "نمونه‌ها معتبر نیستند.") from exc
                    self.models = self.session.customize(payload)
                case "/api/lab" | "/api/batch":
                    pcm = self.body("application/octet-stream", MAX_SECONDS * RATE * 2)
                    filters = set(self.headers.get("X-Filters", "").split())
                    self.send_json(lab_analysis(pcm, filters, self.session.defaults,
                                                batch=urlsplit(self.path).path == "/api/batch",
                                                templates=self.headers.get("X-Compare-Repeats") == "1"))
                    return
                case "/api/predict":
                    active_id = self.models["temporal"].model_id
                    if self.headers.get("X-Temporal-Id", active_id) != active_id:
                        raise ApiError(HTTPStatus.CONFLICT, "تنظیم مدل سوم تغییر کرد. صفحه را تازه کن.")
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
                    device = self.headers.get("X-Device", "")
                    profile = self.headers.get("X-Profile", "")
                    if device and device not in bench.DEVICES:
                        raise ApiError(HTTPStatus.BAD_REQUEST, "دستگاه ضبط معتبر نیست.")
                    if profile and (profile not in bench.PROFILES or rate != RATE):
                        raise ApiError(HTTPStatus.BAD_REQUEST, "تنظیمات پردازش معتبر نیست.")
                    outputs = predict_all(self.models, pcm, rate, microphone=source == "microphone")
                    result = dict(outputs=outputs, source=source or "wav", participant=participant,
                                  device=device, duration=len(pcm)/(2*rate), **signal_levels(pcm))
                    if profile:
                        filtered = filter_pcm(pcm, set(profile.split("-")))
                        result.update(profile=profile, filtered=predict_all(self.models, filtered))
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
            self.send_json(state(self.database, self.models))
        except ApiError as exc:
            self.send_json({"error": str(exc)}, exc.status)
        except personal.ProfileError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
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
                        help="Accepted for older launchers. Both comparisons always run.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    models = load_models()
    if args.self_test:
        n = np.arange(24000)
        test_audio = (2000 * np.sin(2 * np.pi * 500 * n / 24000)).astype("<i2").tobytes()
        for result in predict_all(models, test_audio, 24000).values():
            assert result["candidate"] in LABELS and np.isfinite(result["confidence"])
        assert all(r["reason"] == "quiet" for r in predict_all(models, bytes(RATE * 2)).values())
        lab = lab_analysis(test_audio, set(bench.FILTERS), models)
        assert tuple(lab["after"]) == bench.KEYS and lab["audio"]
        for filename, _ in WEB_FILES.values():
            assert (HERE / filename).stat().st_size
        matrices = bench.empty_matrices()
        bench.score(matrices, NEGATIVE, lab["before"])
        assert all(bench.summary(matrix)["total"] == 1 for matrix in matrices.values())
        assert reference_report(models), "Reference matrices do not match installed models"
        print("Checked all three models", json.dumps(model_info(models)))
        return
    database = data_path() / "trials.sqlite3"
    initialize_stats(database)
    handler = partial(LocalHandler, session=ModelSession(models), database=database)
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
    if "--legacy" in sys.argv or PACKAGED or "--comparison" in sys.argv:
        if "--legacy" in sys.argv:
            sys.argv.remove("--legacy")
        main()
    else:
        sys.modules["local_app"] = sys.modules[__name__]
        from assistant import main as assistant_main
        assistant_main()
