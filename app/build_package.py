"""Create a portable ZIP including the exact saved model and calibration."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUTPUTS = PROJECT / "outputs/current_network_v2/model"
PAIRED = PROJECT / "outputs/paired_commands_v1"
TEMPORAL = PROJECT / "outputs/temporal_commands_v2/model"
METHOD = PROJECT / "methods/current-network"
FILES = (
    "README.md", "local_app.py", "install_deps.py", "start-windows.cmd", "start.sh",
    "index.html", "styles.css", "ui.js", "capture.js", "bench.py", "reports.js", "reference.json",
    "speech.py", "personal.py", "batch.js",
    "fonts/Vazir-Regular.woff2", "fonts/Vazir-Bold.woff2", "fonts/OFL.txt",
)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write_member(archive, name, data, executable=False):
    # Constant metadata makes the same source, weights and tag produce identical ZIPs.
    record = ZipInfo("voice-command-app/" + name, date_time=(2020, 1, 1, 0, 0, 0))
    record.create_system = 3
    record.external_attr = (0o100755 if executable else 0o100644) << 16
    archive.writestr(record, data, compress_type=ZIP_DEFLATED, compresslevel=8)


def v4_files():
    model = PROJECT / "outputs/temporal_commands_v3_2/model"
    files = {name: HERE / name for name in (
        "assistant.py", "streaming.py", "assistant.html", "assistant.css", "assistant.js",
        "sonocommand-icon.png", "local_app.py", "bench.py", "speech.py", "personal.py",
        "capture.js", "start.sh", "start-windows.cmd", "install_deps.py", "test-nova.wav",
        "fonts/Vazir-Regular.woff2", "fonts/Vazir-Bold.woff2", "fonts/OFL.txt")}
    files["README.md"] = HERE / "V4.md"
    wake = PROJECT / "outputs/hey_nova_v4_1"
    files["wake/selected.json"] = wake / "selected.json"
    choice = json.loads((wake / "selected.json").read_text(encoding="utf-8"))
    if choice["model"] not in ("original", "mixed"):
        raise ValueError("Unknown wake model")
    checkpoint = wake / (choice["model"] + ".pth")
    if sha(checkpoint) != choice["sha256"]:
        raise ValueError("V4.1 checkpoint failed calibration checksum")
    files["wake/" + checkpoint.name] = checkpoint
    for module in ("network", "dataset", "classifiers", "temporal_views", "hey_nova",
                   "field_runtime", "far_field"):
        files[f"engine/{module}.py"] = METHOD / f"{module}.py"
    for name in ("routing.json", "base/routing.json"):
        files["v32/" + name] = model / name
    for group in ("base/clean", "base/noisy", "far"):
        for name in ("best_model.pth", "best_config.json"):
            files[f"v32/{group}/{name}"] = model / group / name
    return files


def build_v4(output, version):
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".tmp")
    hashes = {}
    with ZipFile(pending, "w") as archive:
        for name, path in v4_files().items():
            data = path.read_bytes()
            if name.endswith(".cmd"):
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            hashes[name] = sha256(data).hexdigest()
            write_member(archive, name, data, executable=name == "start.sh")
        write_member(archive, "v4.json", json.dumps(dict(version=version, hashes=hashes)).encode())
    with ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise OSError("Generated ZIP failed its CRC check.")
    pending.replace(output)
    print(f"{version} | {output} | {sha(output)}")


def build(output, version):
    if not re.fullmatch(r"voice-app-v[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Version must have format voice-app-vX.Y.Z.")
    if version.startswith("voice-app-v4."):
        return build_v4(output, version)
    checkpoint = OUTPUTS / "best_model.pth"
    config = OUTPUTS / "best_config.json"
    comparisons = {
        "paired": (PAIRED / "training/experiments/paired_commands/best.pth",
                   PAIRED / "evaluation/app_comparison_config.json"),
        "temporal": (TEMPORAL / "best_model.pth", TEMPORAL / "best_config.json"),
    }
    code_files = {name: METHOD / name for name in ("dataset.py", "network.py")}
    classifiers = METHOD / "classifiers.py"
    manifest = {"version": version, "checkpoint_sha256": sha(checkpoint), "settings_sha256": sha(config),
                "source_sha256": {name: sha(path) for name, path in code_files.items()},
                "classifier_sha256": sha(classifiers),
                "temporal_views_sha256": sha(METHOD / "temporal_views.py"),
                "comparisons": {name: {"checkpoint_sha256": sha(weights), "settings_sha256": sha(settings)}
                                for name, (weights, settings) in comparisons.items()}}
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".tmp")
    with ZipFile(pending, "w") as archive:
        for name in FILES:
            data = (HERE / name).read_bytes()
            if name.endswith(".cmd"):
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            write_member(archive, name, data, executable=name == "start.sh")
        for path in (checkpoint, config, *code_files.values()):
            write_member(archive, f"model/{path.name}", path.read_bytes())
        write_member(archive, "model/classifiers.py", classifiers.read_bytes())
        write_member(archive, "model/temporal_views.py", (METHOD / "temporal_views.py").read_bytes())
        for name, (weights, settings) in comparisons.items():
            write_member(archive, f"comparison/{name}/best_model.pth", weights.read_bytes())
            write_member(archive, f"comparison/{name}/best_config.json", settings.read_bytes())
        write_member(archive, "release.json", (json.dumps(manifest, indent=2) + "\n").encode())
    with ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise OSError("Generated ZIP failed its CRC check.")
    pending.replace(output)
    print(f"{version} | {output} | {sha(output)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, default=HERE / "voice-command-app.zip")
    args = parser.parse_args()
    build(args.output, args.version)
