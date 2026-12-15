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
METHOD = PROJECT / "methods/current-network"
FILES = (
    "README.md", "local_app.py", "install_deps.py", "start-windows.cmd", "start.sh",
    "index.html", "styles.css", "ui.js", "capture.js",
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


def build(output, version):
    if not re.fullmatch(r"voice-app-v[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Version must have format voice-app-vX.Y.Z.")
    checkpoint = OUTPUTS / "best_model.pth"
    config = OUTPUTS / "best_config.json"
    experimental_checkpoint = PAIRED / "training/experiments/paired_commands/best.pth"
    experimental_config = PAIRED / "evaluation/app_comparison_config.json"
    code_files = {name: METHOD / name for name in ("dataset.py", "network.py")}
    manifest = {"version": version, "checkpoint_sha256": sha(checkpoint), "settings_sha256": sha(config),
                "source_sha256": {name: sha(path) for name, path in code_files.items()},
                "comparison": {"checkpoint_sha256": sha(experimental_checkpoint),
                               "settings_sha256": sha(experimental_config)}}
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
        write_member(archive, "comparison/best_model.pth", experimental_checkpoint.read_bytes())
        write_member(archive, "comparison/best_config.json", experimental_config.read_bytes())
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
