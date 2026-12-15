"""Install the app's local CPU dependencies in the launcher's virtual environment."""
from pathlib import Path
import platform
import subprocess
import sys


REQUIREMENT = "torch-2.8.0_torchaudio-2.8.0_numpy-2.2.6_scipy-1.13_cpu"
stamp = Path(sys.prefix) / ".voice-command-dependencies"
if sys.version_info[:2] < (3, 10) or sys.version_info[:2] > (3, 13):
    sys.exit("Install 64-bit Python 3.10, 3.11, 3.12, or 3.13 (3.12 recommended).")
if not stamp.is_file() or stamp.read_text() != REQUIREMENT:
    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    wheel_args = ["--index-url", "https://download.pytorch.org/whl/cpu"]
    if sys.platform == "win32" or (sys.platform == "darwin" and platform.machine() == "arm64"):
        wheel_args = []
    subprocess.run([*pip, *wheel_args, "torch==2.8.0", "torchaudio==2.8.0"], check=True)
    subprocess.run([*pip, "numpy==2.2.6", "scipy>=1.13,<2"], check=True)
    subprocess.run([sys.executable, "-c", "import numpy, scipy, torch, torchaudio"], check=True)
    stamp.write_text(REQUIREMENT)
