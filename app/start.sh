#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    "${VOICE_APP_PYTHON:-python3}" -m venv .venv
fi
.venv/bin/python install_deps.py
exec .venv/bin/python local_app.py "$@"
