#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python -m pip wheel --no-deps --no-build-isolation --wheel-dir dist .
