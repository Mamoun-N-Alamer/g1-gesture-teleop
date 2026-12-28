#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PIN=557a836bf82fce8d36494d0c17e95ca236f5611c
UP=dataset_experiments/upstream_dynamic
ENV="${UPSTREAM_DYNAMIC_ENV:-$HOME/g1-dynamic-onnx-env}"
if [ ! -d "$UP/.git" ]; then
    if [ -e "$UP" ]; then echo "Existing $UP is not a Git checkout; move it aside first." >&2; exit 1; fi
    mkdir -p "$(dirname "$UP")"
    git clone https://github.com/ai-forever/dynamic_gestures.git "$UP"
fi
current=$(git -C "$UP" rev-parse HEAD)
if [ "$current" != "$PIN" ]; then
    if [ -n "$(git -C "$UP" status --porcelain)" ]; then echo "Upstream checkout has local changes; refusing checkout." >&2; exit 1; fi
    git -C "$UP" fetch origin "$PIN"
    git -C "$UP" checkout --detach "$PIN"
fi
if [ ! -s "$UP/models/hand_detector.onnx" ] || [ ! -s "$UP/models/crops_classifier.onnx" ]; then
    echo "Upstream ONNX weights are missing." >&2; exit 1
fi
"${PYTHON:-python3}" -m venv "$ENV"
"$ENV/bin/python" -m pip install -r requirements-upstream-dynamic.txt
echo "Installed upstream commit $PIN"
printf 'Run: %s/bin/python hagrid_upstream_dynamic.py\n' "$ENV"
