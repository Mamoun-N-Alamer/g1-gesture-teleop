#!/usr/bin/env bash
# Installs everything and runs the self-tests. Made for Ubuntu 22.04 (Python 3.10).
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

[ -f hand_landmarker.task ] || curl -fL -o hand_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

# Robot model, pinned to the commit this was tested with
repo="$HOME/unitree_mujoco"
if [ ! -f "$repo/unitree_robots/g1/scene_29dof.xml" ]; then
    git init -q "$repo"
    git -C "$repo" fetch -q --depth 1 https://github.com/unitreerobotics/unitree_mujoco.git 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
    git -C "$repo" checkout -q FETCH_HEAD
fi

for name in gestures commands simulate; do
    echo "Testing $name..."
    python "$name.py" test
done
echo "All checks passed."
[ -f static_gestures.joblib ] || echo "Next: record gestures and train (see README)."
