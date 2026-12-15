#!/bin/bash
# Robot and scene assets: the Unitree G1 29-DoF description (URDF + meshes, BSD-3-Clause, Unitree Robotics; mirrored
# in cr8br0ze/DIRECT at a pinned revision), the cached ground asset, and the MJCF/USD conversion.
# Run after tools/setup.sh with env.sh sourced.
set -euo pipefail
cd "$(dirname "$0")/.."
HF_REPO=${HF_REPO:-cr8br0ze/DIRECT}
python - "$HF_REPO" <<"PY"
import sys

from huggingface_hub import snapshot_download

REV = "97075e139011e1cb499b606e72e920de17b4bf42"
print(snapshot_download(sys.argv[1], revision=REV, allow_patterns=["g1_description/*"], local_dir="data"), flush=True)
PY
bash tools/download_ground.sh
python tools/urdf_to_mjcf.py && python tools/mjcf_to_usd.py
