#!/bin/bash
# Native install (no Docker) on Ubuntu 24.04 with Python 3.12: Isaac Lab 3 at the pinned commit, kit-less (Newton +
# MuJoCo-Warp, no Isaac Sim), installed into $VENV with the same steps as Isaac Lab's docker/Dockerfile.kitless; then a
# small venv for the LLM2Vec text encoder that falls back to $VENV's packages; then env.sh, which every command sources.
# As root it also installs the system packages and registers the NVIDIA EGL vendor; otherwise it lists the packages to
# install (tools/render.py points EGL at tools/10_nvidia.json by itself).
# Overridable: PYTHON (a Python 3.12 interpreter), ISAACLAB_PATH, VENV, TEXT_VENV, UV_INSTALL_DIR.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
ISAACLAB_COMMIT=46d6cc3d7b115906fad12efd372fbf69f4e3d3ed
PYTHON=${PYTHON:-$(command -v python3.12 || echo /usr/bin/python3.12)}
ISAACLAB_PATH=${ISAACLAB_PATH:-$REPO/IsaacLab}
VENV=${VENV:-$REPO/.venv}
TEXT_VENV=${TEXT_VENV:-$REPO/.text_venv}

# the build and runtime packages of Isaac Lab's Dockerfile.kitless, plus tmux, ffmpeg (videos) and pigz (BONES archive)
PKGS="build-essential cmake git curl wget ca-certificates python3 python3-dev libglib2.0-0 libegl1 libgl1 libgomp1
  libopengl0 libpython3.12 libvulkan1 libx11-6 libxext6 libxrender1 tmux ffmpeg pigz"
if [ "$(id -u)" = 0 ]; then
  apt-get update
  apt-get install -y --no-install-recommends $PKGS
  # MuJoCo's offscreen renderer needs the NVIDIA EGL vendor registered (else it falls back to CPU rasterization)
  [ -e /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || cp tools/10_nvidia.json /usr/share/glvnd/egl_vendor.d/
  UV_INSTALL_DIR=${UV_INSTALL_DIR:-/usr/local/bin}
else
  echo "not root: skipping the system packages; make sure these are installed:" $PKGS
  UV_INSTALL_DIR=${UV_INSTALL_DIR:-$HOME/.local/bin}
fi
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
  || { echo "PYTHON=$PYTHON is not Python 3.12; set PYTHON to a Python 3.12 interpreter"; exit 1; }
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/0.12.9/install.sh | env UV_INSTALL_DIR="$UV_INSTALL_DIR" sh
  export PATH=$UV_INSTALL_DIR:$PATH
fi

[ -d "$ISAACLAB_PATH" ] || git clone https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_PATH"
git -C "$ISAACLAB_PATH" checkout "$ISAACLAB_COMMIT"
export UV_PYTHON=$PYTHON UV_PYTHON_PREFERENCE=only-system UV_PROJECT_ENVIRONMENT=$VENV VIRTUAL_ENV=$VENV
(cd "$ISAACLAB_PATH" && uv venv --seed "$VENV" && uv sync --frozen --inexact --extra all --extra importers)

# text encoder: pinned versions that work with llm2vec 0.2.3; torch etc. come from $VENV through a .pth file
uv venv --python "$PYTHON" "$TEXT_VENV"
echo "$VENV/lib/python3.12/site-packages" > "$TEXT_VENV/lib/python3.12/site-packages/zz_isaaclab_fallback.pth"
uv pip install --python "$TEXT_VENV/bin/python" --no-deps llm2vec==0.2.3 transformers==4.44.2 tokenizers==0.19.1 peft==0.12.0 \
  huggingface_hub==0.24.7 accelerate==0.33.0 tqdm

cat > env.sh <<EOS
export ISAACLAB_PATH=$ISAACLAB_PATH
export VIRTUAL_ENV=$VENV
export PATH=$VENV/bin:\$PATH
export UV_PYTHON=$PYTHON UV_PYTHON_PREFERENCE=only-system UV_NO_SYNC=1 UV_PROJECT_ENVIRONMENT=$VENV
export TEXT_PYTHON=$TEXT_VENV/bin/python
export WARP_CACHE_PATH=$REPO/.cache/warp
export TORCHINDUCTOR_CACHE_DIR=$REPO/.cache/inductor
export MPLCONFIGDIR=$REPO/.cache/mpl
export PYTHONUNBUFFERED=1
EOS
echo "done: source env.sh"
