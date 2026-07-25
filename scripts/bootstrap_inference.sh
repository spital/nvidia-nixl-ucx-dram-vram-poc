#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
data_root="${XDG_DATA_HOME:-${repo_root}/.local/share}"
cache_root="${XDG_CACHE_HOME:-${repo_root}/.cache}"
venv_path="${NIXL_CPP_VENV:-${data_root}/nixl-ucx-cpp/venv}"
cache_path="${NIXL_CPP_UV_CACHE:-${cache_root}/nixl-ucx-cpp/uv}"

uv venv "${venv_path}" --python 3.12 --allow-existing
UV_CACHE_DIR="${cache_path}" uv pip install \
    --python "${venv_path}/bin/python" \
    -r "${repo_root}/requirements.txt"

echo "Inference environment ready: ${venv_path}"
