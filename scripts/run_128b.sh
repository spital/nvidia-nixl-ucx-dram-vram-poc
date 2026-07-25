#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
data_root="${XDG_DATA_HOME:-${repo_root}/.local/share}"
venv_path="${NIXL_CPP_VENV:-${data_root}/nixl-ucx-cpp/venv}"

source "${repo_root}/scripts/env.sh"
export PYTHONPATH="${repo_root}/build:${repo_root}/python:${PYTHONPATH:-}"
if [[ ! -x "${venv_path}/bin/python" ]]; then
    echo "Inference environment not found: ${venv_path}" >&2
    echo "Run scripts/bootstrap_inference.sh and scripts/configure.sh --bridge." >&2
    exit 1
fi
exec "${venv_path}/bin/python" "${repo_root}/python/run_128b.py" "$@"
