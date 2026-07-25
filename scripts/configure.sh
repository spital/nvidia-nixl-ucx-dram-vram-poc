#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
# shellcheck source=env.sh
source "${script_dir}/env.sh"
data_root="${XDG_DATA_HOME:-${repo_root}/.local/share}"
venv_path="${NIXL_CPP_VENV:-${data_root}/nixl-ucx-cpp/venv}"
build_bridge="${BUILD_VLLM_BRIDGE:-OFF}"

case "${1:-}" in
    --bridge)
        build_bridge=ON
        ;;
    --native-only|"")
        build_bridge=OFF
        ;;
    --help)
        echo "Usage: scripts/configure.sh [--native-only|--bridge]"
        exit 0
        ;;
    *)
        echo "Unknown argument: $1" >&2
        exit 2
        ;;
esac

cmake_args=(
    -S "${repo_root}"
    -B "${repo_root}/build"
    -G Ninja
    --fresh
    -DCMAKE_BUILD_TYPE=Release
    -DBUILD_VLLM_BRIDGE="${build_bridge}"
    -DNIXL_ROOT="${NIXL_CPP_PREFIX}"
    -DCMAKE_PREFIX_PATH="${NIXL_CPP_PREFIX};${CUDA_HOME}"
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
)

if [[ "${build_bridge}" == "ON" ]]; then
    python_executable="${NIXL_CPP_PYTHON:-${venv_path}/bin/python}"
    if [[ ! -x "${python_executable}" ]]; then
        echo "Inference Python not found: ${python_executable}" >&2
        echo "Run scripts/bootstrap_inference.sh before configuring --bridge." >&2
        exit 1
    fi
    cmake_args+=("-DPython3_EXECUTABLE=${python_executable}")
fi

cmake "${cmake_args[@]}"
cmake --build "${repo_root}/build" --parallel
