#!/usr/bin/env bash

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
data_root="${XDG_DATA_HOME:-${repo_root}/.local/share}"
cache_root="${XDG_CACHE_HOME:-${repo_root}/.cache}"
prefix="${NIXL_CPP_PREFIX:-${data_root}/nixl-ucx-cpp/prefix}"

detect_cuda_root() {
    local candidate
    if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
        printf '%s\n' "${CUDA_HOME}"
        return
    fi
    for candidate in /usr/local/cuda /opt/cuda; do
        if [[ -x "${candidate}/bin/nvcc" ]]; then
            printf '%s\n' "${candidate}"
            return
        fi
    done
    if command -v nvcc >/dev/null 2>&1; then
        candidate="$(cd -- "$(dirname -- "$(command -v nvcc)")/.." && pwd)"
        printf '%s\n' "${candidate}"
        return
    fi
    echo "Unable to find nvcc; set CUDA_HOME to a CUDA development toolkit." >&2
    return 1
}

cuda_root="$(detect_cuda_root)" || {
    if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
        return 1
    fi
    exit 1
}

export NIXL_CPP_PREFIX="${prefix}"
export NIXL_CPP_CACHE_ROOT="${NIXL_CPP_CACHE_ROOT:-${cache_root}/nixl-ucx-cpp}"
export CUDA_HOME="${cuda_root}"
export PATH="${prefix}/bin:${cuda_root}/bin:${PATH}"
export PKG_CONFIG_PATH="${prefix}/lib/pkgconfig:${prefix}/lib64/pkgconfig:${PKG_CONFIG_PATH:-}"
export LD_LIBRARY_PATH="${prefix}/lib:${prefix}/lib64:${prefix}/lib/x86_64-linux-gnu:${cuda_root}/lib64:${cuda_root}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"

for plugin_dir in \
    "${prefix}/lib/x86_64-linux-gnu/plugins" \
    "${prefix}/lib/nixl/plugins" \
    "${prefix}/lib64/nixl/plugins" \
    "${prefix}/lib/x86_64-linux-gnu/nixl/plugins"; do
    if [[ -d "${plugin_dir}" ]]; then
        export NIXL_PLUGIN_DIR="${plugin_dir}"
        break
    fi
done

export NIXL_CPP_REPO_ROOT="${repo_root}"
