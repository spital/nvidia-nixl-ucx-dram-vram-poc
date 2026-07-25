#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=env.sh
source "${repo_root}/scripts/env.sh"

deps_root="${NIXL_CPP_DEPS_ROOT:-${NIXL_CPP_CACHE_ROOT}/deps}"
prefix="${NIXL_CPP_PREFIX}"
jobs="${NIXL_CPP_JOBS:-$(nproc)}"
cuda_root="${CUDA_HOME}"
ucx_commit="b6a9d47fccce849c28111f05a7fa8f1c930ff17d"
nixl_commit="b20f4d0adb95f53c4a1272915ef8d86cec304584"
cuda_version="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)"
expected_marker="$(
    printf 'cuda=%s\nucx=%s\nnixl=%s' \
        "${cuda_version}" "${ucx_commit}" "${nixl_commit}"
)"
export PATH="${cuda_root}/bin:${PATH}"
export NIXL_CPP_DEPS_ROOT="${deps_root}"
export LD_LIBRARY_PATH="${prefix}/lib:${prefix}/lib64:${prefix}/lib/x86_64-linux-gnu:${cuda_root}/lib64:${cuda_root}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export PKG_CONFIG_PATH="${prefix}/lib/pkgconfig:${prefix}/lib64/pkgconfig:${PKG_CONFIG_PATH:-}"

ucx_src="${deps_root}/ucx"
nixl_src="${deps_root}/nixl"

mkdir -p "${deps_root}" "${prefix}"

if [[ -x "${prefix}/bin/ucx_info" ||
      -f "${prefix}/lib/libnixl.so" ||
      -f "${prefix}/lib/x86_64-linux-gnu/libnixl.so" ]]; then
    if [[ ! -f "${prefix}/.nixl-ucx-cpp-build" ]]; then
        echo "Existing install prefix has no verifiable build marker: ${prefix}" >&2
        echo "Use a fresh NIXL_CPP_PREFIX." >&2
        exit 1
    fi
    actual_marker="$(<"${prefix}/.nixl-ucx-cpp-build")"
    if [[ "${actual_marker}" != "${expected_marker}" ]]; then
        echo "Existing install prefix does not match the pinned stack:" >&2
        echo "${prefix}" >&2
        exit 1
    fi
fi

checkout_commit() {
    local url="$1"
    local destination="$2"
    local commit="$3"
    local label="$4"

    if [[ ! -e "${destination}" ]]; then
        git init --quiet "${destination}"
        git -C "${destination}" remote add origin "${url}"
        git -C "${destination}" fetch --depth 1 origin "${commit}"
        git -C "${destination}" checkout --quiet --detach "${commit}"
    elif [[ ! -d "${destination}/.git" ]]; then
        echo "${label} source exists but is not a Git checkout: ${destination}" >&2
        exit 1
    fi

    local actual
    actual="$(git -C "${destination}" rev-parse HEAD)"
    if [[ "${actual}" != "${commit}" ]]; then
        echo "${label} checkout mismatch: expected ${commit}, found ${actual}" >&2
        echo "Use a fresh NIXL_CPP_DEPS_ROOT or restore the pinned checkout." >&2
        exit 1
    fi
}

checkout_commit \
    https://github.com/openucx/ucx.git \
    "${ucx_src}" "${ucx_commit}" UCX

if [[ ! -x "${prefix}/bin/ucx_info" ]]; then
    (
        cd "${ucx_src}"
        ./autogen.sh
        mkdir -p build
        cd build
        ../contrib/configure-release-mt \
            --prefix="${prefix}" \
            --disable-static \
            --disable-doxygen-doc \
            --with-cuda="${cuda_root}" \
            --with-verbs \
            --with-rdmacm \
            --without-gdrcopy
        make -j"${jobs}"
        make install-strip
    )
fi
if ! "${prefix}/bin/ucx_info" -v | grep -q 'Library version: 1.21.0'; then
    echo "Existing UCX installation is not version 1.21.0: ${prefix}" >&2
    exit 1
fi

checkout_commit \
    https://github.com/ai-dynamo/nixl.git \
    "${nixl_src}" "${nixl_commit}" NIXL

if [[ ! -f "${prefix}/lib/x86_64-linux-gnu/libnixl.so" &&
      ! -f "${prefix}/lib/libnixl.so" ]]; then
    rm -rf "${nixl_src}/build"
    meson setup "${nixl_src}/build" "${nixl_src}" \
        --prefix="${prefix}" \
        --buildtype=release \
        -Denable_plugins=UCX \
        -Dbuild_tests=false \
        -Dbuild_examples=false \
        -Dwith_trace=false \
        -Dnixl_cuda_arch_list=120 \
        -Ducx_path="${prefix}" \
        -Dcudapath_inc="${cuda_root}/include" \
        -Dcudapath_lib="${cuda_root}/lib64"
    meson compile -C "${nixl_src}/build" -j "${jobs}"
    meson install -C "${nixl_src}/build"
fi

nixl_library="$(
    find "${prefix}" -maxdepth 4 -type f -name 'libnixl.so' -print -quit
)"
ucx_plugin="$(
    find "${prefix}" -maxdepth 6 -type f -name 'libplugin_UCX.so' -print -quit
)"
if [[ -z "${nixl_library}" || -z "${ucx_plugin}" ]]; then
    echo "Pinned NIXL build is incomplete under ${prefix}" >&2
    exit 1
fi

{
    printf 'cuda=%s\n' "${cuda_version}"
    printf 'ucx=%s\n' "${ucx_commit}"
    printf 'nixl=%s\n' "${nixl_commit}"
} >"${prefix}/.nixl-ucx-cpp-build"

"${repo_root}/scripts/show_versions.sh"
