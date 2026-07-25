#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${script_dir}/env.sh"

echo "compiler: $(g++ --version | head -1)"
echo "cuda: $(nvcc --version | tail -1)"
"${NIXL_CPP_PREFIX}/bin/ucx_info" -v | head -8
deps_root="${NIXL_CPP_DEPS_ROOT:-${NIXL_CPP_CACHE_ROOT}/deps}"
if [[ -d "${deps_root}/ucx/.git" ]]; then
    echo "ucx commit: $(git -C "${deps_root}/ucx" rev-parse HEAD)"
fi
if [[ -d "${deps_root}/nixl/.git" ]]; then
    echo "nixl commit: $(git -C "${deps_root}/nixl" rev-parse HEAD)"
fi
find "${NIXL_CPP_PREFIX}" -maxdepth 5 \
    \( -name 'libnixl.so*' -o -name 'libplugin_UCX.so' \) -print
