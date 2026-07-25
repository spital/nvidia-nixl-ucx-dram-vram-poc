#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

mapfile -t shell_files < <(find scripts python_simple -type f -name '*.sh' -print 2>/dev/null)
if ((${#shell_files[@]})); then
    bash -n "${shell_files[@]}"
    shellcheck -x -P scripts "${shell_files[@]}"
fi

python3 -m compileall -q python scripts tests python_simple
python3 -m unittest discover -s tests -v
python3 python/run_128b.py --help >/dev/null
clang-format --dry-run --Werror src/main.cu src/python_bridge.cpp
cmake -S . -B build/ci-configure -DNIXL_POC_CONFIGURE_ONLY=ON
git diff --check
