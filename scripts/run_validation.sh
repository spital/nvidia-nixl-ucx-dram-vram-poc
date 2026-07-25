#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
# shellcheck source=env.sh
source "${script_dir}/env.sh"

full=false
case "${1:-}" in
    --full)
        full=true
        ;;
    --smoke|"")
        ;;
    --help)
        cat <<'EOF'
Usage: scripts/run_validation.sh [--smoke|--full]

The default smoke test pins 128 MiB of host memory. --full reproduces the
481 MiB benchmark and 19.3 GB, 80-layer scheduler validation.
EOF
        exit 0
        ;;
    *)
        echo "Unknown argument: $1" >&2
        exit 2
        ;;
esac

"${script_dir}/configure.sh" --native-only

if [[ "${full}" == "true" ]]; then
    "${repo_root}/build/nixl_ucx_stream" \
        --mode bench --bytes 481MiB --iterations 15 --warmup 3
    "${repo_root}/build/nixl_ucx_stream" \
        --mode stream --bytes 481329152 --layers 80 \
        --host-slots 40 --compute-us 5000
else
    "${repo_root}/build/nixl_ucx_stream" \
        --mode bench --bytes 64MiB --iterations 3 --warmup 1
    "${repo_root}/build/nixl_ucx_stream" \
        --mode stream --bytes 64MiB --layers 8 \
        --host-slots 2 --compute-us 1000
fi
