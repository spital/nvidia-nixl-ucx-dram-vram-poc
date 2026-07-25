#!/usr/bin/env python3
"""Capture native benchmark, pipeline, lane, and machine provenance as JSON."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "nixl_ucx_stream"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination for the machine-readable JSON result.",
    )
    parser.add_argument(
        "--trace-output",
        type=Path,
        help="Optional destination for the captured UCX lane-selection log.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the 481 MiB/40-slot publication configuration.",
    )
    args = parser.parse_args()
    for path in (args.output, args.trace_output):
        if path is not None and not path.parent.is_dir():
            parser.error(f"parent directory does not exist: {path.parent}")
    if not BINARY.is_file():
        parser.error("native binary is missing; run scripts/configure.sh first")
    return args


def run_text(command: list[str], **kwargs: Any) -> str:
    return subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        **kwargs,
    ).stdout.strip()


def run_json(command: list[str]) -> dict[str, Any]:
    return json.loads(run_text(command))


def git(*arguments: str) -> str:
    return run_text(["git", *arguments], cwd=ROOT)


def source_commit(name: str) -> str | None:
    deps_root = Path(
        os.environ.get(
            "NIXL_CPP_DEPS_ROOT",
            Path(os.environ["NIXL_CPP_CACHE_ROOT"]) / "deps",
        )
    )
    checkout = deps_root / name
    if not (checkout / ".git").is_dir():
        return None
    return run_text(["git", "-C", str(checkout), "rev-parse", "HEAD"])


def lscpu_field(name: str) -> str:
    prefix = f"{name}:"
    for line in run_text(["lscpu"]).splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip()
    return "unknown"


def main() -> None:
    args = parse_args()
    if args.full:
        benchmark_argv = [
            str(BINARY),
            "--mode",
            "bench",
            "--bytes",
            "481MiB",
            "--iterations",
            "15",
            "--warmup",
            "3",
        ]
        stream_argv = [
            str(BINARY),
            "--mode",
            "stream",
            "--bytes",
            "481329152",
            "--layers",
            "80",
            "--host-slots",
            "40",
            "--compute-us",
            "5000",
        ]
    else:
        benchmark_argv = [
            str(BINARY),
            "--mode",
            "bench",
            "--bytes",
            "64MiB",
            "--iterations",
            "3",
            "--warmup",
            "1",
        ]
        stream_argv = [
            str(BINARY),
            "--mode",
            "stream",
            "--bytes",
            "64MiB",
            "--layers",
            "8",
            "--host-slots",
            "2",
            "--compute-us",
            "1000",
        ]

    git_commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    benchmark = run_json(benchmark_argv)
    stream = run_json(stream_argv)

    trace_argv = [
        str(BINARY),
        "--mode",
        "bench",
        "--bytes",
        "8MiB",
        "--iterations",
        "1",
        "--warmup",
        "0",
    ]
    trace_env = os.environ.copy()
    trace_env["UCX_LOG_LEVEL"] = "info"
    trace_run = subprocess.run(
        trace_argv,
        check=True,
        capture_output=True,
        text=True,
        env=trace_env,
    )
    trace_text = trace_run.stdout + "\n" + trace_run.stderr
    trace_lines = [
        line
        for line in trace_text.splitlines()
        if line.lstrip().startswith("[") and "UCX" in line
    ]
    lane_lines = [line for line in trace_lines if "self cfg#" in line]
    if not lane_lines:
        raise RuntimeError("UCX lane-selection evidence was not captured")

    if args.full and benchmark["nixl_GBps"] < 28.0:
        raise RuntimeError("full NIXL/UCX benchmark did not reach 28 GB/s")
    if benchmark["verification"] != "passed" or stream["verification"] != "passed":
        raise RuntimeError("native byte verification failed")

    gpu_query = run_text(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max",
            "--format=csv,noheader,nounits",
        ]
    )
    native_cuda_linkage = [
        line.strip()
        for line in run_text(["ldd", str(BINARY)]).splitlines()
        if "libcudart" in line
    ]
    if not native_cuda_linkage:
        raise RuntimeError("native CUDA runtime linkage was not captured")
    if any("libcudart.so.12" in line for line in native_cuda_linkage):
        raise RuntimeError("native executable links a CUDA 12 runtime")

    capture_argv = [
        "./scripts/capture_validation.sh",
        *(["--full"] if args.full else []),
        "--output",
        args.output.as_posix(),
    ]
    if args.trace_output is not None:
        capture_argv.extend(
            ["--trace-output", args.trace_output.as_posix()]
        )
    result = {
        "schema_version": 1,
        "provenance": {
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit,
            "git_worktree_dirty_before_capture": dirty,
            "capture_command": " ".join(map(shlex.quote, capture_argv)),
            "benchmark_argv": [
                "./build/nixl_ucx_stream",
                *benchmark_argv[1:],
            ],
            "stream_argv": [
                "./build/nixl_ucx_stream",
                *stream_argv[1:],
            ],
            "benchmark_shell": " ".join(
                map(shlex.quote, ["./build/nixl_ucx_stream", *benchmark_argv[1:]])
            ),
        },
        "machine": {
            "platform": platform.platform(),
            "kernel": platform.release(),
            "cpu": lscpu_field("Model name"),
            "gpu_query": gpu_query,
        },
        "software": {
            "compiler": run_text(["g++", "--version"]).splitlines()[0],
            "cuda": run_text(["nvcc", "--version"]).splitlines()[-1],
            "ucx": run_text(
                [str(Path(os.environ["NIXL_CPP_PREFIX"]) / "bin" / "ucx_info"), "-v"]
            ).splitlines()[0],
            "ucx_commit": source_commit("ucx"),
            "nixl_commit": source_commit("nixl"),
            "native_cuda_runtime_linkage": native_cuda_linkage,
        },
        "runtime_environment": {
            "CUDA_VISIBLE_DEVICES": os.environ.get(
                "CUDA_VISIBLE_DEVICES", "<unset>"
            ),
            "UCX_TLS": os.environ.get("UCX_TLS", "<unset>"),
            "UCX_NET_DEVICES": os.environ.get(
                "UCX_NET_DEVICES", "<unset>"
            ),
        },
        "ucx_lane_evidence": {
            "log_level": "info",
            "captured_lines": lane_lines,
            "interpretation": (
                "UCX reported rma(self/memory) for this same-process endpoint."
            ),
        },
        "benchmark": benchmark,
        "stream": stream,
    }

    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if args.trace_output is not None:
        args.trace_output.write_text("\n".join(lane_lines) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
