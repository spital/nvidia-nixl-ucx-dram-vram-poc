#!/usr/bin/env python3
"""Compare Python NIXL/UCX and PyTorch H2D copies."""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from nixl_bridge import NixlLoopbackBridge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mib",
        type=int,
        default=481,
        help="Transfer payload in MiB (default: 481).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=15,
        help="Measured repetitions (default: 15).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Warm-up repetitions excluded from timing (default: 3).",
    )
    args = parser.parse_args()
    if args.mib < 1 or args.iterations < 1 or args.warmup < 0:
        parser.error("payload/iterations must be positive and warmup nonnegative")
    return args


def main() -> None:
    args = parse_args()
    nbytes = args.mib * 1024**2
    source = torch.full(
        (nbytes,), 0xA5, dtype=torch.uint8, pin_memory=True
    )
    destination = torch.empty(nbytes, dtype=torch.uint8, device="cuda")

    bridge = NixlLoopbackBridge("python_layer_benchmark")
    request = bridge.prepare(
        [("layer_payload", [source], [destination])]
    )[0]
    for _ in range(args.warmup):
        bridge.start(request)
        bridge.wait(request)

    nixl_times = []
    for _ in range(args.iterations):
        started = time.perf_counter()
        bridge.start(request)
        bridge.wait(request)
        nixl_times.append(time.perf_counter() - started)
    nixl_verified = torch.equal(destination.cpu(), source)

    destination.zero_()
    direct_times = []
    copy_stream = torch.cuda.Stream()
    for _ in range(args.warmup):
        with torch.cuda.stream(copy_stream):
            destination.copy_(source, non_blocking=True)
        copy_stream.synchronize()
    for _ in range(args.iterations):
        started = time.perf_counter()
        with torch.cuda.stream(copy_stream):
            destination.copy_(source, non_blocking=True)
        copy_stream.synchronize()
        direct_times.append(time.perf_counter() - started)
    direct_verified = torch.equal(destination.cpu(), source)

    nixl_median = statistics.median(nixl_times)
    direct_median = statistics.median(direct_times)
    result = {
        "implementation": "python",
        "payload_bytes": nbytes,
        "iterations": args.iterations,
        "warmup": args.warmup,
        "nixl_samples_seconds": nixl_times,
        "torch_samples_seconds": direct_times,
        "nixl_verified": nixl_verified,
        "torch_verified": direct_verified,
        "nixl_backend": bridge.agent.query_xfer_backend(request.handle),
        "nixl_median_seconds": nixl_median,
        "nixl_median_gbps": nbytes / nixl_median / 1e9,
        "torch_median_seconds": direct_median,
        "torch_median_gbps": nbytes / direct_median / 1e9,
    }
    print("POC_TRANSFER_RESULT=" + json.dumps(result))
    if (
        not nixl_verified
        or not direct_verified
        or result["nixl_backend"] != "UCX"
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
