#!/usr/bin/env python3
"""Run the historical 70B Python NIXL/UCX streaming baseline."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def configure_environment() -> None:
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cache_root = Path(
        os.environ.get(
            "XDG_CACHE_HOME", Path.home() / ".cache"
        )
    ) / "nixl-python-baseline"
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(cache_root))
    os.environ.setdefault(
        "TORCH_EXTENSIONS_DIR", str(cache_root / "torch_extensions")
    )
    os.environ["PATH"] = f"{Path(sys.executable).parent}:{os.environ['PATH']}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL_DIR"),
        help="Local 70B checkpoint directory (or set MODEL_DIR). Required.",
    )
    parser.add_argument(
        "--prompt",
        default="The capital of France is",
        help="Deterministic functional smoke-test prompt.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2,
        help="Exact output-token count (default: 2).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=64,
        help="Maximum context length (default: 64).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=2,
        help="Offloader group size (validated default: 2).",
    )
    parser.add_argument(
        "--offload-in-group",
        type=int,
        default=1,
        help="Offloaded modules per group (validated default: 1).",
    )
    args = parser.parse_args()
    if not args.model:
        parser.error("--model is required unless MODEL_DIR is set")
    if not Path(args.model).is_dir():
        parser.error(f"checkpoint directory does not exist: {args.model}")
    if args.max_tokens < 1 or args.max_model_len < 1:
        parser.error("token limits must be positive")
    return args


def main() -> None:
    args = parse_args()
    configure_environment()
    from nixl_bridge import (
        current_vllm_nixl_stats,
        install_vllm_nixl_patch,
    )

    install_vllm_nixl_patch()
    import torch
    from vllm import LLM, SamplingParams

    before_free, total_vram = torch.cuda.mem_get_info()
    started = time.perf_counter()
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        kv_cache_memory_bytes=256 * 1024**2,
        gpu_memory_utilization=0.95,
        enforce_eager=True,
        enable_flashinfer_autotune=False,
        trust_remote_code=False,
        offload_group_size=args.group_size,
        offload_num_in_group=args.offload_in_group,
        offload_prefetch_step=1,
    )
    loaded_seconds = time.perf_counter() - started
    after_load_free, _ = torch.cuda.mem_get_info()
    generation_started = time.perf_counter()
    output = llm.generate(
        [args.prompt],
        SamplingParams(temperature=0, max_tokens=args.max_tokens),
    )[0].outputs[0]
    generation_seconds = time.perf_counter() - generation_started
    result = {
        "model_id": "nvidia/Llama-3.3-70B-Instruct-NVFP4",
        "prompt": args.prompt,
        "text": output.text,
        "token_ids": list(output.token_ids),
        "load_seconds": loaded_seconds,
        "generation_seconds": generation_seconds,
        "vram_total_bytes": total_vram,
        "vram_used_after_load_bytes": total_vram - after_load_free,
        "vram_free_before_load_bytes": before_free,
        "nixl": current_vllm_nixl_stats(),
    }
    print("POC_STREAMED_RESULT=" + json.dumps(result), flush=True)
    if result["nixl"].get("backend") != "UCX":
        raise RuntimeError("generation did not use the Python UCX bridge")


if __name__ == "__main__":
    main()
