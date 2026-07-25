#!/usr/bin/env python3
"""Run dense Mistral Medium 3.5 128B with native NIXL/UCX streaming."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any


MODEL_ID = "nvidia/Mistral-Medium-3.5-128B-NVFP4"
MODEL_REVISION = "b8c66d2098edd8c9c26bde2b2ff41b5967e111ae"


def configure_runtime_environment() -> None:
    """Set safe, persistent defaults before importing CUDA packages."""
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("MAX_JOBS", "1")
    os.environ.setdefault("FLASHINFER_NVCC_THREADS", "1")

    default_cache = Path(
        os.environ.get(
            "NIXL_CPP_CACHE_ROOT",
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            / "nixl-ucx-cpp",
        )
    )
    flashinfer_cache = default_cache / "flashinfer"
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(flashinfer_cache))
    os.environ.setdefault(
        "TORCH_EXTENSIONS_DIR", str(default_cache / "torch_extensions")
    )
    os.environ["PATH"] = f"{Path(sys.executable).parent}:{os.environ['PATH']}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the text-only dense 128B smoke test with 75 language blocks "
            "streamed through native C++ NIXL/UCX requests."
        )
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL_DIR"),
        help="Local checkpoint directory (or set MODEL_DIR). Required.",
    )
    parser.add_argument(
        "--model-id",
        default=MODEL_ID,
        help="Public checkpoint ID recorded in result provenance.",
    )
    parser.add_argument(
        "--model-revision",
        default=MODEL_REVISION,
        help="Public checkpoint revision recorded in result provenance.",
    )
    parser.add_argument(
        "--prompt",
        default="The capital of France is",
        help="Prompt used for each deterministic generation sample.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8,
        help="Exact number of tokens requested per sample (default: 8).",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="Generation repetitions after one model load (default: 1).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=128,
        help="Maximum context length for this memory-constrained POC.",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=7,
        help="vLLM offloader module group size (validated default: 7).",
    )
    parser.add_argument(
        "--offload-in-group",
        type=int,
        default=6,
        help="Modules offloaded in each group (validated default: 6).",
    )
    parser.add_argument(
        "--prefetch-step",
        type=int,
        default=1,
        help="Number of offloaded modules prefetched ahead.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.95,
        help="vLLM GPU memory utilization ceiling.",
    )
    parser.add_argument(
        "--kv-cache-mib",
        type=int,
        default=256,
        help="Explicit FP8 KV-cache allocation in MiB.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON result path; parent directory must exist.",
    )
    args = parser.parse_args(argv)

    if not args.model:
        parser.error("--model is required unless MODEL_DIR is set")
    model_path = Path(args.model)
    if not model_path.is_dir():
        parser.error(f"checkpoint directory does not exist: {model_path}")
    for required in ("config.json", "model.safetensors.index.json"):
        if not (model_path / required).is_file():
            parser.error(f"checkpoint is missing {required}")
    if args.max_tokens < 2:
        parser.error("--max-tokens must be at least 2 to measure decode")
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    if args.max_model_len < len(args.prompt.split()) + args.max_tokens:
        parser.error("--max-model-len is too small for prompt plus output")
    if args.group_size < 1 or args.offload_in_group < 1:
        parser.error("offload group values must be positive")
    if args.offload_in_group >= args.group_size:
        parser.error("--offload-in-group must be smaller than --group-size")
    if args.prefetch_step < 1:
        parser.error("--prefetch-step must be positive")
    if not 0.0 < args.gpu_memory_utilization <= 1.0:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    if args.kv_cache_mib < 1:
        parser.error("--kv-cache-mib must be positive")
    if args.output is not None and not args.output.parent.is_dir():
        parser.error(f"output parent directory does not exist: {args.output.parent}")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_value(repo_root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def lscpu_field(name: str) -> str:
    prefix = f"{name}:"
    result = subprocess.run(
        ["lscpu"],
        check=True,
        capture_output=True,
        text=True,
    )
    for line in result.stdout.splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip()
    return "unknown"


def command_template(args: argparse.Namespace) -> list[str]:
    template = [
        "./scripts/run_128b.sh",
        "--model",
        "$MODEL_DIR",
        "--model-id",
        args.model_id,
        "--model-revision",
        args.model_revision,
        "--prompt",
        args.prompt,
        "--max-tokens",
        str(args.max_tokens),
        "--repetitions",
        str(args.repetitions),
        "--max-model-len",
        str(args.max_model_len),
        "--group-size",
        str(args.group_size),
        "--offload-in-group",
        str(args.offload_in_group),
        "--prefetch-step",
        str(args.prefetch_step),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--kv-cache-mib",
        str(args.kv_cache_mib),
    ]
    if args.output is not None:
        template.extend(["--output", args.output.as_posix()])
    return template


def metric_value(metrics: Any, name: str) -> float | None:
    value = getattr(metrics, name, None) if metrics is not None else None
    return float(value) if value is not None else None


def generation_sample(
    llm: Any,
    sampling_params: Any,
    prompt: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    request = llm.generate([prompt], sampling_params)[0]
    elapsed = time.perf_counter() - started
    output = request.outputs[0]
    token_count = len(output.token_ids)
    metrics = request.metrics
    first_token_latency = metric_value(metrics, "first_token_latency")
    queued = metric_value(metrics, "queued_ts")
    scheduled = metric_value(metrics, "scheduled_ts")
    first_token = metric_value(metrics, "first_token_ts")
    last_token = metric_value(metrics, "last_token_ts")
    ttft = (
        first_token_latency
        if first_token_latency is not None and first_token_latency > 0
        else None
    )
    queue_seconds = (
        scheduled - queued
        if scheduled is not None
        and queued is not None
        and scheduled >= queued
        else None
    )
    prefill_seconds = (
        first_token - scheduled
        if first_token is not None
        and scheduled is not None
        and first_token >= scheduled
        else None
    )
    decode_seconds = (
        last_token - first_token
        if last_token is not None and first_token is not None and token_count > 1
        else None
    )
    return {
        "text": output.text,
        "token_ids": list(output.token_ids),
        "prompt_tokens": len(request.prompt_token_ids or []),
        "generated_tokens": token_count,
        "end_to_end_seconds": elapsed,
        "end_to_end_tokens_per_second": token_count / elapsed,
        "time_to_first_token_seconds": ttft,
        "engine_queue_seconds": queue_seconds,
        "engine_prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "decode_tokens_per_second": (
            (token_count - 1) / decode_seconds
            if decode_seconds is not None and decode_seconds > 0
            else None
        ),
    }


def summarize(samples: list[dict[str, Any]], key: str) -> dict[str, float] | None:
    values = [float(sample[key]) for sample in samples if sample[key] is not None]
    if not values:
        return None
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "pstdev": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    args = parse_args()
    cache_environment = {
        "nixl_cache_root_provided": "NIXL_CPP_CACHE_ROOT" in os.environ,
        "flashinfer_workspace_provided": (
            "FLASHINFER_WORKSPACE_BASE" in os.environ
        ),
        "paths_redacted": True,
    }
    configure_runtime_environment()
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "build"))

    from nixl_vllm import current_vllm_nixl_stats, install_vllm_nixl_patch

    install_vllm_nixl_patch()

    import torch
    from vllm import LLM, SamplingParams

    model_path = Path(args.model)
    git_commit = git_value(repo_root, "rev-parse", "HEAD")
    git_dirty = bool(git_value(repo_root, "status", "--porcelain"))
    before_free, total_vram = torch.cuda.mem_get_info()
    load_started = time.perf_counter()
    llm = LLM(
        model=str(model_path),
        tokenizer_mode="mistral",
        quantization=None,
        max_model_len=args.max_model_len,
        kv_cache_memory_bytes=args.kv_cache_mib * 1024**2,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        enable_flashinfer_autotune=False,
        kernel_config={"enable_cutedsl_warmup": False},
        trust_remote_code=False,
        offload_group_size=args.group_size,
        offload_num_in_group=args.offload_in_group,
        offload_prefetch_step=args.prefetch_step,
        limit_mm_per_prompt={"image": 0, "video": 0},
        enable_prefix_caching=False,
        disable_log_stats=False,
    )
    model_and_engine_init_seconds = time.perf_counter() - load_started
    after_load_free, _ = torch.cuda.mem_get_info()

    sampling_params = SamplingParams(temperature=0, max_tokens=args.max_tokens)
    samples = [
        generation_sample(llm, sampling_params, args.prompt)
        for _ in range(args.repetitions)
    ]
    for sample in samples:
        if sample["generated_tokens"] != args.max_tokens:
            raise RuntimeError("generation stopped before the requested token count")

    stats = current_vllm_nixl_stats()
    if (
        stats.get("implementation") != "native_cpp"
        or stats.get("backend") != "UCX"
        or not stats.get("backend_handle_verified")
    ):
        raise RuntimeError("generation did not verify the native C++ UCX bridge")

    runtime_libraries = sorted(
        {
            Path(line.rsplit(maxsplit=1)[-1]).name
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "libcudart" in line
        }
    )
    if any("libcudart.so.12" in library for library in runtime_libraries):
        raise RuntimeError("inference process loaded a CUDA 12 runtime")

    template = command_template(args)
    shell_template = " ".join(map(shlex.quote, template)).replace(
        shlex.quote("$MODEL_DIR"), '"$MODEL_DIR"'
    )
    result = {
        "schema_version": 1,
        "provenance": {
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit,
            "git_worktree_dirty_before_capture": git_dirty,
            "command_argv_template": template,
            "command_shell_template": shell_template,
        },
        "machine": {
            "platform": platform.platform(),
            "kernel": platform.release(),
            "cpu": lscpu_field("Model name"),
            "gpu": torch.cuda.get_device_name(0),
            "gpu_compute_capability": list(torch.cuda.get_device_capability(0)),
            "gpu_memory_bytes": total_vram,
            "cuda_runtime_libraries": runtime_libraries,
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "vllm": version("vllm"),
            "flashinfer": version("flashinfer-python"),
            "transformers": version("transformers"),
        },
        "runtime_environment": {
            key: os.environ[key]
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "FLASHINFER_NVCC_THREADS",
                "MAX_JOBS",
                "TOKENIZERS_PARALLELISM",
                "VLLM_ENABLE_V1_MULTIPROCESSING",
                "VLLM_USE_V2_MODEL_RUNNER",
            )
            if key in os.environ
        },
        "cache_environment": cache_environment,
        "checkpoint": {
            "id": args.model_id,
            "revision": args.model_revision,
            "config_sha256": sha256_file(model_path / "config.json"),
            "index_sha256": sha256_file(
                model_path / "model.safetensors.index.json"
            ),
            "architecture": "Mistral3ForConditionalGeneration",
            "language_layers": 88,
            "vision_disabled": True,
            "quantization": (
                "ModelOpt mixed: FP8 attention/edge MLP and "
                "NVFP4 middle-layer MLP"
            ),
        },
        "configuration": {
            "prompt": args.prompt,
            "max_tokens": args.max_tokens,
            "repetitions": args.repetitions,
            "max_model_len": args.max_model_len,
            "kv_cache_mib": args.kv_cache_mib,
            "group_size": args.group_size,
            "offload_num_in_group": args.offload_in_group,
            "prefetch_step": args.prefetch_step,
            "gpu_memory_utilization": args.gpu_memory_utilization,
        },
        "initialization": {
            "model_and_engine_seconds": model_and_engine_init_seconds,
            "vram_used_after_load_bytes": total_vram - after_load_free,
            "vram_free_before_load_bytes": before_free,
        },
        "generation": {
            "samples": samples,
            "end_to_end_tokens_per_second": summarize(
                samples, "end_to_end_tokens_per_second"
            ),
            "time_to_first_token_seconds": summarize(
                samples, "time_to_first_token_seconds"
            ),
            "engine_queue_seconds": summarize(
                samples, "engine_queue_seconds"
            ),
            "engine_prefill_seconds": summarize(
                samples, "engine_prefill_seconds"
            ),
            "decode_tokens_per_second": summarize(
                samples, "decode_tokens_per_second"
            ),
        },
        "nixl": stats,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True)
    print("POC_128B_RESULT=" + json.dumps(result, sort_keys=True), flush=True)
    if args.output is not None:
        args.output.write_text(serialized + "\n")


if __name__ == "__main__":
    main()
