"""Route vLLM's prefetch offloader through the native C++ NIXL/UCX bridge."""

from __future__ import annotations

import json
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import torch

from nixl_cpp_bridge import NativeNixlBridge


def _span_nbytes(tensor: torch.Tensor) -> int:
    if tensor.numel() == 0:
        return 0
    max_element_offset = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return (max_element_offset + 1) * tensor.element_size()


def _is_non_overlapping_and_dense(tensor: torch.Tensor) -> bool:
    """Accept contiguous and transposed-dense layouts, but reject holes/aliases."""
    required_stride = 1
    dimensions = sorted(
        range(tensor.ndim), key=lambda dimension: tensor.stride(dimension)
    )
    for dimension in dimensions:
        size = tensor.size(dimension)
        if size <= 1:
            continue
        if tensor.stride(dimension) != required_stride:
            return False
        required_stride *= size
    return True


_ORIGINAL_METHODS: dict[str, Any] = {}
_SUPPORTED_VLLM_VERSION = "0.25.1"


def _validate_tensor(tensor: torch.Tensor, *, expected_device: str, label: str) -> int:
    if tensor.device.type != expected_device:
        raise RuntimeError(
            f"{label} must be on {expected_device}, found {tensor.device}"
        )
    if tensor.numel() == 0:
        raise RuntimeError(f"{label} is empty")
    if not _is_non_overlapping_and_dense(tensor):
        raise RuntimeError(
            f"{label} must have a non-overlapping dense storage layout"
        )
    span_bytes = _span_nbytes(tensor)
    storage_offset_bytes = tensor.storage_offset() * tensor.element_size()
    if storage_offset_bytes + span_bytes > tensor.untyped_storage().nbytes():
        raise RuntimeError(f"{label} exceeds its backing storage")
    return span_bytes


def _require_supported_vllm() -> None:
    try:
        installed = version("vllm")
    except PackageNotFoundError as error:
        raise RuntimeError("vLLM is not installed") from error
    if installed != _SUPPORTED_VLLM_VERSION:
        raise RuntimeError(
            "This private-API integration supports exactly "
            f"vLLM {_SUPPORTED_VLLM_VERSION}; found {installed}."
        )


def install_vllm_nixl_patch() -> None:
    """Replace vLLM eager H2D prefetches with prepared native NIXL requests."""
    _require_supported_vllm()
    import vllm.model_executor.model_loader.utils as loader_utils
    from vllm.model_executor.offloader.prefetch import PrefetchOffloader

    if _ORIGINAL_METHODS:
        return

    _ORIGINAL_METHODS.update(
        device_loading_context=loader_utils.device_loading_context,
        post_init=PrefetchOffloader.post_init,
        start=PrefetchOffloader._start_prefetch,
        wait=PrefetchOffloader._wait_for_layer,
        sync=PrefetchOffloader.sync_prev_onload,
        join=PrefetchOffloader.join_after_forward,
    )

    def sync_reprocessed_cpu_weights() -> None:
        """Release stale pinned copies after each quantized module is processed.

        vLLM normally waits until every layer is processed before refreshing
        offloader storage. A 128B model then temporarily retains both the old
        pinned tensors and every newly repacked CPU tensor, exceeding 120 GiB.
        Refreshing only changed tensors after each module bounds the transient
        duplication to one quantized operator.
        """
        from vllm.model_executor.offloader import get_offloader

        offloader = get_offloader()
        for module_offloader in offloader.module_offloaders:
            for param_offloader in module_offloader._param_offloaders.values():
                try:
                    param = param_offloader._param
                except AttributeError:
                    continue
                storage = param_offloader._cpu_storage
                if (
                    param.data.device.type == "cpu"
                    and storage is not None
                    and param.data.data_ptr() != storage.data_ptr()
                ):
                    refreshed_bytes = _span_nbytes(param.data)
                    param_offloader._update_cpu_storage_from_param()
                    # Make the parameter own the refreshed pinned tensor now,
                    # instead of retaining a second pageable copy until post_init.
                    if param_offloader._cpu_storage is not None:
                        param.data = param_offloader._cpu_storage
                    offloader._nixl_cpp_reprocessed_bytes = (
                        getattr(offloader, "_nixl_cpp_reprocessed_bytes", 0)
                        + refreshed_bytes
                    )

    @contextmanager
    def bounded_device_loading_context(
        module: torch.nn.Module, target_device: torch.device
    ):
        original = _ORIGINAL_METHODS["device_loading_context"]
        with original(module, target_device) as loaded:
            yield loaded
        sync_reprocessed_cpu_weights()

    loader_utils.device_loading_context = bounded_device_loading_context

    def post_init(self: Any) -> None:
        _ORIGINAL_METHODS["post_init"](self)
        if not self.module_offloaders:
            return

        # The stock initializer performs the first direct CUDA prefetch.
        # Drain it before registering stable storage, then overwrite it through
        # NIXL so even the first real layer consumes UCX-delivered weights.
        self.copy_stream.synchronize()
        bridge = NativeNixlBridge()
        specs: list[list[tuple[int, int, int, int]]] = []
        for module_offloader in self.module_offloaders:
            regions = []
            for param_offloader in module_offloader._param_offloaders.values():
                source = param_offloader._cpu_storage
                destination = param_offloader._gpu_buffer
                if source is None or destination is None:
                    raise RuntimeError("vLLM offloader storage is not initialized")
                source_bytes = _validate_tensor(
                    source, expected_device="cpu", label="offloaded source"
                )
                destination_bytes = _validate_tensor(
                    destination,
                    expected_device="cuda",
                    label="staging destination",
                )
                if (
                    source.shape != destination.shape
                    or source.stride() != destination.stride()
                    or source.dtype != destination.dtype
                ):
                    raise RuntimeError(
                        "native NIXL source/destination layout mismatch: "
                        f"shape {tuple(source.shape)}/{tuple(destination.shape)}, "
                        f"stride {source.stride()}/{destination.stride()}, "
                        f"dtype {source.dtype}/{destination.dtype}"
                    )
                if source_bytes != destination_bytes:
                    raise RuntimeError(
                        "native NIXL byte-span mismatch: "
                        f"{source_bytes} != {destination_bytes}"
                    )
                if not source.is_pinned():
                    raise RuntimeError("vLLM offloaded weight is not pinned")
                regions.append(
                    (
                        source.data_ptr(),
                        destination.data_ptr(),
                        source_bytes,
                        destination.get_device(),
                    )
                )
            specs.append(regions)

        bridge.prepare(specs)
        self._nixl_cpp_bridge = bridge
        for index in range(min(self.prefetch_step, len(self.module_offloaders))):
            _nixl_start(self, index)

        print(
            "POC_CPP_NIXL_READY="
            + json.dumps(
                {
                    "implementation": "native_cpp",
                    "backend": "UCX",
                    "offloaded_layers": len(self.module_offloaders),
                    "offloaded_bytes": self.total_offloaded_bytes,
                    "staging_bytes": self.buffer_pool.total_bytes,
                    "requests": bridge.stats()["prepared_requests"],
                    "bounded_reprocessed_bytes": getattr(
                        self, "_nixl_cpp_reprocessed_bytes", 0
                    ),
                }
            ),
            flush=True,
        )

    def _nixl_start(self: Any, layer_idx: int) -> None:
        bridge = getattr(self, "_nixl_cpp_bridge", None)
        if bridge is None:
            _ORIGINAL_METHODS["start"](self, layer_idx)
            return
        # A circular slot may only be overwritten after compute stops reading it.
        torch.cuda.current_stream().synchronize()
        bridge.start(layer_idx)

    def wait_for_layer(self: Any, layer_idx: int) -> None:
        bridge = getattr(self, "_nixl_cpp_bridge", None)
        if bridge is None:
            _ORIGINAL_METHODS["wait"](self, layer_idx)
            return
        bridge.wait(layer_idx)

    def sync_prev(self: Any) -> None:
        bridge = getattr(self, "_nixl_cpp_bridge", None)
        if bridge is None:
            _ORIGINAL_METHODS["sync"](self)
            return
        bridge.wait_all()

    def join_after(self: Any) -> None:
        bridge = getattr(self, "_nixl_cpp_bridge", None)
        if bridge is None:
            _ORIGINAL_METHODS["join"](self)
            return
        bridge.wait_all()

    PrefetchOffloader.post_init = post_init
    PrefetchOffloader._start_prefetch = _nixl_start
    PrefetchOffloader._wait_for_layer = wait_for_layer
    PrefetchOffloader.sync_prev_onload = sync_prev
    PrefetchOffloader.join_after_forward = join_after


def current_vllm_nixl_stats() -> dict[str, int | float | str | bool]:
    from vllm.model_executor.offloader import get_offloader

    bridge = getattr(get_offloader(), "_nixl_cpp_bridge", None)
    return (
        dict(bridge.stats())
        if bridge is not None
        else {"implementation": "native_cpp", "backend": "not-initialized"}
    )
