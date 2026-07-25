"""Historical Python NIXL/UCX bridge for vLLM's prefetch offloader."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import torch
from nixl import nixl_agent, nixl_agent_config


def _span_nbytes(tensor: torch.Tensor) -> int:
    if tensor.numel() == 0:
        return 0
    max_element_offset = sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride())
    )
    return (max_element_offset + 1) * tensor.element_size()


@dataclass
class PreparedTransfer:
    label: str
    nbytes: int
    local_dlist: object
    remote_dlist: object
    handle: object
    pending: bool = False
    started_at: float = 0.0


class NixlLoopbackBridge:
    """Own registered memory and reusable Python NIXL requests."""

    def __init__(self, name: str = "python_vllm_weight_streamer") -> None:
        self.name = name
        config = nixl_agent_config(
            enable_prog_thread=True,
            capture_telemetry=True,
            backends=["UCX"],
        )
        self.agent = nixl_agent(name, config)
        if "UCX" not in self.agent.backends:
            raise RuntimeError("NIXL UCX plugin was not instantiated")
        memory_types = set(self.agent.get_backend_mem_types("UCX"))
        if not {"DRAM_SEG", "VRAM_SEG"}.issubset(memory_types):
            raise RuntimeError(
                f"UCX lacks required DRAM/VRAM support: {memory_types}"
            )
        self.requests: list[PreparedTransfer] = []
        self._registrations: list[object] = []
        self.transfer_count = 0
        self.transferred_bytes = 0
        self.transfer_seconds = 0.0
        self.poll_count = 0

    @staticmethod
    def _regions(
        tensors: Sequence[torch.Tensor], *, registration: bool
    ) -> list[tuple]:
        regions = []
        for tensor in tensors:
            if not tensor.is_contiguous():
                raise ValueError("NIXL tensor must be contiguous")
            nbytes = _span_nbytes(tensor)
            if nbytes <= 0:
                raise ValueError("NIXL cannot prepare an empty tensor")
            device_id = max(tensor.get_device(), 0)
            base = (tensor.data_ptr(), nbytes, device_id)
            regions.append(base + ("",) if registration else base)
        return regions

    def prepare(
        self,
        specs: Sequence[
            tuple[str, Sequence[torch.Tensor], Sequence[torch.Tensor]]
        ],
    ) -> list[PreparedTransfer]:
        all_host: dict[tuple[int, int], torch.Tensor] = {}
        all_gpu: dict[tuple[int, int], torch.Tensor] = {}
        for label, sources, destinations in specs:
            if len(sources) != len(destinations) or not sources:
                raise ValueError(
                    f"{label}: source/destination lists do not match"
                )
            for source, destination in zip(sources, destinations):
                if (
                    source.device.type != "cpu"
                    or destination.device.type != "cuda"
                ):
                    raise ValueError(
                        f"{label}: expected CPU->CUDA, got "
                        f"{source.device}->{destination.device}"
                    )
                source_bytes = _span_nbytes(source)
                destination_bytes = _span_nbytes(destination)
                if source_bytes != destination_bytes:
                    raise ValueError(
                        f"{label}: byte-span mismatch "
                        f"{source_bytes} != {destination_bytes}"
                    )
                if not source.is_pinned():
                    raise ValueError(f"{label}: source is not pinned")
                all_host[(source.data_ptr(), source_bytes)] = source
                all_gpu[(destination.data_ptr(), destination_bytes)] = (
                    destination
                )

        self._registrations.append(
            self.agent.register_memory(
                self._regions(list(all_host.values()), registration=True),
                mem_type="DRAM",
                backends=["UCX"],
            )
        )
        self._registrations.append(
            self.agent.register_memory(
                self._regions(list(all_gpu.values()), registration=True),
                mem_type="VRAM",
                backends=["UCX"],
            )
        )

        for label, sources, destinations in specs:
            local = self.agent.prep_xfer_dlist(
                "",
                self._regions(sources, registration=False),
                mem_type="DRAM",
                backends=["UCX"],
            )
            remote = self.agent.prep_xfer_dlist(
                self.name,
                self._regions(destinations, registration=False),
                mem_type="VRAM",
                backends=["UCX"],
            )
            indices = list(range(len(sources)))
            handle = self.agent.make_prepped_xfer(
                "WRITE",
                local,
                indices,
                remote,
                indices,
                backends=["UCX"],
            )
            selected = self.agent.query_xfer_backend(handle)
            if selected != "UCX":
                raise RuntimeError(
                    f"{label}: expected UCX, NIXL selected {selected}"
                )
            request = PreparedTransfer(
                label=label,
                nbytes=sum(_span_nbytes(tensor) for tensor in sources),
                local_dlist=local,
                remote_dlist=remote,
                handle=handle,
            )
            self.requests.append(request)
        return self.requests

    def start(self, request: PreparedTransfer) -> None:
        if request.pending:
            self.wait(request)
        request.started_at = time.perf_counter()
        state = self.agent.transfer(request.handle)
        if state == "ERR":
            raise RuntimeError(f"NIXL transfer failed to start: {request.label}")
        request.pending = state == "PROC"
        if not request.pending:
            self._finish(request)

    def _finish(self, request: PreparedTransfer) -> None:
        self.transfer_seconds += time.perf_counter() - request.started_at
        self.transfer_count += 1
        self.transferred_bytes += request.nbytes
        request.pending = False

    def wait(self, request: PreparedTransfer) -> None:
        while request.pending:
            state = self.agent.check_xfer_state(request.handle)
            self.poll_count += 1
            if state == "DONE":
                self._finish(request)
            elif state == "ERR":
                request.pending = False
                raise RuntimeError(f"NIXL transfer failed: {request.label}")

    def wait_all(self) -> None:
        for request in self.requests:
            self.wait(request)

    def stats(self) -> dict[str, int | float | str]:
        return {
            "implementation": "python",
            "backend": "UCX",
            "prepared_requests": len(self.requests),
            "transfer_count": self.transfer_count,
            "transferred_bytes": self.transferred_bytes,
            "transfer_seconds": self.transfer_seconds,
            "effective_gbps": (
                self.transferred_bytes / self.transfer_seconds / 1e9
                if self.transfer_seconds
                else 0.0
            ),
            "poll_count": self.poll_count,
        }


_ORIGINAL_METHODS: dict[str, Any] = {}


def install_vllm_nixl_patch() -> None:
    if version("vllm") != "0.25.1":
        raise RuntimeError("The Python baseline requires exactly vLLM 0.25.1")
    from vllm.model_executor.offloader.prefetch import PrefetchOffloader

    if _ORIGINAL_METHODS:
        return
    _ORIGINAL_METHODS.update(
        post_init=PrefetchOffloader.post_init,
        start=PrefetchOffloader._start_prefetch,
        wait=PrefetchOffloader._wait_for_layer,
        sync=PrefetchOffloader.sync_prev_onload,
        join=PrefetchOffloader.join_after_forward,
    )

    def post_init(self: Any) -> None:
        _ORIGINAL_METHODS["post_init"](self)
        if not self.module_offloaders:
            return
        self.copy_stream.synchronize()
        bridge = NixlLoopbackBridge()
        specs = []
        for index, module_offloader in enumerate(self.module_offloaders):
            sources = []
            destinations = []
            for offloader in module_offloader._param_offloaders.values():
                sources.append(offloader._cpu_storage)
                destinations.append(offloader._gpu_buffer)
            specs.append(
                (f"offloaded_layer_{index}", sources, destinations)
            )
        requests = bridge.prepare(specs)
        for module_offloader, request in zip(
            self.module_offloaders, requests
        ):
            module_offloader._python_nixl_request = request
        self._python_nixl_bridge = bridge
        for index in range(
            min(self.prefetch_step, len(self.module_offloaders))
        ):
            start_prefetch(self, index)
        print(
            "POC_PYTHON_NIXL_READY="
            + json.dumps(
                {
                    "implementation": "python",
                    "backend": "UCX",
                    "offloaded_layers": len(self.module_offloaders),
                    "offloaded_bytes": self.total_offloaded_bytes,
                    "staging_bytes": self.buffer_pool.total_bytes,
                }
            ),
            flush=True,
        )

    def start_prefetch(self: Any, layer_index: int) -> None:
        bridge = getattr(self, "_python_nixl_bridge", None)
        if bridge is None:
            _ORIGINAL_METHODS["start"](self, layer_index)
            return
        torch.cuda.current_stream().synchronize()
        request = self.module_offloaders[
            layer_index
        ]._python_nixl_request
        bridge.start(request)

    def wait_for_layer(self: Any, layer_index: int) -> None:
        bridge = getattr(self, "_python_nixl_bridge", None)
        if bridge is None:
            _ORIGINAL_METHODS["wait"](self, layer_index)
            return
        request = self.module_offloaders[
            layer_index
        ]._python_nixl_request
        bridge.wait(request)

    def wait_all(self: Any, original_name: str) -> None:
        bridge = getattr(self, "_python_nixl_bridge", None)
        if bridge is None:
            _ORIGINAL_METHODS[original_name](self)
        else:
            bridge.wait_all()

    PrefetchOffloader.post_init = post_init
    PrefetchOffloader._start_prefetch = start_prefetch
    PrefetchOffloader._wait_for_layer = wait_for_layer
    PrefetchOffloader.sync_prev_onload = lambda self: wait_all(self, "sync")
    PrefetchOffloader.join_after_forward = lambda self: wait_all(self, "join")


def current_vllm_nixl_stats() -> dict[str, int | float | str]:
    from vllm.model_executor.offloader import get_offloader

    bridge = getattr(get_offloader(), "_python_nixl_bridge", None)
    return (
        bridge.stats()
        if bridge is not None
        else {"implementation": "python", "backend": "not-initialized"}
    )
