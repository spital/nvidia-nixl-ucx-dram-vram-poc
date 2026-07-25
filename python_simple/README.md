# Curated Python baseline

This directory preserves the Python NIXL/UCX implementation that motivated
the native C++ path. It is derived from `nixl-llama-stream-poc` commit
`10aeb5f82024a1f066450edbc4264f709ae4b32c`; local paths, the unavailable 8B
checkpoint, and machine-specific cache defaults were removed before import.

The baseline uses NIXL's Python bindings for registration, prepared requests,
progress, and telemetry. vLLM still performs packed NVFP4 inference. On the
original host, a 481 MiB same-process request reached 0.902 GB/s because the
default peer-error mode selected a TCP lane. The root native implementation
demonstrates and captures the faster `rma(self/memory)` route.

This is an optional historical baseline with its own environment:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r python_simple/requirements.txt

# Transfer-only baseline; requires a CUDA GPU and NIXL's UCX plugin.
.venv/bin/python python_simple/benchmark_nixl_ucx.py

# Optional 70B reproduction. Obtain the checkpoint under its Llama 3.3 terms.
export MODEL_DIR=/path/to/nvidia--Llama-3.3-70B-Instruct-NVFP4
.venv/bin/python python_simple/run_streamed.py --model "$MODEL_DIR"
```

The sanitized historical evidence is in
[`results/validation_results.json`](results/validation_results.json). Its raw
timing samples and exact checkpoint revision were not recorded in 2026-07-23,
so it should not be treated as a rigorous current benchmark.
