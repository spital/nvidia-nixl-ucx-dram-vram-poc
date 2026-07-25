# Native NIXL/UCX weight streaming on one RTX 5090

This proof of concept runs the text portion of the dense
[`nvidia/Mistral-Medium-3.5-128B-NVFP4`](https://huggingface.co/nvidia/Mistral-Medium-3.5-128B-NVFP4)
checkpoint on a 32 GB RTX 5090. The packed checkpoint is 95,224,812,960 bytes,
far larger than VRAM, so vLLM keeps most language-block weights in pinned host
memory and stages them through reusable native C++ NIXL/UCX requests.

This repository asks two narrow questions:

1. Can same-process NIXL/UCX host-to-device transfers approach the available
   PCIe bandwidth?
2. Can those transfers drive real dense 128B text inference when most weights
   do not fit in VRAM?

On the CUDA 13 reference host, a byte-verified 504,365,056-byte request reached
**28.407 GB/s through NIXL/UCX**, effectively matching a direct CUDA copy. The
128B functional run generated eight deterministic tokens at **0.3765 token/s
mean end to end** over three repetitions:

```text
prompt: The capital of France is
output:  Paris. Paris is known for its iconic
```

These are proof-of-operation results, not a production serving benchmark. The
inference path is Python/vLLM orchestration with native C++ weight movement;
it is not a C++ transformer implementation.

## How it works

The tested vLLM layout keeps 13 of 88 language blocks resident and offloads
75. The bridge registers stable pinned CPU storage and two GPU staging slots,
prepares one NIXL write request per offloaded block, and verifies that each
request selected the configured UCX backend handle.

```text
packed checkpoint
      |
      v
pinned host weights -- prepared NIXL/UCX write --> GPU staging slot A
                                                \-> GPU staging slot B
                                                        |
                                      vLLM/FlashInfer packed kernels
```

The native scheduler separately demonstrates double buffering: while a CUDA
kernel consumes layer `n` from one slot, UCX transfers layer `n+1` into the
other. Host memory registration, descriptor preparation, and request
construction all happen before its timed loop.

UCX selects `rma(self/memory)` for the fast same-process endpoint when this POC
uses `ucx_error_handling_mode=none`. The `self` transport does not support peer
failure handling, so `--error-mode peer` takes a different, slower path. Do
not use the loopback setting for a remote process or node that can fail.

## Reference result

The publication run used Ubuntu 24.04, Linux 7.1, an RTX 5090 at PCIe Gen4
x16, driver 610.43.03, and a consistently CUDA 13.0 userspace. UCX and NIXL
were rebuilt from the immutable revisions below:

| Component | Tested version |
|---|---|
| CUDA toolkit/runtime | 13.0 / `libcudart.so.13` |
| UCX | 1.21.0, `b6a9d47fccce849c28111f05a7fa8f1c930ff17d` |
| NIXL | 1.3.1, `b20f4d0adb95f53c4a1272915ef8d86cec304584` |
| Python | 3.12.13 |
| PyTorch | 2.11.0+cu130 |
| vLLM | 0.25.1 |
| FlashInfer | 0.6.13 |
| Transformers | 5.14.1 |

The committed full CUDA 13 capture measured:

| Validation | Result |
|---|---:|
| NIXL/UCX, 504,365,056 bytes | 28.4065 GB/s |
| direct `cudaMemcpyAsync` control | 28.2098 GB/s |
| synthetic 80-layer pipeline, 38.506 GB total | 28.2279 GB/s |
| pipeline overlap vs. measured sequential estimate | 1.2757x |
| 128B, three deterministic 8-token samples | 0.37646 token/s mean end to end |
| 128B, warm median | 0.38348 token/s end to end |
| 128B decode-only | 0.44735 token/s mean |
| 128B TTFT | 5.6178 s mean / 5.2117 s median |
| post-load VRAM use | 25,372,590,080 bytes |

The result capture records raw samples, variance, exact commands, machine and
software metadata, Git revision, checkpoint revision and metadata digests,
full-buffer verification, and the UCX lane-selection log. See
[`results/`](results/) for the committed artifacts and their interpretation.
The primary files are
[`native_cuda13.json`](results/native_cuda13.json),
[`ucx_lane_cuda13.log`](results/ucx_lane_cuda13.log), and
[`inference_cuda13.json`](results/inference_cuda13.json).

All three samples produced the same token IDs
`[6993, 1046, 6993, 1395, 4629, 1394, 2246, 90282]`. End-to-end rates were
0.36230, 0.38359, and 0.38348 token/s (population standard deviation
0.01001). Decode-only rates were 0.44729, 0.44746, and 0.44731 token/s.
The first TTFT was 6.4306 seconds because it includes a one-time Triton
slot-mapping compilation; the two warm TTFT samples were 5.2110 and 5.2117
seconds. Warm-cache model-plus-engine initialization took 674.62 seconds,
including a 19.47-second vLLM engine warmup.

## Requirements

The native transfer test needs Linux, a CUDA-capable GPU, a CUDA 13 development
toolkit, a C++20 compiler, CMake, Ninja, Meson, and the UCX build dependencies.
The 128B run additionally needs:

- an RTX 5090-class Blackwell GPU with approximately 32 GB VRAM;
- approximately 120 GiB of available host RAM and unlimited locked memory;
- about 96 GB for the checkpoint, plus persistent build and JIT-cache space;
- Python 3.12 and `uv`;
- access to the gated checkpoint and acceptance of its governing model terms.

The checkpoint model card identifies the NVIDIA Open Model License metadata
and Mistral's Modified MIT terms. Review the current model card and license
before downloading or redistributing weights. The model is not included here.

For a container, expose the GPU, use the host NVIDIA driver, provide a CUDA
13 development image, set unlimited memlock, and leave enough host memory
outside the container for the OS. A large shared-memory mount is optional;
all repository defaults use persistent XDG cache/data locations instead.

Install the Ubuntu 24.04 build packages:

```bash
sudo apt-get update
sudo apt-get install -y \
  autoconf automake cmake libibverbs-dev libnuma-dev librdmacm-dev \
  libtool meson ninja-build pkg-config pybind11-dev python3-dev shellcheck
```

Verify the essential runtime limits before the large test:

```bash
nvcc --version
nvidia-smi
ulimit -l
free -h
```

`ulimit -l` should report `unlimited`.

## Build the native benchmark

The dependency build defaults to ignored persistent directories inside the
checkout. It fetches exact commits, rejects mismatched existing checkouts,
builds UCX and NIXL against the detected CUDA toolkit, and installs them under
`.local/`.

```bash
./scripts/build_deps.sh
./scripts/configure.sh --native-only
./scripts/run_validation.sh          # lightweight 64 MiB smoke test
```

To keep dependencies elsewhere, set `XDG_CACHE_HOME`, `XDG_DATA_HOME`,
`NIXL_CPP_DEPS_ROOT`, or `NIXL_CPP_PREFIX` before the first command.
`CUDA_HOME` is optional when `/usr/local/cuda`, `/opt/cuda`, or `nvcc` on
`PATH` identifies the intended toolkit.

For a disposable test, those cache/data variables may explicitly point into
`/dev/shm`. That tmpfs is volatile and consumes host RAM, so it is unsuitable
for the 128B defaults and can increase out-of-memory risk.

The full publication configuration temporarily pins 19,253,166,080 bytes of
host memory and uses about 1 GB of VRAM:

```bash
./scripts/run_validation.sh --full

./scripts/capture_validation.sh --full \
  --output results/native_cuda13.json \
  --trace-output results/ucx_lane_cuda13.log
```

The capture command fails if full-buffer verification fails, if the backend
handle is not UCX, if the lane log is absent, or if the measured NIXL path is
below 28 GB/s.

## Run dense 128B inference

First obtain the exact public checkpoint revision:

```text
model:    nvidia/Mistral-Medium-3.5-128B-NVFP4
revision: b8c66d2098edd8c9c26bde2b2ff41b5967e111ae
```

For example, after authenticating with Hugging Face, download that revision to
a persistent directory using the `hf download` command from
`huggingface_hub`. Then export its path:

```bash
export MODEL_DIR=/path/to/Mistral-Medium-3.5-128B-NVFP4
```

Install the exact tested direct Python dependencies and build the optional
pybind11 bridge:

```bash
./scripts/bootstrap_inference.sh
./scripts/configure.sh --bridge
```

Run the deterministic publication sample:

```bash
./scripts/run_128b.sh \
  --model "$MODEL_DIR" \
  --max-tokens 8 \
  --repetitions 3 \
  --output results/inference_cuda13.json
```

`--help` documents every model-memory and sampling control. The runner records
the public model ID/revision and metadata SHA-256 values, never the local model
path. It rejects any loaded CUDA 12 runtime and verifies the native backend
handle after generation.

On a cold cache, FlashInfer may compile Blackwell kernels for tens of minutes
while the model is resident. The runner deliberately sets `MAX_JOBS=1` and
`FLASHINFER_NVCC_THREADS=1`; unconstrained compilation can exhaust a 128 GiB
host. Reuse the default persistent cache between runs.

## Native controls

The executable exposes both the transfer-only benchmark and the synthetic
pipeline:

```bash
source ./scripts/env.sh

./build/nixl_ucx_stream \
  --mode bench --bytes 481MiB --iterations 15 --warmup 3

./build/nixl_ucx_stream \
  --mode stream --bytes 481329152 --layers 80 \
  --host-slots 40 --compute-us 5000
```

Every benchmark compares the complete GPU output byte-for-byte outside the
timing interval and includes a direct CUDA control. User-selected host/device
allocation sizes are checked for arithmetic overflow and available memory
before allocation.

For a peer-failure-safe local comparison:

```bash
./build/nixl_ucx_stream \
  --mode bench --bytes 481MiB --iterations 15 --warmup 3 \
  --error-mode peer --chunks 4 --threads 4 --workers 5 \
  --engine-config \
  'TCP_TX_SEG_SIZE=1M,TCP_RX_SEG_SIZE=4M,TCP_SNDBUF=64M,TCP_RCVBUF=64M,TCP_MAX_BW=100GBps'
```

Those TCP values are a local diagnostic, not multi-node tuning advice.

## Historical Python baseline

[`python_simple/`](python_simple/) contains a sanitized, attributed copy of the
earlier Python/default-configuration experiment. Its saved 0.902 GB/s result
used a progress thread, peer/default error handling, and a TCP route, so it is
not evidence that Python is intrinsically slower than C++. It is retained to
show the implementation lineage, not as a controlled language comparison.

## Scope and limitations

- Only the text path is exercised. The vision tower is disabled.
- The checkpoint has 88 dense language layers with ModelOpt mixed
  quantization: FP8 attention and edge MLPs, and NVFP4 middle-layer MLPs.
- vLLM performs tokenization, scheduling, KV-cache management, and packed
  kernels. C++ owns NIXL/UCX memory registration and weight transfers.
- The integration patches private vLLM 0.25.1 prefetch-offloader methods and
  refuses other versions. Any vLLM upgrade requires a fresh audit.
- The 28+ GB/s path is same-process loopback. No remote-process, RDMA,
  multi-GPU, or multi-node claim is made.
- The standalone pipeline uses synthetic CUDA work. Its overlap result is not
  model throughput.
- The inference result is a small, single-request functional sample with a
  128-token maximum context and 256 MiB FP8 KV cache. It is not concurrent or
  long-context serving data.
- First-run JIT compilation and the approximately 11-minute checkpoint load
  make cold-start latency substantial.
- `ucx_error_handling_mode=none` is appropriate only for this local loopback
  experiment. Remote endpoints need suitable failure handling.

## Development and license

Run the non-GPU checks with:

```bash
./scripts/lint.sh
```

CI checks shell syntax and ShellCheck, Python syntax and argument help,
repository metadata, result JSON syntax, and a dependency-free CMake
configuration path. GPU validation remains an explicit local job.

This repository is MIT licensed; see [LICENSE](LICENSE) and
[AUTHORS.md](AUTHORS.md). NIXL, UCX, CUDA, PyTorch, vLLM, FlashInfer, Mistral,
and the checkpoint retain their own licenses and terms.

Upstream projects:

- [NIXL](https://github.com/ai-dynamo/nixl)
- [UCX](https://github.com/openucx/ucx)
- [vLLM](https://github.com/vllm-project/vllm)
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
