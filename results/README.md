# Validation artifacts

The publication workflow generates two machine-readable records and one raw
lane-selection log:

- `native_cuda13.json`: native transfer and synthetic pipeline data, including
  every timing sample, direct-CUDA control, byte-verification status, machine
  metadata, exact dependency commits, command line, timestamp, and source Git
  revision.
- `ucx_lane_cuda13.log`: the `UCX_LOG_LEVEL=info` line showing the transport
  selected for the same-process endpoint. This is supporting trace evidence;
  the program itself verifies the selected NIXL backend handle.
- `inference_cuda13.json`: repeated dense-128B generations, raw token IDs and
  timings, summary statistics, model metadata digests, public checkpoint
  revision, Python stack, CUDA runtime mappings, bridge telemetry, and source
  Git revision.

Regenerate the native files from a clean, committed checkout:

```bash
./scripts/configure.sh --native-only
./scripts/capture_validation.sh --full \
  --output results/native_cuda13.json \
  --trace-output results/ucx_lane_cuda13.log
```

Regenerate inference after building the optional bridge:

```bash
export MODEL_DIR=/path/to/Mistral-Medium-3.5-128B-NVFP4
./scripts/bootstrap_inference.sh
./scripts/configure.sh --bridge
./scripts/run_128b.sh \
  --model "$MODEL_DIR" \
  --max-tokens 8 \
  --repetitions 3 \
  --output results/inference_cuda13.json
```

Bandwidth is decimal GB/s (`bytes / seconds / 1e9`). End-to-end token rate
includes prompt processing and all streamed weight transfers. Bridge aggregate
time spans request post until scheduler-observed completion and can include
prefetch residency; it must not be interpreted as physical bus bandwidth.

The committed files are host-specific experimental evidence, not portable
performance guarantees.
