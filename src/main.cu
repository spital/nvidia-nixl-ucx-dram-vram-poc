#include <cuda_runtime.h>

#include <nixl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t kMiB = 1024ULL * 1024ULL;

struct Options {
  std::string mode = "bench";
  std::size_t bytes = 481ULL * kMiB;
  int iterations = 10;
  int warmup = 2;
  int chunks = 1;
  int threads = 0;
  int workers = 1;
  int layers = 80;
  int host_slots = 4;
  int compute_us = 5000;
  bool progress_thread = false;
  std::string engine_config;
  std::string error_mode = "none";
};

[[noreturn]] void fail(const std::string &message) { throw std::runtime_error(message); }

void cuda_check(cudaError_t status, const char *what) {
  if (status != cudaSuccess) {
    fail(std::string(what) + ": " + cudaGetErrorString(status));
  }
}

void nixl_check(nixl_status_t status, const char *what) {
  if (status != NIXL_SUCCESS) {
    fail(std::string(what) + ": " + nixlEnumStrings::statusStr(status));
  }
}

void wait_xfer(nixlAgent &agent, nixlXferReqH *request, nixl_status_t status) {
  while (status == NIXL_IN_PROG) {
    status = agent.getXferStatus(request);
  }
  nixl_check(status, "NIXL transfer");
}

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::size_t checked_multiply(std::size_t left, std::size_t right, const char *description) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    fail(std::string(description) + " exceeds addressable memory");
  }
  return left * right;
}

std::size_t host_available_bytes() {
  std::ifstream meminfo("/proc/meminfo");
  std::string key;
  unsigned long long kib = 0;
  std::string unit;
  while (meminfo >> key >> kib >> unit) {
    if (key == "MemAvailable:") {
      constexpr auto kKiB = 1024ULL;
      if (kib > std::numeric_limits<std::size_t>::max() / kKiB) {
        return std::numeric_limits<std::size_t>::max();
      }
      return static_cast<std::size_t>(kib * kKiB);
    }
  }
  return std::numeric_limits<std::size_t>::max();
}

void ensure_allocation_capacity(std::size_t host_bytes, std::size_t device_bytes) {
  constexpr std::size_t host_reserve = 2ULL * 1024ULL * kMiB;
  const auto host_available = host_available_bytes();
  if (host_available != std::numeric_limits<std::size_t>::max() &&
      (host_available <= host_reserve || host_bytes > host_available - host_reserve)) {
    fail("requested pinned host allocation leaves less than 2 GiB available");
  }

  std::size_t device_free = 0;
  std::size_t device_total = 0;
  cuda_check(cudaMemGetInfo(&device_free, &device_total), "cudaMemGetInfo");
  if (device_bytes > device_free) {
    fail("requested GPU allocation exceeds currently available VRAM");
  }
}

std::size_t parse_size(const std::string &text) {
  std::size_t used = 0;
  const auto value = std::stoull(text, &used);
  std::size_t multiplier = 1;
  const auto suffix = text.substr(used);
  if (suffix == "K" || suffix == "KiB")
    multiplier = 1024ULL;
  else if (suffix == "M" || suffix == "MiB")
    multiplier = kMiB;
  else if (suffix == "G" || suffix == "GiB")
    multiplier = 1024ULL * kMiB;
  else if (!suffix.empty())
    fail("invalid size suffix: " + suffix);
  if (value > std::numeric_limits<std::size_t>::max() / multiplier) {
    fail("size exceeds addressable memory: " + text);
  }
  return static_cast<std::size_t>(value) * multiplier;
}

Options parse_options(int argc, char **argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (++i >= argc)
        fail("missing value after " + arg);
      return argv[i];
    };
    if (arg == "--mode")
      opts.mode = next();
    else if (arg == "--bytes")
      opts.bytes = parse_size(next());
    else if (arg == "--iterations")
      opts.iterations = std::stoi(next());
    else if (arg == "--warmup")
      opts.warmup = std::stoi(next());
    else if (arg == "--chunks")
      opts.chunks = std::stoi(next());
    else if (arg == "--threads")
      opts.threads = std::stoi(next());
    else if (arg == "--workers")
      opts.workers = std::stoi(next());
    else if (arg == "--layers")
      opts.layers = std::stoi(next());
    else if (arg == "--host-slots")
      opts.host_slots = std::stoi(next());
    else if (arg == "--compute-us")
      opts.compute_us = std::stoi(next());
    else if (arg == "--progress-thread")
      opts.progress_thread = std::stoi(next()) != 0;
    else if (arg == "--engine-config")
      opts.engine_config = next();
    else if (arg == "--error-mode")
      opts.error_mode = next();
    else if (arg == "--help") {
      std::cout
          << "Usage: nixl_ucx_stream [options]\n"
          << "  --mode bench|stream       benchmark or 80-layer scheduler\n"
          << "  --bytes N[KiB|MiB|GiB]    bytes per layer (default 481MiB)\n"
          << "  --iterations N            measured benchmark repetitions\n"
          << "  --warmup N                warm-up repetitions\n"
          << "  --chunks N                contiguous NIXL descriptors/request\n"
          << "  --threads N               dedicated UCX backend threads\n"
          << "  --workers N               UCX workers (must exceed threads)\n"
          << "  --progress-thread 0|1     NIXL shared progress thread\n"
          << "  --engine-config K=V,...   raw UCX context settings\n"
          << "  --error-mode peer|none    UCX endpoint error handling (default none for loopback)\n"
          << "  --layers N                scheduler layer count (default 80)\n"
          << "  --host-slots N            cyclic pinned source buffers\n"
          << "  --compute-us N            synthetic GPU work per layer\n";
      std::exit(0);
    } else {
      fail("unknown argument: " + arg);
    }
  }
  if (opts.mode != "bench" && opts.mode != "stream")
    fail("--mode must be bench or stream");
  if (opts.error_mode != "peer" && opts.error_mode != "none") {
    fail("--error-mode must be peer or none");
  }
  if (opts.bytes == 0 || opts.chunks < 1 || opts.iterations < 1 || opts.warmup < 0 ||
      opts.threads < 0 || opts.workers < 1 || opts.layers < 1 || opts.host_slots < 1 ||
      opts.compute_us < 0) {
    fail("numeric options are out of range");
  }
  if (static_cast<std::size_t>(opts.chunks) > opts.bytes) {
    fail("chunks exceed bytes");
  }
  if (opts.threads > 0 && opts.workers <= opts.threads)
    opts.workers = opts.threads + 1;
  return opts;
}

struct NativeBuffers {
  std::uint8_t *host = nullptr;
  std::uint8_t *device = nullptr;
  std::size_t host_bytes = 0;
  std::size_t device_bytes = 0;

  NativeBuffers(std::size_t host_size, std::size_t device_size)
      : host_bytes(host_size), device_bytes(device_size) {
    ensure_allocation_capacity(host_bytes, device_bytes);
    cuda_check(cudaHostAlloc(reinterpret_cast<void **>(&host), host_bytes, cudaHostAllocPortable),
               "cudaHostAlloc");
    try {
      cuda_check(cudaMalloc(reinterpret_cast<void **>(&device), device_bytes), "cudaMalloc");
    } catch (...) {
      cudaFreeHost(host);
      throw;
    }
  }
  ~NativeBuffers() {
    if (device)
      cudaFree(device);
    if (host)
      cudaFreeHost(host);
  }
  NativeBuffers(const NativeBuffers &) = delete;
  NativeBuffers &operator=(const NativeBuffers &) = delete;
};

std::vector<std::pair<std::size_t, std::size_t>> segments(std::size_t bytes, int count) {
  std::vector<std::pair<std::size_t, std::size_t>> result;
  result.reserve(count);
  std::size_t offset = 0;
  for (int i = 0; i < count; ++i) {
    const std::size_t remain = bytes - offset;
    const std::size_t length = remain / static_cast<std::size_t>(count - i);
    result.emplace_back(offset, length);
    offset += length;
  }
  return result;
}

struct NixlContext {
  std::string name = "cpp-stream-loopback";
  nixlAgent agent;
  nixlBackendH *backend = nullptr;
  nixl_opt_args_t hints;
  nixl_reg_dlist_t host_registration{DRAM_SEG};
  nixl_reg_dlist_t device_registration{VRAM_SEG};
  bool host_registered = false;
  bool device_registered = false;

  NixlContext(const Options &opts, std::uint8_t *host, std::size_t host_bytes, std::uint8_t *device,
              std::size_t device_bytes)
      : agent(name, make_config(opts)) {
    std::vector<nixl_backend_t> plugins;
    nixl_check(agent.getAvailPlugins(plugins), "getAvailPlugins");
    if (std::find(plugins.begin(), plugins.end(), "UCX") == plugins.end()) {
      fail("UCX plugin is not discoverable; check NIXL_PLUGIN_DIR");
    }

    nixl_mem_list_t memories;
    nixl_b_params_t params;
    nixl_check(agent.getPluginParams("UCX", memories, params), "getPluginParams(UCX)");
    params["num_workers"] = std::to_string(opts.workers);
    params["num_threads"] = std::to_string(opts.threads);
    params["split_batch_size"] = opts.threads > 0 ? "1" : "1024";
    params["ucx_num_device_channels"] = "4";
    params["ucx_error_handling_mode"] = opts.error_mode;
    if (!opts.engine_config.empty())
      params["engine_config"] = opts.engine_config;
    nixl_check(agent.createBackend("UCX", params, backend), "createBackend(UCX)");
    hints.backends.push_back(backend);

    host_registration.addDesc(nixlBlobDesc(reinterpret_cast<std::uintptr_t>(host), host_bytes, 0));
    device_registration.addDesc(
        nixlBlobDesc(reinterpret_cast<std::uintptr_t>(device), device_bytes, 0));
    nixl_check(agent.registerMem(host_registration, &hints), "register pinned DRAM");
    host_registered = true;
    nixl_check(agent.registerMem(device_registration, &hints), "register VRAM");
    device_registered = true;
  }

  ~NixlContext() {
    if (device_registered)
      agent.deregisterMem(device_registration, &hints);
    if (host_registered)
      agent.deregisterMem(host_registration, &hints);
  }

  static nixlAgentConfig make_config(const Options &opts) {
    nixlAgentConfig config;
    config.useProgThread = opts.progress_thread;
    config.captureTelemetry = true;
    config.pthrDelay = 0;
    return config;
  }
};

struct PreparedRequest {
  nixlAgent &agent;
  nixlDlistH *local = nullptr;
  nixlDlistH *remote = nullptr;
  nixlXferReqH *request = nullptr;

  PreparedRequest(nixlAgent &agent_in, const std::string &self_name,
                  const nixl_xfer_dlist_t &source, const nixl_xfer_dlist_t &destination,
                  const nixl_opt_args_t &hints)
      : agent(agent_in) {
    auto *hint_ptr = const_cast<nixl_opt_args_t *>(&hints);
    nixl_check(agent.prepXferDlist(source, local, hint_ptr), "prep local descriptor list");
    try {
      nixl_check(agent.prepXferDlist(self_name, destination, remote, hint_ptr),
                 "prep loopback descriptor list");
      std::vector<int> indices(source.descCount());
      std::iota(indices.begin(), indices.end(), 0);
      nixl_check(agent.makeXferReq(NIXL_WRITE, local, indices, remote, indices, request, hint_ptr),
                 "make NIXL request");
    } catch (...) {
      if (remote)
        agent.releasedDlistH(remote);
      if (local)
        agent.releasedDlistH(local);
      throw;
    }
  }
  ~PreparedRequest() {
    if (request)
      agent.releaseXferReq(request);
    if (remote)
      agent.releasedDlistH(remote);
    if (local)
      agent.releasedDlistH(local);
  }
  PreparedRequest(const PreparedRequest &) = delete;
  PreparedRequest &operator=(const PreparedRequest &) = delete;
};

nixl_xfer_dlist_t make_list(nixl_mem_t type, std::uint8_t *base, std::size_t bytes, int chunks) {
  nixl_xfer_dlist_t list(type);
  for (const auto &[offset, length] : segments(bytes, chunks)) {
    list.addDesc(nixlBasicDesc(reinterpret_cast<std::uintptr_t>(base + offset), length, 0));
  }
  return list;
}

double percentile(std::vector<double> values, double fraction) {
  std::sort(values.begin(), values.end());
  const auto index = static_cast<std::size_t>((values.size() - 1) * fraction);
  return values[index];
}

void print_samples(const std::vector<double> &values) {
  std::cout << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0)
      std::cout << ", ";
    std::cout << values[index];
  }
  std::cout << ']';
}

void verify_buffer(const std::uint8_t *host, const std::uint8_t *device, std::size_t bytes) {
  constexpr std::size_t verification_chunk = 8 * kMiB;
  std::vector<std::uint8_t> output(std::min(bytes, verification_chunk));
  for (std::size_t offset = 0; offset < bytes; offset += output.size()) {
    const std::size_t length = std::min(output.size(), bytes - offset);
    cuda_check(cudaMemcpy(output.data(), device + offset, length, cudaMemcpyDeviceToHost),
               "copy verification chunk");
    if (std::memcmp(output.data(), host + offset, length) != 0) {
      fail("GPU full-buffer verification mismatch at offset " + std::to_string(offset));
    }
  }
}

void run_benchmark(const Options &opts) {
  NativeBuffers buffers(opts.bytes, opts.bytes);
  std::memset(buffers.host, 0xA5, opts.bytes);
  cuda_check(cudaMemset(buffers.device, 0, opts.bytes), "cudaMemset");

  NixlContext context(opts, buffers.host, opts.bytes, buffers.device, opts.bytes);
  auto source = make_list(DRAM_SEG, buffers.host, opts.bytes, opts.chunks);
  auto destination = make_list(VRAM_SEG, buffers.device, opts.bytes, opts.chunks);
  PreparedRequest prepared(context.agent, context.name, source, destination, context.hints);

  nixlBackendH *selected = nullptr;
  nixl_check(context.agent.queryXferBackend(prepared.request, selected), "queryXferBackend");
  if (selected != context.backend)
    fail("request did not select the configured UCX backend");

  std::vector<double> nixl_times;
  for (int i = 0; i < opts.warmup + opts.iterations; ++i) {
    const auto start = Clock::now();
    const auto status = context.agent.postXferReq(prepared.request);
    if (status < NIXL_SUCCESS)
      nixl_check(status, "postXferReq");
    wait_xfer(context.agent, prepared.request, status);
    const double elapsed = seconds_since(start);
    if (i >= opts.warmup)
      nixl_times.push_back(elapsed);
  }
  verify_buffer(buffers.host, buffers.device, opts.bytes);

  cudaStream_t stream = nullptr;
  cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  std::vector<double> cuda_times;
  for (int i = 0; i < opts.warmup + opts.iterations; ++i) {
    const auto start = Clock::now();
    cuda_check(
        cudaMemcpyAsync(buffers.device, buffers.host, opts.bytes, cudaMemcpyHostToDevice, stream),
        "cudaMemcpyAsync");
    cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    const double elapsed = seconds_since(start);
    if (i >= opts.warmup)
      cuda_times.push_back(elapsed);
  }
  cudaStreamDestroy(stream);
  verify_buffer(buffers.host, buffers.device, opts.bytes);

  const double nixl_median = percentile(nixl_times, 0.5);
  const double cuda_median = percentile(cuda_times, 0.5);
  const double nixl_gbps = static_cast<double>(opts.bytes) / nixl_median / 1e9;
  const double cuda_gbps = static_cast<double>(opts.bytes) / cuda_median / 1e9;
  std::cout << std::fixed << std::setprecision(6) << "{\n"
            << "  \"mode\": \"bench\",\n"
            << "  \"backend\": \"UCX\",\n"
            << "  \"backend_handle_verified\": true,\n"
            << "  \"verification\": \"passed\",\n"
            << "  \"bytes\": " << opts.bytes << ",\n"
            << "  \"chunks\": " << opts.chunks << ",\n"
            << "  \"threads\": " << opts.threads << ",\n"
            << "  \"workers\": " << opts.workers << ",\n"
            << "  \"progress_thread\": " << (opts.progress_thread ? "true" : "false") << ",\n"
            << "  \"ucx_error_mode\": \"" << opts.error_mode << "\",\n"
            << "  \"iterations\": " << opts.iterations << ",\n"
            << "  \"nixl_samples_seconds\": ";
  print_samples(nixl_times);
  std::cout << ",\n"
            << "  \"nixl_median_seconds\": " << nixl_median << ",\n"
            << "  \"nixl_GBps\": " << nixl_gbps << ",\n"
            << "  \"cuda_samples_seconds\": ";
  print_samples(cuda_times);
  std::cout << ",\n"
            << "  \"cuda_median_seconds\": " << cuda_median << ",\n"
            << "  \"cuda_GBps\": " << cuda_gbps << ",\n"
            << "  \"nixl_fraction_of_cuda\": " << nixl_gbps / cuda_gbps << "\n"
            << "}\n";
}

__global__ void timed_layer_kernel(const std::uint8_t *data, unsigned long long cycles,
                                   unsigned long long *sink) {
  const auto start = clock64();
  unsigned long long value = data[threadIdx.x & 255];
  while (clock64() - start < cycles) {
    value = (value * 6364136223846793005ULL + threadIdx.x + clock64()) ^ (value >> 17);
  }
  if (threadIdx.x == 0)
    atomicXor(sink, value);
}

void run_stream(const Options &opts) {
  const std::size_t host_total = checked_multiply(
      opts.bytes, static_cast<std::size_t>(opts.host_slots), "pinned host allocation");
  const std::size_t device_total = checked_multiply(opts.bytes, 2ULL, "GPU staging allocation");
  NativeBuffers buffers(host_total, device_total);
  for (int slot = 0; slot < opts.host_slots; ++slot) {
    std::memset(buffers.host + static_cast<std::size_t>(slot) * opts.bytes, 0x20 + (slot % 0x5f),
                opts.bytes);
  }
  cuda_check(cudaMemset(buffers.device, 0, device_total), "cudaMemset");

  NixlContext context(opts, buffers.host, host_total, buffers.device, device_total);
  std::vector<PreparedRequest *> requests;
  requests.reserve(opts.layers);
  try {
    for (int layer = 0; layer < opts.layers; ++layer) {
      auto *host = buffers.host + static_cast<std::size_t>(layer % opts.host_slots) * opts.bytes;
      auto *device = buffers.device + static_cast<std::size_t>(layer % 2) * opts.bytes;
      auto source = make_list(DRAM_SEG, host, opts.bytes, opts.chunks);
      auto destination = make_list(VRAM_SEG, device, opts.bytes, opts.chunks);
      requests.push_back(
          new PreparedRequest(context.agent, context.name, source, destination, context.hints));
      nixlBackendH *selected = nullptr;
      nixl_check(context.agent.queryXferBackend(requests.back()->request, selected),
                 "queryXferBackend");
      if (selected != context.backend)
        fail("stream request did not select UCX");
    }

    int clock_rate_khz = 0;
    cuda_check(cudaDeviceGetAttribute(&clock_rate_khz, cudaDevAttrClockRate, 0),
               "cudaDeviceGetAttribute clock rate");
    if (clock_rate_khz <= 0)
      fail("CUDA returned an invalid device clock rate");
    const auto cycles = static_cast<unsigned long long>(static_cast<double>(opts.compute_us) *
                                                        clock_rate_khz / 1000.0);
    cudaStream_t compute_stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking),
               "cudaStreamCreate");
    unsigned long long *sink = nullptr;
    cuda_check(cudaMalloc(reinterpret_cast<void **>(&sink), sizeof(*sink)), "cudaMalloc sink");
    cuda_check(cudaMemset(sink, 0, sizeof(*sink)), "cudaMemset sink");

    double compute_only_seconds = 0.0;
    if (cycles > 0) {
      timed_layer_kernel<<<1, 256, 0, compute_stream>>>(buffers.device, cycles, sink);
      cuda_check(cudaGetLastError(), "warm-up timed_layer_kernel");
      cuda_check(cudaStreamSynchronize(compute_stream), "compute warm-up");
      const auto compute_start = Clock::now();
      for (int layer = 0; layer < opts.layers; ++layer) {
        timed_layer_kernel<<<1, 256, 0, compute_stream>>>(buffers.device, cycles, sink);
      }
      cuda_check(cudaGetLastError(), "compute-only timed_layer_kernel");
      cuda_check(cudaStreamSynchronize(compute_stream), "compute-only synchronize");
      compute_only_seconds = seconds_since(compute_start);
      cuda_check(cudaMemset(sink, 0, sizeof(*sink)), "reset compute sink");
    }

    double summed_transfer = 0.0;
    const auto pipeline_start = Clock::now();
    auto status = context.agent.postXferReq(requests[0]->request);
    if (status < NIXL_SUCCESS)
      nixl_check(status, "post first layer");
    auto posted = Clock::now();
    wait_xfer(context.agent, requests[0]->request, status);
    summed_transfer += seconds_since(posted);

    for (int layer = 0; layer < opts.layers; ++layer) {
      nixl_status_t next_status = NIXL_SUCCESS;
      Clock::time_point next_start{};
      if (layer + 1 < opts.layers) {
        next_start = Clock::now();
        next_status = context.agent.postXferReq(requests[layer + 1]->request);
        if (next_status < NIXL_SUCCESS)
          nixl_check(next_status, "post next layer");
      }

      if (cycles > 0) {
        timed_layer_kernel<<<1, 256, 0, compute_stream>>>(
            buffers.device + static_cast<std::size_t>(layer % 2) * opts.bytes, cycles, sink);
        cuda_check(cudaGetLastError(), "timed_layer_kernel");
      }

      if (layer + 1 < opts.layers) {
        wait_xfer(context.agent, requests[layer + 1]->request, next_status);
        summed_transfer += seconds_since(next_start);
      }
      cuda_check(cudaStreamSynchronize(compute_stream), "compute stream synchronize");
    }
    const double pipeline_seconds = seconds_since(pipeline_start);

    const int last = opts.layers - 1;
    auto *expected = buffers.host + static_cast<std::size_t>(last % opts.host_slots) * opts.bytes;
    auto *actual = buffers.device + static_cast<std::size_t>(last % 2) * opts.bytes;
    verify_buffer(expected, actual, opts.bytes);

    unsigned long long sink_value = 0;
    cuda_check(cudaMemcpy(&sink_value, sink, sizeof(sink_value), cudaMemcpyDeviceToHost),
               "copy compute sink");
    cudaFree(sink);
    cudaStreamDestroy(compute_stream);

    const double payload_gb = static_cast<double>(opts.bytes) * opts.layers / 1e9;
    const double sequential_estimate = summed_transfer + compute_only_seconds;
    std::cout << std::fixed << std::setprecision(6) << "{\n"
              << "  \"mode\": \"stream\",\n"
              << "  \"backend\": \"UCX\",\n"
              << "  \"backend_handle_verified\": true,\n"
              << "  \"verification\": \"passed\",\n"
              << "  \"layers\": " << opts.layers << ",\n"
              << "  \"bytes_per_layer\": " << opts.bytes << ",\n"
              << "  \"total_payload_GB\": " << payload_gb << ",\n"
              << "  \"host_slots\": " << opts.host_slots << ",\n"
              << "  \"device_slots\": 2,\n"
              << "  \"ucx_error_mode\": \"" << opts.error_mode << "\",\n"
              << "  \"compute_us_per_layer\": " << opts.compute_us << ",\n"
              << "  \"compute_only_seconds\": " << compute_only_seconds << ",\n"
              << "  \"pipeline_seconds\": " << pipeline_seconds << ",\n"
              << "  \"pipeline_payload_GBps\": " << payload_gb / pipeline_seconds << ",\n"
              << "  \"summed_transfer_seconds\": " << summed_transfer << ",\n"
              << "  \"sequential_estimate_seconds\": " << sequential_estimate << ",\n"
              << "  \"overlap_speedup\": " << sequential_estimate / pipeline_seconds << ",\n"
              << "  \"compute_sink\": " << sink_value << "\n"
              << "}\n";
  } catch (...) {
    for (auto *request : requests)
      delete request;
    throw;
  }
  for (auto *request : requests)
    delete request;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const auto opts = parse_options(argc, argv);
    if (opts.mode == "bench")
      run_benchmark(opts);
    else
      run_stream(opts);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
