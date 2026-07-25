#include <nixl.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

using Clock = std::chrono::steady_clock;
using RegionSpec = std::tuple<std::uintptr_t, std::uintptr_t, std::size_t, int>;
using LayerSpec = std::vector<RegionSpec>;

[[noreturn]] void fail(const std::string &message) { throw std::runtime_error(message); }

void nixl_check(nixl_status_t status, const char *what) {
  if (status != NIXL_SUCCESS) {
    fail(std::string(what) + ": " + nixlEnumStrings::statusStr(status));
  }
}

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

struct PreparedRequest {
  nixlAgent &agent;
  nixlDlistH *local = nullptr;
  nixlDlistH *remote = nullptr;
  nixlXferReqH *request = nullptr;
  std::size_t bytes = 0;
  bool pending = false;
  Clock::time_point started{};

  PreparedRequest(nixlAgent &agent_in, const std::string &self_name,
                  const nixl_xfer_dlist_t &source, const nixl_xfer_dlist_t &destination,
                  const nixl_opt_args_t &hints, std::size_t byte_count)
      : agent(agent_in), bytes(byte_count) {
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

struct MemoryRegion {
  std::uintptr_t address;
  std::size_t bytes;
  int device;
};

std::uintptr_t checked_end(const MemoryRegion &region) {
  if (region.bytes > std::numeric_limits<std::uintptr_t>::max() - region.address) {
    fail("transfer region address overflows uintptr_t");
  }
  return region.address + region.bytes;
}

bool region_less(const MemoryRegion &left, const MemoryRegion &right) {
  if (left.device != right.device)
    return left.device < right.device;
  if (left.address != right.address)
    return left.address < right.address;
  return left.bytes < right.bytes;
}

void reject_request_overlaps(std::vector<MemoryRegion> regions, const char *description) {
  std::sort(regions.begin(), regions.end(), region_less);
  for (std::size_t index = 1; index < regions.size(); ++index) {
    const auto &previous = regions[index - 1];
    const auto &current = regions[index];
    if (previous.device == current.device && checked_end(previous) > current.address) {
      fail(std::string(description) + " contains overlapping regions in one request");
    }
  }
}

std::vector<MemoryRegion> merge_registration_regions(std::vector<MemoryRegion> regions) {
  std::sort(regions.begin(), regions.end(), region_less);
  std::vector<MemoryRegion> merged;
  for (const auto &region : regions) {
    checked_end(region);
    if (merged.empty() || merged.back().device != region.device ||
        checked_end(merged.back()) <= region.address) {
      merged.push_back(region);
      continue;
    }
    const auto combined_end = std::max(checked_end(merged.back()), checked_end(region));
    merged.back().bytes = combined_end - merged.back().address;
  }
  return merged;
}

void checked_add(std::size_t &total, std::size_t value, const char *description) {
  if (value > std::numeric_limits<std::size_t>::max() - total) {
    fail(std::string(description) + " exceeds size_t");
  }
  total += value;
}

class NativeNixlBridge {
public:
  explicit NativeNixlBridge(std::string name = "vllm_cpp_weight_streamer")
      : name_(std::move(name)), agent_(name_, make_config()) {
    std::vector<nixl_backend_t> plugins;
    nixl_check(agent_.getAvailPlugins(plugins), "getAvailPlugins");
    if (std::find(plugins.begin(), plugins.end(), "UCX") == plugins.end()) {
      fail("UCX plugin is not discoverable; source scripts/env.sh");
    }

    nixl_mem_list_t memories;
    nixl_b_params_t params;
    nixl_check(agent_.getPluginParams("UCX", memories, params), "getPluginParams(UCX)");
    params["num_workers"] = "1";
    params["num_threads"] = "0";
    params["split_batch_size"] = "1024";
    params["ucx_num_device_channels"] = "4";
    params["ucx_error_handling_mode"] = "none";
    nixl_check(agent_.createBackend("UCX", params, backend_), "createBackend(UCX)");
    hints_.backends.push_back(backend_);
  }

  ~NativeNixlBridge() {
    // NIXL requests own pointers into vLLM storage. Never release a
    // request or deregister its memory while UCX may still be using it.
    for (auto &request : requests_) {
      if (!request->pending)
        continue;
      auto status = NIXL_IN_PROG;
      while (status == NIXL_IN_PROG) {
        status = agent_.getXferStatus(request->request);
      }
      request->pending = false;
    }
    requests_.clear();
    if (device_registered_) {
      agent_.deregisterMem(device_registration_, &hints_);
    }
    if (host_registered_) {
      agent_.deregisterMem(host_registration_, &hints_);
    }
  }

  void prepare(const std::vector<LayerSpec> &layers) {
    if (host_registered_ || device_registered_ || !requests_.empty()) {
      fail("prepare may only be called once");
    }
    if (layers.empty())
      fail("no layer transfer specifications supplied");

    std::vector<MemoryRegion> all_host;
    std::vector<MemoryRegion> all_device;
    for (const auto &layer : layers) {
      if (layer.empty())
        fail("a layer transfer has no regions");
      std::vector<MemoryRegion> layer_host;
      std::vector<MemoryRegion> layer_device;
      for (const auto &[host, device, bytes, device_id] : layer) {
        if (host == 0 || device == 0 || bytes == 0 || device_id < 0) {
          fail("invalid host/device transfer region");
        }
        layer_host.push_back(MemoryRegion{host, bytes, 0});
        layer_device.push_back(MemoryRegion{device, bytes, device_id});
      }
      reject_request_overlaps(layer_host, "host descriptor list");
      reject_request_overlaps(layer_device, "device descriptor list");
      all_host.insert(all_host.end(), layer_host.begin(), layer_host.end());
      all_device.insert(all_device.end(), layer_device.begin(), layer_device.end());
    }

    for (const auto &region : merge_registration_regions(std::move(all_host))) {
      host_registration_.addDesc(nixlBlobDesc(region.address, region.bytes, region.device));
    }
    for (const auto &region : merge_registration_regions(std::move(all_device))) {
      device_registration_.addDesc(nixlBlobDesc(region.address, region.bytes, region.device));
    }
    nixl_check(agent_.registerMem(host_registration_, &hints_), "register pinned DRAM");
    host_registered_ = true;
    nixl_check(agent_.registerMem(device_registration_, &hints_), "register VRAM");
    device_registered_ = true;

    requests_.reserve(layers.size());
    for (const auto &layer : layers) {
      nixl_xfer_dlist_t source(DRAM_SEG);
      nixl_xfer_dlist_t destination(VRAM_SEG);
      std::size_t bytes = 0;
      for (const auto &[host, device, length, device_id] : layer) {
        source.addDesc(nixlBasicDesc(host, length, 0));
        destination.addDesc(nixlBasicDesc(device, length, device_id));
        checked_add(bytes, length, "request byte count");
      }
      auto request =
          std::make_unique<PreparedRequest>(agent_, name_, source, destination, hints_, bytes);
      nixlBackendH *selected = nullptr;
      nixl_check(agent_.queryXferBackend(request->request, selected), "queryXferBackend");
      if (selected != backend_) {
        fail("NIXL did not select the configured UCX backend");
      }
      requests_.push_back(std::move(request));
      checked_add(prepared_bytes_, bytes, "prepared byte count");
    }
  }

  void start(std::size_t index) {
    auto &request = at(index);
    if (request.pending)
      wait(index);
    request.started = Clock::now();
    const auto status = agent_.postXferReq(request.request);
    if (status < NIXL_SUCCESS)
      nixl_check(status, "postXferReq");
    request.pending = status == NIXL_IN_PROG;
    if (!request.pending)
      finish(request);
  }

  void wait(std::size_t index) {
    auto &request = at(index);
    if (!request.pending)
      return;
    auto status = NIXL_IN_PROG;
    while (status == NIXL_IN_PROG) {
      status = agent_.getXferStatus(request.request);
      ++poll_count_;
    }
    nixl_check(status, "NIXL transfer");
    finish(request);
  }

  void wait_all() {
    for (std::size_t index = 0; index < requests_.size(); ++index) {
      wait(index);
    }
  }

  py::dict stats() const {
    py::dict result;
    result["implementation"] = "native_cpp";
    result["backend"] = "UCX";
    result["backend_handle_verified"] = true;
    result["ucx_error_mode"] = "none";
    result["prepared_requests"] = requests_.size();
    result["prepared_bytes"] = prepared_bytes_;
    result["transfer_count"] = transfer_count_;
    result["transferred_bytes"] = transferred_bytes_;
    result["transfer_seconds"] = transfer_seconds_;
    result["timing_scope"] = "post_to_observed_completion";
    result["effective_gbps"] = transfer_seconds_ == 0.0 ? 0.0
                                                        : static_cast<double>(transferred_bytes_) /
                                                              transfer_seconds_ / 1e9;
    result["poll_count"] = poll_count_;
    return result;
  }

private:
  static nixlAgentConfig make_config() {
    nixlAgentConfig config;
    config.useProgThread = false;
    config.captureTelemetry = true;
    config.pthrDelay = 0;
    return config;
  }

  PreparedRequest &at(std::size_t index) {
    if (index >= requests_.size())
      fail("transfer request index is out of range");
    return *requests_[index];
  }

  void finish(PreparedRequest &request) {
    transfer_seconds_ += seconds_since(request.started);
    transferred_bytes_ += request.bytes;
    ++transfer_count_;
    request.pending = false;
  }

  std::string name_;
  nixlAgent agent_;
  nixlBackendH *backend_ = nullptr;
  nixl_opt_args_t hints_;
  nixl_reg_dlist_t host_registration_{DRAM_SEG};
  nixl_reg_dlist_t device_registration_{VRAM_SEG};
  bool host_registered_ = false;
  bool device_registered_ = false;
  std::vector<std::unique_ptr<PreparedRequest>> requests_;
  std::size_t prepared_bytes_ = 0;
  std::size_t transfer_count_ = 0;
  std::size_t transferred_bytes_ = 0;
  std::size_t poll_count_ = 0;
  double transfer_seconds_ = 0.0;
};

} // namespace

PYBIND11_MODULE(nixl_cpp_bridge, module) {
  module.doc() = "Native C++ NIXL/UCX bridge for vLLM weight streaming";
  py::class_<NativeNixlBridge>(module, "NativeNixlBridge")
      .def(py::init<std::string>(), py::arg("name") = "vllm_cpp_weight_streamer")
      .def("prepare", &NativeNixlBridge::prepare, py::call_guard<py::gil_scoped_release>())
      .def("start", &NativeNixlBridge::start, py::call_guard<py::gil_scoped_release>())
      .def("wait", &NativeNixlBridge::wait, py::call_guard<py::gil_scoped_release>())
      .def("wait_all", &NativeNixlBridge::wait_all, py::call_guard<py::gil_scoped_release>())
      .def("stats", &NativeNixlBridge::stats);
}
