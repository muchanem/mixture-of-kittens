#pragma once

#include "mok_megakernel.cuh"
#include "scheduler.cuh"
#include "utils.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <xla/ffi/api/ffi.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace levanter_mok_ffi {

namespace ffi = xla::ffi;
namespace py = pybind11;

inline constexpr int64_t kAbiVersion = 1;
inline constexpr size_t kScratchAlignment = 256;

struct RegisteredWorkspace {
    int device_ordinal;
    int ep_rank;
    int ep_size;
    int num_local_tokens;
    int hidden_size;
    int topk;
    int schedule_capacity;
    int fwd_num_comm_sms;
    int bwd_num_comm_sms;
    int minibatch_size;
    int macrobatch_size;
    int all_gather_chunk_bytes;

    at::Tensor x_buffer;
    at::Tensor combine_buffer;
    at::Tensor d_y_buffer;
    at::Tensor d_x_routed_buffer;
    at::Tensor router_weight_buffer;
    at::Tensor d_router_weight_buffer;
    at::Tensor all_gather_top_experts_buffer;
    at::Tensor barrier_buffer;
    at::Tensor barrier_target;

    std::vector<int64_t> x_buffer_ptrs;
    std::vector<int64_t> combine_buffer_ptrs;
    std::vector<int64_t> d_y_buffer_ptrs;
    std::vector<int64_t> d_x_routed_buffer_ptrs;
    std::vector<int64_t> router_weight_buffer_ptrs;
    std::vector<int64_t> d_router_weight_buffer_ptrs;
    std::vector<int64_t> barrier_buffer_ptrs;
    int64_t all_gather_multicast_ptr;
    int64_t barrier_multicast_ptr;
};

inline std::mutex workspace_mutex;
inline std::unordered_map<int64_t, std::shared_ptr<RegisteredWorkspace>> workspaces;

inline int device_index(const at::Tensor &tensor) {
    if (!tensor.is_cuda()) throw std::invalid_argument("MoK FFI workspace tensors must be CUDA tensors");
    return tensor.get_device();
}

inline void check_pointer_list(const std::vector<int64_t> &pointers, int ep_size, const char *name) {
    if (static_cast<int>(pointers.size()) != ep_size)
        throw std::invalid_argument(std::string(name) + " length must equal ep_size");
    for (int64_t pointer : pointers)
        if (pointer <= 0) throw std::invalid_argument(std::string(name) + " contains a null pointer");
}

inline void register_workspace_v1(int64_t workspace_id, const py::object &workspace, const py::object &config) {
    if (workspace_id < 0) throw std::invalid_argument("workspace_id must be nonnegative");
    auto registered = std::make_shared<RegisteredWorkspace>();
    registered->ep_rank = workspace.attr("ep_rank").cast<int>();
    registered->ep_size = workspace.attr("ep_size").cast<int>();
    registered->num_local_tokens = workspace.attr("num_local_tokens").cast<int>();
    registered->hidden_size = workspace.attr("hidden_size").cast<int>();
    registered->topk = workspace.attr("topk").cast<int>();
    registered->schedule_capacity = workspace.attr("schedule_capacity").cast<int>();
    registered->fwd_num_comm_sms = config.attr("fwd_num_comm_sms").cast<int>();
    registered->bwd_num_comm_sms = config.attr("bwd_num_comm_sms").cast<int>();
    registered->minibatch_size = config.attr("minibatch_size").cast<int>();
    registered->macrobatch_size = config.attr("macrobatch_size").cast<int>();
    registered->all_gather_chunk_bytes = config.attr("all_gather_top_experts_chunk_bytes").cast<int>();

    registered->x_buffer = workspace.attr("x_buffer").cast<at::Tensor>();
    registered->combine_buffer = workspace.attr("combine_buffer").cast<at::Tensor>();
    registered->d_y_buffer = workspace.attr("d_y_buffer").cast<at::Tensor>();
    registered->d_x_routed_buffer = workspace.attr("d_x_routed_buffer").cast<at::Tensor>();
    registered->router_weight_buffer = workspace.attr("router_weight_buffer").cast<at::Tensor>();
    registered->d_router_weight_buffer = workspace.attr("d_router_weight_buffer").cast<at::Tensor>();
    registered->all_gather_top_experts_buffer = workspace.attr("all_gather_top_experts_buffer").cast<at::Tensor>();
    registered->barrier_buffer = workspace.attr("barrier_buffer").cast<at::Tensor>();
    registered->barrier_target = workspace.attr("barrier_target").cast<at::Tensor>();
    registered->device_ordinal = device_index(registered->x_buffer);

    registered->x_buffer_ptrs = workspace.attr("x_buffer_ptrs").cast<std::vector<int64_t>>();
    registered->combine_buffer_ptrs = workspace.attr("combine_buffer_ptrs").cast<std::vector<int64_t>>();
    registered->d_y_buffer_ptrs = workspace.attr("d_y_buffer_ptrs").cast<std::vector<int64_t>>();
    registered->d_x_routed_buffer_ptrs = workspace.attr("d_x_routed_buffer_ptrs").cast<std::vector<int64_t>>();
    registered->router_weight_buffer_ptrs = workspace.attr("router_weight_buffer_ptrs").cast<std::vector<int64_t>>();
    registered->d_router_weight_buffer_ptrs = workspace.attr("d_router_weight_buffer_ptrs").cast<std::vector<int64_t>>();
    registered->barrier_buffer_ptrs = workspace.attr("barrier_buffer_ptrs").cast<std::vector<int64_t>>();
    registered->all_gather_multicast_ptr = workspace.attr("all_gather_top_experts_buffer_multicast_ptr").cast<int64_t>();
    registered->barrier_multicast_ptr = workspace.attr("barrier_buffer_multicast_ptr").cast<int64_t>();

    if (registered->ep_size != 4 && registered->ep_size != 8 && registered->ep_size != 16 &&
        registered->ep_size != 32 && registered->ep_size != 64)
        throw std::invalid_argument("MoK FFI ep_size must be 4, 8, 16, 32, or 64");
    if (registered->ep_rank < 0 || registered->ep_rank >= registered->ep_size)
        throw std::invalid_argument("MoK FFI ep_rank is out of range");
    check_pointer_list(registered->x_buffer_ptrs, registered->ep_size, "x_buffer_ptrs");
    check_pointer_list(registered->combine_buffer_ptrs, registered->ep_size, "combine_buffer_ptrs");
    check_pointer_list(registered->d_y_buffer_ptrs, registered->ep_size, "d_y_buffer_ptrs");
    check_pointer_list(registered->d_x_routed_buffer_ptrs, registered->ep_size, "d_x_routed_buffer_ptrs");
    check_pointer_list(registered->router_weight_buffer_ptrs, registered->ep_size, "router_weight_buffer_ptrs");
    check_pointer_list(registered->d_router_weight_buffer_ptrs, registered->ep_size, "d_router_weight_buffer_ptrs");
    check_pointer_list(registered->barrier_buffer_ptrs, registered->ep_size, "barrier_buffer_ptrs");
    if (registered->all_gather_multicast_ptr <= 0 || registered->barrier_multicast_ptr <= 0)
        throw std::invalid_argument("MoK FFI multicast pointers must be nonzero");

    std::lock_guard lock(workspace_mutex);
    if (!workspaces.emplace(workspace_id, std::move(registered)).second)
        throw std::invalid_argument("workspace_id is already registered");
}

inline void close_workspace_v1(int64_t workspace_id) {
    std::lock_guard lock(workspace_mutex);
    if (workspaces.erase(workspace_id) != 1)
        throw std::invalid_argument("workspace_id is not registered");
}

inline std::shared_ptr<RegisteredWorkspace> lookup_workspace(int64_t workspace_id) {
    std::lock_guard lock(workspace_mutex);
    auto it = workspaces.find(workspace_id);
    if (it == workspaces.end()) throw std::invalid_argument("workspace_id is not registered");
    return it->second;
}

inline size_t align_scratch(size_t offset) {
    return (offset + kScratchAlignment - 1) & ~(kScratchAlignment - 1);
}

inline size_t add_scratch(size_t offset, size_t bytes) {
    return align_scratch(offset) + bytes;
}

inline void cuda_check(cudaError_t error, const char *operation) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

inline int64_t forward_scratch_bytes_v1(
    int64_t b, int64_t h, int64_t k, int64_t e, int64_t ir, int64_t is,
    int64_t world_size, int64_t macrobatch, int64_t minibatch, int64_t schedule_capacity
) {
    (void)k;
    if (b <= 0 || h <= 0 || e <= 0 || ir <= 0 || is <= 0 || world_size <= 0 ||
        macrobatch <= 0 || minibatch <= 0 || schedule_capacity <= 0)
        throw std::invalid_argument("MoK FFI scratch dimensions must be positive");
    const int64_t global_minibatches = (schedule_capacity + minibatch - 1) / minibatch;
    const int64_t shared_rows = b / 256;
    const int64_t routed_rows = schedule_capacity / 256;
    size_t bytes = 0;
    // Keep every zero-initialized scheduler/readiness view in one prefix so
    // the handler can initialize them with a single small memset.
    bytes = add_scratch(bytes, e * world_size * sizeof(int32_t));
    bytes = add_scratch(bytes, global_minibatches * sizeof(int32_t));
    bytes = add_scratch(bytes, (shared_rows * (is / 256) + routed_rows * (ir / 256)) * sizeof(int32_t));
    bytes = add_scratch(bytes, (shared_rows + routed_rows) * sizeof(int32_t));
    bytes = add_scratch(bytes, global_minibatches * sizeof(int32_t));
    bytes = add_scratch(bytes, (schedule_capacity / 128) * sizeof(int32_t));
    bytes = add_scratch(bytes, b * h * sizeof(uint16_t));
    bytes = add_scratch(bytes, macrobatch * h * sizeof(uint16_t));
    return static_cast<int64_t>(align_scratch(bytes));
}

inline int64_t backward_scratch_bytes_v1(
    int64_t b, int64_t h, int64_t k, int64_t e, int64_t ir, int64_t is,
    int64_t world_size, int64_t macrobatch, int64_t minibatch, int64_t schedule_capacity
) {
    (void)k; (void)e; (void)world_size;
    if (b <= 0 || h <= 0 || ir <= 0 || is <= 0 || macrobatch <= 0 ||
        minibatch <= 0 || schedule_capacity <= 0)
        throw std::invalid_argument("MoK FFI scratch dimensions must be positive");
    const int64_t global_minibatches = (schedule_capacity + minibatch - 1) / minibatch;
    const int64_t macrobatches = (schedule_capacity + macrobatch - 1) / macrobatch;
    const int64_t shared_rows = b / 256;
    const int64_t routed_rows = schedule_capacity / 256;
    size_t bytes = 0;
    // Readiness/counter prefix (zero-initialized together).
    bytes = add_scratch(bytes, global_minibatches * sizeof(int32_t));
    bytes = add_scratch(bytes, (shared_rows * (is / 256) + routed_rows * (ir / 256)) * sizeof(int32_t));
    bytes = add_scratch(bytes, (shared_rows + routed_rows) * sizeof(int32_t));
    bytes = add_scratch(bytes, global_minibatches * sizeof(int32_t));
    bytes = add_scratch(bytes, global_minibatches * sizeof(int32_t));
    bytes = add_scratch(bytes, routed_rows * (ir / 256) * sizeof(int32_t));
    bytes = add_scratch(bytes, routed_rows * sizeof(int32_t));
    bytes = add_scratch(bytes, macrobatches * sizeof(int32_t));
    bytes = add_scratch(bytes, macrobatches * sizeof(int32_t));
    // Payload suffix (left uninitialized, matching the allocator-backed path).
    bytes = add_scratch(bytes, macrobatch * sizeof(float));
    bytes = add_scratch(bytes, macrobatch * (ir / 128) * sizeof(float));
    bytes = add_scratch(bytes, macrobatch * h * sizeof(uint16_t));
    bytes = add_scratch(bytes, b * is * sizeof(uint16_t));
    bytes = add_scratch(bytes, macrobatch * ir * sizeof(uint16_t));
    bytes = add_scratch(bytes, b * is * sizeof(uint16_t));
    bytes = add_scratch(bytes, macrobatch * ir * sizeof(uint16_t));
    bytes = add_scratch(bytes, b * is * sizeof(uint16_t));
    bytes = add_scratch(bytes, macrobatch * ir * sizeof(uint16_t));
    bytes = add_scratch(bytes, b * h * sizeof(uint16_t));
    bytes = add_scratch(bytes, macrobatch * h * sizeof(uint16_t));
    return static_cast<int64_t>(align_scratch(bytes));
}

inline at::Tensor tensor_view(void *data, at::IntArrayRef shape, at::ScalarType dtype, int device) {
    return at::from_blob(data, shape, at::TensorOptions().device(at::kCUDA, device).dtype(dtype));
}

class ScratchViews {
public:
    ScratchViews(void *data, size_t bytes, int device) : base_(static_cast<uint8_t *>(data)), bytes_(bytes), device_(device) {}

    at::Tensor take(at::IntArrayRef shape, at::ScalarType dtype) {
        size_t elements = 1;
        for (int64_t dim : shape) elements *= static_cast<size_t>(dim);
        const size_t item_size = c10::elementSize(dtype);
        offset_ = align_scratch(offset_);
        const size_t allocation = elements * item_size;
        if (allocation > bytes_ - offset_) throw std::invalid_argument("MoK FFI scratch output is too small");
        at::Tensor result = tensor_view(base_ + offset_, shape, dtype, device_);
        offset_ += allocation;
        return result;
    }

    void zero_allocated(cudaStream_t stream) const {
        const size_t initialized_bytes = align_scratch(offset_);
        if (initialized_bytes > bytes_)
            throw std::invalid_argument("MoK FFI counter prefix exceeds scratch output");
        cuda_check(cudaMemsetAsync(base_, 0, initialized_bytes, stream), "initialize MoK FFI scratch counters");
    }

private:
    uint8_t *base_;
    size_t bytes_;
    int device_;
    size_t offset_ = 0;
};

inline void validate_rank(const ffi::Span<const int64_t> &dims, size_t rank, const char *name) {
    if (dims.size() != rank) throw std::invalid_argument(std::string(name) + " has an invalid rank");
}

inline void validate_shape(
    const ffi::Span<const int64_t> &dims,
    std::initializer_list<int64_t> expected,
    const char *name
) {
    if (dims.size() != expected.size())
        throw std::invalid_argument(std::string(name) + " has an invalid rank");
    size_t index = 0;
    for (int64_t dim : expected) {
        if (dims[index++] != dim)
            throw std::invalid_argument(std::string(name) + " has an invalid shape");
    }
}

template <int NumDevices>
inline void launch_forward_megakernel(
    const RegisteredWorkspace &ws,
    const at::Tensor &x, const at::Tensor &w_shared_gate, const at::Tensor &w_routed_gate,
    const at::Tensor &w_shared_up, const at::Tensor &w_routed_up,
    const at::Tensor &w_shared_down, const at::Tensor &w_routed_down,
    const at::Tensor &schedule_peer_rank, const at::Tensor &schedule_peer_token_idx,
    const at::Tensor &num_tokens, const at::Tensor &tokens_per_expert,
    int num_comm_sms, int macrobatch, int minibatch,
    const at::Tensor &x_routed, const at::Tensor &gate_shared, const at::Tensor &gate_routed,
    const at::Tensor &up_shared, const at::Tensor &up_routed,
    const at::Tensor &hidden_shared, const at::Tensor &hidden_routed,
    const at::Tensor &y_shared, const at::Tensor &y_routed,
    const at::Tensor &x_routed_ready, const at::Tensor &gate_up_tile_ready,
    const at::Tensor &hidden_row_block_ready, const at::Tensor &y_routed_ready,
    const at::Tensor &y_routed_done
) {
    using Kernel = dispatch_mlp_swiglu_combiner<NumDevices, utils::RoutedPrecision::BF16>;
    Kernel::dispatch_mlp_swiglu_combine_fwd_bf16_out(
        x, ws.x_buffer_ptrs, ws.combine_buffer, ws.combine_buffer_ptrs,
        w_shared_gate, w_routed_gate, w_shared_up, w_routed_up, w_shared_down, w_routed_down,
        schedule_peer_rank, schedule_peer_token_idx, num_tokens, tokens_per_expert,
        ws.topk, num_comm_sms, macrobatch, minibatch,
        x_routed, gate_shared, gate_routed, up_shared, up_routed, hidden_shared, hidden_routed,
        y_shared, y_routed, x_routed_ready, gate_up_tile_ready, hidden_row_block_ready,
        y_routed_ready, y_routed_done);
}

template <int NumDevices>
inline void launch_backward_megakernel(
    const RegisteredWorkspace &ws,
    const at::Tensor &w_shared_gate, const at::Tensor &w_routed_gate,
    const at::Tensor &w_shared_up, const at::Tensor &w_routed_up,
    const at::Tensor &w_shared_down, const at::Tensor &w_routed_down,
    const at::Tensor &x_routed, const at::Tensor &gate_shared, const at::Tensor &gate_routed,
    const at::Tensor &up_shared, const at::Tensor &up_routed,
    const at::Tensor &hidden_shared, const at::Tensor &hidden_routed, const at::Tensor &x,
    const at::Tensor &schedule_peer_rank, const at::Tensor &schedule_peer_token_idx,
    const at::Tensor &num_tokens, const at::Tensor &tokens_per_expert,
    int num_comm_sms, int macrobatch, int minibatch,
    const at::Tensor &router_weights, const at::Tensor &d_router_weight_partials,
    const at::Tensor &d_y_routed, const at::Tensor &d_hidden_shared,
    const at::Tensor &d_hidden_routed, const at::Tensor &d_gate_shared,
    const at::Tensor &d_gate_routed, const at::Tensor &d_up_shared,
    const at::Tensor &d_up_routed, const at::Tensor &d_x_shared,
    const at::Tensor &d_x_routed, const at::Tensor &d_w_shared_gate,
    const at::Tensor &d_w_routed_gate, const at::Tensor &d_w_shared_up,
    const at::Tensor &d_w_routed_up, const at::Tensor &d_w_shared_down,
    const at::Tensor &d_w_routed_down, const at::Tensor &d_y_routed_ready,
    const at::Tensor &d_hidden_ready, const at::Tensor &d_gate_up_ready,
    const at::Tensor &d_x_routed_ready, const at::Tensor &replayed_x_routed_ready,
    const at::Tensor &replayed_gate_up_ready, const at::Tensor &replayed_hidden_ready,
    const at::Tensor &routed_buffers_done, const at::Tensor &router_weights_ready
) {
    using Kernel = dispatch_mlp_swiglu_combiner<NumDevices, utils::RoutedPrecision::BF16>;
    Kernel::dispatch_mlp_swiglu_combine_bwd_bf16_out(
        ws.d_y_buffer, ws.d_y_buffer_ptrs, ws.d_x_routed_buffer, ws.d_x_routed_buffer_ptrs,
        ws.router_weight_buffer, ws.router_weight_buffer_ptrs,
        ws.d_router_weight_buffer, ws.d_router_weight_buffer_ptrs,
        w_shared_gate, w_routed_gate, w_shared_up, w_routed_up, w_shared_down, w_routed_down,
        x_routed, gate_shared, gate_routed, up_shared, up_routed, hidden_shared, hidden_routed,
        x, ws.x_buffer_ptrs, schedule_peer_rank, schedule_peer_token_idx, num_tokens, tokens_per_expert,
        ws.topk, num_comm_sms, macrobatch, minibatch,
        router_weights, d_router_weight_partials, d_y_routed, d_hidden_shared, d_hidden_routed,
        d_gate_shared, d_gate_routed, d_up_shared, d_up_routed, d_x_shared, d_x_routed,
        d_w_shared_gate, d_w_routed_gate, d_w_shared_up, d_w_routed_up,
        d_w_shared_down, d_w_routed_down, d_y_routed_ready, d_hidden_ready,
        d_gate_up_ready, d_x_routed_ready, replayed_x_routed_ready,
        replayed_gate_up_ready, replayed_hidden_ready, routed_buffers_done, router_weights_ready);
}

inline void barrier(const RegisteredWorkspace &ws) {
    utils::barrier_all::entrypoint_out(
        reinterpret_cast<uint32_t *>(ws.barrier_buffer.data_ptr<int>()),
        reinterpret_cast<uint32_t *>(ws.barrier_multicast_ptr),
        reinterpret_cast<uint32_t *>(ws.barrier_target.data_ptr<int>()),
        static_cast<uint32_t>(ws.ep_size));
}

inline ffi::Error forward(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> x_buffer, ffi::Buffer<ffi::S32> selected_buffer,
    ffi::Buffer<ffi::F32> router_buffer,
    ffi::Buffer<ffi::BF16> shared_gate_buffer, ffi::Buffer<ffi::BF16> shared_up_buffer,
    ffi::Buffer<ffi::BF16> shared_down_buffer, ffi::Buffer<ffi::BF16> routed_gate_buffer,
    ffi::Buffer<ffi::BF16> routed_up_buffer, ffi::Buffer<ffi::BF16> routed_down_buffer,
    ffi::ResultBuffer<ffi::BF16> y_buffer, ffi::ResultBuffer<ffi::BF16> x_routed_buffer,
    ffi::ResultBuffer<ffi::BF16> gate_shared_buffer, ffi::ResultBuffer<ffi::BF16> gate_routed_buffer,
    ffi::ResultBuffer<ffi::BF16> up_shared_buffer, ffi::ResultBuffer<ffi::BF16> up_routed_buffer,
    ffi::ResultBuffer<ffi::BF16> hidden_shared_buffer, ffi::ResultBuffer<ffi::BF16> hidden_routed_buffer,
    ffi::ResultBuffer<ffi::S32> schedule_peer_rank_buffer,
    ffi::ResultBuffer<ffi::S32> schedule_peer_token_idx_buffer,
    ffi::ResultBuffer<ffi::S32> num_tokens_buffer,
    ffi::ResultBuffer<ffi::S32> tokens_per_expert_buffer,
    ffi::ResultBuffer<ffi::U8> scratch_buffer,
    int64_t workspace_id, int64_t fwd_num_comm_sms, int64_t bwd_num_comm_sms,
    int64_t minibatch, int64_t macrobatch, float schedule_capacity_multiplier,
    int64_t all_gather_chunk_bytes
) {
    (void)bwd_num_comm_sms; (void)schedule_capacity_multiplier;
    try {
        auto ws = lookup_workspace(workspace_id);
        validate_rank(x_buffer.dimensions(), 2, "x");
        validate_rank(selected_buffer.dimensions(), 2, "selected");
        validate_rank(shared_gate_buffer.dimensions(), 2, "shared_gate");
        validate_rank(routed_gate_buffer.dimensions(), 3, "routed_gate");
        validate_rank(schedule_peer_rank_buffer->dimensions(), 1, "schedule_peer_rank");
        const int b = x_buffer.dimensions()[0];
        const int h = x_buffer.dimensions()[1];
        const int topk = selected_buffer.dimensions()[1];
        const int is = shared_gate_buffer.dimensions()[0];
        const int e = routed_gate_buffer.dimensions()[0];
        const int ir = routed_gate_buffer.dimensions()[1];
        const int capacity = schedule_peer_rank_buffer->dimensions()[0];
        validate_shape(selected_buffer.dimensions(), {b, topk}, "selected");
        validate_shape(router_buffer.dimensions(), {b, topk}, "router_weights");
        validate_shape(shared_gate_buffer.dimensions(), {is, h}, "shared_gate");
        validate_shape(shared_up_buffer.dimensions(), {is, h}, "shared_up");
        validate_shape(shared_down_buffer.dimensions(), {h, is}, "shared_down");
        validate_shape(routed_gate_buffer.dimensions(), {e, ir, h}, "routed_gate");
        validate_shape(routed_up_buffer.dimensions(), {e, ir, h}, "routed_up");
        validate_shape(routed_down_buffer.dimensions(), {e, h, ir}, "routed_down");
        validate_shape(y_buffer->dimensions(), {b, h}, "y");
        validate_shape(x_routed_buffer->dimensions(), {macrobatch, h}, "x_routed");
        validate_shape(gate_shared_buffer->dimensions(), {b, is}, "gate_shared");
        validate_shape(gate_routed_buffer->dimensions(), {macrobatch, ir}, "gate_routed");
        validate_shape(up_shared_buffer->dimensions(), {b, is}, "up_shared");
        validate_shape(up_routed_buffer->dimensions(), {macrobatch, ir}, "up_routed");
        validate_shape(hidden_shared_buffer->dimensions(), {b, is}, "hidden_shared");
        validate_shape(hidden_routed_buffer->dimensions(), {macrobatch, ir}, "hidden_routed");
        validate_shape(schedule_peer_rank_buffer->dimensions(), {capacity}, "schedule_peer_rank");
        validate_shape(schedule_peer_token_idx_buffer->dimensions(), {capacity}, "schedule_peer_token_idx");
        validate_shape(num_tokens_buffer->dimensions(), {1}, "num_tokens");
        validate_shape(tokens_per_expert_buffer->dimensions(), {e}, "tokens_per_expert");
        if (b != ws->num_local_tokens || h != ws->hidden_size || topk != ws->topk ||
            capacity != ws->schedule_capacity || minibatch != ws->minibatch_size ||
            macrobatch != ws->macrobatch_size || fwd_num_comm_sms != ws->fwd_num_comm_sms ||
            all_gather_chunk_bytes != ws->all_gather_chunk_bytes)
            return ffi::Error::InvalidArgument("MoK FFI forward attributes do not match registered workspace");

        c10::cuda::CUDAGuard device_guard(ws->device_ordinal);
        c10::cuda::CUDAStreamGuard stream_guard(
            c10::cuda::getStreamFromExternal(stream, ws->device_ordinal));
        auto bf16 = at::kBFloat16;
        auto x = tensor_view(x_buffer.untyped_data(), {b, h}, bf16, ws->device_ordinal);
        auto selected = tensor_view(selected_buffer.untyped_data(), {b, topk}, at::kInt, ws->device_ordinal);
        auto router = tensor_view(router_buffer.untyped_data(), {b, topk}, at::kFloat, ws->device_ordinal);
        auto wsg = tensor_view(shared_gate_buffer.untyped_data(), {is, h}, bf16, ws->device_ordinal);
        auto wsu = tensor_view(shared_up_buffer.untyped_data(), {is, h}, bf16, ws->device_ordinal);
        auto wsd = tensor_view(shared_down_buffer.untyped_data(), {h, is}, bf16, ws->device_ordinal);
        auto wrg = tensor_view(routed_gate_buffer.untyped_data(), {e, ir, h}, bf16, ws->device_ordinal);
        auto wru = tensor_view(routed_up_buffer.untyped_data(), {e, ir, h}, bf16, ws->device_ordinal);
        auto wrd = tensor_view(routed_down_buffer.untyped_data(), {e, h, ir}, bf16, ws->device_ordinal);
        auto y = tensor_view(y_buffer->untyped_data(), {b, h}, bf16, ws->device_ordinal);
        auto x_routed = tensor_view(x_routed_buffer->untyped_data(), {macrobatch, h}, bf16, ws->device_ordinal);
        auto gate_shared = tensor_view(gate_shared_buffer->untyped_data(), {b, is}, bf16, ws->device_ordinal);
        auto gate_routed = tensor_view(gate_routed_buffer->untyped_data(), {macrobatch, ir}, bf16, ws->device_ordinal);
        auto up_shared = tensor_view(up_shared_buffer->untyped_data(), {b, is}, bf16, ws->device_ordinal);
        auto up_routed = tensor_view(up_routed_buffer->untyped_data(), {macrobatch, ir}, bf16, ws->device_ordinal);
        auto hidden_shared = tensor_view(hidden_shared_buffer->untyped_data(), {b, is}, bf16, ws->device_ordinal);
        auto hidden_routed = tensor_view(hidden_routed_buffer->untyped_data(), {macrobatch, ir}, bf16, ws->device_ordinal);
        auto schedule_peer_rank = tensor_view(schedule_peer_rank_buffer->untyped_data(), {capacity}, at::kInt, ws->device_ordinal);
        auto schedule_peer_token_idx = tensor_view(schedule_peer_token_idx_buffer->untyped_data(), {capacity}, at::kInt, ws->device_ordinal);
        auto num_tokens = tensor_view(num_tokens_buffer->untyped_data(), {1}, at::kInt, ws->device_ordinal);
        auto tokens_per_expert = tensor_view(tokens_per_expert_buffer->untyped_data(), {e}, at::kInt, ws->device_ordinal);

        const size_t scratch_bytes = scratch_buffer->dimensions()[0];
        const size_t required = forward_scratch_bytes_v1(b, h, topk, e, ir, is, ws->ep_size,
                                                         macrobatch, minibatch, capacity);
        if (scratch_bytes < required) return ffi::Error::InvalidArgument("MoK FFI forward scratch output is too small");
        cuda_check(cudaMemsetAsync(schedule_peer_rank.data_ptr(), 0xff, capacity * sizeof(int32_t), stream),
                   "initialize MoK FFI schedule peer ranks");
        cuda_check(cudaMemsetAsync(num_tokens.data_ptr(), 0, sizeof(int32_t), stream),
                   "initialize MoK FFI schedule token count");
        ScratchViews scratch(scratch_buffer->untyped_data(), scratch_bytes, ws->device_ordinal);
        const int global_minibatches = (capacity + minibatch - 1) / minibatch;
        const int shared_rows = b / 256;
        const int routed_rows = capacity / 256;
        // Match the allocator-backed path: only this contiguous prefix of
        // scheduler/megakernel counters is zero-initialized. At Hero dimensions
        // the one memset clears 2,008,576 of 2,417,927,680 scratch bytes,
        // removing an exact 2,415,919,104-byte adapter-only write per call.
        auto tokens_per_expert_and_peer = scratch.take({e * ws->ep_size}, at::kInt);
        auto x_routed_ready = scratch.take({global_minibatches}, at::kInt);
        auto gate_up_tile_ready = scratch.take(
            {shared_rows * (is / 256) + routed_rows * (ir / 256)}, at::kInt);
        auto hidden_row_block_ready = scratch.take({shared_rows + routed_rows}, at::kInt);
        auto y_routed_ready = scratch.take({global_minibatches}, at::kInt);
        auto y_routed_done = scratch.take({capacity / 128}, at::kInt);
        scratch.zero_allocated(stream);
        // Payload views are fully produced before consumption and therefore
        // remain uninitialized, matching the prior allocator-backed path.
        auto y_shared = scratch.take({b, h}, bf16);
        auto y_routed = scratch.take({macrobatch, h}, bf16);

        cuda_check(cudaMemcpyAsync(ws->x_buffer.data_ptr(), x.data_ptr(), b * h * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, stream),
                   "stage MoK FFI forward activations");
        cuda_check(cudaMemcpyAsync(ws->router_weight_buffer.data_ptr(), router.data_ptr(), b * topk * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream),
                   "stage MoK FFI forward router weights");
        utils::all_gather_top_experts::entrypoint_out(
            selected.data_ptr<int>(), reinterpret_cast<int *>(ws->all_gather_multicast_ptr),
            b * topk, ws->ep_rank, all_gather_chunk_bytes);
        barrier(*ws);
        scheduler::schedule_out(ws->all_gather_top_experts_buffer, e, ws->ep_rank,
                                schedule_peer_rank, schedule_peer_token_idx, num_tokens,
                                tokens_per_expert, tokens_per_expert_and_peer);
        barrier(*ws);

        auto launch = [&]<int N>() {
            launch_forward_megakernel<N>(*ws, ws->x_buffer, wsg, wrg, wsu, wru, wsd, wrd,
                schedule_peer_rank, schedule_peer_token_idx, num_tokens, tokens_per_expert,
                fwd_num_comm_sms, macrobatch, minibatch, x_routed, gate_shared, gate_routed,
                up_shared, up_routed, hidden_shared, hidden_routed, y_shared, y_routed,
                x_routed_ready, gate_up_tile_ready, hidden_row_block_ready, y_routed_ready, y_routed_done);
        };
        switch (ws->ep_size) {
            case 4: launch.template operator()<4>(); break;
            case 8: launch.template operator()<8>(); break;
            case 16: launch.template operator()<16>(); break;
            case 32: launch.template operator()<32>(); break;
            case 64: launch.template operator()<64>(); break;
        }
        barrier(*ws);
        utils::fwd_epilogue_out(y_shared, ws->combine_buffer, ws->router_weight_buffer, y);
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(error));
        return ffi::Error::Success();
    } catch (const std::exception &error) {
        return ffi::Error::InvalidArgument(error.what());
    }
}

inline ffi::Error backward(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> grad_y_buffer, ffi::Buffer<ffi::BF16> x_buffer,
    ffi::Buffer<ffi::F32> router_buffer,
    ffi::Buffer<ffi::BF16> shared_gate_buffer, ffi::Buffer<ffi::BF16> shared_up_buffer,
    ffi::Buffer<ffi::BF16> shared_down_buffer, ffi::Buffer<ffi::BF16> routed_gate_buffer,
    ffi::Buffer<ffi::BF16> routed_up_buffer, ffi::Buffer<ffi::BF16> routed_down_buffer,
    ffi::Buffer<ffi::BF16> x_routed_buffer, ffi::Buffer<ffi::BF16> gate_shared_buffer,
    ffi::Buffer<ffi::BF16> gate_routed_buffer, ffi::Buffer<ffi::BF16> up_shared_buffer,
    ffi::Buffer<ffi::BF16> up_routed_buffer, ffi::Buffer<ffi::BF16> hidden_shared_buffer,
    ffi::Buffer<ffi::BF16> hidden_routed_buffer,
    ffi::Buffer<ffi::S32> schedule_peer_rank_buffer,
    ffi::Buffer<ffi::S32> schedule_peer_token_idx_buffer,
    ffi::Buffer<ffi::S32> num_tokens_buffer, ffi::Buffer<ffi::S32> tokens_per_expert_buffer,
    ffi::ResultBuffer<ffi::BF16> d_x_buffer, ffi::ResultBuffer<ffi::F32> d_router_buffer,
    ffi::ResultBuffer<ffi::BF16> d_shared_gate_buffer,
    ffi::ResultBuffer<ffi::BF16> d_shared_up_buffer,
    ffi::ResultBuffer<ffi::BF16> d_shared_down_buffer,
    ffi::ResultBuffer<ffi::BF16> d_routed_gate_buffer,
    ffi::ResultBuffer<ffi::BF16> d_routed_up_buffer,
    ffi::ResultBuffer<ffi::BF16> d_routed_down_buffer,
    ffi::ResultBuffer<ffi::U8> scratch_buffer,
    int64_t workspace_id, int64_t fwd_num_comm_sms, int64_t bwd_num_comm_sms,
    int64_t minibatch, int64_t macrobatch, float schedule_capacity_multiplier,
    int64_t all_gather_chunk_bytes
) {
    (void)fwd_num_comm_sms; (void)schedule_capacity_multiplier; (void)all_gather_chunk_bytes;
    try {
        auto ws = lookup_workspace(workspace_id);
        validate_rank(x_buffer.dimensions(), 2, "x");
        validate_rank(router_buffer.dimensions(), 2, "router_weights");
        validate_rank(shared_gate_buffer.dimensions(), 2, "shared_gate");
        validate_rank(routed_gate_buffer.dimensions(), 3, "routed_gate");
        validate_rank(schedule_peer_rank_buffer.dimensions(), 1, "schedule_peer_rank");
        const int b = x_buffer.dimensions()[0];
        const int h = x_buffer.dimensions()[1];
        const int topk = router_buffer.dimensions()[1];
        const int is = shared_gate_buffer.dimensions()[0];
        const int e = routed_gate_buffer.dimensions()[0];
        const int ir = routed_gate_buffer.dimensions()[1];
        const int capacity = schedule_peer_rank_buffer.dimensions()[0];
        validate_shape(grad_y_buffer.dimensions(), {b, h}, "grad_y");
        validate_shape(router_buffer.dimensions(), {b, topk}, "router_weights");
        validate_shape(shared_gate_buffer.dimensions(), {is, h}, "shared_gate");
        validate_shape(shared_up_buffer.dimensions(), {is, h}, "shared_up");
        validate_shape(shared_down_buffer.dimensions(), {h, is}, "shared_down");
        validate_shape(routed_gate_buffer.dimensions(), {e, ir, h}, "routed_gate");
        validate_shape(routed_up_buffer.dimensions(), {e, ir, h}, "routed_up");
        validate_shape(routed_down_buffer.dimensions(), {e, h, ir}, "routed_down");
        validate_shape(x_routed_buffer.dimensions(), {macrobatch, h}, "x_routed");
        validate_shape(gate_shared_buffer.dimensions(), {b, is}, "gate_shared");
        validate_shape(gate_routed_buffer.dimensions(), {macrobatch, ir}, "gate_routed");
        validate_shape(up_shared_buffer.dimensions(), {b, is}, "up_shared");
        validate_shape(up_routed_buffer.dimensions(), {macrobatch, ir}, "up_routed");
        validate_shape(hidden_shared_buffer.dimensions(), {b, is}, "hidden_shared");
        validate_shape(hidden_routed_buffer.dimensions(), {macrobatch, ir}, "hidden_routed");
        validate_shape(schedule_peer_token_idx_buffer.dimensions(), {capacity}, "schedule_peer_token_idx");
        validate_shape(num_tokens_buffer.dimensions(), {1}, "num_tokens");
        validate_shape(tokens_per_expert_buffer.dimensions(), {e}, "tokens_per_expert");
        validate_shape(d_x_buffer->dimensions(), {b, h}, "d_x");
        validate_shape(d_router_buffer->dimensions(), {b, topk}, "d_router_weights");
        validate_shape(d_shared_gate_buffer->dimensions(), {is, h}, "d_shared_gate");
        validate_shape(d_shared_up_buffer->dimensions(), {is, h}, "d_shared_up");
        validate_shape(d_shared_down_buffer->dimensions(), {h, is}, "d_shared_down");
        validate_shape(d_routed_gate_buffer->dimensions(), {e, ir, h}, "d_routed_gate");
        validate_shape(d_routed_up_buffer->dimensions(), {e, ir, h}, "d_routed_up");
        validate_shape(d_routed_down_buffer->dimensions(), {e, h, ir}, "d_routed_down");
        if (b != ws->num_local_tokens || h != ws->hidden_size || topk != ws->topk ||
            capacity != ws->schedule_capacity || minibatch != ws->minibatch_size ||
            macrobatch != ws->macrobatch_size || bwd_num_comm_sms != ws->bwd_num_comm_sms)
            return ffi::Error::InvalidArgument("MoK FFI backward attributes do not match registered workspace");

        c10::cuda::CUDAGuard device_guard(ws->device_ordinal);
        c10::cuda::CUDAStreamGuard stream_guard(
            c10::cuda::getStreamFromExternal(stream, ws->device_ordinal));
        auto bf16 = at::kBFloat16;
        auto grad_y = tensor_view(grad_y_buffer.untyped_data(), {b, h}, bf16, ws->device_ordinal);
        auto x = tensor_view(x_buffer.untyped_data(), {b, h}, bf16, ws->device_ordinal);
        auto router = tensor_view(router_buffer.untyped_data(), {b, topk}, at::kFloat, ws->device_ordinal);
        auto wsg = tensor_view(shared_gate_buffer.untyped_data(), {is, h}, bf16, ws->device_ordinal);
        auto wsu = tensor_view(shared_up_buffer.untyped_data(), {is, h}, bf16, ws->device_ordinal);
        auto wsd = tensor_view(shared_down_buffer.untyped_data(), {h, is}, bf16, ws->device_ordinal);
        auto wrg = tensor_view(routed_gate_buffer.untyped_data(), {e, ir, h}, bf16, ws->device_ordinal);
        auto wru = tensor_view(routed_up_buffer.untyped_data(), {e, ir, h}, bf16, ws->device_ordinal);
        auto wrd = tensor_view(routed_down_buffer.untyped_data(), {e, h, ir}, bf16, ws->device_ordinal);
        auto x_routed = tensor_view(x_routed_buffer.untyped_data(), {macrobatch, h}, bf16, ws->device_ordinal);
        auto gate_shared = tensor_view(gate_shared_buffer.untyped_data(), {b, is}, bf16, ws->device_ordinal);
        auto gate_routed = tensor_view(gate_routed_buffer.untyped_data(), {macrobatch, ir}, bf16, ws->device_ordinal);
        auto up_shared = tensor_view(up_shared_buffer.untyped_data(), {b, is}, bf16, ws->device_ordinal);
        auto up_routed = tensor_view(up_routed_buffer.untyped_data(), {macrobatch, ir}, bf16, ws->device_ordinal);
        auto hidden_shared = tensor_view(hidden_shared_buffer.untyped_data(), {b, is}, bf16, ws->device_ordinal);
        auto hidden_routed = tensor_view(hidden_routed_buffer.untyped_data(), {macrobatch, ir}, bf16, ws->device_ordinal);
        auto schedule_peer_rank = tensor_view(schedule_peer_rank_buffer.untyped_data(), {capacity}, at::kInt, ws->device_ordinal);
        auto schedule_peer_token_idx = tensor_view(schedule_peer_token_idx_buffer.untyped_data(), {capacity}, at::kInt, ws->device_ordinal);
        auto num_tokens = tensor_view(num_tokens_buffer.untyped_data(), {1}, at::kInt, ws->device_ordinal);
        auto tokens_per_expert = tensor_view(tokens_per_expert_buffer.untyped_data(), {e}, at::kInt, ws->device_ordinal);
        auto d_x = tensor_view(d_x_buffer->untyped_data(), {b, h}, bf16, ws->device_ordinal);
        auto d_router = tensor_view(d_router_buffer->untyped_data(), {b, topk}, at::kFloat, ws->device_ordinal);
        auto dwsg = tensor_view(d_shared_gate_buffer->untyped_data(), {is, h}, bf16, ws->device_ordinal);
        auto dwsu = tensor_view(d_shared_up_buffer->untyped_data(), {is, h}, bf16, ws->device_ordinal);
        auto dwsd = tensor_view(d_shared_down_buffer->untyped_data(), {h, is}, bf16, ws->device_ordinal);
        auto dwrg = tensor_view(d_routed_gate_buffer->untyped_data(), {e, ir, h}, bf16, ws->device_ordinal);
        auto dwru = tensor_view(d_routed_up_buffer->untyped_data(), {e, ir, h}, bf16, ws->device_ordinal);
        auto dwrd = tensor_view(d_routed_down_buffer->untyped_data(), {e, h, ir}, bf16, ws->device_ordinal);

        const size_t scratch_bytes = scratch_buffer->dimensions()[0];
        const size_t required = backward_scratch_bytes_v1(b, h, topk, e, ir, is, ws->ep_size,
                                                          macrobatch, minibatch, capacity);
        if (scratch_bytes < required) return ffi::Error::InvalidArgument("MoK FFI backward scratch output is too small");
        ScratchViews scratch(scratch_buffer->untyped_data(), scratch_bytes, ws->device_ordinal);
        const int global_minibatches = (capacity + minibatch - 1) / minibatch;
        const int macrobatches = (capacity + macrobatch - 1) / macrobatch;
        const int shared_rows = b / 256;
        const int routed_rows = capacity / 256;
        // Keep all nine readiness regions in one prefix. At Hero dimensions
        // the one memset clears 3,458,560 of 8,874,935,808 scratch bytes,
        // removing exactly 8,871,477,248 adapter-only bytes per call.
        auto d_y_routed_ready = scratch.take({global_minibatches}, at::kInt);
        auto d_hidden_ready = scratch.take(
            {shared_rows * (is / 256) + routed_rows * (ir / 256)}, at::kInt);
        auto d_gate_up_ready = scratch.take({shared_rows + routed_rows}, at::kInt);
        auto d_x_routed_ready = scratch.take({global_minibatches}, at::kInt);
        auto replayed_x_routed_ready = scratch.take({global_minibatches}, at::kInt);
        auto replayed_gate_up_ready = scratch.take({routed_rows * (ir / 256)}, at::kInt);
        auto replayed_hidden_ready = scratch.take({routed_rows}, at::kInt);
        auto routed_buffers_done = scratch.take({macrobatches}, at::kInt);
        auto router_weights_ready = scratch.take({macrobatches}, at::kInt);
        scratch.zero_allocated(stream);
        // These eleven payload views are fully produced before consumption,
        // matching the prior allocator-backed uninitialized allocations.
        auto staged_router = scratch.take({macrobatch}, at::kFloat);
        auto d_router_partials = scratch.take({macrobatch, ir / 128}, at::kFloat);
        auto d_y_routed = scratch.take({macrobatch, h}, bf16);
        auto d_hidden_shared = scratch.take({b, is}, bf16);
        auto d_hidden_routed = scratch.take({macrobatch, ir}, bf16);
        auto d_gate_shared = scratch.take({b, is}, bf16);
        auto d_gate_routed = scratch.take({macrobatch, ir}, bf16);
        auto d_up_shared = scratch.take({b, is}, bf16);
        auto d_up_routed = scratch.take({macrobatch, ir}, bf16);
        auto d_x_shared = scratch.take({b, h}, bf16);
        auto d_x_routed = scratch.take({macrobatch, h}, bf16);

        cuda_check(cudaMemcpyAsync(ws->d_y_buffer.data_ptr(), grad_y.data_ptr(), b * h * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, stream),
                   "stage MoK FFI output gradients");
        cuda_check(cudaMemcpyAsync(ws->x_buffer.data_ptr(), x.data_ptr(), b * h * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, stream),
                   "stage MoK FFI backward activations");
        cuda_check(cudaMemcpyAsync(ws->router_weight_buffer.data_ptr(), router.data_ptr(), b * topk * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream),
                   "stage MoK FFI backward router weights");
        barrier(*ws);

        auto launch = [&]<int N>() {
            launch_backward_megakernel<N>(*ws, wsg, wrg, wsu, wru, wsd, wrd,
                x_routed, gate_shared, gate_routed, up_shared, up_routed, hidden_shared,
                hidden_routed, ws->x_buffer, schedule_peer_rank, schedule_peer_token_idx,
                num_tokens, tokens_per_expert, bwd_num_comm_sms, macrobatch, minibatch,
                staged_router, d_router_partials, d_y_routed, d_hidden_shared, d_hidden_routed,
                d_gate_shared, d_gate_routed, d_up_shared, d_up_routed, d_x_shared, d_x_routed,
                dwsg, dwrg, dwsu, dwru, dwsd, dwrd, d_y_routed_ready, d_hidden_ready,
                d_gate_up_ready, d_x_routed_ready, replayed_x_routed_ready,
                replayed_gate_up_ready, replayed_hidden_ready, routed_buffers_done, router_weights_ready);
        };
        switch (ws->ep_size) {
            case 4: launch.template operator()<4>(); break;
            case 8: launch.template operator()<8>(); break;
            case 16: launch.template operator()<16>(); break;
            case 32: launch.template operator()<32>(); break;
            case 64: launch.template operator()<64>(); break;
        }
        barrier(*ws);
        utils::bwd_epilogue_out(d_x_shared, ws->d_x_routed_buffer, d_x);
        cuda_check(cudaMemcpyAsync(d_router.data_ptr(), ws->d_router_weight_buffer.data_ptr(),
                                   b * topk * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                   "return MoK FFI router gradients");
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(error));
        return ffi::Error::Success();
    } catch (const std::exception &error) {
        return ffi::Error::InvalidArgument(error.what());
    }
}

} // namespace levanter_mok_ffi

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    levanter_mok_bf16_forward, levanter_mok_ffi::forward,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::S32>>()
        .Arg<xla::ffi::Buffer<xla::ffi::F32>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::S32>>().Ret<xla::ffi::Buffer<xla::ffi::S32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::S32>>().Ret<xla::ffi::Buffer<xla::ffi::S32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::U8>>()
        .Attr<int64_t>("workspace_id").Attr<int64_t>("fwd_num_comm_sms")
        .Attr<int64_t>("bwd_num_comm_sms").Attr<int64_t>("minibatch_size")
        .Attr<int64_t>("macrobatch_size").Attr<float>("schedule_capacity_multiplier")
        .Attr<int64_t>("all_gather_top_experts_chunk_bytes"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    levanter_mok_bf16_backward, levanter_mok_ffi::backward,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::F32>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::S32>>().Arg<xla::ffi::Buffer<xla::ffi::S32>>()
        .Arg<xla::ffi::Buffer<xla::ffi::S32>>().Arg<xla::ffi::Buffer<xla::ffi::S32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::F32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::U8>>()
        .Attr<int64_t>("workspace_id").Attr<int64_t>("fwd_num_comm_sms")
        .Attr<int64_t>("bwd_num_comm_sms").Attr<int64_t>("minibatch_size")
        .Attr<int64_t>("macrobatch_size").Attr<float>("schedule_capacity_multiplier")
        .Attr<int64_t>("all_gather_top_experts_chunk_bytes"));

extern "C" int64_t levanter_mok_ffi_abi_version() {
    return levanter_mok_ffi::kAbiVersion;
}
