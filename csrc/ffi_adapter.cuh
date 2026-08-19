#pragma once

#include "latent.cuh"
#include "mok_megakernel.cuh"
#include "scheduler.cuh"
#include "utils.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <xla/ffi/api/ffi.h>

#include <algorithm>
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

// v2 separates the shared/hidden token width from the routed/latent one: the scratch queries gained
// a `latent_size` argument and were renamed, and both handlers gained the latent operands.
inline constexpr int64_t kAbiVersion = 2;
inline constexpr size_t kScratchAlignment = 256;

struct RegisteredWorkspace {
    int device_ordinal;
    int ep_rank;
    int ep_size;
    int num_local_tokens;
    int hidden_size;  // the shared experts' token width, H
    int routed_size;  // the width every symmetric buffer is allocated at: L under a latent
                      // projection, otherwise H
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

inline void check_symmetric_shape(
    const at::Tensor &tensor, int64_t rows, int64_t cols, at::ScalarType dtype, const char *name
) {
    if (tensor.dim() != 2 || tensor.size(0) != rows || tensor.size(1) != cols)
        throw std::invalid_argument(std::string(name) + " has the wrong shape for this workspace");
    if (tensor.scalar_type() != dtype)
        throw std::invalid_argument(std::string(name) + " has the wrong dtype for this workspace");
}

inline void register_workspace_v1(int64_t workspace_id, const py::object &workspace, const py::object &config) {
    if (workspace_id < 0) throw std::invalid_argument("workspace_id must be nonnegative");
    auto registered = std::make_shared<RegisteredWorkspace>();
    registered->ep_rank = workspace.attr("ep_rank").cast<int>();
    registered->ep_size = workspace.attr("ep_size").cast<int>();
    registered->num_local_tokens = workspace.attr("num_local_tokens").cast<int>();
    registered->hidden_size = workspace.attr("hidden_size").cast<int>();
    registered->routed_size = workspace.attr("routed_size").cast<int>();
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
    if (registered->hidden_size <= 0 || registered->hidden_size % 256 != 0)
        throw std::invalid_argument("MoK FFI hidden_size must be positive and divisible by 256");
    if (registered->routed_size <= 0 || registered->routed_size % 256 != 0)
        throw std::invalid_argument("MoK FFI routed_size must be positive and divisible by 256");
    if (registered->num_local_tokens <= 0 || registered->topk <= 0)
        throw std::invalid_argument("MoK FFI num_local_tokens and topk must be positive");

    // Every symmetric buffer is sized at the ROUTED width, which is what makes the hero shape fit;
    // check it here so a mis-sized workspace fails at setup instead of as an out-of-bounds device
    // write on every step.
    const int64_t tokens = registered->num_local_tokens;
    const int64_t routed = registered->routed_size;
    const int64_t topk = registered->topk;
    check_symmetric_shape(registered->x_buffer, tokens, routed, at::kBFloat16, "x_buffer");
    check_symmetric_shape(registered->d_y_buffer, tokens, routed, at::kBFloat16, "d_y_buffer");
    check_symmetric_shape(registered->combine_buffer, tokens * topk, routed, at::kBFloat16, "combine_buffer");
    check_symmetric_shape(registered->d_x_routed_buffer, tokens * topk, routed, at::kBFloat16,
                          "d_x_routed_buffer");
    check_symmetric_shape(registered->router_weight_buffer, tokens, topk, at::kFloat, "router_weight_buffer");
    check_symmetric_shape(registered->d_router_weight_buffer, tokens, topk, at::kFloat,
                          "d_router_weight_buffer");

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

// `l` is the `latent_size` attribute: 0 means no latent projection, in which case the routed path
// runs at the hidden width. It is the THIRD positional argument, which is why these are `_v2` and
// not an in-place extension of `_v1` -- a caller that had not been updated would otherwise pass
// `topk` here and get a nonsense byte count instead of a missing-symbol error.
inline int64_t forward_scratch_bytes_v2(
    int64_t b, int64_t h, int64_t l, int64_t k, int64_t e, int64_t ir, int64_t is,
    int64_t world_size, int64_t macrobatch, int64_t minibatch, int64_t schedule_capacity
) {
    (void)k;
    if (b <= 0 || h <= 0 || l < 0 || e <= 0 || ir <= 0 || is <= 0 || world_size <= 0 ||
        macrobatch <= 0 || minibatch <= 0 || schedule_capacity <= 0)
        throw std::invalid_argument("MoK FFI scratch dimensions must be positive");
    const int64_t routed = l != 0 ? l : h;
    const int64_t global_minibatches = (schedule_capacity + minibatch - 1) / minibatch;
    const int64_t shared_rows = b / 256;
    const int64_t routed_rows = schedule_capacity / 256;
    size_t bytes = 0;
    // Keep every zero-initialized scheduler/readiness view in one prefix so
    // the handler can initialize them with a single small memset. This prefix is
    // width-independent and identical in both branches below.
    bytes = add_scratch(bytes, e * world_size * sizeof(int32_t));
    bytes = add_scratch(bytes, global_minibatches * sizeof(int32_t));
    bytes = add_scratch(bytes, (shared_rows * (is / 256) + routed_rows * (ir / 256)) * sizeof(int32_t));
    bytes = add_scratch(bytes, (shared_rows + routed_rows) * sizeof(int32_t));
    bytes = add_scratch(bytes, global_minibatches * sizeof(int32_t));
    bytes = add_scratch(bytes, (schedule_capacity / 128) * sizeof(int32_t));
    // Payload. `forward_exec` takes the same branch in the same order; the two must be read
    // together, since `ScratchViews::take` is a bump allocator.
    if (l == 0) {
        bytes = add_scratch(bytes, b * h * sizeof(uint16_t));            // y_shared (b, H)
    }
    // Under a latent projection the megakernel writes the shared experts' output straight into the
    // `y` result buffer, so no (b, H) scratch is needed at all.
    bytes = add_scratch(bytes, macrobatch * routed * sizeof(uint16_t));  // y_routed (macrobatch, L)
    return static_cast<int64_t>(align_scratch(bytes));
}

inline int64_t backward_scratch_bytes_v2(
    int64_t b, int64_t h, int64_t l, int64_t k, int64_t e, int64_t ir, int64_t is,
    int64_t world_size, int64_t macrobatch, int64_t minibatch, int64_t schedule_capacity
) {
    (void)k; (void)e; (void)world_size;
    if (b <= 0 || h <= 0 || l < 0 || ir <= 0 || is <= 0 || macrobatch <= 0 ||
        minibatch <= 0 || schedule_capacity <= 0)
        throw std::invalid_argument("MoK FFI scratch dimensions must be positive");
    const int64_t routed = l != 0 ? l : h;
    const int64_t global_minibatches = (schedule_capacity + minibatch - 1) / minibatch;
    const int64_t macrobatches = (schedule_capacity + macrobatch - 1) / macrobatch;
    const int64_t shared_rows = b / 256;
    const int64_t routed_rows = schedule_capacity / 256;
    size_t bytes = 0;
    // Readiness/counter prefix (zero-initialized together), identical in both branches.
    bytes = add_scratch(bytes, global_minibatches * sizeof(int32_t));
    bytes = add_scratch(bytes, (shared_rows * (is / 256) + routed_rows * (ir / 256)) * sizeof(int32_t));
    bytes = add_scratch(bytes, (shared_rows + routed_rows) * sizeof(int32_t));
    bytes = add_scratch(bytes, global_minibatches * sizeof(int32_t));
    bytes = add_scratch(bytes, global_minibatches * sizeof(int32_t));
    bytes = add_scratch(bytes, routed_rows * (ir / 256) * sizeof(int32_t));
    bytes = add_scratch(bytes, routed_rows * sizeof(int32_t));
    bytes = add_scratch(bytes, macrobatches * sizeof(int32_t));
    bytes = add_scratch(bytes, macrobatches * sizeof(int32_t));
    // Payload suffix (left uninitialized, matching the allocator-backed path). `backward_exec`
    // takes the same branch in the same order.
    bytes = add_scratch(bytes, macrobatch * sizeof(float));                    // staged_router
    bytes = add_scratch(bytes, macrobatch * (ir / 128) * sizeof(float));       // d_router_partials
    bytes = add_scratch(bytes, macrobatch * routed * sizeof(uint16_t));        // d_y_routed
    bytes = add_scratch(bytes, b * is * sizeof(uint16_t));                     // d_hidden_shared
    bytes = add_scratch(bytes, macrobatch * ir * sizeof(uint16_t));            // d_hidden_routed
    bytes = add_scratch(bytes, b * is * sizeof(uint16_t));                     // d_gate_shared
    bytes = add_scratch(bytes, macrobatch * ir * sizeof(uint16_t));            // d_gate_routed
    bytes = add_scratch(bytes, b * is * sizeof(uint16_t));                     // d_up_shared
    bytes = add_scratch(bytes, macrobatch * ir * sizeof(uint16_t));            // d_up_routed
    bytes = add_scratch(bytes, macrobatch * routed * sizeof(uint16_t));        // d_x_routed
    if (l == 0) {
        bytes = add_scratch(bytes, b * h * sizeof(uint16_t));                  // d_x_shared (b, H)
    } else {
        // The `d_x` result buffer is the megakernel's `d_x_shared`, so the (b, H) scratch is gone;
        // what a latent projection needs instead is the norm backward's working set.
        bytes = add_scratch(bytes, b * l * sizeof(uint16_t));                  // d_projected (b, L)
        bytes = add_scratch(bytes, b * sizeof(float));                         // rstd_recompute (b,)
        const int64_t norm_blocks = std::min<int64_t>(b, latent::RMSNORM_BWD_MAX_BLOCKS);
        bytes = add_scratch(bytes, norm_blocks * l * sizeof(float));           // norm_partials
    }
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

// Generic over the dimension container on purpose: the XLA handlers hold `ffi::Span`s and the
// `_exec` bodies hold `at::IntArrayRef`s, and both have to go through the same rules.
template <typename Dims>
inline void validate_shape(
    const Dims &dims,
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

inline void check_tensor(
    const at::Tensor &tensor, std::initializer_list<int64_t> expected, at::ScalarType dtype, const char *name
) {
    if (!tensor.defined()) throw std::invalid_argument(std::string(name) + " is undefined");
    if (static_cast<size_t>(tensor.dim()) != expected.size())
        throw std::invalid_argument(std::string(name) + " has an invalid rank");
    size_t index = 0;
    for (int64_t dim : expected) {
        if (tensor.size(static_cast<int64_t>(index++)) != dim)
            throw std::invalid_argument(std::string(name) + " has an invalid shape");
    }
    if (tensor.scalar_type() != dtype)
        throw std::invalid_argument(std::string(name) + " has an invalid dtype");
}

// The latent axis is the zeroed one when the projection is disabled, and it lands in a DIFFERENT
// position in each operand: axis 0 for `latent_down`, axis 1 for `latent_up`. These two functions
// are the ONLY place either convention is written down. Both XLA handlers and both `_exec` bodies
// validate through them, and `test_ffi_latent_disabled_bf16` hands the `_exec` bodies real
// zero-length tensors, so inverting an axis here fails a test instead of rejecting every Marin
// `--latent-dim 0` call on the rack.
template <typename Dims>
inline void validate_latent_shapes(
    bool enabled, int64_t b, int64_t h, int64_t l,
    const Dims &down, const Dims &gain, const Dims &up,
    const Dims &projected, const Dims &rstd, const Dims &combined
) {
    const int64_t latent_axis = enabled ? l : 0;
    validate_shape(down, {latent_axis, h}, "latent_down");
    validate_shape(gain, {latent_axis}, "latent_norm_gain");
    validate_shape(up, {h, latent_axis}, "latent_up");
    validate_shape(projected, {b, latent_axis}, "latent_projected");
    validate_shape(rstd, {enabled ? b : 0}, "latent_rstd");
    validate_shape(combined, {b, latent_axis}, "latent_combined");
}

// The three latent weight gradients mirror their primals, zeroed axis included.
template <typename Dims>
inline void validate_latent_grad_shapes(
    bool enabled, int64_t h, int64_t l,
    const Dims &d_down, const Dims &d_gain, const Dims &d_up
) {
    const int64_t latent_axis = enabled ? l : 0;
    validate_shape(d_down, {latent_axis, h}, "d_latent_down");
    validate_shape(d_gain, {latent_axis}, "d_latent_norm_gain");
    validate_shape(d_up, {h, latent_axis}, "d_latent_up");
}

// Latent tensors are either all supplied (the pybind test entry points pass real zero-length ones
// when the projection is off) or all undefined (what the XLA handlers pass in that case).
inline int count_defined_latent(std::initializer_list<const at::Tensor *> tensors) {
    int defined = 0;
    for (const at::Tensor *tensor : tensors) defined += tensor->defined() ? 1 : 0;
    if (defined != 0 && defined != static_cast<int>(tensors.size()))
        throw std::invalid_argument("latent tensors must be either all supplied or all undefined");
    return defined;
}

// The three pairs of widths this kernel juggles are (H vs L) token widths, (is vs ir) intermediate
// widths, and (b vs macrobatch vs capacity) row counts. Every one of them is checked independently;
// conflating any two is the defect class this file exists to prevent.
inline void check_dimensions(
    int64_t b, int64_t h, int64_t l, int64_t is, int64_t ir, int64_t capacity,
    int64_t macrobatch, int64_t minibatch
) {
    if (b <= 0 || b % 256 != 0) throw std::invalid_argument("num_local_tokens must be positive and divisible by 256");
    if (capacity <= 0 || capacity % 256 != 0) throw std::invalid_argument("schedule capacity must be positive and divisible by 256");
    if (h <= 0 || h % 256 != 0) throw std::invalid_argument("hidden_size must be positive and divisible by 256");
    if (l <= 0 || l % 256 != 0) throw std::invalid_argument("routed (latent) size must be positive and divisible by 256");
    if (is <= 0 || is % 256 != 0) throw std::invalid_argument("shared_intermediate_size must be positive and divisible by 256");
    if (ir <= 0 || ir % 256 != 0) throw std::invalid_argument("routed_intermediate_size must be positive and divisible by 256");
    if (macrobatch <= 0 || minibatch <= 0) throw std::invalid_argument("macrobatch_size and minibatch_size must be positive");
    if (macrobatch % minibatch != 0) throw std::invalid_argument("macrobatch_size must be a multiple of minibatch_size");
    // Deliberately NOT checked: capacity % minibatch. The megakernel takes ceil(capacity/minibatch)
    // everywhere, and real shapes violate it -- e.g. 512 tokens x top-6 x a 6x capacity factor is
    // 18432 against a 4096 minibatch, which the torch path runs today.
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
    const at::Tensor &y_routed_done,
    // The full-width tokens the shared experts read. Undefined keeps both paths on `x`, which is
    // the symmetric buffer and therefore the ROUTED width.
    const at::Tensor &x_shared_or_undefined
) {
    using Kernel = dispatch_mlp_swiglu_combiner<NumDevices, utils::RoutedPrecision::BF16>;
    Kernel::dispatch_mlp_swiglu_combine_fwd_bf16_out(
        x, ws.x_buffer_ptrs, ws.combine_buffer, ws.combine_buffer_ptrs,
        w_shared_gate, w_routed_gate, w_shared_up, w_routed_up, w_shared_down, w_routed_down,
        schedule_peer_rank, schedule_peer_token_idx, num_tokens, tokens_per_expert,
        ws.topk, num_comm_sms, macrobatch, minibatch,
        x_routed, gate_shared, gate_routed, up_shared, up_routed, hidden_shared, hidden_routed,
        y_shared, y_routed, x_routed_ready, gate_up_tile_ready, hidden_row_block_ready,
        y_routed_ready, y_routed_done, x_shared_or_undefined);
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
    const at::Tensor &routed_buffers_done, const at::Tensor &router_weights_ready,
    // The full-width forward tokens and output gradient the shared experts see. Undefined keeps
    // both on the routed-width symmetric buffers.
    const at::Tensor &x_shared_or_undefined, const at::Tensor &d_y_shared_or_undefined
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
        replayed_gate_up_ready, replayed_hidden_ready, routed_buffers_done, router_weights_ready,
        x_shared_or_undefined, d_y_shared_or_undefined);
}

inline void barrier(const RegisteredWorkspace &ws) {
    utils::barrier_all::entrypoint_out(
        reinterpret_cast<uint32_t *>(ws.barrier_buffer.data_ptr<int>()),
        reinterpret_cast<uint32_t *>(ws.barrier_multicast_ptr),
        reinterpret_cast<uint32_t *>(ws.barrier_target.data_ptr<int>()),
        static_cast<uint32_t>(ws.ep_size));
}

// ============================================================================
// Execution
//
// The two `_exec` functions below hold the whole width-sensitive body. Both the XLA FFI handlers and
// the pybind entry points at the bottom of this header call them, so the distributed test suite
// exercises exactly the code XLA runs -- only the buffer unwrapping differs. Every existing suite
// runs at H == L, which is precisely how the last width bug survived.
//
// Naming rule, enforced by review: SHARED widths come from `x` / `grad_y` / the shared weights;
// ROUTED widths come from the routed weights / `ws.x_buffer` / `ws.d_x_routed_buffer`. There is no
// variable named `hidden_size` on the routed path.
// ============================================================================

// `latent_size == 0` disables the projection; the six latent tensors are then never touched and may
// be undefined (the FFI handler passes them that way) or zero-length.
inline void forward_exec(
    cudaStream_t stream,
    const RegisteredWorkspace &ws,
    // ---- inputs ----
    const at::Tensor &x,                 // (b, H)      bf16   full-width tokens
    const at::Tensor &selected,          // (b, topk)   s32
    const at::Tensor &router,            // (b, topk)   f32
    const at::Tensor &w_shared_gate,     // (is, H)     bf16
    const at::Tensor &w_shared_up,       // (is, H)     bf16
    const at::Tensor &w_shared_down,     // (H, is)     bf16
    const at::Tensor &w_routed_gate,     // (e, ir, L)  bf16
    const at::Tensor &w_routed_up,       // (e, ir, L)  bf16
    const at::Tensor &w_routed_down,     // (e, L, ir)  bf16
    const at::Tensor &latent_down,       // (L, H)      bf16
    const at::Tensor &latent_norm_gain,  // (L,)        f32
    const at::Tensor &latent_up,         // (H, L)      bf16
    // ---- outputs ----
    const at::Tensor &y,                 // (b, H)              bf16
    const at::Tensor &x_routed,          // (macrobatch, L)     bf16
    const at::Tensor &gate_shared,       // (b, is)             bf16
    const at::Tensor &gate_routed,       // (macrobatch, ir)    bf16
    const at::Tensor &up_shared,         // (b, is)             bf16
    const at::Tensor &up_routed,         // (macrobatch, ir)    bf16
    const at::Tensor &hidden_shared,     // (b, is)             bf16
    const at::Tensor &hidden_routed,     // (macrobatch, ir)    bf16
    const at::Tensor &schedule_peer_rank,      // (capacity,)   s32
    const at::Tensor &schedule_peer_token_idx, // (capacity,)   s32
    const at::Tensor &num_tokens,        // (1,)                s32
    const at::Tensor &tokens_per_expert, // (e,)                s32
    const at::Tensor &latent_projected,  // (b, L)              bf16
    const at::Tensor &latent_rstd,       // (b,)                f32
    const at::Tensor &latent_combined,   // (b, L)              bf16
    const at::Tensor &scratch,           // (bytes,)            u8
    // ---- attributes ----
    int64_t fwd_num_comm_sms, int64_t macrobatch, int64_t minibatch,
    int64_t all_gather_chunk_bytes, int64_t latent_size, double latent_norm_eps
) {
    const bool latent_enabled = latent_size != 0;
    const auto bf16 = at::kBFloat16;

    const int64_t b = x.size(0);
    const int64_t h = x.size(1);                 // SHARED width
    const int64_t topk = selected.size(1);
    const int64_t is = w_shared_gate.size(0);
    const int64_t e = w_routed_gate.size(0);
    const int64_t ir = w_routed_gate.size(1);
    const int64_t l = w_routed_gate.size(2);     // ROUTED width
    const int64_t capacity = schedule_peer_rank.size(0);
    check_dimensions(b, h, l, is, ir, capacity, macrobatch, minibatch);
    if (latent_enabled && latent_size != l)
        throw std::invalid_argument("latent_size does not match the routed weights' width");
    if (!latent_enabled && l != h)
        throw std::invalid_argument("without a latent projection the routed weights must be hidden-width");
    if (b != ws.num_local_tokens || h != ws.hidden_size || l != ws.routed_size || topk != ws.topk ||
        capacity != ws.schedule_capacity || minibatch != ws.minibatch_size ||
        macrobatch != ws.macrobatch_size || fwd_num_comm_sms != ws.fwd_num_comm_sms ||
        all_gather_chunk_bytes != ws.all_gather_chunk_bytes)
        throw std::invalid_argument("MoK FFI forward attributes do not match the registered workspace");

    check_tensor(x, {b, h}, bf16, "x");
    check_tensor(selected, {b, topk}, at::kInt, "selected");
    check_tensor(router, {b, topk}, at::kFloat, "router_weights");
    check_tensor(w_shared_gate, {is, h}, bf16, "shared_gate");
    check_tensor(w_shared_up, {is, h}, bf16, "shared_up");
    check_tensor(w_shared_down, {h, is}, bf16, "shared_down");
    check_tensor(w_routed_gate, {e, ir, l}, bf16, "routed_gate");
    check_tensor(w_routed_up, {e, ir, l}, bf16, "routed_up");
    check_tensor(w_routed_down, {e, l, ir}, bf16, "routed_down");
    check_tensor(y, {b, h}, bf16, "y");
    check_tensor(x_routed, {macrobatch, l}, bf16, "x_routed");
    check_tensor(gate_shared, {b, is}, bf16, "gate_shared");
    check_tensor(gate_routed, {macrobatch, ir}, bf16, "gate_routed");
    check_tensor(up_shared, {b, is}, bf16, "up_shared");
    check_tensor(up_routed, {macrobatch, ir}, bf16, "up_routed");
    check_tensor(hidden_shared, {b, is}, bf16, "hidden_shared");
    check_tensor(hidden_routed, {macrobatch, ir}, bf16, "hidden_routed");
    check_tensor(schedule_peer_rank, {capacity}, at::kInt, "schedule_peer_rank");
    check_tensor(schedule_peer_token_idx, {capacity}, at::kInt, "schedule_peer_token_idx");
    check_tensor(num_tokens, {1}, at::kInt, "num_tokens");
    check_tensor(tokens_per_expert, {e}, at::kInt, "tokens_per_expert");
    if (latent_enabled) {
        // W_down is (L, H) and W_up is (H, L): the latent axis lands in a different position in
        // each, which is exactly the transpose Marin has to apply on its side.
        check_tensor(latent_down, {l, h}, bf16, "latent_down");
        check_tensor(latent_norm_gain, {l}, at::kFloat, "latent_norm_gain");
        check_tensor(latent_up, {h, l}, bf16, "latent_up");
        check_tensor(latent_projected, {b, l}, bf16, "latent_projected");
        check_tensor(latent_rstd, {b}, at::kFloat, "latent_rstd");
        check_tensor(latent_combined, {b, l}, bf16, "latent_combined");
        if (!(latent_norm_eps > 0.0)) throw std::invalid_argument("latent_norm_eps must be positive");
    } else if (count_defined_latent({&latent_down, &latent_norm_gain, &latent_up, &latent_projected,
                                     &latent_rstd, &latent_combined}) != 0) {
        // The XLA handler leaves these undefined on the control arm, but the test entry points pass
        // the zero-length tensors Marin passes, so this is where the disabled axis convention the
        // handlers enforce actually gets executed.
        validate_latent_shapes(false, b, h, l, latent_down.sizes(), latent_norm_gain.sizes(),
                               latent_up.sizes(), latent_projected.sizes(), latent_rstd.sizes(),
                               latent_combined.sizes());
    }
    if (!scratch.defined() || scratch.dim() != 1 || scratch.scalar_type() != at::kByte)
        throw std::invalid_argument("scratch must be a 1D uint8 buffer");

    c10::cuda::CUDAGuard device_guard(ws.device_ordinal);
    c10::cuda::CUDAStreamGuard stream_guard(
        c10::cuda::getStreamFromExternal(stream, ws.device_ordinal));

    const size_t scratch_bytes = static_cast<size_t>(scratch.numel());
    const size_t required = static_cast<size_t>(forward_scratch_bytes_v2(
        b, h, latent_enabled ? l : 0, topk, e, ir, is, ws.ep_size, macrobatch, minibatch, capacity));
    if (scratch_bytes < required) throw std::invalid_argument("MoK FFI forward scratch output is too small");
    cuda_check(cudaMemsetAsync(schedule_peer_rank.data_ptr(), 0xff, capacity * sizeof(int32_t), stream),
               "initialize MoK FFI schedule peer ranks");
    cuda_check(cudaMemsetAsync(num_tokens.data_ptr(), 0, sizeof(int32_t), stream),
               "initialize MoK FFI schedule token count");
    ScratchViews scratch_views(scratch.data_ptr(), scratch_bytes, ws.device_ordinal);
    const int64_t global_minibatches = (capacity + minibatch - 1) / minibatch;
    const int64_t shared_rows = b / 256;
    const int64_t routed_rows = capacity / 256;
    // Match the allocator-backed path: only this contiguous prefix of
    // scheduler/megakernel counters is zero-initialized. At Hero dimensions
    // the one memset clears ~2 MB of a multi-GB scratch buffer, removing an
    // adapter-only write of everything else per call.
    auto tokens_per_expert_and_peer = scratch_views.take({e * ws.ep_size}, at::kInt);
    auto x_routed_ready = scratch_views.take({global_minibatches}, at::kInt);
    auto gate_up_tile_ready = scratch_views.take(
        {shared_rows * (is / 256) + routed_rows * (ir / 256)}, at::kInt);
    auto hidden_row_block_ready = scratch_views.take({shared_rows + routed_rows}, at::kInt);
    auto y_routed_ready = scratch_views.take({global_minibatches}, at::kInt);
    auto y_routed_done = scratch_views.take({capacity / 128}, at::kInt);
    scratch_views.zero_allocated(stream);
    // Payload views are fully produced before consumption and therefore remain uninitialized.
    // The branch here must mirror `forward_scratch_bytes_v2`'s payload branch exactly.
    at::Tensor y_shared;
    if (latent_enabled) {
        // The `y` result buffer IS the megakernel's shared output: the shared down-GEMM writes all
        // H columns of it, and the up-projection then accumulates the routed term on top. Pointing
        // this at a routed-width buffer would write H columns into an L-wide allocation.
        y_shared = y;
    } else {
        y_shared = scratch_views.take({b, h}, bf16);
    }
    auto y_routed = scratch_views.take({macrobatch, l}, bf16);

    if (latent_enabled) {
        // Prologue. 1) p = x @ W_down^T -- gemm_mode::ABt, a (b,H) x b (L,H) -> (b,L), K = H.
        latent::latent_gemm_out(latent_projected, x, latent_down, /*mode=*/0 /*ABt*/, /*accumulate=*/false);
        // 2) RMSNorm straight into the L-wide symmetric buffer. There is deliberately no staging
        //    memcpy on this path: `ws.x_buffer` is only `routed_size` wide, so copying b*H bytes
        //    into it would run 402 MB past the end of a symmetric allocation at the hero shape.
        latent::rmsnorm_fwd_out(ws.x_buffer, latent_projected, latent_norm_gain, latent_rstd, latent_norm_eps);
    } else {
        cuda_check(cudaMemcpyAsync(ws.x_buffer.data_ptr(), x.data_ptr(),
                                   static_cast<size_t>(b) * h * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, stream),
                   "stage MoK FFI forward activations");
    }
    cuda_check(cudaMemcpyAsync(ws.router_weight_buffer.data_ptr(), router.data_ptr(),
                               static_cast<size_t>(b) * topk * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream),
               "stage MoK FFI forward router weights");
    utils::all_gather_top_experts::entrypoint_out(
        selected.data_ptr<int>(), reinterpret_cast<int *>(ws.all_gather_multicast_ptr),
        static_cast<int>(b * topk), ws.ep_rank, static_cast<int>(all_gather_chunk_bytes));
    barrier(ws);
    scheduler::schedule_out(ws.all_gather_top_experts_buffer, static_cast<int>(e), ws.ep_rank,
                            schedule_peer_rank, schedule_peer_token_idx, num_tokens,
                            tokens_per_expert, tokens_per_expert_and_peer);
    barrier(ws);

    const at::Tensor x_shared = latent_enabled ? x : at::Tensor();
    auto launch = [&]<int N>() {
        launch_forward_megakernel<N>(ws, ws.x_buffer, w_shared_gate, w_routed_gate, w_shared_up,
            w_routed_up, w_shared_down, w_routed_down,
            schedule_peer_rank, schedule_peer_token_idx, num_tokens, tokens_per_expert,
            static_cast<int>(fwd_num_comm_sms), static_cast<int>(macrobatch), static_cast<int>(minibatch),
            x_routed, gate_shared, gate_routed, up_shared, up_routed, hidden_shared, hidden_routed,
            y_shared, y_routed, x_routed_ready, gate_up_tile_ready, hidden_row_block_ready,
            y_routed_ready, y_routed_done, x_shared);
    };
    switch (ws.ep_size) {
        case 4: launch.template operator()<4>(); break;
        case 8: launch.template operator()<8>(); break;
        case 16: launch.template operator()<16>(); break;
        case 32: launch.template operator()<32>(); break;
        case 64: launch.template operator()<64>(); break;
    }
    barrier(ws);
    if (latent_enabled) {
        // Routed-only reduce at the LATENT width. `fwd_epilogue_out`'s grid comes from `output`,
        // so `output` must be the L-wide combined buffer -- passing the H-wide `y` here would read
        // H - L columns past the end of every combine-buffer row.
        utils::fwd_epilogue_out(latent_combined, ws.combine_buffer, ws.router_weight_buffer,
                                latent_combined, /*add_shared=*/false);
        // Epilogue: y += r @ W_up^T -- gemm_mode::ABt, a (b,L) x b (H,L) -> (b,H), K = L, accumulating
        // in place on top of the shared experts' output the megakernel already wrote into `y`.
        latent::latent_gemm_out(y, latent_combined, latent_up, /*mode=*/0 /*ABt*/, /*accumulate=*/true);
    } else {
        utils::fwd_epilogue_out(y_shared, ws.combine_buffer, ws.router_weight_buffer, y);
    }
}

inline void backward_exec(
    cudaStream_t stream,
    const RegisteredWorkspace &ws,
    // ---- inputs ----
    const at::Tensor &grad_y,            // (b, H)      bf16
    const at::Tensor &x,                 // (b, H)      bf16
    const at::Tensor &router,            // (b, topk)   f32
    const at::Tensor &w_shared_gate,     // (is, H)     bf16
    const at::Tensor &w_shared_up,       // (is, H)     bf16
    const at::Tensor &w_shared_down,     // (H, is)     bf16
    const at::Tensor &w_routed_gate,     // (e, ir, L)  bf16
    const at::Tensor &w_routed_up,       // (e, ir, L)  bf16
    const at::Tensor &w_routed_down,     // (e, L, ir)  bf16
    const at::Tensor &latent_down,       // (L, H)      bf16
    const at::Tensor &latent_norm_gain,  // (L,)        f32
    const at::Tensor &latent_up,         // (H, L)      bf16
    // ---- forward context ----
    const at::Tensor &x_routed,          // (macrobatch, L)     bf16
    const at::Tensor &gate_shared,       // (b, is)             bf16
    const at::Tensor &gate_routed,       // (macrobatch, ir)    bf16
    const at::Tensor &up_shared,         // (b, is)             bf16
    const at::Tensor &up_routed,         // (macrobatch, ir)    bf16
    const at::Tensor &hidden_shared,     // (b, is)             bf16
    const at::Tensor &hidden_routed,     // (macrobatch, ir)    bf16
    const at::Tensor &schedule_peer_rank,      // (capacity,)   s32
    const at::Tensor &schedule_peer_token_idx, // (capacity,)   s32
    const at::Tensor &num_tokens,        // (1,)                s32
    const at::Tensor &tokens_per_expert, // (e,)                s32
    const at::Tensor &latent_projected,  // (b, L)              bf16
    const at::Tensor &latent_rstd,       // (b,)                f32
    const at::Tensor &latent_combined,   // (b, L)              bf16
    // ---- outputs ----
    const at::Tensor &d_x,               // (b, H)      bf16
    const at::Tensor &d_router,          // (b, topk)   f32
    const at::Tensor &d_w_shared_gate,   // (is, H)     bf16
    const at::Tensor &d_w_shared_up,     // (is, H)     bf16
    const at::Tensor &d_w_shared_down,   // (H, is)     bf16
    const at::Tensor &d_w_routed_gate,   // (e, ir, L)  bf16
    const at::Tensor &d_w_routed_up,     // (e, ir, L)  bf16
    const at::Tensor &d_w_routed_down,   // (e, L, ir)  bf16
    const at::Tensor &d_latent_down,     // (L, H)      bf16
    const at::Tensor &d_latent_norm_gain,// (L,)        f32
    const at::Tensor &d_latent_up,       // (H, L)      bf16
    const at::Tensor &scratch,           // (bytes,)    u8
    // ---- attributes ----
    int64_t bwd_num_comm_sms, int64_t macrobatch, int64_t minibatch,
    int64_t latent_size, double latent_norm_eps
) {
    const bool latent_enabled = latent_size != 0;
    const auto bf16 = at::kBFloat16;

    const int64_t b = x.size(0);
    const int64_t h = x.size(1);                 // SHARED width
    const int64_t topk = router.size(1);
    const int64_t is = w_shared_gate.size(0);
    const int64_t e = w_routed_gate.size(0);
    const int64_t ir = w_routed_gate.size(1);
    const int64_t l = w_routed_gate.size(2);     // ROUTED width
    const int64_t capacity = schedule_peer_rank.size(0);
    check_dimensions(b, h, l, is, ir, capacity, macrobatch, minibatch);
    if (latent_enabled && latent_size != l)
        throw std::invalid_argument("latent_size does not match the routed weights' width");
    if (!latent_enabled && l != h)
        throw std::invalid_argument("without a latent projection the routed weights must be hidden-width");
    if (b != ws.num_local_tokens || h != ws.hidden_size || l != ws.routed_size || topk != ws.topk ||
        capacity != ws.schedule_capacity || minibatch != ws.minibatch_size ||
        macrobatch != ws.macrobatch_size || bwd_num_comm_sms != ws.bwd_num_comm_sms)
        throw std::invalid_argument("MoK FFI backward attributes do not match the registered workspace");

    check_tensor(grad_y, {b, h}, bf16, "grad_y");
    check_tensor(x, {b, h}, bf16, "x");
    check_tensor(router, {b, topk}, at::kFloat, "router_weights");
    check_tensor(w_shared_gate, {is, h}, bf16, "shared_gate");
    check_tensor(w_shared_up, {is, h}, bf16, "shared_up");
    check_tensor(w_shared_down, {h, is}, bf16, "shared_down");
    check_tensor(w_routed_gate, {e, ir, l}, bf16, "routed_gate");
    check_tensor(w_routed_up, {e, ir, l}, bf16, "routed_up");
    check_tensor(w_routed_down, {e, l, ir}, bf16, "routed_down");
    check_tensor(x_routed, {macrobatch, l}, bf16, "x_routed");
    check_tensor(gate_shared, {b, is}, bf16, "gate_shared");
    check_tensor(gate_routed, {macrobatch, ir}, bf16, "gate_routed");
    check_tensor(up_shared, {b, is}, bf16, "up_shared");
    check_tensor(up_routed, {macrobatch, ir}, bf16, "up_routed");
    check_tensor(hidden_shared, {b, is}, bf16, "hidden_shared");
    check_tensor(hidden_routed, {macrobatch, ir}, bf16, "hidden_routed");
    check_tensor(schedule_peer_rank, {capacity}, at::kInt, "schedule_peer_rank");
    check_tensor(schedule_peer_token_idx, {capacity}, at::kInt, "schedule_peer_token_idx");
    check_tensor(num_tokens, {1}, at::kInt, "num_tokens");
    check_tensor(tokens_per_expert, {e}, at::kInt, "tokens_per_expert");
    check_tensor(d_x, {b, h}, bf16, "d_x");
    check_tensor(d_router, {b, topk}, at::kFloat, "d_router_weights");
    check_tensor(d_w_shared_gate, {is, h}, bf16, "d_shared_gate");
    check_tensor(d_w_shared_up, {is, h}, bf16, "d_shared_up");
    check_tensor(d_w_shared_down, {h, is}, bf16, "d_shared_down");
    check_tensor(d_w_routed_gate, {e, ir, l}, bf16, "d_routed_gate");
    check_tensor(d_w_routed_up, {e, ir, l}, bf16, "d_routed_up");
    check_tensor(d_w_routed_down, {e, l, ir}, bf16, "d_routed_down");
    if (latent_enabled) {
        check_tensor(latent_down, {l, h}, bf16, "latent_down");
        check_tensor(latent_norm_gain, {l}, at::kFloat, "latent_norm_gain");
        check_tensor(latent_up, {h, l}, bf16, "latent_up");
        check_tensor(latent_projected, {b, l}, bf16, "latent_projected");
        check_tensor(latent_rstd, {b}, at::kFloat, "latent_rstd");
        check_tensor(latent_combined, {b, l}, bf16, "latent_combined");
        check_tensor(d_latent_down, {l, h}, bf16, "d_latent_down");
        check_tensor(d_latent_norm_gain, {l}, at::kFloat, "d_latent_norm_gain");
        check_tensor(d_latent_up, {h, l}, bf16, "d_latent_up");
        if (!(latent_norm_eps > 0.0)) throw std::invalid_argument("latent_norm_eps must be positive");
    } else if (count_defined_latent({&latent_down, &latent_norm_gain, &latent_up, &latent_projected,
                                     &latent_rstd, &latent_combined, &d_latent_down,
                                     &d_latent_norm_gain, &d_latent_up}) != 0) {
        validate_latent_shapes(false, b, h, l, latent_down.sizes(), latent_norm_gain.sizes(),
                               latent_up.sizes(), latent_projected.sizes(), latent_rstd.sizes(),
                               latent_combined.sizes());
        validate_latent_grad_shapes(false, h, l, d_latent_down.sizes(),
                                    d_latent_norm_gain.sizes(), d_latent_up.sizes());
    }
    if (!scratch.defined() || scratch.dim() != 1 || scratch.scalar_type() != at::kByte)
        throw std::invalid_argument("scratch must be a 1D uint8 buffer");

    c10::cuda::CUDAGuard device_guard(ws.device_ordinal);
    c10::cuda::CUDAStreamGuard stream_guard(
        c10::cuda::getStreamFromExternal(stream, ws.device_ordinal));

    const size_t scratch_bytes = static_cast<size_t>(scratch.numel());
    const size_t required = static_cast<size_t>(backward_scratch_bytes_v2(
        b, h, latent_enabled ? l : 0, topk, e, ir, is, ws.ep_size, macrobatch, minibatch, capacity));
    if (scratch_bytes < required) throw std::invalid_argument("MoK FFI backward scratch output is too small");
    ScratchViews scratch_views(scratch.data_ptr(), scratch_bytes, ws.device_ordinal);
    const int64_t global_minibatches = (capacity + minibatch - 1) / minibatch;
    const int64_t macrobatches = (capacity + macrobatch - 1) / macrobatch;
    const int64_t shared_rows = b / 256;
    const int64_t routed_rows = capacity / 256;
    // Keep all nine readiness regions in one prefix, identical in both branches.
    auto d_y_routed_ready = scratch_views.take({global_minibatches}, at::kInt);
    auto d_hidden_ready = scratch_views.take(
        {shared_rows * (is / 256) + routed_rows * (ir / 256)}, at::kInt);
    auto d_gate_up_ready = scratch_views.take({shared_rows + routed_rows}, at::kInt);
    auto d_x_routed_ready = scratch_views.take({global_minibatches}, at::kInt);
    auto replayed_x_routed_ready = scratch_views.take({global_minibatches}, at::kInt);
    auto replayed_gate_up_ready = scratch_views.take({routed_rows * (ir / 256)}, at::kInt);
    auto replayed_hidden_ready = scratch_views.take({routed_rows}, at::kInt);
    auto routed_buffers_done = scratch_views.take({macrobatches}, at::kInt);
    auto router_weights_ready = scratch_views.take({macrobatches}, at::kInt);
    scratch_views.zero_allocated(stream);
    // Payload views are fully produced before consumption. This list and its branch must mirror
    // `backward_scratch_bytes_v2`'s payload exactly, in order.
    auto staged_router = scratch_views.take({macrobatch}, at::kFloat);
    auto d_router_partials = scratch_views.take({macrobatch, ir / 128}, at::kFloat);
    auto d_y_routed = scratch_views.take({macrobatch, l}, bf16);
    auto d_hidden_shared = scratch_views.take({b, is}, bf16);
    auto d_hidden_routed = scratch_views.take({macrobatch, ir}, bf16);
    auto d_gate_shared = scratch_views.take({b, is}, bf16);
    auto d_gate_routed = scratch_views.take({macrobatch, ir}, bf16);
    auto d_up_shared = scratch_views.take({b, is}, bf16);
    auto d_up_routed = scratch_views.take({macrobatch, ir}, bf16);
    auto d_x_routed = scratch_views.take({macrobatch, l}, bf16);
    at::Tensor d_x_shared, d_projected, rstd_recompute, norm_partials;
    if (latent_enabled) {
        // The `d_x` result buffer IS the megakernel's `d_x_shared`; the down-projection's dgrad then
        // accumulates on top of it. Zeroing it here would silently drop the shared experts.
        d_x_shared = d_x;
        d_projected = scratch_views.take({b, l}, bf16);
        rstd_recompute = scratch_views.take({b}, at::kFloat);
        norm_partials = scratch_views.take(
            {std::min<int64_t>(b, latent::RMSNORM_BWD_MAX_BLOCKS), l}, at::kFloat);
    } else {
        d_x_shared = scratch_views.take({b, h}, bf16);
    }

    if (latent_enabled) {
        // d_r = d_y @ W_up -- gemm_mode::AB, a (b,H) x b (H,L) -> (b,L), K = H, written straight
        // into the L-wide symmetric buffer. As in forward, no staging memcpy exists here: copying
        // b*H bytes into a routed-width symmetric buffer is an out-of-bounds device write.
        latent::latent_gemm_out(ws.d_y_buffer, grad_y, latent_up, /*mode=*/1 /*AB*/, /*accumulate=*/false);
        // The megakernel replays the routed forward, so `x_buffer` has to hold the projected tokens
        // again. `rstd_recompute` is written and never read.
        latent::rmsnorm_fwd_out(ws.x_buffer, latent_projected, latent_norm_gain, rstd_recompute,
                                latent_norm_eps);
    } else {
        cuda_check(cudaMemcpyAsync(ws.d_y_buffer.data_ptr(), grad_y.data_ptr(),
                                   static_cast<size_t>(b) * h * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, stream),
                   "stage MoK FFI output gradients");
        cuda_check(cudaMemcpyAsync(ws.x_buffer.data_ptr(), x.data_ptr(),
                                   static_cast<size_t>(b) * h * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, stream),
                   "stage MoK FFI backward activations");
    }
    cuda_check(cudaMemcpyAsync(ws.router_weight_buffer.data_ptr(), router.data_ptr(),
                               static_cast<size_t>(b) * topk * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream),
               "stage MoK FFI backward router weights");
    barrier(ws);

    const at::Tensor x_shared = latent_enabled ? x : at::Tensor();
    const at::Tensor d_y_shared = latent_enabled ? grad_y : at::Tensor();
    auto launch = [&]<int N>() {
        launch_backward_megakernel<N>(ws, w_shared_gate, w_routed_gate, w_shared_up, w_routed_up,
            w_shared_down, w_routed_down,
            x_routed, gate_shared, gate_routed, up_shared, up_routed, hidden_shared,
            hidden_routed, ws.x_buffer, schedule_peer_rank, schedule_peer_token_idx,
            num_tokens, tokens_per_expert, static_cast<int>(bwd_num_comm_sms),
            static_cast<int>(macrobatch), static_cast<int>(minibatch),
            staged_router, d_router_partials, d_y_routed, d_hidden_shared, d_hidden_routed,
            d_gate_shared, d_gate_routed, d_up_shared, d_up_routed, d_x_shared, d_x_routed,
            d_w_shared_gate, d_w_routed_gate, d_w_shared_up, d_w_routed_up, d_w_shared_down,
            d_w_routed_down, d_y_routed_ready, d_hidden_ready,
            d_gate_up_ready, d_x_routed_ready, replayed_x_routed_ready,
            replayed_gate_up_ready, replayed_hidden_ready, routed_buffers_done, router_weights_ready,
            x_shared, d_y_shared);
    };
    switch (ws.ep_size) {
        case 4: launch.template operator()<4>(); break;
        case 8: launch.template operator()<8>(); break;
        case 16: launch.template operator()<16>(); break;
        case 32: launch.template operator()<32>(); break;
        case 64: launch.template operator()<64>(); break;
    }
    barrier(ws);
    cuda_check(cudaMemcpyAsync(d_router.data_ptr(), ws.d_router_weight_buffer.data_ptr(),
                               static_cast<size_t>(b) * topk * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream),
               "return MoK FFI router gradients");
    if (latent_enabled) {
        // `bwd_epilogue_out` is latent-OFF only: it derives its column blocks from `d_x_shared`,
        // which is H-wide, and then TMA-loads the L-wide `d_x_routed_buffer` at those blocks. The
        // norm backward below replaces it and fuses the top-k reduce in.
        latent::rmsnorm_bwd_out(d_projected, d_latent_norm_gain, norm_partials,
                                ws.d_x_routed_buffer, latent_projected, latent_rstd,
                                latent_norm_gain, ws.topk);
        // d_W_down = d_p^T @ x -- gemm_mode::AtB, a (b,L) x b (b,H) -> (L,H), K = b.
        latent::latent_gemm_out(d_latent_down, d_projected, x, /*mode=*/2 /*AtB*/, /*accumulate=*/false);
        // d_W_up = d_y^T @ r -- gemm_mode::AtB, a (b,H) x b (b,L) -> (H,L), K = b.
        latent::latent_gemm_out(d_latent_up, grad_y, latent_combined, /*mode=*/2 /*AtB*/, /*accumulate=*/false);
        // d_x += d_p @ W_down -- gemm_mode::AB, a (b,L) x b (L,H) -> (b,H), K = L, accumulating on
        // the shared-expert dgrad the megakernel already wrote into `d_x`.
        latent::latent_gemm_out(d_x, d_projected, latent_down, /*mode=*/1 /*AB*/, /*accumulate=*/true);
    } else {
        utils::bwd_epilogue_out(d_x_shared, ws.d_x_routed_buffer, d_x);
    }
}

// ============================================================================
// XLA FFI handlers
//
// These unwrap buffers and check shapes; `forward_exec` / `backward_exec` above do the work. The
// bind order below is Ctx -> all Args -> all Rets -> all Attrs, and the parameter lists match it.
// Buffers stay unranked (`ffi::Buffer<T>`), with ranks checked by `validate_rank`.
// ============================================================================

inline ffi::Error forward(
    cudaStream_t stream,
    // ---------------- Args (12) ----------------
    ffi::Buffer<ffi::BF16> x_buffer,                 // A0  (b, H)
    ffi::Buffer<ffi::S32>  selected_buffer,          // A1  (b, topk)
    ffi::Buffer<ffi::F32>  router_buffer,            // A2  (b, topk)
    ffi::Buffer<ffi::BF16> shared_gate_buffer,       // A3  (is, H)
    ffi::Buffer<ffi::BF16> shared_up_buffer,         // A4  (is, H)
    ffi::Buffer<ffi::BF16> shared_down_buffer,       // A5  (H, is)
    ffi::Buffer<ffi::BF16> routed_gate_buffer,       // A6  (e, ir, L)
    ffi::Buffer<ffi::BF16> routed_up_buffer,         // A7  (e, ir, L)
    ffi::Buffer<ffi::BF16> routed_down_buffer,       // A8  (e, L, ir)
    ffi::Buffer<ffi::BF16> latent_down_buffer,       // A9  (L, H)   [(0, H) when disabled]
    ffi::Buffer<ffi::F32>  latent_norm_gain_buffer,  // A10 (L,)     [(0,)   when disabled]
    ffi::Buffer<ffi::BF16> latent_up_buffer,         // A11 (H, L)   [(H, 0) when disabled]
    // ---------------- Rets (16) ----------------
    ffi::ResultBuffer<ffi::BF16> y_buffer,                       // R0  (b, H)
    ffi::ResultBuffer<ffi::BF16> x_routed_buffer,                // R1  (macrobatch, L)
    ffi::ResultBuffer<ffi::BF16> gate_shared_buffer,             // R2  (b, is)
    ffi::ResultBuffer<ffi::BF16> gate_routed_buffer,             // R3  (macrobatch, ir)
    ffi::ResultBuffer<ffi::BF16> up_shared_buffer,               // R4  (b, is)
    ffi::ResultBuffer<ffi::BF16> up_routed_buffer,               // R5  (macrobatch, ir)
    ffi::ResultBuffer<ffi::BF16> hidden_shared_buffer,           // R6  (b, is)
    ffi::ResultBuffer<ffi::BF16> hidden_routed_buffer,           // R7  (macrobatch, ir)
    ffi::ResultBuffer<ffi::S32>  schedule_peer_rank_buffer,      // R8  (capacity,)
    ffi::ResultBuffer<ffi::S32>  schedule_peer_token_idx_buffer, // R9  (capacity,)
    ffi::ResultBuffer<ffi::S32>  num_tokens_buffer,              // R10 (1,)
    ffi::ResultBuffer<ffi::S32>  tokens_per_expert_buffer,       // R11 (e,)
    ffi::ResultBuffer<ffi::BF16> latent_projected_buffer,        // R12 (b, L)  [(b, 0) when disabled]
    ffi::ResultBuffer<ffi::F32>  latent_rstd_buffer,             // R13 (b,)    [(0,)   when disabled]
    ffi::ResultBuffer<ffi::BF16> latent_combined_buffer,         // R14 (b, L)  [(b, 0) when disabled]
    ffi::ResultBuffer<ffi::U8>   scratch_buffer,                 // R15 (bytes,)
    // ---------------- Attrs (9) ----------------
    int64_t workspace_id, int64_t fwd_num_comm_sms, int64_t bwd_num_comm_sms,
    int64_t minibatch, int64_t macrobatch, float schedule_capacity_multiplier,
    int64_t all_gather_chunk_bytes, int64_t latent_size, float latent_norm_eps
) {
    (void)bwd_num_comm_sms; (void)schedule_capacity_multiplier;
    try {
        auto ws = lookup_workspace(workspace_id);
        validate_rank(x_buffer.dimensions(), 2, "x");
        validate_rank(selected_buffer.dimensions(), 2, "selected");
        validate_rank(shared_gate_buffer.dimensions(), 2, "shared_gate");
        validate_rank(routed_gate_buffer.dimensions(), 3, "routed_gate");
        validate_rank(schedule_peer_rank_buffer->dimensions(), 1, "schedule_peer_rank");
        validate_rank(scratch_buffer->dimensions(), 1, "scratch");
        const int64_t b = x_buffer.dimensions()[0];
        const int64_t h = x_buffer.dimensions()[1];              // SHARED width
        const int64_t topk = selected_buffer.dimensions()[1];
        const int64_t is = shared_gate_buffer.dimensions()[0];
        const int64_t e = routed_gate_buffer.dimensions()[0];
        const int64_t ir = routed_gate_buffer.dimensions()[1];
        const int64_t capacity = schedule_peer_rank_buffer->dimensions()[0];
        // The routed width comes from the attribute, never from a buffer: 0 means the routed path
        // runs at the hidden width and the latent operands are zero-length.
        const int64_t l = latent_size != 0 ? latent_size : h;
        validate_shape(selected_buffer.dimensions(), {b, topk}, "selected");
        validate_shape(router_buffer.dimensions(), {b, topk}, "router_weights");
        validate_shape(shared_gate_buffer.dimensions(), {is, h}, "shared_gate");
        validate_shape(shared_up_buffer.dimensions(), {is, h}, "shared_up");
        validate_shape(shared_down_buffer.dimensions(), {h, is}, "shared_down");
        validate_shape(routed_gate_buffer.dimensions(), {e, ir, l}, "routed_gate");
        validate_shape(routed_up_buffer.dimensions(), {e, ir, l}, "routed_up");
        validate_shape(routed_down_buffer.dimensions(), {e, l, ir}, "routed_down");
        validate_shape(y_buffer->dimensions(), {b, h}, "y");
        validate_shape(x_routed_buffer->dimensions(), {macrobatch, l}, "x_routed");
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
        validate_latent_shapes(
            latent_size != 0, b, h, l,
            latent_down_buffer.dimensions(), latent_norm_gain_buffer.dimensions(),
            latent_up_buffer.dimensions(), latent_projected_buffer->dimensions(),
            latent_rstd_buffer->dimensions(), latent_combined_buffer->dimensions());

        c10::cuda::CUDAGuard device_guard(ws->device_ordinal);
        const auto bf16 = at::kBFloat16;
        const int device = ws->device_ordinal;
        auto x = tensor_view(x_buffer.untyped_data(), {b, h}, bf16, device);
        auto selected = tensor_view(selected_buffer.untyped_data(), {b, topk}, at::kInt, device);
        auto router = tensor_view(router_buffer.untyped_data(), {b, topk}, at::kFloat, device);
        auto wsg = tensor_view(shared_gate_buffer.untyped_data(), {is, h}, bf16, device);
        auto wsu = tensor_view(shared_up_buffer.untyped_data(), {is, h}, bf16, device);
        auto wsd = tensor_view(shared_down_buffer.untyped_data(), {h, is}, bf16, device);
        auto wrg = tensor_view(routed_gate_buffer.untyped_data(), {e, ir, l}, bf16, device);
        auto wru = tensor_view(routed_up_buffer.untyped_data(), {e, ir, l}, bf16, device);
        auto wrd = tensor_view(routed_down_buffer.untyped_data(), {e, l, ir}, bf16, device);
        auto y = tensor_view(y_buffer->untyped_data(), {b, h}, bf16, device);
        auto x_routed = tensor_view(x_routed_buffer->untyped_data(), {macrobatch, l}, bf16, device);
        auto gate_shared = tensor_view(gate_shared_buffer->untyped_data(), {b, is}, bf16, device);
        auto gate_routed = tensor_view(gate_routed_buffer->untyped_data(), {macrobatch, ir}, bf16, device);
        auto up_shared = tensor_view(up_shared_buffer->untyped_data(), {b, is}, bf16, device);
        auto up_routed = tensor_view(up_routed_buffer->untyped_data(), {macrobatch, ir}, bf16, device);
        auto hidden_shared = tensor_view(hidden_shared_buffer->untyped_data(), {b, is}, bf16, device);
        auto hidden_routed = tensor_view(hidden_routed_buffer->untyped_data(), {macrobatch, ir}, bf16, device);
        auto schedule_peer_rank = tensor_view(schedule_peer_rank_buffer->untyped_data(), {capacity}, at::kInt, device);
        auto schedule_peer_token_idx = tensor_view(schedule_peer_token_idx_buffer->untyped_data(), {capacity}, at::kInt, device);
        auto num_tokens = tensor_view(num_tokens_buffer->untyped_data(), {1}, at::kInt, device);
        auto tokens_per_expert = tensor_view(tokens_per_expert_buffer->untyped_data(), {e}, at::kInt, device);
        auto scratch = tensor_view(scratch_buffer->untyped_data(),
                                   {scratch_buffer->dimensions()[0]}, at::kByte, device);
        // Zero-length latent buffers are never dereferenced; they stay undefined tensors.
        at::Tensor latent_down, latent_norm_gain, latent_up, latent_projected, latent_rstd, latent_combined;
        if (latent_size != 0) {
            latent_down = tensor_view(latent_down_buffer.untyped_data(), {l, h}, bf16, device);
            latent_norm_gain = tensor_view(latent_norm_gain_buffer.untyped_data(), {l}, at::kFloat, device);
            latent_up = tensor_view(latent_up_buffer.untyped_data(), {h, l}, bf16, device);
            latent_projected = tensor_view(latent_projected_buffer->untyped_data(), {b, l}, bf16, device);
            latent_rstd = tensor_view(latent_rstd_buffer->untyped_data(), {b}, at::kFloat, device);
            latent_combined = tensor_view(latent_combined_buffer->untyped_data(), {b, l}, bf16, device);
        }

        forward_exec(stream, *ws, x, selected, router, wsg, wsu, wsd, wrg, wru, wrd,
                     latent_down, latent_norm_gain, latent_up,
                     y, x_routed, gate_shared, gate_routed, up_shared, up_routed,
                     hidden_shared, hidden_routed, schedule_peer_rank, schedule_peer_token_idx,
                     num_tokens, tokens_per_expert,
                     latent_projected, latent_rstd, latent_combined, scratch,
                     fwd_num_comm_sms, macrobatch, minibatch, all_gather_chunk_bytes,
                     latent_size, static_cast<double>(latent_norm_eps));
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(error));
        return ffi::Error::Success();
    } catch (const std::exception &error) {
        return ffi::Error::InvalidArgument(error.what());
    }
}

inline ffi::Error backward(
    cudaStream_t stream,
    // ---------------- Args (26) ----------------
    ffi::Buffer<ffi::BF16> grad_y_buffer,            // A0  (b, H)
    ffi::Buffer<ffi::BF16> x_buffer,                 // A1  (b, H)
    ffi::Buffer<ffi::F32>  router_buffer,            // A2  (b, topk)
    ffi::Buffer<ffi::BF16> shared_gate_buffer,       // A3  (is, H)
    ffi::Buffer<ffi::BF16> shared_up_buffer,         // A4  (is, H)
    ffi::Buffer<ffi::BF16> shared_down_buffer,       // A5  (H, is)
    ffi::Buffer<ffi::BF16> routed_gate_buffer,       // A6  (e, ir, L)
    ffi::Buffer<ffi::BF16> routed_up_buffer,         // A7  (e, ir, L)
    ffi::Buffer<ffi::BF16> routed_down_buffer,       // A8  (e, L, ir)
    ffi::Buffer<ffi::BF16> latent_down_buffer,       // A9  (L, H)   [(0, H) when disabled]
    ffi::Buffer<ffi::F32>  latent_norm_gain_buffer,  // A10 (L,)     [(0,)   when disabled]
    ffi::Buffer<ffi::BF16> latent_up_buffer,         // A11 (H, L)   [(H, 0) when disabled]
    ffi::Buffer<ffi::BF16> x_routed_buffer,          // A12 (macrobatch, L)   <- fwd R1
    ffi::Buffer<ffi::BF16> gate_shared_buffer,       // A13 (b, is)           <- fwd R2
    ffi::Buffer<ffi::BF16> gate_routed_buffer,       // A14 (macrobatch, ir)  <- fwd R3
    ffi::Buffer<ffi::BF16> up_shared_buffer,         // A15 (b, is)           <- fwd R4
    ffi::Buffer<ffi::BF16> up_routed_buffer,         // A16 (macrobatch, ir)  <- fwd R5
    ffi::Buffer<ffi::BF16> hidden_shared_buffer,     // A17 (b, is)           <- fwd R6
    ffi::Buffer<ffi::BF16> hidden_routed_buffer,     // A18 (macrobatch, ir)  <- fwd R7
    ffi::Buffer<ffi::S32>  schedule_peer_rank_buffer,      // A19 (capacity,) <- fwd R8
    ffi::Buffer<ffi::S32>  schedule_peer_token_idx_buffer, // A20 (capacity,) <- fwd R9
    ffi::Buffer<ffi::S32>  num_tokens_buffer,        // A21 (1,)              <- fwd R10
    ffi::Buffer<ffi::S32>  tokens_per_expert_buffer, // A22 (e,)              <- fwd R11
    ffi::Buffer<ffi::BF16> latent_projected_buffer,  // A23 (b, L)            <- fwd R12
    ffi::Buffer<ffi::F32>  latent_rstd_buffer,       // A24 (b,)              <- fwd R13
    ffi::Buffer<ffi::BF16> latent_combined_buffer,   // A25 (b, L)            <- fwd R14
    // ---------------- Rets (12) ----------------
    ffi::ResultBuffer<ffi::BF16> d_x_buffer,                // R0  (b, H)
    ffi::ResultBuffer<ffi::F32>  d_router_buffer,           // R1  (b, topk)
    ffi::ResultBuffer<ffi::BF16> d_shared_gate_buffer,      // R2  (is, H)
    ffi::ResultBuffer<ffi::BF16> d_shared_up_buffer,        // R3  (is, H)
    ffi::ResultBuffer<ffi::BF16> d_shared_down_buffer,      // R4  (H, is)
    ffi::ResultBuffer<ffi::BF16> d_routed_gate_buffer,      // R5  (e, ir, L)
    ffi::ResultBuffer<ffi::BF16> d_routed_up_buffer,        // R6  (e, ir, L)
    ffi::ResultBuffer<ffi::BF16> d_routed_down_buffer,      // R7  (e, L, ir)
    ffi::ResultBuffer<ffi::BF16> d_latent_down_buffer,      // R8  (L, H)  [(0, H) when disabled]
    ffi::ResultBuffer<ffi::F32>  d_latent_norm_gain_buffer, // R9  (L,)    [(0,)   when disabled]
    ffi::ResultBuffer<ffi::BF16> d_latent_up_buffer,        // R10 (H, L)  [(H, 0) when disabled]
    ffi::ResultBuffer<ffi::U8>   scratch_buffer,            // R11 (bytes,)
    // ---------------- Attrs (9) ----------------
    int64_t workspace_id, int64_t fwd_num_comm_sms, int64_t bwd_num_comm_sms,
    int64_t minibatch, int64_t macrobatch, float schedule_capacity_multiplier,
    int64_t all_gather_chunk_bytes, int64_t latent_size, float latent_norm_eps
) {
    (void)fwd_num_comm_sms; (void)schedule_capacity_multiplier; (void)all_gather_chunk_bytes;
    try {
        auto ws = lookup_workspace(workspace_id);
        validate_rank(x_buffer.dimensions(), 2, "x");
        validate_rank(router_buffer.dimensions(), 2, "router_weights");
        validate_rank(shared_gate_buffer.dimensions(), 2, "shared_gate");
        validate_rank(routed_gate_buffer.dimensions(), 3, "routed_gate");
        validate_rank(schedule_peer_rank_buffer.dimensions(), 1, "schedule_peer_rank");
        validate_rank(scratch_buffer->dimensions(), 1, "scratch");
        const int64_t b = x_buffer.dimensions()[0];
        const int64_t h = x_buffer.dimensions()[1];              // SHARED width
        const int64_t topk = router_buffer.dimensions()[1];
        const int64_t is = shared_gate_buffer.dimensions()[0];
        const int64_t e = routed_gate_buffer.dimensions()[0];
        const int64_t ir = routed_gate_buffer.dimensions()[1];
        const int64_t capacity = schedule_peer_rank_buffer.dimensions()[0];
        const int64_t l = latent_size != 0 ? latent_size : h;    // ROUTED width
        validate_shape(grad_y_buffer.dimensions(), {b, h}, "grad_y");
        validate_shape(router_buffer.dimensions(), {b, topk}, "router_weights");
        validate_shape(shared_gate_buffer.dimensions(), {is, h}, "shared_gate");
        validate_shape(shared_up_buffer.dimensions(), {is, h}, "shared_up");
        validate_shape(shared_down_buffer.dimensions(), {h, is}, "shared_down");
        validate_shape(routed_gate_buffer.dimensions(), {e, ir, l}, "routed_gate");
        validate_shape(routed_up_buffer.dimensions(), {e, ir, l}, "routed_up");
        validate_shape(routed_down_buffer.dimensions(), {e, l, ir}, "routed_down");
        validate_shape(x_routed_buffer.dimensions(), {macrobatch, l}, "x_routed");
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
        validate_shape(d_routed_gate_buffer->dimensions(), {e, ir, l}, "d_routed_gate");
        validate_shape(d_routed_up_buffer->dimensions(), {e, ir, l}, "d_routed_up");
        validate_shape(d_routed_down_buffer->dimensions(), {e, l, ir}, "d_routed_down");
        validate_latent_shapes(
            latent_size != 0, b, h, l,
            latent_down_buffer.dimensions(), latent_norm_gain_buffer.dimensions(),
            latent_up_buffer.dimensions(), latent_projected_buffer.dimensions(),
            latent_rstd_buffer.dimensions(), latent_combined_buffer.dimensions());
        validate_latent_grad_shapes(
            latent_size != 0, h, l,
            d_latent_down_buffer->dimensions(), d_latent_norm_gain_buffer->dimensions(),
            d_latent_up_buffer->dimensions());

        c10::cuda::CUDAGuard device_guard(ws->device_ordinal);
        const auto bf16 = at::kBFloat16;
        const int device = ws->device_ordinal;
        auto grad_y = tensor_view(grad_y_buffer.untyped_data(), {b, h}, bf16, device);
        auto x = tensor_view(x_buffer.untyped_data(), {b, h}, bf16, device);
        auto router = tensor_view(router_buffer.untyped_data(), {b, topk}, at::kFloat, device);
        auto wsg = tensor_view(shared_gate_buffer.untyped_data(), {is, h}, bf16, device);
        auto wsu = tensor_view(shared_up_buffer.untyped_data(), {is, h}, bf16, device);
        auto wsd = tensor_view(shared_down_buffer.untyped_data(), {h, is}, bf16, device);
        auto wrg = tensor_view(routed_gate_buffer.untyped_data(), {e, ir, l}, bf16, device);
        auto wru = tensor_view(routed_up_buffer.untyped_data(), {e, ir, l}, bf16, device);
        auto wrd = tensor_view(routed_down_buffer.untyped_data(), {e, l, ir}, bf16, device);
        auto x_routed = tensor_view(x_routed_buffer.untyped_data(), {macrobatch, l}, bf16, device);
        auto gate_shared = tensor_view(gate_shared_buffer.untyped_data(), {b, is}, bf16, device);
        auto gate_routed = tensor_view(gate_routed_buffer.untyped_data(), {macrobatch, ir}, bf16, device);
        auto up_shared = tensor_view(up_shared_buffer.untyped_data(), {b, is}, bf16, device);
        auto up_routed = tensor_view(up_routed_buffer.untyped_data(), {macrobatch, ir}, bf16, device);
        auto hidden_shared = tensor_view(hidden_shared_buffer.untyped_data(), {b, is}, bf16, device);
        auto hidden_routed = tensor_view(hidden_routed_buffer.untyped_data(), {macrobatch, ir}, bf16, device);
        auto schedule_peer_rank = tensor_view(schedule_peer_rank_buffer.untyped_data(), {capacity}, at::kInt, device);
        auto schedule_peer_token_idx = tensor_view(schedule_peer_token_idx_buffer.untyped_data(), {capacity}, at::kInt, device);
        auto num_tokens = tensor_view(num_tokens_buffer.untyped_data(), {1}, at::kInt, device);
        auto tokens_per_expert = tensor_view(tokens_per_expert_buffer.untyped_data(), {e}, at::kInt, device);
        auto d_x = tensor_view(d_x_buffer->untyped_data(), {b, h}, bf16, device);
        auto d_router = tensor_view(d_router_buffer->untyped_data(), {b, topk}, at::kFloat, device);
        auto dwsg = tensor_view(d_shared_gate_buffer->untyped_data(), {is, h}, bf16, device);
        auto dwsu = tensor_view(d_shared_up_buffer->untyped_data(), {is, h}, bf16, device);
        auto dwsd = tensor_view(d_shared_down_buffer->untyped_data(), {h, is}, bf16, device);
        auto dwrg = tensor_view(d_routed_gate_buffer->untyped_data(), {e, ir, l}, bf16, device);
        auto dwru = tensor_view(d_routed_up_buffer->untyped_data(), {e, ir, l}, bf16, device);
        auto dwrd = tensor_view(d_routed_down_buffer->untyped_data(), {e, l, ir}, bf16, device);
        auto scratch = tensor_view(scratch_buffer->untyped_data(),
                                   {scratch_buffer->dimensions()[0]}, at::kByte, device);
        at::Tensor latent_down, latent_norm_gain, latent_up, latent_projected, latent_rstd,
                   latent_combined, d_latent_down, d_latent_norm_gain, d_latent_up;
        if (latent_size != 0) {
            latent_down = tensor_view(latent_down_buffer.untyped_data(), {l, h}, bf16, device);
            latent_norm_gain = tensor_view(latent_norm_gain_buffer.untyped_data(), {l}, at::kFloat, device);
            latent_up = tensor_view(latent_up_buffer.untyped_data(), {h, l}, bf16, device);
            latent_projected = tensor_view(latent_projected_buffer.untyped_data(), {b, l}, bf16, device);
            latent_rstd = tensor_view(latent_rstd_buffer.untyped_data(), {b}, at::kFloat, device);
            latent_combined = tensor_view(latent_combined_buffer.untyped_data(), {b, l}, bf16, device);
            d_latent_down = tensor_view(d_latent_down_buffer->untyped_data(), {l, h}, bf16, device);
            d_latent_norm_gain = tensor_view(d_latent_norm_gain_buffer->untyped_data(), {l}, at::kFloat, device);
            d_latent_up = tensor_view(d_latent_up_buffer->untyped_data(), {h, l}, bf16, device);
        }

        backward_exec(stream, *ws, grad_y, x, router, wsg, wsu, wsd, wrg, wru, wrd,
                      latent_down, latent_norm_gain, latent_up,
                      x_routed, gate_shared, gate_routed, up_shared, up_routed,
                      hidden_shared, hidden_routed, schedule_peer_rank, schedule_peer_token_idx,
                      num_tokens, tokens_per_expert,
                      latent_projected, latent_rstd, latent_combined,
                      d_x, d_router, dwsg, dwsu, dwsd, dwrg, dwru, dwrd,
                      d_latent_down, d_latent_norm_gain, d_latent_up, scratch,
                      bwd_num_comm_sms, macrobatch, minibatch,
                      latent_size, static_cast<double>(latent_norm_eps));
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(error));
        return ffi::Error::Success();
    } catch (const std::exception &error) {
        return ffi::Error::InvalidArgument(error.what());
    }
}

// ============================================================================
// Test entry points
//
// The distributed suite drives `forward_exec` / `backward_exec` through these, on the current torch
// stream, so that H != L is exercised by pytest rather than only by XLA. They are bound positionally
// (no pybind argument annotations), which is why the operand order here is the ABI's.
// ============================================================================

inline void forward_exec_current_stream(
    int64_t workspace_id,
    const at::Tensor &x, const at::Tensor &selected, const at::Tensor &router,
    const at::Tensor &w_shared_gate, const at::Tensor &w_shared_up, const at::Tensor &w_shared_down,
    const at::Tensor &w_routed_gate, const at::Tensor &w_routed_up, const at::Tensor &w_routed_down,
    const at::Tensor &latent_down, const at::Tensor &latent_norm_gain, const at::Tensor &latent_up,
    const at::Tensor &y, const at::Tensor &x_routed,
    const at::Tensor &gate_shared, const at::Tensor &gate_routed,
    const at::Tensor &up_shared, const at::Tensor &up_routed,
    const at::Tensor &hidden_shared, const at::Tensor &hidden_routed,
    const at::Tensor &schedule_peer_rank, const at::Tensor &schedule_peer_token_idx,
    const at::Tensor &num_tokens, const at::Tensor &tokens_per_expert,
    const at::Tensor &latent_projected, const at::Tensor &latent_rstd,
    const at::Tensor &latent_combined, const at::Tensor &scratch,
    int64_t fwd_num_comm_sms, int64_t macrobatch, int64_t minibatch,
    int64_t all_gather_chunk_bytes, int64_t latent_size, double latent_norm_eps
) {
    auto ws = lookup_workspace(workspace_id);
    forward_exec(c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(ws->device_ordinal)).stream(), *ws,
                 x, selected, router, w_shared_gate, w_shared_up, w_shared_down,
                 w_routed_gate, w_routed_up, w_routed_down,
                 latent_down, latent_norm_gain, latent_up,
                 y, x_routed, gate_shared, gate_routed, up_shared, up_routed,
                 hidden_shared, hidden_routed, schedule_peer_rank, schedule_peer_token_idx,
                 num_tokens, tokens_per_expert, latent_projected, latent_rstd, latent_combined,
                 scratch, fwd_num_comm_sms, macrobatch, minibatch, all_gather_chunk_bytes,
                 latent_size, latent_norm_eps);
}

inline void backward_exec_current_stream(
    int64_t workspace_id,
    const at::Tensor &grad_y, const at::Tensor &x, const at::Tensor &router,
    const at::Tensor &w_shared_gate, const at::Tensor &w_shared_up, const at::Tensor &w_shared_down,
    const at::Tensor &w_routed_gate, const at::Tensor &w_routed_up, const at::Tensor &w_routed_down,
    const at::Tensor &latent_down, const at::Tensor &latent_norm_gain, const at::Tensor &latent_up,
    const at::Tensor &x_routed, const at::Tensor &gate_shared, const at::Tensor &gate_routed,
    const at::Tensor &up_shared, const at::Tensor &up_routed,
    const at::Tensor &hidden_shared, const at::Tensor &hidden_routed,
    const at::Tensor &schedule_peer_rank, const at::Tensor &schedule_peer_token_idx,
    const at::Tensor &num_tokens, const at::Tensor &tokens_per_expert,
    const at::Tensor &latent_projected, const at::Tensor &latent_rstd,
    const at::Tensor &latent_combined,
    const at::Tensor &d_x, const at::Tensor &d_router,
    const at::Tensor &d_w_shared_gate, const at::Tensor &d_w_shared_up, const at::Tensor &d_w_shared_down,
    const at::Tensor &d_w_routed_gate, const at::Tensor &d_w_routed_up, const at::Tensor &d_w_routed_down,
    const at::Tensor &d_latent_down, const at::Tensor &d_latent_norm_gain, const at::Tensor &d_latent_up,
    const at::Tensor &scratch,
    int64_t bwd_num_comm_sms, int64_t macrobatch, int64_t minibatch,
    int64_t latent_size, double latent_norm_eps
) {
    auto ws = lookup_workspace(workspace_id);
    backward_exec(c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(ws->device_ordinal)).stream(), *ws,
                  grad_y, x, router, w_shared_gate, w_shared_up, w_shared_down,
                  w_routed_gate, w_routed_up, w_routed_down,
                  latent_down, latent_norm_gain, latent_up,
                  x_routed, gate_shared, gate_routed, up_shared, up_routed,
                  hidden_shared, hidden_routed, schedule_peer_rank, schedule_peer_token_idx,
                  num_tokens, tokens_per_expert, latent_projected, latent_rstd, latent_combined,
                  d_x, d_router, d_w_shared_gate, d_w_shared_up, d_w_shared_down,
                  d_w_routed_gate, d_w_routed_up, d_w_routed_down,
                  d_latent_down, d_latent_norm_gain, d_latent_up, scratch,
                  bwd_num_comm_sms, macrobatch, minibatch, latent_size, latent_norm_eps);
}

} // namespace levanter_mok_ffi

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    levanter_mok_bf16_forward, levanter_mok_ffi::forward,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        // Args (12)
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::S32>>()
        .Arg<xla::ffi::Buffer<xla::ffi::F32>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::F32>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        // Rets (16)
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::S32>>().Ret<xla::ffi::Buffer<xla::ffi::S32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::S32>>().Ret<xla::ffi::Buffer<xla::ffi::S32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::F32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::U8>>()
        // Attrs (9)
        .Attr<int64_t>("workspace_id").Attr<int64_t>("fwd_num_comm_sms")
        .Attr<int64_t>("bwd_num_comm_sms").Attr<int64_t>("minibatch_size")
        .Attr<int64_t>("macrobatch_size").Attr<float>("schedule_capacity_multiplier")
        .Attr<int64_t>("all_gather_top_experts_chunk_bytes")
        .Attr<int64_t>("latent_size").Attr<float>("latent_norm_eps"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    levanter_mok_bf16_backward, levanter_mok_ffi::backward,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        // Args (26)
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::F32>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::F32>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Arg<xla::ffi::Buffer<xla::ffi::S32>>().Arg<xla::ffi::Buffer<xla::ffi::S32>>()
        .Arg<xla::ffi::Buffer<xla::ffi::S32>>().Arg<xla::ffi::Buffer<xla::ffi::S32>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>().Arg<xla::ffi::Buffer<xla::ffi::F32>>()
        .Arg<xla::ffi::Buffer<xla::ffi::BF16>>()
        // Rets (12)
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::F32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>().Ret<xla::ffi::Buffer<xla::ffi::F32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::BF16>>()
        .Ret<xla::ffi::Buffer<xla::ffi::U8>>()
        // Attrs (9)
        .Attr<int64_t>("workspace_id").Attr<int64_t>("fwd_num_comm_sms")
        .Attr<int64_t>("bwd_num_comm_sms").Attr<int64_t>("minibatch_size")
        .Attr<int64_t>("macrobatch_size").Attr<float>("schedule_capacity_multiplier")
        .Attr<int64_t>("all_gather_top_experts_chunk_bytes")
        .Attr<int64_t>("latent_size").Attr<float>("latent_norm_eps"));

extern "C" int64_t levanter_mok_ffi_abi_version() {
    return levanter_mok_ffi::kAbiVersion;
}
