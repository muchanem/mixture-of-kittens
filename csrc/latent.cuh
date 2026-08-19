#pragma once

// LatentMoE: the two fused projections that bracket the megakernel.
//
// A latent MoE narrows tokens from the hidden width H to a latent width L before the expert-parallel
// all-to-all, and expands back to H after it. Neither projection can live inside the megakernel's
// minibatch pipeline: `dispatch_kernel` reads peers' `x` buffers through a peer-pointer array, so
// every rank's tokens must already be projected when *any* rank dispatches them, and `combine_kernel`
// writes peers' combine buffers, so the combine result is not readable until the post-megakernel
// `barrier_all`. Both orderings are cross-rank; the megakernel's readiness counters are plain local
// `gl`s that sequence producers and consumers within a single rank, so they cannot express either.
//
// Hence a fused prologue and a fused epilogue on either side of the existing barriers:
//
//   prologue   p = x @ W_down^T                       (latent_gemm, ABt)
//              routed_x = RMSNorm(p) * g              (latent_rmsnorm_fwd, straight into the
//                                                      symmetric x buffer -- no staging copy)
//   epilogue   y = y_shared + r @ W_up^T              (latent_gemm accumulating in place into
//                                                      y_shared -- no separate add pass)
//
// and the mirror image in backward, where the top-k reduce of `d_x_routed_buffer` is fused into the
// RMSNorm backward, and the down-projection's dgrad accumulates in place into `d_x_shared`, which is
// exactly what `bwd_epilogue` would otherwise have to do in a pass of its own.

#include "kittens.cuh"
#include "pyutils/torchutils.cuh"

#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>

#include <algorithm>
#include <tuple>

using namespace kittens;

namespace latent {

// ============================================================================
// BF16 GEMM
//
// One 2-CTA tcgen05 GEMM covers every projection in both directions, in three operand forms. The
// weight layouts are chosen so that no transpose ever has to be materialized:
//
//   W_down is (L, H): p = x  @ W_down^T   ABt      d_x += d_p @ W_down   AB      d_W_down = d_p^T @ x  AtB
//   W_up   is (H, L): y = r  @ W_up^T     ABt      d_r  = d_y @ W_up     AB      d_W_up   = d_y^T @ r  AtB
// ============================================================================

enum class gemm_mode { ABt = 0, AB = 1, AtB = 2 };

struct gemm_config {
    static constexpr int Mb = 256; // output rows per cluster
    static constexpr int Nb = 256; // output cols per cluster
    static constexpr int Kb = 64;
    static constexpr int SUPERGROUP_SIZE = 8;
    static constexpr int LOAD_PIPE_DEPTH = 5;
    static constexpr int EPI_PIPE_DEPTH = 8;
    static constexpr int NUM_D_TILES = 3;

    static constexpr int CLUSTER_SIZE = 2;
    static constexpr int NUM_CONSUMERS = 1;
    static constexpr int NUM_PRODUCERS = 1;
    static constexpr int NUM_WARPS = (NUM_CONSUMERS + NUM_PRODUCERS) * WARPGROUP_WARPS;
    static constexpr int NUM_THREADS = NUM_WARPS * WARP_THREADS;
    static constexpr int DYNAMIC_SHARED_MEMORY = MAX_SHARED_MEMORY - 1024;
};

using gemm_mn_tile = st_bf<gemm_config::Mb / 2, gemm_config::Kb>; // (M or N)-major, K contiguous
using gemm_k_tile  = st_bf<gemm_config::Kb, gemm_config::Mb / 2>; // K-major
using gemm_d_tile  = st_bf<gemm_config::Mb / 2, gemm_config::Nb / gemm_config::EPI_PIPE_DEPTH>;

using gemm_operand_gl = gl<bf16, 1, 1, -1, -1, gemm_mn_tile, gemm_k_tile>;
using gemm_output_gl  = gl<bf16, 1, 1, -1, -1, gemm_d_tile>;

template <gemm_mode MODE, bool ACCUMULATE>
struct gemm_globals {
    gemm_operand_gl a; // ABt/AB: (M, K); AtB: (K, M)
    gemm_operand_gl b; // ABt: (N, K); AB/AtB: (K, N)
    gemm_output_gl d;  // (M, N)

    __host__ inline dim3 grid() const {
        return dim3(gemm_config::CLUSTER_SIZE * (d.rows() / gemm_config::Mb) * (d.cols() / gemm_config::Nb));
    }
};

template <gemm_mode MODE, bool ACCUMULATE>
static __device__ __forceinline__ void gemm_kernel(const gemm_globals<MODE, ACCUMULATE> &g) {
    using a_tile = std::conditional_t<MODE == gemm_mode::AtB, gemm_k_tile, gemm_mn_tile>;
    using b_tile = std::conditional_t<MODE == gemm_mode::ABt, gemm_mn_tile, gemm_k_tile>;
    using d_tt_t = tt<float, gemm_config::Mb / 2, gemm_config::Nb>;
    constexpr int EPI_Nb = gemm_config::Nb / gemm_config::EPI_PIPE_DEPTH;

    const int cta_rank = cluster_ctarank();
    const int cluster_idx = clusterIdx().x;

    const int row_blocks = g.d.rows() / gemm_config::Mb;
    const int col_blocks = g.d.cols() / gemm_config::Nb;
    const int2 tile_coord = get_swizzled_2d_idx<gemm_config::SUPERGROUP_SIZE>(row_blocks, col_blocks, cluster_idx);
    const int k_iters = (MODE == gemm_mode::AtB ? g.a.rows() : g.a.cols()) / gemm_config::Kb;

    extern __shared__ int __shm[];
    tma_swizzle_allocator al(&__shm[0]);
    a_tile (&a_smem)[gemm_config::LOAD_PIPE_DEPTH]  = al.allocate<a_tile, gemm_config::LOAD_PIPE_DEPTH>();
    b_tile (&b_smem)[gemm_config::LOAD_PIPE_DEPTH]  = al.allocate<b_tile, gemm_config::LOAD_PIPE_DEPTH>();
    gemm_d_tile (&d_smem)[gemm_config::NUM_D_TILES] = al.allocate<gemm_d_tile, gemm_config::NUM_D_TILES>();

    __shared__ semaphore inputs_arrived[gemm_config::LOAD_PIPE_DEPTH];
    __shared__ semaphore inputs_finished[gemm_config::LOAD_PIPE_DEPTH];
    __shared__ semaphore outputs_arrived;
    uint32_t bitfield = 0xFFFF0000;

    if (threadIdx.x == 0) {
        #pragma unroll
        for (int i = 0; i < gemm_config::LOAD_PIPE_DEPTH; ++i) {
            init_semaphore(inputs_arrived[i], 0, 1);
            init_semaphore(inputs_finished[i], 0, 1);
        }
        init_semaphore(outputs_arrived, 0, 1);
    }

    tensor_allocator<1, gemm_config::CLUSTER_SIZE> tm_alloc{};
    d_tt_t d_tt = tm_alloc.template allocate<d_tt_t>(0);
    everyone::tma::cluster::sync();

    if (warpgroup::groupid() == gemm_config::NUM_CONSUMERS) {
        if (warpgroup::warpid() == 3 && warp::elect_leader()) {
            int ring = 0;
            for (int idx = 0; idx < k_iters; ++idx) {
                wait(inputs_finished[ring], get_phasebit<1>(bitfield, ring));
                if constexpr (MODE == gemm_mode::ABt) {
                    tma::cluster::load_async(a_smem[ring], g.a, {tile_coord.x * 2 + cta_rank, idx}, inputs_arrived[ring], (uint16_t)(1 << cta_rank), 0);
                    tma::cluster::load_async(b_smem[ring], g.b, {tile_coord.y * 2 + cta_rank, idx}, inputs_arrived[ring], (uint16_t)(1 << cta_rank), 0);
                } else if constexpr (MODE == gemm_mode::AB) {
                    tma::cluster::load_async(a_smem[ring], g.a, {tile_coord.x * 2 + cta_rank, idx}, inputs_arrived[ring], (uint16_t)(1 << cta_rank), 0);
                    tma::cluster::load_async(b_smem[ring], g.b, {idx, tile_coord.y * 2 + cta_rank}, inputs_arrived[ring], (uint16_t)(1 << cta_rank), 0);
                } else {
                    tma::cluster::load_async(a_smem[ring], g.a, {idx, tile_coord.x * 2 + cta_rank}, inputs_arrived[ring], (uint16_t)(1 << cta_rank), 0);
                    tma::cluster::load_async(b_smem[ring], g.b, {idx, tile_coord.y * 2 + cta_rank}, inputs_arrived[ring], (uint16_t)(1 << cta_rank), 0);
                }
                update_phasebit<1>(bitfield, ring);
                ring = ring_advance<gemm_config::LOAD_PIPE_DEPTH>(ring);
            }
        } else if (cta_rank == 0 && warpgroup::warpid() == 0 && warp::elect_leader()) {
            int ring = 0;
            tensor_after_thread_sync();
            for (int idx = 0; idx < k_iters; ++idx) {
                tma::expect_bytes(inputs_arrived[ring], gemm_config::CLUSTER_SIZE * (sizeof(a_tile) + sizeof(b_tile)));
                wait(inputs_arrived[ring], get_phasebit<0>(bitfield, ring));
                if constexpr (MODE == gemm_mode::ABt) {
                    if (idx == 0) mm2_ABt (d_tt, a_smem[ring], b_smem[ring], inputs_finished[ring]);
                    else          mma2_ABt(d_tt, a_smem[ring], b_smem[ring], inputs_finished[ring]);
                } else if constexpr (MODE == gemm_mode::AB) {
                    if (idx == 0) mm2_AB (d_tt, a_smem[ring], b_smem[ring], inputs_finished[ring]);
                    else          mma2_AB(d_tt, a_smem[ring], b_smem[ring], inputs_finished[ring]);
                } else {
                    if (idx == 0) mm2_AtB (d_tt, a_smem[ring], b_smem[ring], inputs_finished[ring]);
                    else          mma2_AtB(d_tt, a_smem[ring], b_smem[ring], inputs_finished[ring]);
                }
                update_phasebit<0>(bitfield, ring);
                ring = ring_advance<gemm_config::LOAD_PIPE_DEPTH>(ring);
            }
            detail::tcgen05::commit<gemm_config::CLUSTER_SIZE>(outputs_arrived);
        }
    } else {
        wait(outputs_arrived, 0);

        rt_bf<gemm_config::Mb / 8, EPI_Nb> d_reg[gemm_config::EPI_PIPE_DEPTH];
        #pragma unroll
        for (int i = 0; i < gemm_config::EPI_PIPE_DEPTH; ++i)
            warpgroup::load_async(d_reg[i], d_tt.template subtile<tt<float, gemm_config::Mb / 2, EPI_Nb>>(0, EPI_Nb * i));
        tensor_load_wait();
        warpgroup::sync(1);

        #pragma unroll
        for (int i = 0; i < gemm_config::EPI_PIPE_DEPTH; ++i) {
            warpgroup::tma::store_async_read_wait<gemm_config::NUM_D_TILES - 1>();
            warpgroup::sync(1);
            warpgroup::store(d_smem[i % gemm_config::NUM_D_TILES], d_reg[i]);
            warpgroup::sync(1);
            const int out_row = 2 * tile_coord.x + cta_rank;
            const int out_col = gemm_config::EPI_PIPE_DEPTH * tile_coord.y + i;
            if constexpr (ACCUMULATE)
                warpgroup::tma::store_add_async<dim::ROW, cache_policy::EVICT_FIRST>(g.d, d_smem[i % gemm_config::NUM_D_TILES], {out_row, out_col});
            else
                warpgroup::tma::store_async<dim::ROW, cache_policy::EVICT_FIRST>(g.d, d_smem[i % gemm_config::NUM_D_TILES], {out_row, out_col});
        }
        warpgroup::tma::store_async_read_wait();
    }

    // The tensor allocator's destructor holds a cluster barrier before it deallocates, which is what
    // keeps either CTA from retiring while the other is still driving the cluster-scoped MMA.
}

template <gemm_mode MODE, bool ACCUMULATE>
static __host__ inline void gemm_launch(const at::Tensor &a, const at::Tensor &b, const at::Tensor &d) {
    gemm_globals<MODE, ACCUMULATE> g {
        .a = kittens::py::tensor_to_gl<gemm_operand_gl>(a),
        .b = kittens::py::tensor_to_gl<gemm_operand_gl>(b),
        .d = kittens::py::tensor_to_gl<gemm_output_gl>(d),
    };
    kittens::py::launch_kernel<gemm_config, gemm_globals<MODE, ACCUMULATE>, gemm_kernel<MODE, ACCUMULATE>>(g);
}

// `mode` mirrors `gemm_mode`. `accumulate` turns the TMA epilogue store into a reduction, which is
// how the up-projection lands on top of `y_shared` and the down-projection's dgrad on top of
// `d_x_shared` without a second pass over either.
static __host__ inline void latent_gemm_out(
    const at::Tensor &out,
    const at::Tensor &a,
    const at::Tensor &b,
    int64_t mode,
    bool accumulate
) {
    TORCH_CHECK(a.scalar_type() == at::ScalarType::BFloat16, "a must be bfloat16");
    TORCH_CHECK(b.scalar_type() == at::ScalarType::BFloat16, "b must be bfloat16");
    TORCH_CHECK(out.scalar_type() == at::ScalarType::BFloat16, "out must be bfloat16");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2, "latent_gemm operands must be 2D");
    TORCH_CHECK(out.size(0) % gemm_config::Mb == 0, "latent_gemm output rows must be divisible by 256");
    TORCH_CHECK(out.size(1) % gemm_config::Nb == 0, "latent_gemm output cols must be divisible by 256");

    switch (mode) {
        case 0: // ABt: a (M, K), b (N, K)
            TORCH_CHECK(a.size(0) == out.size(0) && b.size(0) == out.size(1) && a.size(1) == b.size(1),
                        "latent_gemm ABt shape mismatch");
            TORCH_CHECK(a.size(1) % gemm_config::Kb == 0, "latent_gemm K must be divisible by 64");
            if (accumulate) gemm_launch<gemm_mode::ABt, true>(a, b, out);
            else            gemm_launch<gemm_mode::ABt, false>(a, b, out);
            break;
        case 1: // AB: a (M, K), b (K, N)
            TORCH_CHECK(a.size(0) == out.size(0) && b.size(1) == out.size(1) && a.size(1) == b.size(0),
                        "latent_gemm AB shape mismatch");
            TORCH_CHECK(a.size(1) % gemm_config::Kb == 0, "latent_gemm K must be divisible by 64");
            if (accumulate) gemm_launch<gemm_mode::AB, true>(a, b, out);
            else            gemm_launch<gemm_mode::AB, false>(a, b, out);
            break;
        case 2: // AtB: a (K, M), b (K, N)
            TORCH_CHECK(a.size(1) == out.size(0) && b.size(1) == out.size(1) && a.size(0) == b.size(0),
                        "latent_gemm AtB shape mismatch");
            TORCH_CHECK(a.size(0) % gemm_config::Kb == 0, "latent_gemm K must be divisible by 64");
            if (accumulate) gemm_launch<gemm_mode::AtB, true>(a, b, out);
            else            gemm_launch<gemm_mode::AtB, false>(a, b, out);
            break;
        default:
            TORCH_CHECK(false, "latent_gemm mode must be 0 (ABt), 1 (AB) or 2 (AtB)");
    }
}

static __host__ inline at::Tensor latent_gemm(
    const at::Tensor &a,
    const at::Tensor &b,
    int64_t mode
) {
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "latent_gemm operands must be 2D");
    const int64_t rows = mode == 2 ? a.size(1) : a.size(0);
    const int64_t cols = mode == 0 ? b.size(0) : b.size(1);
    at::Tensor out = at::empty({rows, cols}, a.options());
    latent_gemm_out(out, a, b, mode, /*accumulate=*/false);
    return out;
}

// ============================================================================
// RMSNorm, forward
//
// One CTA per token: the reduction is over the whole latent row, so it cannot be split across CTAs
// without either a grid-wide handshake or a second pass. Writing straight into the caller's buffer
// is the point -- that buffer is the symmetric `x` the dispatch will read, so the usual
// "normalize, then copy into the symmetric buffer" pair collapses to one pass.
// ============================================================================

struct rmsnorm_config {
    static constexpr int CLUSTER_SIZE = 1;
    static constexpr int NUM_THREADS = 256;
    static constexpr int NUM_WARPS = NUM_THREADS / WARP_THREADS;
    static constexpr int DYNAMIC_SHARED_MEMORY = 0;
};

// Same block shape, but the backward stages a token's reduced gradient and its private slice of the
// weight gradient in dynamic shared memory, so it cannot take the static-size path.
struct rmsnorm_bwd_config {
    static constexpr int CLUSTER_SIZE = 1;
    static constexpr int NUM_THREADS = rmsnorm_config::NUM_THREADS;
    static constexpr int NUM_WARPS = rmsnorm_config::NUM_WARPS;
};

static __device__ __forceinline__ float block_sum(float value, float (&scratch)[rmsnorm_config::NUM_WARPS]) {
    #pragma unroll
    for (int offset = WARP_THREADS / 2; offset > 0; offset >>= 1)
        value += __shfl_down_sync(0xFFFFFFFF, value, offset);
    __syncthreads(); // the previous use of `scratch` is finished
    if (threadIdx.x % WARP_THREADS == 0)
        scratch[threadIdx.x / WARP_THREADS] = value;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < rmsnorm_config::NUM_WARPS; ++i)
        total += scratch[i];
    return total;
}

struct rmsnorm_fwd_globals {
    const bf16 *p;       // (rows, cols)
    const float *weight; // (cols,)
    bf16 *out;           // (rows, cols)
    float *rstd;         // (rows,)
    int rows;
    int cols;
    float eps;

    __host__ inline dim3 grid() const { return dim3(rows); }
};

static __device__ __forceinline__ void rmsnorm_fwd_kernel(const rmsnorm_fwd_globals &g) {
    __shared__ float scratch[rmsnorm_config::NUM_WARPS];
    const int tid = threadIdx.x;
    const size_t row_offset = static_cast<size_t>(blockIdx.x) * g.cols;
    const bf16 *row_in = g.p + row_offset;
    bf16 *row_out = g.out + row_offset;

    float sumsq = 0.0f;
    for (int col = tid; col < g.cols; col += rmsnorm_config::NUM_THREADS) {
        const float value = __bfloat162float(row_in[col]);
        sumsq += value * value;
    }
    const float inv_rms = rsqrtf(block_sum(sumsq, scratch) / g.cols + g.eps);
    if (tid == 0)
        g.rstd[blockIdx.x] = inv_rms;

    for (int col = tid; col < g.cols; col += rmsnorm_config::NUM_THREADS)
        row_out[col] = __float2bfloat16_rn(__bfloat162float(row_in[col]) * inv_rms * g.weight[col]);
}

// `rstd` is supplied by the caller so that the XLA FFI adapter, whose result and scratch buffers are
// all preallocated, can run this without an allocator. `rmsnorm_fwd` below is the allocating wrapper
// the torch path keeps using.
static __host__ inline void rmsnorm_fwd_out(
    const at::Tensor &out,
    const at::Tensor &p,
    const at::Tensor &weight,
    const at::Tensor &rstd,
    double eps
) {
    TORCH_CHECK(p.dim() == 2 && out.dim() == 2, "latent_rmsnorm_fwd expects 2D activations");
    TORCH_CHECK(p.sizes() == out.sizes(), "latent_rmsnorm_fwd output must match the input shape");
    TORCH_CHECK(p.scalar_type() == at::ScalarType::BFloat16 && out.scalar_type() == at::ScalarType::BFloat16,
                "latent_rmsnorm_fwd activations must be bfloat16");
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == p.size(1), "norm weight must be (cols,)");
    TORCH_CHECK(weight.scalar_type() == at::ScalarType::Float, "norm weight must be float32");
    TORCH_CHECK(rstd.dim() == 1 && rstd.size(0) == p.size(0), "rstd must be (rows,)");
    TORCH_CHECK(rstd.scalar_type() == at::ScalarType::Float, "rstd must be float32");
    TORCH_CHECK(p.is_contiguous() && out.is_contiguous() && weight.is_contiguous() && rstd.is_contiguous(),
                "latent_rmsnorm_fwd tensors must be contiguous");

    rmsnorm_fwd_globals g {
        .p = reinterpret_cast<const bf16 *>(p.data_ptr()),
        .weight = weight.data_ptr<float>(),
        .out = reinterpret_cast<bf16 *>(out.data_ptr()),
        .rstd = rstd.data_ptr<float>(),
        .rows = static_cast<int>(p.size(0)),
        .cols = static_cast<int>(p.size(1)),
        .eps = static_cast<float>(eps),
    };
    kittens::py::launch_kernel<rmsnorm_config, rmsnorm_fwd_globals, rmsnorm_fwd_kernel>(g);
}

static __host__ inline at::Tensor rmsnorm_fwd(
    const at::Tensor &out,
    const at::Tensor &p,
    const at::Tensor &weight,
    double eps
) {
    TORCH_CHECK(p.dim() == 2, "latent_rmsnorm_fwd expects 2D activations");
    at::Tensor rstd = at::empty({p.size(0)}, p.options().dtype(at::kFloat));
    rmsnorm_fwd_out(out, p, weight, rstd, eps);
    return rstd;
}

// ============================================================================
// RMSNorm, backward -- with the routed top-k reduce fused in
//
// The gradient arriving from the experts is `topk` rows per token in `d_x_routed_buffer`. Summing
// them is a separate pass in the non-latent path (`bwd_epilogue`); here it is the first thing this
// kernel does, so the sum never reaches HBM. Each block owns a strided set of tokens and a private
// `d_weight` partial row, which keeps the weight gradient's summation order fixed.
// ============================================================================

struct rmsnorm_bwd_globals {
    const bf16 *d_routed;     // (rows * topk, cols)
    const bf16 *p;            // (rows, cols)
    const float *rstd;        // (rows,)
    const float *weight;      // (cols,)
    bf16 *d_p;                // (rows, cols)
    float *d_weight_partials; // (num_blocks, cols)
    int rows;
    int cols;
    int topk;
    int num_blocks;

    __host__ inline dim3 grid() const { return dim3(num_blocks); }
    __host__ inline int dynamic_shared_memory() const {
        return 2 * cols * static_cast<int>(sizeof(float)) + 1024;
    }
};

static __device__ __forceinline__ void rmsnorm_bwd_kernel(const rmsnorm_bwd_globals &g) {
    __shared__ float scratch[rmsnorm_config::NUM_WARPS];
    extern __shared__ int __shm[];
    float *d_out = reinterpret_cast<float *>(&__shm[0]);
    float *d_weight = d_out + g.cols;

    const int tid = threadIdx.x;
    for (int col = tid; col < g.cols; col += rmsnorm_config::NUM_THREADS)
        d_weight[col] = 0.0f;
    __syncthreads();

    for (int token = blockIdx.x; token < g.rows; token += gridDim.x) {
        const size_t row_offset = static_cast<size_t>(token) * g.cols;
        const size_t routed_offset = static_cast<size_t>(token) * g.topk * g.cols;
        const float inv_rms = g.rstd[token];

        __syncthreads(); // `d_out` from the previous token is fully consumed
        for (int col = tid; col < g.cols; col += rmsnorm_config::NUM_THREADS) {
            float accumulator = 0.0f;
            for (int k = 0; k < g.topk; ++k)
                accumulator += __bfloat162float(g.d_routed[routed_offset + static_cast<size_t>(k) * g.cols + col]);
            d_out[col] = accumulator;
        }
        __syncthreads();

        float dot = 0.0f;
        for (int col = tid; col < g.cols; col += rmsnorm_config::NUM_THREADS) {
            const float normalized = __bfloat162float(g.p[row_offset + col]) * inv_rms;
            dot += d_out[col] * g.weight[col] * normalized;
        }
        const float mean_dot = block_sum(dot, scratch) / g.cols;

        for (int col = tid; col < g.cols; col += rmsnorm_config::NUM_THREADS) {
            const float normalized = __bfloat162float(g.p[row_offset + col]) * inv_rms;
            const float d_normalized = d_out[col] * g.weight[col];
            g.d_p[row_offset + col] = __float2bfloat16_rn(inv_rms * (d_normalized - normalized * mean_dot));
            d_weight[col] += d_out[col] * normalized;
        }
    }

    __syncthreads();
    const size_t partial_offset = static_cast<size_t>(blockIdx.x) * g.cols;
    for (int col = tid; col < g.cols; col += rmsnorm_config::NUM_THREADS)
        g.d_weight_partials[partial_offset + col] = d_weight[col];
}

struct rmsnorm_bwd_reduce_globals {
    const float *partials; // (num_blocks, cols)
    float *d_weight;       // (cols,)
    int num_blocks;
    int cols;

    __host__ inline dim3 grid() const {
        return dim3((cols + rmsnorm_config::NUM_THREADS - 1) / rmsnorm_config::NUM_THREADS);
    }
};

static __device__ __forceinline__ void rmsnorm_bwd_reduce_kernel(const rmsnorm_bwd_reduce_globals &g) {
    const int col = blockIdx.x * rmsnorm_config::NUM_THREADS + threadIdx.x;
    if (col >= g.cols) return;
    float total = 0.0f;
    for (int block = 0; block < g.num_blocks; ++block)
        total += g.partials[static_cast<size_t>(block) * g.cols + col];
    g.d_weight[col] = total;
}

static constexpr int RMSNORM_BWD_MAX_BLOCKS = 512;

// As with `rmsnorm_fwd_out`, every output is caller-supplied so the allocator-free FFI path can call
// it. `partials` must be exactly (min(rows, RMSNORM_BWD_MAX_BLOCKS), cols) float32: the block count
// is what the kernel's grid uses, so a taller or shorter buffer is a silent overrun either way.
static __host__ inline void rmsnorm_bwd_out(
    const at::Tensor &d_p,
    const at::Tensor &d_weight,
    const at::Tensor &partials,
    const at::Tensor &d_routed,
    const at::Tensor &p,
    const at::Tensor &rstd,
    const at::Tensor &weight,
    int64_t topk
) {
    TORCH_CHECK(p.dim() == 2 && d_routed.dim() == 2, "latent_rmsnorm_bwd expects 2D activations");
    TORCH_CHECK(p.scalar_type() == at::ScalarType::BFloat16 && d_routed.scalar_type() == at::ScalarType::BFloat16,
                "latent_rmsnorm_bwd activations must be bfloat16");
    TORCH_CHECK(topk > 0, "topk must be positive");
    TORCH_CHECK(d_routed.size(0) == p.size(0) * topk && d_routed.size(1) == p.size(1),
                "d_routed must have shape (rows * topk, cols)");
    TORCH_CHECK(rstd.dim() == 1 && rstd.size(0) == p.size(0) && rstd.scalar_type() == at::ScalarType::Float,
                "rstd must be a float32 (rows,) tensor");
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == p.size(1) && weight.scalar_type() == at::ScalarType::Float,
                "norm weight must be a float32 (cols,) tensor");
    TORCH_CHECK(p.is_contiguous() && d_routed.is_contiguous() && rstd.is_contiguous() && weight.is_contiguous(),
                "latent_rmsnorm_bwd tensors must be contiguous");

    const int rows = static_cast<int>(p.size(0));
    const int cols = static_cast<int>(p.size(1));
    const int num_blocks = std::min(rows, RMSNORM_BWD_MAX_BLOCKS);

    TORCH_CHECK(d_p.dim() == 2 && d_p.sizes() == p.sizes() && d_p.scalar_type() == at::ScalarType::BFloat16
                    && d_p.is_contiguous(),
                "latent_rmsnorm_bwd d_p must be a contiguous bfloat16 (rows, cols) tensor");
    TORCH_CHECK(d_weight.dim() == 1 && d_weight.size(0) == cols
                    && d_weight.scalar_type() == at::ScalarType::Float && d_weight.is_contiguous(),
                "latent_rmsnorm_bwd d_weight must be a contiguous float32 (cols,) tensor");
    TORCH_CHECK(partials.dim() == 2 && partials.size(0) == num_blocks && partials.size(1) == cols
                    && partials.scalar_type() == at::ScalarType::Float && partials.is_contiguous(),
                "latent_rmsnorm_bwd partials must be a contiguous float32 "
                "(min(rows, 512), cols) tensor");

    rmsnorm_bwd_globals g {
        .d_routed = reinterpret_cast<const bf16 *>(d_routed.data_ptr()),
        .p = reinterpret_cast<const bf16 *>(p.data_ptr()),
        .rstd = rstd.data_ptr<float>(),
        .weight = weight.data_ptr<float>(),
        .d_p = reinterpret_cast<bf16 *>(d_p.data_ptr()),
        .d_weight_partials = partials.data_ptr<float>(),
        .rows = rows,
        .cols = cols,
        .topk = static_cast<int>(topk),
        .num_blocks = num_blocks,
    };
    kittens::py::launch_kernel<rmsnorm_bwd_config, rmsnorm_bwd_globals, rmsnorm_bwd_kernel>(g);

    rmsnorm_bwd_reduce_globals r {
        .partials = partials.data_ptr<float>(),
        .d_weight = d_weight.data_ptr<float>(),
        .num_blocks = num_blocks,
        .cols = cols,
    };
    kittens::py::launch_kernel<rmsnorm_config, rmsnorm_bwd_reduce_globals, rmsnorm_bwd_reduce_kernel>(r);
}

static __host__ inline std::tuple<at::Tensor, at::Tensor> rmsnorm_bwd(
    const at::Tensor &d_routed,
    const at::Tensor &p,
    const at::Tensor &rstd,
    const at::Tensor &weight,
    int64_t topk
) {
    TORCH_CHECK(p.dim() == 2, "latent_rmsnorm_bwd expects 2D activations");
    const int rows = static_cast<int>(p.size(0));
    const int cols = static_cast<int>(p.size(1));
    const int num_blocks = std::min(rows, RMSNORM_BWD_MAX_BLOCKS);

    at::Tensor d_p = at::empty_like(p);
    at::Tensor partials = at::empty({num_blocks, cols}, p.options().dtype(at::kFloat));
    at::Tensor d_weight = at::empty({cols}, p.options().dtype(at::kFloat));

    rmsnorm_bwd_out(d_p, d_weight, partials, d_routed, p, rstd, weight, topk);
    return {d_p, d_weight};
}

} // namespace latent
