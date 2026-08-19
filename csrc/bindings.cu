#include "mok_megakernel.cuh"
#include "mxfp8.cuh"
#include "scheduler.cuh"
#include "utils.cuh"
#include "latent.cuh"
#include "ffi_adapter.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("all_gather_top_experts", &utils::all_gather_top_experts::entrypoint, "",
          pybind11::arg("top_experts"), pybind11::arg("all_gather_top_experts_buffer"),
          pybind11::arg("all_gather_top_experts_buffer_multicast_ptr"), pybind11::arg("rank"), pybind11::arg("chunk_bytes"));
    m.def("barrier_all", &utils::barrier_all::entrypoint, "",
          pybind11::arg("barrier_buffer"), pybind11::arg("barrier_buffer_ptrs"),
          pybind11::arg("barrier_buffer_multicast_ptr"), pybind11::arg("target"));
    m.def("schedule", &scheduler::schedule, "",
          pybind11::arg("topk_all"), pybind11::arg("num_local_experts"), pybind11::arg("schedule_capacity"), pybind11::arg("rank"));
    m.def("mxfp8_quantize", &mxfp8_quantize::mxfp8_quantize_entrypoint, "",
          pybind11::arg("x_bf16"),
          pybind11::arg("return_normal"), pybind11::arg("return_transposed"));
    m.def("dispatch_mlp_swiglu_combine_fwd_mxfp8", &dispatch_mlp_swiglu_combine_fwd_mxfp8, "",
          pybind11::arg("x"), pybind11::arg("x_ptrs"),
          pybind11::arg("combine_buffer"), pybind11::arg("combine_buffer_ptrs"),
          pybind11::arg("w_shared_gate"), pybind11::arg("w_routed_gate"), pybind11::arg("w_routed_gate_sc"),
          pybind11::arg("w_shared_up"), pybind11::arg("w_routed_up"), pybind11::arg("w_routed_up_sc"),
          pybind11::arg("w_shared_down"), pybind11::arg("w_routed_down"), pybind11::arg("w_routed_down_sc"),
          pybind11::arg("schedule_peer_rank"), pybind11::arg("schedule_peer_token_idx"),
          pybind11::arg("num_tokens"), pybind11::arg("tokens_per_expert"),
          pybind11::arg("topk"), pybind11::arg("num_comm_sms"),
          pybind11::arg("macrobatch_size"), pybind11::arg("minibatch_size"));
    m.def("dispatch_mlp_swiglu_combine_bwd_mxfp8", &dispatch_mlp_swiglu_combine_bwd_mxfp8, "",
          pybind11::arg("d_y_buffer"), pybind11::arg("d_y_buffer_ptrs"),
          pybind11::arg("d_x_routed_buffer"), pybind11::arg("d_x_routed_buffer_ptrs"),
          pybind11::arg("router_weight_buffer"), pybind11::arg("router_weight_buffer_ptrs"),
          pybind11::arg("d_router_weight_buffer"), pybind11::arg("d_router_weight_buffer_ptrs"),
          pybind11::arg("w_shared_gate"), pybind11::arg("w_routed_gate_T"), pybind11::arg("w_routed_gate_T_sc"),
          pybind11::arg("w_shared_up"), pybind11::arg("w_routed_up_T"), pybind11::arg("w_routed_up_T_sc"),
          pybind11::arg("w_shared_down"), pybind11::arg("w_routed_down_T"), pybind11::arg("w_routed_down_T_sc"),
          pybind11::arg("x_fp8_t_routed"), pybind11::arg("x_sc_t_routed"),
          pybind11::arg("gate_shared"), pybind11::arg("gate_fp8_routed"), pybind11::arg("gate_sc_routed"),
          pybind11::arg("up_shared"), pybind11::arg("up_fp8_routed"), pybind11::arg("up_sc_routed"),
          pybind11::arg("hidden_shared"), pybind11::arg("hidden_fp8_t_routed"), pybind11::arg("hidden_sc_t_routed"),
          pybind11::arg("x"), pybind11::arg("x_ptrs"),
          pybind11::arg("w_routed_gate"), pybind11::arg("w_routed_gate_sc"),
          pybind11::arg("w_routed_up"), pybind11::arg("w_routed_up_sc"),
          pybind11::arg("schedule_peer_rank"), pybind11::arg("schedule_peer_token_idx"),
          pybind11::arg("num_tokens"), pybind11::arg("tokens_per_expert"),
          pybind11::arg("topk"), pybind11::arg("num_comm_sms"),
          pybind11::arg("macrobatch_size"), pybind11::arg("minibatch_size"));
    m.def("dispatch_mlp_swiglu_combine_fwd_bf16", &dispatch_mlp_swiglu_combine_fwd_bf16, "",
          pybind11::arg("x"), pybind11::arg("x_ptrs"),
          pybind11::arg("combine_buffer"), pybind11::arg("combine_buffer_ptrs"),
          pybind11::arg("w_shared_gate"), pybind11::arg("w_routed_gate"),
          pybind11::arg("w_shared_up"), pybind11::arg("w_routed_up"),
          pybind11::arg("w_shared_down"), pybind11::arg("w_routed_down"),
          pybind11::arg("schedule_peer_rank"), pybind11::arg("schedule_peer_token_idx"),
          pybind11::arg("num_tokens"), pybind11::arg("tokens_per_expert"),
          pybind11::arg("topk"), pybind11::arg("num_comm_sms"),
          pybind11::arg("macrobatch_size"), pybind11::arg("minibatch_size"),
          // Undefined keeps both paths on `x`, which is the single-width behaviour.
          pybind11::arg("x_shared") = at::Tensor());
    m.def("dispatch_mlp_swiglu_combine_bwd_bf16", &dispatch_mlp_swiglu_combine_bwd_bf16, "",
          pybind11::arg("d_y_buffer"), pybind11::arg("d_y_buffer_ptrs"),
          pybind11::arg("d_x_routed_buffer"), pybind11::arg("d_x_routed_buffer_ptrs"),
          pybind11::arg("router_weight_buffer"), pybind11::arg("router_weight_buffer_ptrs"),
          pybind11::arg("d_router_weight_buffer"), pybind11::arg("d_router_weight_buffer_ptrs"),
          pybind11::arg("w_shared_gate"), pybind11::arg("w_routed_gate"),
          pybind11::arg("w_shared_up"), pybind11::arg("w_routed_up"),
          pybind11::arg("w_shared_down"), pybind11::arg("w_routed_down"),
          pybind11::arg("x_routed"),
          pybind11::arg("gate_shared"), pybind11::arg("gate_routed"),
          pybind11::arg("up_shared"), pybind11::arg("up_routed"),
          pybind11::arg("hidden_shared"), pybind11::arg("hidden_routed"),
          pybind11::arg("x"), pybind11::arg("x_ptrs"),
          pybind11::arg("schedule_peer_rank"), pybind11::arg("schedule_peer_token_idx"),
          pybind11::arg("num_tokens"), pybind11::arg("tokens_per_expert"),
          pybind11::arg("topk"), pybind11::arg("num_comm_sms"),
          pybind11::arg("macrobatch_size"), pybind11::arg("minibatch_size"),
          // Undefined keeps the shared path on `x` and `d_y_buffer`, which is single-width.
          pybind11::arg("x_shared") = at::Tensor(),
          pybind11::arg("d_y_shared") = at::Tensor());
    m.def("fwd_epilogue", &utils::fwd_epilogue, "",
          pybind11::arg("y_shared"), pybind11::arg("combine_buffer"), pybind11::arg("topk_weights"));
    m.def("fwd_epilogue_routed", &utils::fwd_epilogue_routed, "",
          pybind11::arg("combine_buffer"), pybind11::arg("topk_weights"));
    m.def("bwd_epilogue", &utils::bwd_epilogue, "",
          pybind11::arg("d_x_shared"), pybind11::arg("d_x_routed_buffer"));
    m.def("latent_gemm", &latent::latent_gemm, "",
          pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("mode"));
    m.def("latent_gemm_out", &latent::latent_gemm_out, "",
          pybind11::arg("out"), pybind11::arg("a"), pybind11::arg("b"),
          pybind11::arg("mode"), pybind11::arg("accumulate"));
    m.def("latent_rmsnorm_fwd", &latent::rmsnorm_fwd, "",
          pybind11::arg("out"), pybind11::arg("p"), pybind11::arg("norm_weight"), pybind11::arg("eps"));
    m.def("latent_rmsnorm_fwd_out", &latent::rmsnorm_fwd_out, "",
          pybind11::arg("out"), pybind11::arg("p"), pybind11::arg("norm_weight"),
          pybind11::arg("rstd"), pybind11::arg("eps"));
    m.def("latent_rmsnorm_bwd", &latent::rmsnorm_bwd, "",
          pybind11::arg("d_routed"), pybind11::arg("p"), pybind11::arg("rstd"),
          pybind11::arg("norm_weight"), pybind11::arg("topk"));
    m.def("latent_rmsnorm_bwd_out", &latent::rmsnorm_bwd_out, "",
          pybind11::arg("d_p"), pybind11::arg("d_norm_weight"), pybind11::arg("partials"),
          pybind11::arg("d_routed"), pybind11::arg("p"), pybind11::arg("rstd"),
          pybind11::arg("norm_weight"), pybind11::arg("topk"));
    m.def("levanter_mok_ffi_abi_version", []() { return levanter_mok_ffi_abi_version(); });
    m.def("levanter_mok_bf16_forward", []() {
        return pybind11::capsule(reinterpret_cast<void *>(levanter_mok_bf16_forward));
    });
    m.def("levanter_mok_bf16_backward", []() {
        return pybind11::capsule(reinterpret_cast<void *>(levanter_mok_bf16_backward));
    });
    // `latent_size` is the THIRD positional argument, so these are renamed rather than extended in
    // place: an un-updated caller passing `topk` there would otherwise get a nonsense byte count
    // instead of a missing-symbol error. Eleven arguments, eleven annotations.
    m.def("levanter_mok_bf16_forward_scratch_bytes_v2",
          &levanter_mok_ffi::forward_scratch_bytes_v2,
          pybind11::arg("num_local_tokens"), pybind11::arg("hidden_size"),
          pybind11::arg("latent_size"),
          pybind11::arg("topk"), pybind11::arg("num_local_experts"),
          pybind11::arg("routed_intermediate_size"), pybind11::arg("shared_intermediate_size"),
          pybind11::arg("world_size"), pybind11::arg("macrobatch_size"),
          pybind11::arg("minibatch_size"), pybind11::arg("schedule_capacity"));
    m.def("levanter_mok_bf16_backward_scratch_bytes_v2",
          &levanter_mok_ffi::backward_scratch_bytes_v2,
          pybind11::arg("num_local_tokens"), pybind11::arg("hidden_size"),
          pybind11::arg("latent_size"),
          pybind11::arg("topk"), pybind11::arg("num_local_experts"),
          pybind11::arg("routed_intermediate_size"), pybind11::arg("shared_intermediate_size"),
          pybind11::arg("world_size"), pybind11::arg("macrobatch_size"),
          pybind11::arg("minibatch_size"), pybind11::arg("schedule_capacity"));
    // The bodies the XLA handlers run, reachable from pytest. Bound positionally on purpose: the
    // operand order is the ABI's, and no annotation list can drift out of sync with it.
    m.def("levanter_mok_bf16_forward_exec", &levanter_mok_ffi::forward_exec_current_stream);
    m.def("levanter_mok_bf16_backward_exec", &levanter_mok_ffi::backward_exec_current_stream);
    m.def("levanter_mok_register_workspace_v1", &levanter_mok_ffi::register_workspace_v1,
          pybind11::arg("workspace_id"), pybind11::arg("workspace"), pybind11::arg("config"));
    m.def("levanter_mok_close_workspace_v1", &levanter_mok_ffi::close_workspace_v1,
          pybind11::arg("workspace_id"));
}
