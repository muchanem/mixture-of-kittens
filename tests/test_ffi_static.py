from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_xla_ffi_v1_surface_and_allocator_contract() -> None:
    adapter = (REPO_ROOT / "csrc" / "ffi_adapter.cuh").read_text()
    bindings = (REPO_ROOT / "csrc" / "bindings.cu").read_text()

    for symbol in (
        "levanter_mok_bf16_forward",
        "levanter_mok_bf16_backward",
    ):
        assert f"XLA_FFI_DEFINE_HANDLER_SYMBOL(\n    {symbol}" in adapter
        assert f'm.def("{symbol}"' in bindings

    for method in (
        "levanter_mok_ffi_abi_version",
        "levanter_mok_bf16_forward_scratch_bytes_v1",
        "levanter_mok_bf16_backward_scratch_bytes_v1",
        "levanter_mok_register_workspace_v1",
        "levanter_mok_close_workspace_v1",
    ):
        assert f'm.def("{method}"' in bindings

    ffi_execution = adapter[adapter.index("inline ffi::Error forward(") :]
    assert "at::empty" not in ffi_execution
    assert "CUDAStreamGuard" in ffi_execution
    assert "getStreamFromExternal" in ffi_execution
    assert "CUDACHECK(" not in ffi_execution
    assert "cudaMemsetAsync(schedule_peer_rank.data_ptr(), 0xff" in ffi_execution
    assert "cudaMemsetAsync(scratch_buffer->untyped_data(), 0" not in ffi_execution

    forward_binding = adapter[
        adapter.index(
            "XLA_FFI_DEFINE_HANDLER_SYMBOL(\n    levanter_mok_bf16_forward"
        ) : adapter.index(
            "XLA_FFI_DEFINE_HANDLER_SYMBOL(\n    levanter_mok_bf16_backward"
        )
    ]
    backward_binding = adapter[
        adapter.index(
            "XLA_FFI_DEFINE_HANDLER_SYMBOL(\n    levanter_mok_bf16_backward"
        ) : adapter.index('extern "C" int64_t levanter_mok_ffi_abi_version')
    ]
    assert forward_binding.count(".Arg<") == 9
    assert forward_binding.count(".Ret<") == 13
    assert backward_binding.count(".Arg<") == 20
    assert backward_binding.count(".Ret<") == 9
    backward_args = backward_binding[: backward_binding.index(".Ret<")]
    assert backward_args.count("Buffer<xla::ffi::S32>") == 4
    assert backward_args.count("Buffer<xla::ffi::F32>") == 1


def test_xla_ffi_scratch_only_zeroes_scheduler_and_megakernel_counters() -> None:
    adapter = (REPO_ROOT / "csrc" / "ffi_adapter.cuh").read_text()
    scratch_views = adapter[
        adapter.index("class ScratchViews") : adapter.index("inline void validate_rank")
    ]
    forward = adapter[
        adapter.index("inline ffi::Error forward(") : adapter.index(
            "inline ffi::Error backward("
        )
    ]
    backward = adapter[
        adapter.index("inline ffi::Error backward(") : adapter.index(
            "} // namespace levanter_mok_ffi"
        )
    ]

    assert scratch_views.count("cudaMemsetAsync(") == 1
    assert forward.count("scratch.zero_allocated(stream)") == 1
    assert backward.count("scratch.zero_allocated(stream)") == 1

    forward_zero = forward.index("scratch.zero_allocated(stream)")
    backward_zero = backward.index("scratch.zero_allocated(stream)")
    for counter in (
        "tokens_per_expert_and_peer",
        "x_routed_ready",
        "gate_up_tile_ready",
        "hidden_row_block_ready",
        "y_routed_ready",
        "y_routed_done",
    ):
        assert forward.index(f"auto {counter} = scratch.take(") < forward_zero
    for counter in (
        "d_y_routed_ready",
        "d_hidden_ready",
        "d_gate_up_ready",
        "d_x_routed_ready",
        "replayed_x_routed_ready",
        "replayed_gate_up_ready",
        "replayed_hidden_ready",
        "routed_buffers_done",
        "router_weights_ready",
    ):
        assert backward.index(f"auto {counter} = scratch.take(") < backward_zero

    for payload in ("y_shared", "y_routed"):
        assert forward.index(f"auto {payload} = scratch.take(") > forward_zero
    for payload in (
        "staged_router",
        "d_router_partials",
        "d_y_routed",
        "d_hidden_shared",
        "d_hidden_routed",
        "d_gate_shared",
        "d_gate_routed",
        "d_up_shared",
        "d_up_routed",
        "d_x_shared",
        "d_x_routed",
    ):
        assert backward.index(f"auto {payload} = scratch.take(") > backward_zero


def test_torch_bf16_paths_delegate_to_out_launchers() -> None:
    megakernel = (REPO_ROOT / "csrc" / "mok_megakernel.cuh").read_text()
    utils = (REPO_ROOT / "csrc" / "utils.cuh").read_text()
    scheduler = (REPO_ROOT / "csrc" / "scheduler.cuh").read_text()

    assert "dispatch_mlp_swiglu_combine_fwd_bf16_out(" in megakernel
    assert "dispatch_mlp_swiglu_combine_bwd_bf16_out(" in megakernel
    assert "fwd_epilogue_out(y_shared, combine_buffer, topk_weights, output)" in utils
    assert "bwd_epilogue_out(d_x_shared, d_x_routed_buffer, d_x)" in utils
    assert "schedule_out(topk_all, num_local_experts, rank," in scheduler
