"""Source-level invariants of the XLA FFI adapter.

These run in one process with no GPU, so they are the first thing the remote build runs: they catch
a signature or layout change before twenty minutes of distributed tests do. The numerical behaviour
of the adapter is covered by `test_ffi_latent.py`, which drives its actual bodies at H != L.
"""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _adapter() -> str:
    return (REPO_ROOT / "csrc" / "ffi_adapter.cuh").read_text()


def _section(text: str, start: str, end: str | None = None) -> str:
    return text[text.index(start) : (text.index(end) if end is not None else len(text))]


def test_xla_ffi_v2_surface_and_allocator_contract() -> None:
    adapter = _adapter()
    bindings = (REPO_ROOT / "csrc" / "bindings.cu").read_text()

    for symbol in (
        "levanter_mok_bf16_forward",
        "levanter_mok_bf16_backward",
    ):
        assert f"XLA_FFI_DEFINE_HANDLER_SYMBOL(\n    {symbol}" in adapter
        assert f'm.def("{symbol}"' in bindings

    for method in (
        "levanter_mok_ffi_abi_version",
        "levanter_mok_bf16_forward_scratch_bytes_v2",
        "levanter_mok_bf16_backward_scratch_bytes_v2",
        "levanter_mok_bf16_forward_exec",
        "levanter_mok_bf16_backward_exec",
        "levanter_mok_register_workspace_v1",
        "levanter_mok_close_workspace_v1",
    ):
        assert f'm.def("{method}"' in bindings

    # The scratch queries gained `latent_size` as their THIRD positional argument, so the old names
    # must be gone: a caller that had not been updated would otherwise pass `topk` there.
    assert "scratch_bytes_v1" not in bindings
    assert "scratch_bytes_v1" not in adapter
    assert "inline constexpr int64_t kAbiVersion = 2;" in adapter

    ffi_execution = _section(adapter, "inline void forward_exec(")
    assert "at::empty" not in ffi_execution
    assert "CUDAStreamGuard" in ffi_execution
    assert "getStreamFromExternal" in ffi_execution
    assert "CUDACHECK(" not in ffi_execution
    assert "cudaMemsetAsync(schedule_peer_rank.data_ptr(), 0xff" in ffi_execution
    assert "cudaMemsetAsync(scratch_buffer->untyped_data(), 0" not in ffi_execution

    forward_binding = _section(
        adapter,
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(\n    levanter_mok_bf16_forward",
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(\n    levanter_mok_bf16_backward",
    )
    backward_binding = _section(
        adapter,
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(\n    levanter_mok_bf16_backward",
        'extern "C" int64_t levanter_mok_ffi_abi_version',
    )
    # 12 args / 16 rets forward, 26 args / 12 rets backward: the latent weights, the latent forward
    # residuals, and the latent weight gradients are the additions over v1.
    assert forward_binding.count(".Arg<") == 12
    assert forward_binding.count(".Ret<") == 16
    assert backward_binding.count(".Arg<") == 26
    assert backward_binding.count(".Ret<") == 12
    for binding in (forward_binding, backward_binding):
        assert binding.count(".Attr<") == 9
        assert '.Attr<int64_t>("latent_size")' in binding
        assert '.Attr<float>("latent_norm_eps")' in binding

    forward_args = forward_binding[: forward_binding.index(".Ret<")]
    assert forward_args.count("Buffer<xla::ffi::S32>") == 1   # selected_experts
    assert forward_args.count("Buffer<xla::ffi::F32>") == 2   # router weights, latent norm gain
    backward_args = backward_binding[: backward_binding.index(".Ret<")]
    assert backward_args.count("Buffer<xla::ffi::S32>") == 4  # the four schedule residuals
    assert backward_args.count("Buffer<xla::ffi::F32>") == 3  # router, norm gain, latent rstd
    backward_rets = backward_binding[backward_binding.index(".Ret<") :]
    # d_router and d_latent_norm_gain are the only float32 gradients; the six expert weight
    # gradients and both latent projection gradients stay bf16.
    assert backward_rets.count("Buffer<xla::ffi::F32>") == 2


def test_xla_ffi_scratch_only_zeroes_scheduler_and_megakernel_counters() -> None:
    adapter = _adapter()
    scratch_views = _section(adapter, "class ScratchViews", "inline void validate_rank")
    forward = _section(adapter, "inline void forward_exec(", "inline void backward_exec(")
    backward = _section(adapter, "inline void backward_exec(", "// XLA FFI handlers")

    assert scratch_views.count("cudaMemsetAsync(") == 1
    assert forward.count("scratch_views.zero_allocated(stream)") == 1
    assert backward.count("scratch_views.zero_allocated(stream)") == 1

    forward_zero = forward.index("scratch_views.zero_allocated(stream)")
    backward_zero = backward.index("scratch_views.zero_allocated(stream)")
    for counter in (
        "tokens_per_expert_and_peer",
        "x_routed_ready",
        "gate_up_tile_ready",
        "hidden_row_block_ready",
        "y_routed_ready",
        "y_routed_done",
    ):
        assert forward.index(f"{counter} = scratch_views.take(") < forward_zero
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
        assert backward.index(f"{counter} = scratch_views.take(") < backward_zero

    for payload in ("y_shared", "y_routed"):
        assert forward.index(f"{payload} = scratch_views.take(") > forward_zero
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
        "d_projected",
        "rstd_recompute",
        "norm_partials",
    ):
        assert backward.index(f"{payload} = scratch_views.take(") > backward_zero


def test_xla_ffi_never_sizes_routed_work_from_the_shared_width() -> None:
    """The one defect class this file exists to prevent.

    Rows dispatched to the experts are `macrobatch`-many and carry ROUTED-width columns; the shared
    experts' rows are `b`-many and carry SHARED-width ones. A `{macrobatch, h}` view anywhere in the
    adapter is a width confusion by construction, and so is a `b * l` staging memcpy. Neither faults
    deterministically -- the megakernel hangs waiting for dispatch arrivals that never come.
    """
    adapter = _adapter()
    forward = _section(adapter, "inline void forward_exec(", "inline void backward_exec(")
    backward = _section(adapter, "inline void backward_exec(", "// XLA FFI handlers")

    for body in (forward, backward):
        assert "{macrobatch, h}" not in body
        assert "{macrobatch, l}" in body

    # The staging memcpys are the destructive case: `ws.x_buffer` and `ws.d_y_buffer` are only
    # `routed_size` wide, so a b*H copy into either runs past the end of a symmetric allocation
    # other ranks are reading. They exist ONLY on the latent-off path, where L == H.
    assert forward.count("* h * sizeof(uint16_t)") == 1
    assert backward.count("* h * sizeof(uint16_t)") == 2
    for body in (forward, backward):
        assert "* l * sizeof(uint16_t)" not in body

    # The routed-only reduce must be given the latent-width buffer for BOTH parameters; the grid
    # comes from `output`, so passing the H-wide result there overruns every combine-buffer row.
    assert ("utils::fwd_epilogue_out(latent_combined, ws.combine_buffer, ws.router_weight_buffer,\n"
            "                                latent_combined, /*add_shared=*/false)") in forward
    # `bwd_epilogue_out` derives its column blocks from the shared width and then loads the
    # routed-width buffer, so it is latent-off only.
    assert backward.count("utils::bwd_epilogue_out(") == 1
    assert backward.index("utils::bwd_epilogue_out(") > backward.index("latent::rmsnorm_bwd_out(")


def test_scratch_queries_and_handlers_take_the_same_latent_branch() -> None:
    """`ScratchViews::take` is a bump allocator, so the query and the handler must agree exactly.

    If they disagree the failure is either loud ("scratch output is too small") or silent
    (overlapping views of a buffer the caller sized larger). `test_ffi_latent.py` allocates exactly
    the reported size so the loud one is what happens.
    """
    adapter = _adapter()
    forward_query = _section(adapter, "inline int64_t forward_scratch_bytes_v2(",
                             "inline int64_t backward_scratch_bytes_v2(")
    backward_query = _section(adapter, "inline int64_t backward_scratch_bytes_v2(",
                              "inline at::Tensor tensor_view(")

    for query in (forward_query, backward_query):
        assert "int64_t b, int64_t h, int64_t l, int64_t k," in query
        assert "const int64_t routed = l != 0 ? l : h;" in query
        # The (b, H) shared payload exists only when the latent projection is off; with it on, the
        # result buffer serves as the megakernel's shared output instead.
        assert "if (l == 0) {" in query
        assert "b * h * sizeof(uint16_t)" in query
    assert "b * l * sizeof(uint16_t)" in backward_query          # d_projected
    assert "latent::RMSNORM_BWD_MAX_BLOCKS" in backward_query    # norm_partials row cap
    assert "b * l * sizeof(uint16_t)" not in forward_query


def test_torch_bf16_paths_delegate_to_out_launchers() -> None:
    megakernel = (REPO_ROOT / "csrc" / "mok_megakernel.cuh").read_text()
    utils = (REPO_ROOT / "csrc" / "utils.cuh").read_text()
    scheduler = (REPO_ROOT / "csrc" / "scheduler.cuh").read_text()
    latent = (REPO_ROOT / "csrc" / "latent.cuh").read_text()

    assert "dispatch_mlp_swiglu_combine_fwd_bf16_out(" in megakernel
    assert "dispatch_mlp_swiglu_combine_bwd_bf16_out(" in megakernel
    assert "fwd_epilogue_out(y_shared, combine_buffer, topk_weights, output)" in utils
    assert "bwd_epilogue_out(d_x_shared, d_x_routed_buffer, d_x)" in utils
    assert "schedule_out(topk_all, num_local_experts, rank," in scheduler
    # The allocating latent wrappers must delegate too, so the torch path and the FFI path cannot
    # drift apart.
    assert "rmsnorm_fwd_out(out, p, weight, rstd, eps)" in latent
    assert "rmsnorm_bwd_out(d_p, d_weight, partials, d_routed, p, rstd, weight, topk)" in latent
