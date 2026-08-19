"""The XLA FFI adapter's own bodies, driven at H != L.

`csrc/ffi_adapter.cuh` is the path Marin's JAX side calls. It is the only place in this repo where
the shared/hidden token width and the routed/latent one have to be tracked independently through a
scratch layout, a symmetric workspace, and two megakernel launches -- and it is the only path no
suite covered, because `mok.functional` is what every other test drives. Every other suite runs at
H == L, which is exactly how the last width bug (routed work sized from `d_y_shared.cols()`) reached
a rack.

`levanter_mok_bf16_{forward,backward}_exec` are the same functions the XLA handlers call, one layer
below the `ffi::Buffer` unwrapping, so what runs here is the adapter's real body: its scratch
bump-allocation, its aliasing of the `y`/`d_x` result buffers as the megakernel's shared outputs,
and its latent prologue/epilogue. The scratch buffers are allocated at exactly the size the `_v2`
queries report, so a disagreement between the query and the handler raises "scratch output is too
small" instead of silently overlapping views.
"""

import itertools

import torch
import torch.distributed as dist

from mok import _C
from mok import functional
from mok.functional import get_workspace

from .utils import (
    BF16_TOLERANCE,
    check_correctness,
    generate_inputs,
    generate_latent_inputs,
    latent_shapes,
    run_latent_reference_bf16,
    run_reference_bf16,
)


# Workspace ids only have to be unique within the process.
_workspace_ids = itertools.count(9000)

_LATENT_RESULT_NAMES = (
    "output",
    "d_x",
    "d_router_weights",
    "d_w_routed_gate",
    "d_w_routed_up",
    "d_w_routed_down",
    "d_w_shared_gate",
    "d_w_shared_up",
    "d_w_shared_down",
    "d_w_latent_down",
    "d_latent_norm_weight",
    "d_w_latent_up",
)


def _run_ffi_pair(
    config: functional.MoKConfig,
    workspace: functional.MoKWorkspace,
    *,
    x: torch.Tensor,
    topk_experts: torch.Tensor,
    router_weights: torch.Tensor,
    w_shared_gate: torch.Tensor,
    w_shared_up: torch.Tensor,
    w_shared_down: torch.Tensor,
    w_routed_gate: torch.Tensor,
    w_routed_up: torch.Tensor,
    w_routed_down: torch.Tensor,
    w_latent_down: torch.Tensor | None,
    latent_norm_weight: torch.Tensor | None,
    w_latent_up: torch.Tensor | None,
    eps: float,
    d_output: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Runs one forward/backward pair through the FFI adapter's bodies.

    Returns the results in `run_latent_reference_bf16`'s order, minus the three latent gradients
    when the latent projection is disabled.
    """
    device = workspace.device
    bf16, f32, i32 = torch.bfloat16, torch.float32, torch.int32

    num_local_tokens, shared_dim = x.shape
    topk = topk_experts.shape[1]
    num_local_experts, routed_intermediate, routed_dim = w_routed_gate.shape
    shared_intermediate = w_shared_gate.shape[0]
    capacity = workspace.schedule_capacity
    macrobatch = config.macrobatch_size
    minibatch = config.minibatch_size
    latent_enabled = w_latent_down is not None
    latent_size = routed_dim if latent_enabled else 0

    assert shared_dim == workspace.hidden_size
    assert routed_dim == workspace.routed_size
    if latent_enabled:
        # The two leaves are transposed in opposite directions relative to Marin's layout, so their
        # shapes are the cheapest available check that neither transpose was skipped.
        assert tuple(w_latent_down.shape) == (routed_dim, shared_dim)
        assert tuple(w_latent_up.shape) == (shared_dim, routed_dim)

    def empty(*shape: int, dtype: torch.dtype = bf16) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device=device)

    # Forward results. Index 0 is at the SHARED width and index 1 at the ROUTED one; conflating the
    # two is the single most confusable pair in this ABI.
    y = empty(num_local_tokens, shared_dim)
    x_routed = empty(macrobatch, routed_dim)
    gate_shared = empty(num_local_tokens, shared_intermediate)
    gate_routed = empty(macrobatch, routed_intermediate)
    up_shared = empty(num_local_tokens, shared_intermediate)
    up_routed = empty(macrobatch, routed_intermediate)
    hidden_shared = empty(num_local_tokens, shared_intermediate)
    hidden_routed = empty(macrobatch, routed_intermediate)
    schedule_peer_rank = empty(capacity, dtype=i32)
    schedule_peer_token_idx = empty(capacity, dtype=i32)
    num_tokens = empty(1, dtype=i32)
    tokens_per_expert = empty(num_local_experts, dtype=i32)

    # The latent axis is the zeroed one when the projection is off, which lands in a different
    # position for `down` than for `up`.
    latent_axis = routed_dim if latent_enabled else 0
    latent_down = w_latent_down if latent_enabled else empty(0, shared_dim)
    norm_gain = latent_norm_weight if latent_enabled else empty(0, dtype=f32)
    latent_up = w_latent_up if latent_enabled else empty(shared_dim, 0)
    latent_projected = empty(num_local_tokens, latent_axis)
    latent_rstd = empty(num_local_tokens if latent_enabled else 0, dtype=f32)
    latent_combined = empty(num_local_tokens, latent_axis)

    forward_bytes = _C.levanter_mok_bf16_forward_scratch_bytes_v2(
        num_local_tokens, shared_dim, latent_size, topk, num_local_experts,
        routed_intermediate, shared_intermediate, workspace.ep_size,
        macrobatch, minibatch, capacity,
    )
    backward_bytes = _C.levanter_mok_bf16_backward_scratch_bytes_v2(
        num_local_tokens, shared_dim, latent_size, topk, num_local_experts,
        routed_intermediate, shared_intermediate, workspace.ep_size,
        macrobatch, minibatch, capacity,
    )
    # Exactly the reported size: the handler's bump allocator must fit in what the query promised.
    forward_scratch = torch.empty(forward_bytes, dtype=torch.uint8, device=device)
    backward_scratch = torch.empty(backward_bytes, dtype=torch.uint8, device=device)

    workspace_id = next(_workspace_ids)
    _C.levanter_mok_register_workspace_v1(workspace_id, workspace, config)
    try:
        _C.levanter_mok_bf16_forward_exec(
            workspace_id,
            x, topk_experts.to(i32), router_weights,
            w_shared_gate, w_shared_up, w_shared_down,
            w_routed_gate, w_routed_up, w_routed_down,
            latent_down, norm_gain, latent_up,
            y, x_routed, gate_shared, gate_routed, up_shared, up_routed,
            hidden_shared, hidden_routed,
            schedule_peer_rank, schedule_peer_token_idx, num_tokens, tokens_per_expert,
            latent_projected, latent_rstd, latent_combined, forward_scratch,
            config.fwd_num_comm_sms, macrobatch, minibatch,
            config.all_gather_top_experts_chunk_bytes, latent_size, eps,
        )

        d_x = empty(num_local_tokens, shared_dim)
        d_router = empty(num_local_tokens, topk, dtype=f32)
        d_w_shared_gate = empty(shared_intermediate, shared_dim)
        d_w_shared_up = empty(shared_intermediate, shared_dim)
        d_w_shared_down = empty(shared_dim, shared_intermediate)
        d_w_routed_gate = empty(num_local_experts, routed_intermediate, routed_dim)
        d_w_routed_up = empty(num_local_experts, routed_intermediate, routed_dim)
        d_w_routed_down = empty(num_local_experts, routed_dim, routed_intermediate)
        d_latent_down = empty(latent_axis, shared_dim)
        d_norm_gain = empty(latent_axis, dtype=f32)
        d_latent_up = empty(shared_dim, latent_axis)

        _C.levanter_mok_bf16_backward_exec(
            workspace_id,
            d_output, x, router_weights,
            w_shared_gate, w_shared_up, w_shared_down,
            w_routed_gate, w_routed_up, w_routed_down,
            latent_down, norm_gain, latent_up,
            x_routed, gate_shared, gate_routed, up_shared, up_routed,
            hidden_shared, hidden_routed,
            schedule_peer_rank, schedule_peer_token_idx, num_tokens, tokens_per_expert,
            latent_projected, latent_rstd, latent_combined,
            d_x, d_router,
            d_w_shared_gate, d_w_shared_up, d_w_shared_down,
            d_w_routed_gate, d_w_routed_up, d_w_routed_down,
            d_latent_down, d_norm_gain, d_latent_up, backward_scratch,
            config.bwd_num_comm_sms, macrobatch, minibatch, latent_size, eps,
        )
    finally:
        _C.levanter_mok_close_workspace_v1(workspace_id)

    results = (y, d_x, d_router, d_w_routed_gate, d_w_routed_up, d_w_routed_down,
               d_w_shared_gate, d_w_shared_up, d_w_shared_down)
    if latent_enabled:
        results = results + (d_latent_down, d_norm_gain, d_latent_up)
    return results


def test_ffi_latent_bf16(context: tuple[int, int, torch.device]) -> None:
    """The FFI adapter with a latent projection: routed at L, shared at H, in one call.

    The shapes below include one where L == H ("Latent no narrowing"), which is what every other
    suite runs, and three where L < H, which is what the hero shape runs. A width confusion that
    only bites when H != L hangs rather than crashing, so a shape list that spans both is the point.
    """
    rank, world_size, device = context
    eps = 1e-6
    for shape in latent_shapes(world_size):
        (shape_name, num_experts, hidden_dim, latent_dim,
         intermediate_dim, shared_intermediate_dim, topk, num_local_tokens) = shape
        assert num_experts % world_size == 0
        num_local_experts = num_experts // world_size
        config = functional.MoKConfig(schedule_capacity_multiplier=1.5)
        workspace = get_workspace(
            config,
            dist.group.WORLD,
            device=device,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim,
            topk=topk,
            latent_size=latent_dim,
        )
        # Every symmetric buffer is sized at the ROUTED width; widening any of them to H is a
        # multi-gigabyte regression at the hero shape, not a rounding error.
        assert workspace.x_buffer.shape == (num_local_tokens, latent_dim)
        assert workspace.d_y_buffer.shape == (num_local_tokens, latent_dim)
        assert workspace.combine_buffer.shape == (num_local_tokens * topk, latent_dim)
        assert workspace.d_x_routed_buffer.shape == (num_local_tokens * topk, latent_dim)

        (x, topk_experts, router_weights, w_shared_gate, w_shared_up, w_shared_down,
         w_routed_gate, w_routed_up, w_routed_down, w_latent_down, latent_norm_weight,
         w_latent_up, d_output) = generate_latent_inputs(
            rank, device, num_experts, num_local_experts, topk, num_local_tokens,
            hidden_dim, latent_dim, intermediate_dim, shared_intermediate_dim,
        )

        actual = _run_ffi_pair(
            config,
            workspace,
            x=x,
            topk_experts=topk_experts,
            router_weights=router_weights,
            w_shared_gate=w_shared_gate,
            w_shared_up=w_shared_up,
            w_shared_down=w_shared_down,
            w_routed_gate=w_routed_gate,
            w_routed_up=w_routed_up,
            w_routed_down=w_routed_down,
            w_latent_down=w_latent_down,
            latent_norm_weight=latent_norm_weight,
            w_latent_up=w_latent_up,
            eps=eps,
            d_output=d_output,
        )
        reference = run_latent_reference_bf16(
            x, topk_experts, router_weights, w_shared_gate, w_shared_up, w_shared_down,
            w_routed_gate, w_routed_up, w_routed_down, w_latent_down, latent_norm_weight,
            w_latent_up, eps, d_output,
        )
        for name, expected, result in zip(_LATENT_RESULT_NAMES, reference, actual, strict=True):
            check_correctness(
                f"{shape_name}/{name}",
                expected,
                result,
                BF16_TOLERANCE,
                print_stats=rank == 0,
            )


def test_ffi_latent_disabled_bf16(context: tuple[int, int, torch.device]) -> None:
    """The `latent_size == 0` control arm through the same entry point.

    Marin runs this arm for `--latent-dim 0`, so it has to keep working: the latent operands become
    zero-length, the prologue and epilogue disappear, and the scratch layout grows back the (b, H)
    `y_shared` / `d_x_shared` the latent path does without.
    """
    rank, world_size, device = context
    num_experts = 2 * world_size
    num_local_experts = num_experts // world_size
    # The shared and routed intermediate widths differ here too: the adapter re-derives every
    # readiness-array size from them independently of the megakernel's allocating wrapper, and at
    # is == ir a swap between the two is byte-identical.
    hidden_dim, intermediate_dim, shared_intermediate_dim = 1024, 256, 512
    topk, num_local_tokens = 4, 512
    config = functional.MoKConfig(schedule_capacity_multiplier=1.5)
    workspace = get_workspace(
        config,
        dist.group.WORLD,
        device=device,
        num_local_tokens=num_local_tokens,
        hidden_size=hidden_dim,
        topk=topk,
    )
    assert workspace.routed_size == hidden_dim

    (x, topk_experts, router_weights, w_shared_gate, w_shared_up, w_shared_down,
     w_routed_gate, w_routed_up, w_routed_down, d_output) = generate_inputs(
        rank, device, num_experts, num_local_experts, topk, num_local_tokens,
        hidden_dim, intermediate_dim, shared_intermediate_dim,
    )

    actual = _run_ffi_pair(
        config,
        workspace,
        x=x,
        topk_experts=topk_experts,
        router_weights=router_weights,
        w_shared_gate=w_shared_gate,
        w_shared_up=w_shared_up,
        w_shared_down=w_shared_down,
        w_routed_gate=w_routed_gate,
        w_routed_up=w_routed_up,
        w_routed_down=w_routed_down,
        w_latent_down=None,
        latent_norm_weight=None,
        w_latent_up=None,
        eps=1e-6,
        d_output=d_output,
    )
    reference = run_reference_bf16(
        x, topk_experts, router_weights, w_shared_gate, w_shared_up, w_shared_down,
        w_routed_gate, w_routed_up, w_routed_down, d_output,
    )
    for name, expected, result in zip(_LATENT_RESULT_NAMES[:9], reference, actual, strict=True):
        check_correctness(
            f"latent-off/{name}",
            expected,
            result,
            BF16_TOLERANCE,
            print_stats=rank == 0,
        )
