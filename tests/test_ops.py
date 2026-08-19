import itertools
import math

import torch
import torch.distributed as dist

from mok import functional
from mok.functional import get_workspace
from mok.ops import (
    LATENT_GEMM_AB,
    LATENT_GEMM_ABT,
    LATENT_GEMM_ATB,
    all_gather_top_experts,
    barrier_all,
    bwd_epilogue,
    dispatch_mlp_swiglu_combine_bwd_mxfp8,
    dispatch_mlp_swiglu_combine_bwd_bf16,
    dispatch_mlp_swiglu_combine_fwd_mxfp8,
    dispatch_mlp_swiglu_combine_fwd_bf16,
    fwd_epilogue,
    fwd_epilogue_routed,
    latent_gemm,
    latent_gemm_out,
    latent_rmsnorm_bwd,
    latent_rmsnorm_fwd,
    mxfp8_quantize,
    schedule,
)

from .utils import (
    check_correctness,
    generate_inputs,
    generate_topk_experts,
    latent_norm_row_counts,
    latent_shapes,
    mok_params,
    run_all_gather_top_experts_reference,
    run_bwd_epilogue_reference,
    run_forward_reference_bf16,
    run_fwd_epilogue_reference,
    run_fwd_epilogue_routed_reference,
    run_latent_rmsnorm_bwd_reference,
    run_latent_rmsnorm_fwd_reference,
    run_mxfp8_quantize_reference,
    run_reference_bf16,
    run_schedule_reference,
    shapes,
)

EXACT_TOLERANCE = (0.0, 0.0)
BF16_TOLERANCE = (0.5, 0.01)
MXFP8_TOLERANCE = (1.0, 0.1)
FORWARD_RESULT_NAMES = (
    "combine_buffer",
    "gate_shared",
    "up_shared",
    "hidden_shared",
    "y_shared",
)
BACKWARD_RESULT_NAMES = (
    "d_x",
    "d_router_weights",
    "d_w_routed_gate",
    "d_w_routed_up",
    "d_w_routed_down",
    "d_w_shared_gate",
    "d_w_shared_up",
    "d_w_shared_down",
)
MXFP8_RESULT_NAMES = (
    "normal",
    "normal_scales",
    "transposed",
    "transposed_scales",
)


def test_all_gather_top_experts(context: tuple[int, int, torch.device]) -> None:
    rank, world_size, device = context
    for shape in shapes(world_size):
        shape_name, num_experts, hidden_dim, _, topk, num_local_tokens = shape
        config = functional.MoKConfig(schedule_capacity_multiplier=1.5)
        workspace = get_workspace(
            config,
            dist.group.WORLD,
            device=device,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim,
            topk=topk,
        )
        topk_experts = generate_topk_experts(rank, device, num_experts, topk, num_local_tokens).to(torch.int32)

        all_gather_top_experts(
            topk_experts,
            workspace.all_gather_top_experts_buffer,
            workspace.all_gather_top_experts_buffer_multicast_ptr,
            rank,
            config.all_gather_top_experts_chunk_bytes,
        )
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )

        reference = run_all_gather_top_experts_reference(topk_experts)
        check_correctness(
            shape_name,
            reference,
            workspace.all_gather_top_experts_buffer,
            EXACT_TOLERANCE,
            print_stats=rank == 0,
        )

    num_experts = world_size
    hidden_dim = 256
    topk = 1
    num_local_tokens = 512
    config = functional.MoKConfig(schedule_capacity_multiplier=1.5)
    workspace = get_workspace(
        config,
        dist.group.WORLD,
        device=device,
        num_local_tokens=num_local_tokens,
        hidden_size=hidden_dim,
        topk=topk,
    )
    topk_experts = generate_topk_experts(
        rank, device, num_experts, topk, num_local_tokens).to(torch.int32)

    all_gather_top_experts(
        topk_experts,
        workspace.all_gather_top_experts_buffer,
        workspace.all_gather_top_experts_buffer_multicast_ptr,
        rank,
        16,
    )
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    reference = run_all_gather_top_experts_reference(topk_experts)
    check_correctness(
        "Minimum chunk bytes",
        reference,
        workspace.all_gather_top_experts_buffer,
        EXACT_TOLERANCE,
        print_stats=rank == 0,
    )

    valid_kwargs = {
        "top_experts": topk_experts,
        "all_gather_top_experts_buffer": workspace.all_gather_top_experts_buffer,
        "all_gather_top_experts_buffer_multicast_ptr":
            workspace.all_gather_top_experts_buffer_multicast_ptr,
        "rank": rank,
        "chunk_bytes": 16,
    }
    for failure_name, overrides, expected_exception in (
        ("top_experts dtype", {"top_experts": topk_experts.to(torch.int64)}, ValueError),
        (
            "all-gather buffer dtype",
            {"all_gather_top_experts_buffer":
             workspace.all_gather_top_experts_buffer.to(torch.int64)},
            TypeError,
        ),
        (
            "multicast pointer",
            {"all_gather_top_experts_buffer_multicast_ptr": 0},
            TypeError,
        ),
        ("rank", {"rank": world_size}, ValueError),
        ("chunk alignment", {"chunk_bytes": 15}, ValueError),
        ("chunk divisibility", {"chunk_bytes": 48}, ValueError),
    ):
        try:
            all_gather_top_experts(**(valid_kwargs | overrides))
        except expected_exception:
            pass
        else:
            raise AssertionError(f"{failure_name} should have failed")


def test_schedule(context: tuple[int, int, torch.device]) -> None:
    rank, world_size, device = context
    for shape in shapes(world_size):
        shape_name, num_experts, _, _, topk, num_local_tokens = shape
        assert num_experts % world_size == 0
        num_local_experts = num_experts // world_size
        schedule_capacity = num_local_tokens * topk * max(2, math.ceil(world_size * 1.5))
        topk_experts = generate_topk_experts(rank, device, num_experts, topk, num_local_tokens).to(torch.int32)
        topk_all = run_all_gather_top_experts_reference(topk_experts)

        actual = schedule(topk_all, num_local_experts, schedule_capacity, rank)
        reference = run_schedule_reference(topk_all, num_local_experts, schedule_capacity, rank)
        valid_tokens = reference[0] >= 0
        for name, expected, result in (
            ("peer_rank", reference[0], actual[0]),
            ("peer_token_idx", reference[1][valid_tokens], actual[1][valid_tokens]),
            ("num_tokens", reference[2], actual[2]),
            ("tokens_per_expert", reference[3], actual[3]),
        ):
            check_correctness(
                f"{shape_name}/{name}",
                expected,
                result,
                EXACT_TOLERANCE,
                print_stats=rank == 0,
            )

    num_local_experts = 1
    num_local_tokens = 512
    topk = 1
    schedule_capacity = num_local_tokens * topk
    route_pattern = torch.arange(
        num_local_tokens, dtype=torch.int32, device=device).remainder(world_size)
    topk_all = route_pattern.view(1, num_local_tokens, topk).expand(
        world_size, -1, -1).contiguous()

    actual = schedule(
        topk_all, num_local_experts, schedule_capacity, rank)
    reference = run_schedule_reference(
        topk_all, num_local_experts, schedule_capacity, rank)
    valid_tokens = reference[0] >= 0
    for name, expected, result in (
        ("peer_rank", reference[0], actual[0]),
        ("peer_token_idx", reference[1][valid_tokens], actual[1][valid_tokens]),
        ("num_tokens", reference[2], actual[2]),
        ("tokens_per_expert", reference[3], actual[3]),
    ):
        check_correctness(
            f"Minimum schedule capacity/{name}",
            expected,
            result,
            EXACT_TOLERANCE,
            print_stats=rank == 0,
        )

    valid_kwargs = {
        "topk_all": topk_all,
        "num_local_experts": num_local_experts,
        "schedule_capacity": schedule_capacity,
        "rank": rank,
    }
    for failure_name, overrides, expected_exception in (
        ("topk_all rank", {"topk_all": topk_all.squeeze(-1)}, ValueError),
        (
            "topk_all EP size",
            {"topk_all": topk_all[:1]},
            ValueError,
        ),
        ("local experts", {"num_local_experts": 0}, ValueError),
        ("schedule capacity zero", {"schedule_capacity": 0}, ValueError),
        ("schedule capacity alignment", {"schedule_capacity": 128}, ValueError),
        ("schedule capacity size", {"schedule_capacity": 256}, ValueError),
        ("rank", {"rank": world_size}, ValueError),
    ):
        try:
            schedule(**(valid_kwargs | overrides))
        except expected_exception:
            pass
        else:
            raise AssertionError(f"{failure_name} should have failed")


def test_mxfp8_quantize(context: tuple[int, int, torch.device]) -> None:
    rank, world_size, device = context
    for shape in shapes(world_size):
        shape_name, num_experts, hidden_dim, intermediate_dim, _, num_local_tokens = shape
        assert num_experts % world_size == 0
        num_local_experts = num_experts // world_size
        generator = torch.Generator(device=device).manual_seed(1234 + rank)
        input_shapes = (
            ("2D", (num_local_tokens, hidden_dim)),
            ("3D", (num_local_experts, intermediate_dim, hidden_dim)),
        )
        for input_name, input_shape in input_shapes:
            x_bf16 = torch.randn(
                input_shape,
                generator=generator,
                device=device,
                dtype=torch.bfloat16,
            )
            actual = mxfp8_quantize(x_bf16, True, True)
            reference = run_mxfp8_quantize_reference(x_bf16, True, True)
            for name, expected, result in zip(
                MXFP8_RESULT_NAMES, reference, actual, strict=True
            ):
                assert expected is not None
                assert result is not None
                if expected.dtype == torch.float8_e4m3fn:
                    expected = expected.view(torch.uint8)
                    result = result.view(torch.uint8)
                check_correctness(
                    f"{shape_name}/{input_name}/{name}",
                    expected,
                    result,
                    EXACT_TOLERANCE,
                    print_stats=rank == 0,
                )

    generator = torch.Generator(device=device).manual_seed(5678 + rank)
    x_bf16 = torch.randn(
        128, 128, generator=generator, device=device, dtype=torch.bfloat16)
    for layout_name, return_normal, return_transposed in (
        ("Normal only", True, False),
        ("Transposed only", False, True),
    ):
        actual = mxfp8_quantize(
            x_bf16, return_normal, return_transposed)
        reference = run_mxfp8_quantize_reference(
            x_bf16, return_normal, return_transposed)
        for name, expected, result in zip(
            MXFP8_RESULT_NAMES, reference, actual, strict=True
        ):
            if expected is None:
                assert result is None
                continue
            assert result is not None
            if expected.dtype == torch.float8_e4m3fn:
                expected = expected.view(torch.uint8)
                result = result.view(torch.uint8)
            check_correctness(
                f"{layout_name}/{name}",
                expected,
                result,
                EXACT_TOLERANCE,
                print_stats=rank == 0,
            )

    for failure_name, x, return_normal, return_transposed in (
        ("input rank", x_bf16.flatten(), True, True),
        (
            "row divisibility",
            torch.randn(127, 128, device=device, dtype=torch.bfloat16),
            True,
            True,
        ),
        (
            "column divisibility",
            torch.randn(128, 127, device=device, dtype=torch.bfloat16),
            True,
            True,
        ),
        ("missing layout", x_bf16, False, False),
    ):
        try:
            mxfp8_quantize(x, return_normal, return_transposed)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{failure_name} should have failed")


def test_dispatch_mlp_swiglu_combine_fwd_mxfp8(
    context: tuple[int, int, torch.device],
) -> None:
    rank, world_size, device = context
    for shape, params in itertools.product(shapes(world_size), mok_params()):
        shape_name, num_experts, hidden_dim, intermediate_dim, topk, num_local_tokens = shape
        params_name, fwd_num_comm_sms, bwd_num_comm_sms, minibatch_size, macrobatch_size = params
        assert num_experts % world_size == 0
        num_local_experts = num_experts // world_size
        config = functional.MoKConfig(
            fwd_num_comm_sms=fwd_num_comm_sms,
            bwd_num_comm_sms=bwd_num_comm_sms,
            minibatch_size=minibatch_size,
            macrobatch_size=macrobatch_size,
            schedule_capacity_multiplier=1.5,
        )
        workspace = get_workspace(
            config,
            dist.group.WORLD,
            device=device,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim,
            topk=topk,
        )
        inputs = generate_inputs(
            rank,
            device,
            num_experts,
            num_local_experts,
            topk,
            num_local_tokens,
            hidden_dim,
            intermediate_dim,
        )
        (
            x,
            topk_experts,
            _,
            w_shared_gate,
            w_shared_up,
            w_shared_down,
            w_routed_gate,
            w_routed_up,
            w_routed_down,
            _,
        ) = inputs
        mok_schedule = functional.build_schedule(
            workspace,
            config,
            topk_experts,
            num_local_experts=num_local_experts,
        )
        (
            w_routed_gate_fp8,
            w_routed_gate_sc,
            _,
            _,
        ) = mxfp8_quantize(w_routed_gate, True, False)
        (
            w_routed_up_fp8,
            w_routed_up_sc,
            _,
            _,
        ) = mxfp8_quantize(w_routed_up, True, False)
        (
            w_routed_down_fp8,
            w_routed_down_sc,
            _,
            _,
        ) = mxfp8_quantize(w_routed_down, True, False)

        workspace.x_buffer.copy_(x)
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )
        outputs = dispatch_mlp_swiglu_combine_fwd_mxfp8(
            workspace.x_buffer,
            workspace.x_buffer_ptrs,
            workspace.combine_buffer,
            workspace.combine_buffer_ptrs,
            w_shared_gate,
            w_routed_gate_fp8,
            w_routed_gate_sc,
            w_shared_up,
            w_routed_up_fp8,
            w_routed_up_sc,
            w_shared_down,
            w_routed_down_fp8,
            w_routed_down_sc,
            mok_schedule.peer_rank,
            mok_schedule.peer_token_idx,
            mok_schedule.num_tokens,
            mok_schedule.tokens_per_expert,
            topk,
            fwd_num_comm_sms,
            macrobatch_size,
            minibatch_size,
        )
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )
        actual = (
            workspace.combine_buffer,
            outputs[2],
            outputs[5],
            outputs[8],
            outputs[11],
        )
        reference = run_forward_reference_bf16(
            x,
            topk_experts,
            w_shared_gate,
            w_shared_up,
            w_shared_down,
            w_routed_gate,
            w_routed_up,
            w_routed_down,
        )
        for name, expected, result in zip(
            FORWARD_RESULT_NAMES, reference, actual, strict=True
        ):
            check_correctness(
                f"{shape_name}/{params_name}/{name}",
                expected,
                result,
                MXFP8_TOLERANCE,
                print_stats=rank == 0,
            )

    num_experts = world_size
    num_local_experts = 1
    hidden_dim = 256
    intermediate_dim = 256
    topk = 1
    num_local_tokens = 512
    config = functional.MoKConfig(
        fwd_num_comm_sms=2,
        bwd_num_comm_sms=2,
        minibatch_size=256,
        macrobatch_size=256,
        schedule_capacity_multiplier=1.5,
    )
    workspace = get_workspace(
        config,
        dist.group.WORLD,
        device=device,
        num_local_tokens=num_local_tokens,
        hidden_size=hidden_dim,
        topk=topk,
    )
    inputs = generate_inputs(
        rank,
        device,
        num_experts,
        num_local_experts,
        topk,
        num_local_tokens,
        hidden_dim,
        intermediate_dim,
    )
    (
        x,
        topk_experts,
        _,
        w_shared_gate,
        w_shared_up,
        w_shared_down,
        w_routed_gate,
        w_routed_up,
        w_routed_down,
        _,
    ) = inputs
    mok_schedule = functional.build_schedule(
        workspace,
        config,
        topk_experts,
        num_local_experts=num_local_experts,
    )
    w_routed_gate_fp8, w_routed_gate_sc, _, _ = mxfp8_quantize(
        w_routed_gate, True, False)
    w_routed_up_fp8, w_routed_up_sc, _, _ = mxfp8_quantize(
        w_routed_up, True, False)
    w_routed_down_fp8, w_routed_down_sc, _, _ = mxfp8_quantize(
        w_routed_down, True, False)
    workspace.x_buffer.copy_(x)
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    valid_kwargs = {
        "x": workspace.x_buffer,
        "x_ptrs": workspace.x_buffer_ptrs,
        "combine_buffer": workspace.combine_buffer,
        "combine_buffer_ptrs": workspace.combine_buffer_ptrs,
        "w_shared_gate": w_shared_gate,
        "w_routed_gate": w_routed_gate_fp8,
        "w_routed_gate_sc": w_routed_gate_sc,
        "w_shared_up": w_shared_up,
        "w_routed_up": w_routed_up_fp8,
        "w_routed_up_sc": w_routed_up_sc,
        "w_shared_down": w_shared_down,
        "w_routed_down": w_routed_down_fp8,
        "w_routed_down_sc": w_routed_down_sc,
        "schedule_peer_rank": mok_schedule.peer_rank,
        "schedule_peer_token_idx": mok_schedule.peer_token_idx,
        "num_tokens": mok_schedule.num_tokens,
        "tokens_per_expert": mok_schedule.tokens_per_expert,
        "topk": topk,
        "num_comm_sms": 2,
        "macrobatch_size": 256,
        "minibatch_size": 256,
    }

    outputs = dispatch_mlp_swiglu_combine_fwd_mxfp8(**valid_kwargs)
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    actual = (
        workspace.combine_buffer,
        outputs[2],
        outputs[5],
        outputs[8],
        outputs[11],
    )
    reference = run_forward_reference_bf16(
        x,
        topk_experts,
        w_shared_gate,
        w_shared_up,
        w_shared_down,
        w_routed_gate,
        w_routed_up,
        w_routed_down,
    )
    for name, expected, result in zip(
        FORWARD_RESULT_NAMES, reference, actual, strict=True
    ):
        check_correctness(
            f"All combined minimums/{name}",
            expected,
            result,
            MXFP8_TOLERANCE,
            print_stats=rank == 0,
        )

    for failure_name, overrides, expected_exception in (
        ("input rank", {"x": workspace.x_buffer.unsqueeze(0)}, ValueError),
        ("top-k", {"topk": 0}, ValueError),
        ("communication SMs", {"num_comm_sms": 1}, ValueError),
        ("minibatch alignment", {"minibatch_size": 128}, ValueError),
        ("macrobatch multiple", {"macrobatch_size": 384}, ValueError),
        ("pointer EP size", {"x_ptrs": workspace.x_buffer_ptrs[:-1]}, ValueError),
    ):
        try:
            dispatch_mlp_swiglu_combine_fwd_mxfp8(
                **(valid_kwargs | overrides))
        except expected_exception:
            pass
        else:
            raise AssertionError(f"{failure_name} should have failed")


def test_dispatch_mlp_swiglu_combine_fwd_bf16(
    context: tuple[int, int, torch.device],
) -> None:
    rank, world_size, device = context
    for shape, params in itertools.product(shapes(world_size), mok_params()):
        shape_name, num_experts, hidden_dim, intermediate_dim, topk, num_local_tokens = shape
        params_name, fwd_num_comm_sms, bwd_num_comm_sms, minibatch_size, macrobatch_size = params
        assert num_experts % world_size == 0
        num_local_experts = num_experts // world_size
        config = functional.MoKConfig(
            fwd_num_comm_sms=fwd_num_comm_sms,
            bwd_num_comm_sms=bwd_num_comm_sms,
            minibatch_size=minibatch_size,
            macrobatch_size=macrobatch_size,
            schedule_capacity_multiplier=1.5,
        )
        workspace = get_workspace(
            config,
            dist.group.WORLD,
            device=device,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim,
            topk=topk,
        )
        inputs = generate_inputs(
            rank,
            device,
            num_experts,
            num_local_experts,
            topk,
            num_local_tokens,
            hidden_dim,
            intermediate_dim,
        )
        (
            x,
            topk_experts,
            _,
            w_shared_gate,
            w_shared_up,
            w_shared_down,
            w_routed_gate,
            w_routed_up,
            w_routed_down,
            _,
        ) = inputs
        mok_schedule = functional.build_schedule(
            workspace,
            config,
            topk_experts,
            num_local_experts=num_local_experts,
        )

        workspace.x_buffer.copy_(x)
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )
        outputs = dispatch_mlp_swiglu_combine_fwd_bf16(
            workspace.x_buffer,
            workspace.x_buffer_ptrs,
            workspace.combine_buffer,
            workspace.combine_buffer_ptrs,
            w_shared_gate,
            w_routed_gate,
            w_shared_up,
            w_routed_up,
            w_shared_down,
            w_routed_down,
            mok_schedule.peer_rank,
            mok_schedule.peer_token_idx,
            mok_schedule.num_tokens,
            mok_schedule.tokens_per_expert,
            topk,
            fwd_num_comm_sms,
            macrobatch_size,
            minibatch_size,
        )
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )
        actual = (
            workspace.combine_buffer,
            outputs[1],
            outputs[3],
            outputs[5],
            outputs[7],
        )
        reference = run_forward_reference_bf16(
            x,
            topk_experts,
            w_shared_gate,
            w_shared_up,
            w_shared_down,
            w_routed_gate,
            w_routed_up,
            w_routed_down,
        )
        for name, expected, result in zip(
            FORWARD_RESULT_NAMES, reference, actual, strict=True
        ):
            check_correctness(
                f"{shape_name}/{params_name}/{name}",
                expected,
                result,
                BF16_TOLERANCE,
                print_stats=rank == 0,
            )

    num_experts = world_size
    num_local_experts = 1
    hidden_dim = 256
    intermediate_dim = 256
    topk = 1
    num_local_tokens = 512
    config = functional.MoKConfig(
        fwd_num_comm_sms=2,
        bwd_num_comm_sms=2,
        minibatch_size=256,
        macrobatch_size=256,
        schedule_capacity_multiplier=1.5,
    )
    workspace = get_workspace(
        config,
        dist.group.WORLD,
        device=device,
        num_local_tokens=num_local_tokens,
        hidden_size=hidden_dim,
        topk=topk,
    )
    inputs = generate_inputs(
        rank,
        device,
        num_experts,
        num_local_experts,
        topk,
        num_local_tokens,
        hidden_dim,
        intermediate_dim,
    )
    (
        x,
        topk_experts,
        _,
        w_shared_gate,
        w_shared_up,
        w_shared_down,
        w_routed_gate,
        w_routed_up,
        w_routed_down,
        _,
    ) = inputs
    mok_schedule = functional.build_schedule(
        workspace,
        config,
        topk_experts,
        num_local_experts=num_local_experts,
    )
    workspace.x_buffer.copy_(x)
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    valid_kwargs = {
        "x": workspace.x_buffer,
        "x_ptrs": workspace.x_buffer_ptrs,
        "combine_buffer": workspace.combine_buffer,
        "combine_buffer_ptrs": workspace.combine_buffer_ptrs,
        "w_shared_gate": w_shared_gate,
        "w_routed_gate": w_routed_gate,
        "w_shared_up": w_shared_up,
        "w_routed_up": w_routed_up,
        "w_shared_down": w_shared_down,
        "w_routed_down": w_routed_down,
        "schedule_peer_rank": mok_schedule.peer_rank,
        "schedule_peer_token_idx": mok_schedule.peer_token_idx,
        "num_tokens": mok_schedule.num_tokens,
        "tokens_per_expert": mok_schedule.tokens_per_expert,
        "topk": topk,
        "num_comm_sms": 2,
        "macrobatch_size": 256,
        "minibatch_size": 256,
    }

    outputs = dispatch_mlp_swiglu_combine_fwd_bf16(**valid_kwargs)
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    actual = (
        workspace.combine_buffer,
        outputs[1],
        outputs[3],
        outputs[5],
        outputs[7],
    )
    reference = run_forward_reference_bf16(
        x,
        topk_experts,
        w_shared_gate,
        w_shared_up,
        w_shared_down,
        w_routed_gate,
        w_routed_up,
        w_routed_down,
    )
    for name, expected, result in zip(
        FORWARD_RESULT_NAMES, reference, actual, strict=True
    ):
        check_correctness(
            f"All combined minimums/{name}",
            expected,
            result,
            BF16_TOLERANCE,
            print_stats=rank == 0,
        )

    for failure_name, overrides, expected_exception in (
        ("input rank", {"x": workspace.x_buffer.unsqueeze(0)}, ValueError),
        ("top-k", {"topk": 0}, ValueError),
        ("communication SMs", {"num_comm_sms": 1}, ValueError),
        ("minibatch alignment", {"minibatch_size": 128}, ValueError),
        ("macrobatch multiple", {"macrobatch_size": 384}, ValueError),
        ("pointer EP size", {"x_ptrs": workspace.x_buffer_ptrs[:-1]}, ValueError),
    ):
        try:
            dispatch_mlp_swiglu_combine_fwd_bf16(
                **(valid_kwargs | overrides))
        except expected_exception:
            pass
        else:
            raise AssertionError(f"{failure_name} should have failed")


def test_dispatch_mlp_swiglu_combine_bwd_mxfp8(
    context: tuple[int, int, torch.device],
) -> None:
    rank, world_size, device = context
    for shape, params in itertools.product(shapes(world_size), mok_params()):
        shape_name, num_experts, hidden_dim, intermediate_dim, topk, num_local_tokens = shape
        params_name, fwd_num_comm_sms, bwd_num_comm_sms, minibatch_size, macrobatch_size = params
        assert num_experts % world_size == 0
        num_local_experts = num_experts // world_size
        config = functional.MoKConfig(
            fwd_num_comm_sms=fwd_num_comm_sms,
            bwd_num_comm_sms=bwd_num_comm_sms,
            minibatch_size=minibatch_size,
            macrobatch_size=macrobatch_size,
            schedule_capacity_multiplier=1.5,
        )
        workspace = get_workspace(
            config,
            dist.group.WORLD,
            device=device,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim,
            topk=topk,
        )
        inputs = generate_inputs(
            rank,
            device,
            num_experts,
            num_local_experts,
            topk,
            num_local_tokens,
            hidden_dim,
            intermediate_dim,
        )
        (
            x,
            topk_experts,
            router_weights,
            w_shared_gate,
            w_shared_up,
            w_shared_down,
            w_routed_gate,
            w_routed_up,
            w_routed_down,
            d_output,
        ) = inputs
        mok_schedule = functional.build_schedule(
            workspace,
            config,
            topk_experts,
            num_local_experts=num_local_experts,
        )
        (
            w_routed_gate_fp8,
            w_routed_gate_sc,
            w_routed_gate_t_fp8,
            w_routed_gate_t_sc,
        ) = mxfp8_quantize(w_routed_gate, True, True)
        (
            w_routed_up_fp8,
            w_routed_up_sc,
            w_routed_up_t_fp8,
            w_routed_up_t_sc,
        ) = mxfp8_quantize(w_routed_up, True, True)
        (
            w_routed_down_fp8,
            w_routed_down_sc,
            w_routed_down_t_fp8,
            w_routed_down_t_sc,
        ) = mxfp8_quantize(w_routed_down, True, True)

        workspace.x_buffer.copy_(x)
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )
        (
            x_fp8_t_routed,
            x_sc_t_routed,
            gate_shared,
            gate_fp8_routed,
            gate_sc_routed,
            up_shared,
            up_fp8_routed,
            up_sc_routed,
            hidden_shared,
            hidden_fp8_t_routed,
            hidden_sc_t_routed,
            _,
            _,
        ) = dispatch_mlp_swiglu_combine_fwd_mxfp8(
            workspace.x_buffer,
            workspace.x_buffer_ptrs,
            workspace.combine_buffer,
            workspace.combine_buffer_ptrs,
            w_shared_gate,
            w_routed_gate_fp8,
            w_routed_gate_sc,
            w_shared_up,
            w_routed_up_fp8,
            w_routed_up_sc,
            w_shared_down,
            w_routed_down_fp8,
            w_routed_down_sc,
            mok_schedule.peer_rank,
            mok_schedule.peer_token_idx,
            mok_schedule.num_tokens,
            mok_schedule.tokens_per_expert,
            topk,
            fwd_num_comm_sms,
            macrobatch_size,
            minibatch_size,
        )
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )

        workspace.d_y_buffer.copy_(d_output)
        workspace.x_buffer.copy_(x)
        workspace.router_weight_buffer.copy_(router_weights)
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )
        outputs = dispatch_mlp_swiglu_combine_bwd_mxfp8(
            workspace.d_y_buffer,
            workspace.d_y_buffer_ptrs,
            workspace.d_x_routed_buffer,
            workspace.d_x_routed_buffer_ptrs,
            workspace.router_weight_buffer,
            workspace.router_weight_buffer_ptrs,
            workspace.d_router_weight_buffer,
            workspace.d_router_weight_buffer_ptrs,
            w_shared_gate,
            w_routed_gate_t_fp8,
            w_routed_gate_t_sc,
            w_shared_up,
            w_routed_up_t_fp8,
            w_routed_up_t_sc,
            w_shared_down,
            w_routed_down_t_fp8,
            w_routed_down_t_sc,
            x_fp8_t_routed,
            x_sc_t_routed,
            gate_shared,
            gate_fp8_routed,
            gate_sc_routed,
            up_shared,
            up_fp8_routed,
            up_sc_routed,
            hidden_shared,
            hidden_fp8_t_routed,
            hidden_sc_t_routed,
            workspace.x_buffer,
            workspace.x_buffer_ptrs,
            w_routed_gate_fp8,
            w_routed_gate_sc,
            w_routed_up_fp8,
            w_routed_up_sc,
            mok_schedule.peer_rank,
            mok_schedule.peer_token_idx,
            mok_schedule.num_tokens,
            mok_schedule.tokens_per_expert,
            topk,
            bwd_num_comm_sms,
            macrobatch_size,
            minibatch_size,
        )
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )
        actual = (
            run_bwd_epilogue_reference(outputs[0], workspace.d_x_routed_buffer),
            workspace.d_router_weight_buffer.clone(),
            outputs[13],
            outputs[15],
            outputs[17],
            outputs[12],
            outputs[14],
            outputs[16],
        )
        reference = run_reference_bf16(*inputs)[1:]
        for name, expected, result in zip(
            BACKWARD_RESULT_NAMES, reference, actual, strict=True
        ):
            check_correctness(
                f"{shape_name}/{params_name}/{name}",
                expected,
                result,
                MXFP8_TOLERANCE,
                print_stats=rank == 0,
            )

    num_experts = world_size
    num_local_experts = 1
    hidden_dim = 256
    intermediate_dim = 256
    topk = 1
    num_local_tokens = 512
    config = functional.MoKConfig(
        fwd_num_comm_sms=2,
        bwd_num_comm_sms=2,
        minibatch_size=256,
        macrobatch_size=256,
        schedule_capacity_multiplier=1.5,
    )
    workspace = get_workspace(
        config,
        dist.group.WORLD,
        device=device,
        num_local_tokens=num_local_tokens,
        hidden_size=hidden_dim,
        topk=topk,
    )
    inputs = generate_inputs(
        rank,
        device,
        num_experts,
        num_local_experts,
        topk,
        num_local_tokens,
        hidden_dim,
        intermediate_dim,
    )
    (
        x,
        topk_experts,
        router_weights,
        w_shared_gate,
        w_shared_up,
        w_shared_down,
        w_routed_gate,
        w_routed_up,
        w_routed_down,
        d_output,
    ) = inputs
    mok_schedule = functional.build_schedule(
        workspace,
        config,
        topk_experts,
        num_local_experts=num_local_experts,
    )
    (
        w_routed_gate_fp8,
        w_routed_gate_sc,
        w_routed_gate_t_fp8,
        w_routed_gate_t_sc,
    ) = mxfp8_quantize(w_routed_gate, True, True)
    (
        w_routed_up_fp8,
        w_routed_up_sc,
        w_routed_up_t_fp8,
        w_routed_up_t_sc,
    ) = mxfp8_quantize(w_routed_up, True, True)
    (
        w_routed_down_fp8,
        w_routed_down_sc,
        w_routed_down_t_fp8,
        w_routed_down_t_sc,
    ) = mxfp8_quantize(w_routed_down, True, True)
    workspace.x_buffer.copy_(x)
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    (
        x_fp8_t_routed,
        x_sc_t_routed,
        gate_shared,
        gate_fp8_routed,
        gate_sc_routed,
        up_shared,
        up_fp8_routed,
        up_sc_routed,
        hidden_shared,
        hidden_fp8_t_routed,
        hidden_sc_t_routed,
        _,
        _,
    ) = dispatch_mlp_swiglu_combine_fwd_mxfp8(
        workspace.x_buffer,
        workspace.x_buffer_ptrs,
        workspace.combine_buffer,
        workspace.combine_buffer_ptrs,
        w_shared_gate,
        w_routed_gate_fp8,
        w_routed_gate_sc,
        w_shared_up,
        w_routed_up_fp8,
        w_routed_up_sc,
        w_shared_down,
        w_routed_down_fp8,
        w_routed_down_sc,
        mok_schedule.peer_rank,
        mok_schedule.peer_token_idx,
        mok_schedule.num_tokens,
        mok_schedule.tokens_per_expert,
        topk,
        2,
        256,
        256,
    )
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    workspace.d_y_buffer.copy_(d_output)
    workspace.x_buffer.copy_(x)
    workspace.router_weight_buffer.copy_(router_weights)
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    valid_kwargs = {
        "d_y_buffer": workspace.d_y_buffer,
        "d_y_buffer_ptrs": workspace.d_y_buffer_ptrs,
        "d_x_routed_buffer": workspace.d_x_routed_buffer,
        "d_x_routed_buffer_ptrs": workspace.d_x_routed_buffer_ptrs,
        "router_weight_buffer": workspace.router_weight_buffer,
        "router_weight_buffer_ptrs": workspace.router_weight_buffer_ptrs,
        "d_router_weight_buffer": workspace.d_router_weight_buffer,
        "d_router_weight_buffer_ptrs":
            workspace.d_router_weight_buffer_ptrs,
        "w_shared_gate": w_shared_gate,
        "w_routed_gate_T": w_routed_gate_t_fp8,
        "w_routed_gate_T_sc": w_routed_gate_t_sc,
        "w_shared_up": w_shared_up,
        "w_routed_up_T": w_routed_up_t_fp8,
        "w_routed_up_T_sc": w_routed_up_t_sc,
        "w_shared_down": w_shared_down,
        "w_routed_down_T": w_routed_down_t_fp8,
        "w_routed_down_T_sc": w_routed_down_t_sc,
        "x_fp8_t_routed": x_fp8_t_routed,
        "x_sc_t_routed": x_sc_t_routed,
        "gate_shared": gate_shared,
        "gate_fp8_routed": gate_fp8_routed,
        "gate_sc_routed": gate_sc_routed,
        "up_shared": up_shared,
        "up_fp8_routed": up_fp8_routed,
        "up_sc_routed": up_sc_routed,
        "hidden_shared": hidden_shared,
        "hidden_fp8_t_routed": hidden_fp8_t_routed,
        "hidden_sc_t_routed": hidden_sc_t_routed,
        "x": workspace.x_buffer,
        "x_ptrs": workspace.x_buffer_ptrs,
        "w_routed_gate": w_routed_gate_fp8,
        "w_routed_gate_sc": w_routed_gate_sc,
        "w_routed_up": w_routed_up_fp8,
        "w_routed_up_sc": w_routed_up_sc,
        "schedule_peer_rank": mok_schedule.peer_rank,
        "schedule_peer_token_idx": mok_schedule.peer_token_idx,
        "num_tokens": mok_schedule.num_tokens,
        "tokens_per_expert": mok_schedule.tokens_per_expert,
        "topk": topk,
        "num_comm_sms": 2,
        "macrobatch_size": 256,
        "minibatch_size": 256,
    }

    outputs = dispatch_mlp_swiglu_combine_bwd_mxfp8(**valid_kwargs)
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    actual = (
        run_bwd_epilogue_reference(outputs[0], workspace.d_x_routed_buffer),
        workspace.d_router_weight_buffer.clone(),
        outputs[13],
        outputs[15],
        outputs[17],
        outputs[12],
        outputs[14],
        outputs[16],
    )
    reference = run_reference_bf16(*inputs)[1:]
    for name, expected, result in zip(
        BACKWARD_RESULT_NAMES, reference, actual, strict=True
    ):
        check_correctness(
            f"All combined minimums/{name}",
            expected,
            result,
            MXFP8_TOLERANCE,
            print_stats=rank == 0,
        )

    for failure_name, overrides, expected_exception in (
        ("input rank", {"x": workspace.x_buffer.unsqueeze(0)}, ValueError),
        ("top-k", {"topk": 0}, ValueError),
        ("communication SMs", {"num_comm_sms": 1}, ValueError),
        ("minibatch alignment", {"minibatch_size": 128}, ValueError),
        ("macrobatch multiple", {"macrobatch_size": 384}, ValueError),
        ("pointer EP size", {"x_ptrs": workspace.x_buffer_ptrs[:-1]}, ValueError),
        (
            "gradient output shape",
            {"d_y_buffer": workspace.d_y_buffer[:, :-1]},
            ValueError,
        ),
    ):
        try:
            dispatch_mlp_swiglu_combine_bwd_mxfp8(
                **(valid_kwargs | overrides))
        except expected_exception:
            pass
        else:
            raise AssertionError(f"{failure_name} should have failed")


def test_dispatch_mlp_swiglu_combine_bwd_bf16(
    context: tuple[int, int, torch.device],
) -> None:
    rank, world_size, device = context
    for shape, params in itertools.product(shapes(world_size), mok_params()):
        shape_name, num_experts, hidden_dim, intermediate_dim, topk, num_local_tokens = shape
        params_name, fwd_num_comm_sms, bwd_num_comm_sms, minibatch_size, macrobatch_size = params
        assert num_experts % world_size == 0
        num_local_experts = num_experts // world_size
        config = functional.MoKConfig(
            fwd_num_comm_sms=fwd_num_comm_sms,
            bwd_num_comm_sms=bwd_num_comm_sms,
            minibatch_size=minibatch_size,
            macrobatch_size=macrobatch_size,
            schedule_capacity_multiplier=1.5,
        )
        workspace = get_workspace(
            config,
            dist.group.WORLD,
            device=device,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim,
            topk=topk,
        )
        inputs = generate_inputs(
            rank,
            device,
            num_experts,
            num_local_experts,
            topk,
            num_local_tokens,
            hidden_dim,
            intermediate_dim,
        )
        (
            x,
            topk_experts,
            router_weights,
            w_shared_gate,
            w_shared_up,
            w_shared_down,
            w_routed_gate,
            w_routed_up,
            w_routed_down,
            d_output,
        ) = inputs
        mok_schedule = functional.build_schedule(
            workspace,
            config,
            topk_experts,
            num_local_experts=num_local_experts,
        )

        workspace.x_buffer.copy_(x)
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )
        (
            x_routed,
            gate_shared,
            gate_routed,
            up_shared,
            up_routed,
            hidden_shared,
            hidden_routed,
            _,
            _,
        ) = dispatch_mlp_swiglu_combine_fwd_bf16(
            workspace.x_buffer,
            workspace.x_buffer_ptrs,
            workspace.combine_buffer,
            workspace.combine_buffer_ptrs,
            w_shared_gate,
            w_routed_gate,
            w_shared_up,
            w_routed_up,
            w_shared_down,
            w_routed_down,
            mok_schedule.peer_rank,
            mok_schedule.peer_token_idx,
            mok_schedule.num_tokens,
            mok_schedule.tokens_per_expert,
            topk,
            fwd_num_comm_sms,
            macrobatch_size,
            minibatch_size,
        )
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )

        workspace.d_y_buffer.copy_(d_output)
        workspace.x_buffer.copy_(x)
        workspace.router_weight_buffer.copy_(router_weights)
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )
        outputs = dispatch_mlp_swiglu_combine_bwd_bf16(
            workspace.d_y_buffer,
            workspace.d_y_buffer_ptrs,
            workspace.d_x_routed_buffer,
            workspace.d_x_routed_buffer_ptrs,
            workspace.router_weight_buffer,
            workspace.router_weight_buffer_ptrs,
            workspace.d_router_weight_buffer,
            workspace.d_router_weight_buffer_ptrs,
            w_shared_gate,
            w_routed_gate,
            w_shared_up,
            w_routed_up,
            w_shared_down,
            w_routed_down,
            x_routed,
            gate_shared,
            gate_routed,
            up_shared,
            up_routed,
            hidden_shared,
            hidden_routed,
            workspace.x_buffer,
            workspace.x_buffer_ptrs,
            mok_schedule.peer_rank,
            mok_schedule.peer_token_idx,
            mok_schedule.num_tokens,
            mok_schedule.tokens_per_expert,
            topk,
            bwd_num_comm_sms,
            macrobatch_size,
            minibatch_size,
        )
        barrier_all(
            workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
        )
        actual = (
            run_bwd_epilogue_reference(outputs[0], workspace.d_x_routed_buffer),
            workspace.d_router_weight_buffer.clone(),
            outputs[10],
            outputs[12],
            outputs[14],
            outputs[9],
            outputs[11],
            outputs[13],
        )
        reference = run_reference_bf16(*inputs)[1:]
        for name, expected, result in zip(
            BACKWARD_RESULT_NAMES, reference, actual, strict=True
        ):
            check_correctness(
                f"{shape_name}/{params_name}/{name}",
                expected,
                result,
                BF16_TOLERANCE,
                print_stats=rank == 0,
            )

    num_experts = world_size
    num_local_experts = 1
    hidden_dim = 256
    intermediate_dim = 256
    topk = 1
    num_local_tokens = 512
    config = functional.MoKConfig(
        fwd_num_comm_sms=2,
        bwd_num_comm_sms=2,
        minibatch_size=256,
        macrobatch_size=256,
        schedule_capacity_multiplier=1.5,
    )
    workspace = get_workspace(
        config,
        dist.group.WORLD,
        device=device,
        num_local_tokens=num_local_tokens,
        hidden_size=hidden_dim,
        topk=topk,
    )
    inputs = generate_inputs(
        rank,
        device,
        num_experts,
        num_local_experts,
        topk,
        num_local_tokens,
        hidden_dim,
        intermediate_dim,
    )
    (
        x,
        topk_experts,
        router_weights,
        w_shared_gate,
        w_shared_up,
        w_shared_down,
        w_routed_gate,
        w_routed_up,
        w_routed_down,
        d_output,
    ) = inputs
    mok_schedule = functional.build_schedule(
        workspace,
        config,
        topk_experts,
        num_local_experts=num_local_experts,
    )
    workspace.x_buffer.copy_(x)
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    (
        x_routed,
        gate_shared,
        gate_routed,
        up_shared,
        up_routed,
        hidden_shared,
        hidden_routed,
        _,
        _,
    ) = dispatch_mlp_swiglu_combine_fwd_bf16(
        workspace.x_buffer,
        workspace.x_buffer_ptrs,
        workspace.combine_buffer,
        workspace.combine_buffer_ptrs,
        w_shared_gate,
        w_routed_gate,
        w_shared_up,
        w_routed_up,
        w_shared_down,
        w_routed_down,
        mok_schedule.peer_rank,
        mok_schedule.peer_token_idx,
        mok_schedule.num_tokens,
        mok_schedule.tokens_per_expert,
        topk,
        2,
        256,
        256,
    )
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    workspace.d_y_buffer.copy_(d_output)
    workspace.x_buffer.copy_(x)
    workspace.router_weight_buffer.copy_(router_weights)
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    valid_kwargs = {
        "d_y_buffer": workspace.d_y_buffer,
        "d_y_buffer_ptrs": workspace.d_y_buffer_ptrs,
        "d_x_routed_buffer": workspace.d_x_routed_buffer,
        "d_x_routed_buffer_ptrs": workspace.d_x_routed_buffer_ptrs,
        "router_weight_buffer": workspace.router_weight_buffer,
        "router_weight_buffer_ptrs": workspace.router_weight_buffer_ptrs,
        "d_router_weight_buffer": workspace.d_router_weight_buffer,
        "d_router_weight_buffer_ptrs":
            workspace.d_router_weight_buffer_ptrs,
        "w_shared_gate": w_shared_gate,
        "w_routed_gate": w_routed_gate,
        "w_shared_up": w_shared_up,
        "w_routed_up": w_routed_up,
        "w_shared_down": w_shared_down,
        "w_routed_down": w_routed_down,
        "x_routed": x_routed,
        "gate_shared": gate_shared,
        "gate_routed": gate_routed,
        "up_shared": up_shared,
        "up_routed": up_routed,
        "hidden_shared": hidden_shared,
        "hidden_routed": hidden_routed,
        "x": workspace.x_buffer,
        "x_ptrs": workspace.x_buffer_ptrs,
        "schedule_peer_rank": mok_schedule.peer_rank,
        "schedule_peer_token_idx": mok_schedule.peer_token_idx,
        "num_tokens": mok_schedule.num_tokens,
        "tokens_per_expert": mok_schedule.tokens_per_expert,
        "topk": topk,
        "num_comm_sms": 2,
        "macrobatch_size": 256,
        "minibatch_size": 256,
    }

    outputs = dispatch_mlp_swiglu_combine_bwd_bf16(**valid_kwargs)
    barrier_all(
        workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
        workspace.barrier_buffer_multicast_ptr, workspace.barrier_target
    )
    actual = (
        run_bwd_epilogue_reference(outputs[0], workspace.d_x_routed_buffer),
        workspace.d_router_weight_buffer.clone(),
        outputs[10],
        outputs[12],
        outputs[14],
        outputs[9],
        outputs[11],
        outputs[13],
    )
    reference = run_reference_bf16(*inputs)[1:]
    for name, expected, result in zip(
        BACKWARD_RESULT_NAMES, reference, actual, strict=True
    ):
        check_correctness(
            f"All combined minimums/{name}",
            expected,
            result,
            BF16_TOLERANCE,
            print_stats=rank == 0,
        )

    for failure_name, overrides, expected_exception in (
        ("input rank", {"x": workspace.x_buffer.unsqueeze(0)}, ValueError),
        ("top-k", {"topk": 0}, ValueError),
        ("communication SMs", {"num_comm_sms": 1}, ValueError),
        ("minibatch alignment", {"minibatch_size": 128}, ValueError),
        ("macrobatch multiple", {"macrobatch_size": 384}, ValueError),
        ("pointer EP size", {"x_ptrs": workspace.x_buffer_ptrs[:-1]}, ValueError),
        (
            "gradient output shape",
            {"d_y_buffer": workspace.d_y_buffer[:, :-1]},
            ValueError,
        ),
    ):
        try:
            dispatch_mlp_swiglu_combine_bwd_bf16(
                **(valid_kwargs | overrides))
        except expected_exception:
            pass
        else:
            raise AssertionError(f"{failure_name} should have failed")


def test_fwd_epilogue_routed(context: tuple[int, int, torch.device]) -> None:
    """The routed-only reduce, which is what a latent projection needs.

    With a latent projection the shared experts are wider than the combine buffer, so they cannot
    be folded in here. Reducing alone has to agree with the fused epilogue minus its shared term,
    which is checked directly below by adding the shared term back.
    """
    rank, world_size, device = context
    for shape in shapes(world_size):
        shape_name, _, hidden_dim, _, topk, num_local_tokens = shape
        generator = torch.Generator(device=device).manual_seed(4321 + rank)
        y_shared = torch.randn(
            num_local_tokens,
            hidden_dim,
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        combine_buffer = torch.randn(
            num_local_tokens * topk,
            hidden_dim,
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        topk_weights = torch.softmax(
            torch.randn(
                num_local_tokens,
                topk,
                generator=generator,
                device=device,
            ),
            dim=-1,
        )
        actual = fwd_epilogue_routed(combine_buffer, topk_weights)
        reference = run_fwd_epilogue_routed_reference(combine_buffer, topk_weights)
        check_correctness(
            f"{shape_name}-routed-only",
            reference,
            actual,
            BF16_TOLERANCE,
            print_stats=rank == 0,
        )
        # Adding the shared term back has to reproduce the fused epilogue.
        check_correctness(
            f"{shape_name}-routed-plus-shared",
            fwd_epilogue(y_shared, combine_buffer, topk_weights),
            (actual.float() + y_shared.float()).to(torch.bfloat16),
            BF16_TOLERANCE,
            print_stats=rank == 0,
        )


def test_fwd_epilogue(context: tuple[int, int, torch.device]) -> None:
    rank, world_size, device = context
    for shape in shapes(world_size):
        shape_name, _, hidden_dim, _, topk, num_local_tokens = shape
        generator = torch.Generator(device=device).manual_seed(1234 + rank)
        y_shared = torch.randn(
            num_local_tokens,
            hidden_dim,
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        combine_buffer = torch.randn(
            num_local_tokens * topk,
            hidden_dim,
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        topk_weights = torch.softmax(
            torch.randn(
                num_local_tokens,
                topk,
                generator=generator,
                device=device,
            ),
            dim=-1,
        )
        actual = fwd_epilogue(y_shared, combine_buffer, topk_weights)
        reference = run_fwd_epilogue_reference(y_shared, combine_buffer, topk_weights)
        check_correctness(
            shape_name,
            reference,
            actual,
            BF16_TOLERANCE,
            print_stats=rank == 0,
        )

    num_local_tokens = 512
    hidden_dim = 256
    shared_memory_limit = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    topk = (shared_memory_limit - 5120) // 4104
    generator = torch.Generator(device=device).manual_seed(5678 + rank)
    y_shared = torch.randn(
        num_local_tokens, hidden_dim, generator=generator,
        device=device, dtype=torch.bfloat16)
    combine_buffer = torch.randn(
        num_local_tokens * topk, hidden_dim, generator=generator,
        device=device, dtype=torch.bfloat16)
    topk_weights = torch.softmax(
        torch.randn(
            num_local_tokens, topk, generator=generator, device=device),
        dim=-1,
    )

    actual = fwd_epilogue(y_shared, combine_buffer, topk_weights)
    reference = run_fwd_epilogue_reference(
        y_shared, combine_buffer, topk_weights)
    check_correctness(
        "Maximum executable top-k",
        reference,
        actual,
        BF16_TOLERANCE,
        print_stats=rank == 0,
    )

    valid_kwargs = {
        "y_shared": y_shared,
        "combine_buffer": combine_buffer,
        "topk_weights": topk_weights,
    }
    for failure_name, overrides, expected_exception in (
        ("shared output rank", {"y_shared": y_shared.unsqueeze(0)}, ValueError),
        ("local token minimum", {"y_shared": y_shared[:256]}, ValueError),
        ("hidden alignment", {"y_shared": y_shared[:, :128]}, ValueError),
        (
            "top-k minimum",
            {
                "topk_weights": topk_weights[:, :0],
                "combine_buffer": combine_buffer[:0],
            },
            ValueError,
        ),
        (
            "top-k maximum",
            {"topk_weights": topk_weights.new_empty(
                num_local_tokens, 256)},
            ValueError,
        ),
        (
            "combine shape",
            {"combine_buffer": combine_buffer[:-1]},
            ValueError,
        ),
    ):
        try:
            fwd_epilogue(**(valid_kwargs | overrides))
        except expected_exception:
            pass
        else:
            raise AssertionError(f"{failure_name} should have failed")


def test_bwd_epilogue(context: tuple[int, int, torch.device]) -> None:
    rank, world_size, device = context
    for shape in shapes(world_size):
        shape_name, _, hidden_dim, _, topk, num_local_tokens = shape
        generator = torch.Generator(device=device).manual_seed(1234 + rank)
        d_x_shared = torch.randn(
            num_local_tokens,
            hidden_dim,
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        d_x_routed_buffer = torch.randn(
            num_local_tokens * topk,
            hidden_dim,
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        actual = bwd_epilogue(d_x_shared, d_x_routed_buffer)
        reference = run_bwd_epilogue_reference(d_x_shared, d_x_routed_buffer)
        check_correctness(
            shape_name,
            reference,
            actual,
            BF16_TOLERANCE,
            print_stats=rank == 0,
        )

    num_local_tokens = 512
    hidden_dim = 256
    topk = 55
    generator = torch.Generator(device=device).manual_seed(5678 + rank)
    d_x_shared = torch.randn(
        num_local_tokens, hidden_dim, generator=generator,
        device=device, dtype=torch.bfloat16)
    d_x_routed_buffer = torch.randn(
        num_local_tokens * topk, hidden_dim, generator=generator,
        device=device, dtype=torch.bfloat16)

    actual = bwd_epilogue(d_x_shared, d_x_routed_buffer)
    reference = run_bwd_epilogue_reference(
        d_x_shared, d_x_routed_buffer)
    check_correctness(
        "Large top-k",
        reference,
        actual,
        BF16_TOLERANCE,
        print_stats=rank == 0,
    )

    # CUDA limits grid.y to 65,535. This shape exercises the flattened launch
    # indexing required by Grug MoE's 65,536-token local batch.
    boundary_tokens = 65_536
    boundary_hidden_dim = 256
    d_x_shared_boundary = torch.ones(
        boundary_tokens, boundary_hidden_dim, device=device, dtype=torch.bfloat16
    )
    d_x_routed_boundary = torch.ones_like(d_x_shared_boundary)
    actual_boundary = bwd_epilogue(d_x_shared_boundary, d_x_routed_boundary)
    torch.testing.assert_close(
        actual_boundary,
        torch.full_like(actual_boundary, 2),
        rtol=0,
        atol=0,
    )

    valid_kwargs = {
        "d_x_shared": d_x_shared,
        "d_x_routed_buffer": d_x_routed_buffer,
    }
    for failure_name, overrides, expected_exception in (
        (
            "shared gradient rank",
            {"d_x_shared": d_x_shared.unsqueeze(0)},
            ValueError,
        ),
        (
            "local token minimum",
            {"d_x_shared": d_x_shared[:256]},
            ValueError,
        ),
        (
            "hidden alignment",
            {"d_x_shared": d_x_shared[:, :128]},
            ValueError,
        ),
        (
            "routed gradient rank",
            {"d_x_routed_buffer": d_x_routed_buffer.flatten()},
            ValueError,
        ),
        (
            "top-k minimum",
            {"d_x_routed_buffer": d_x_routed_buffer[:0]},
            ValueError,
        ),
        (
            "routed gradient shape",
            {"d_x_routed_buffer": d_x_routed_buffer[:-1]},
            ValueError,
        ),
    ):
        try:
            bwd_epilogue(**(valid_kwargs | overrides))
        except expected_exception:
            pass
        else:
            raise AssertionError(f"{failure_name} should have failed")


def test_latent_gemm(context: tuple[int, int, torch.device]) -> None:
    """The one BF16 GEMM every latent projection runs, in all three operand forms.

    The weight layouts are picked so that neither direction needs a materialized transpose, which
    means the forward, the dgrad and the wgrad each land on a different form. All three are checked
    here against torch, in both the plain-store and accumulating variants.
    """
    rank, world_size, device = context
    cases = (  # (name, M, N, K)
        ("512x1024x2048", 512, 1024, 2048),
        ("768x256x6144", 768, 256, 6144),
        ("256x3072x512", 256, 3072, 512),
    )
    for name, m, n, k in cases:
        generator = torch.Generator(device=device).manual_seed(9876 + rank)

        def sample(*shape: int) -> torch.Tensor:
            return torch.randn(*shape, generator=generator, device=device, dtype=torch.bfloat16) * shape[-1] ** -0.5

        a_mk, b_nk, b_kn, a_km = sample(m, k), sample(n, k), sample(k, n), sample(k, m)
        base = sample(m, n)
        for mode_name, mode, a, b, reference in (
            ("ABt", LATENT_GEMM_ABT, a_mk, b_nk, a_mk.float() @ b_nk.float().T),
            ("AB", LATENT_GEMM_AB, a_mk, b_kn, a_mk.float() @ b_kn.float()),
            ("AtB", LATENT_GEMM_ATB, a_km, b_kn, a_km.float().T @ b_kn.float()),
        ):
            check_correctness(
                f"{name}/{mode_name}",
                reference.to(torch.bfloat16),
                latent_gemm(a, b, mode),
                BF16_TOLERANCE,
                print_stats=rank == 0,
            )
            accumulated = base.clone()
            latent_gemm_out(accumulated, a, b, mode, True)
            check_correctness(
                f"{name}/{mode_name}-accumulate",
                (base.float() + reference).to(torch.bfloat16),
                accumulated,
                BF16_TOLERANCE,
                print_stats=rank == 0,
            )


def test_latent_rmsnorm(context: tuple[int, int, torch.device]) -> None:
    """The fused prologue norm and the fused backward that reduces the routed rows with it.

    The backward reference differentiates a plain torch RMSNorm with autograd, so this is a real
    gradient check on the kernel rather than a restatement of its own arithmetic.

    The row counts from `latent_norm_row_counts` are here and not in `latent_shapes` because the
    backward's across-token block loop is the only thing they exercise, and every other latent
    suite would pay for them. Both of that loop's outputs are checked at every one of them: the
    `d_weight` the loop accumulates in shared memory, and the `d_p` that depends on the shared
    `d_out` buffer being resynchronized before it is refilled.
    """
    rank, world_size, device = context
    eps = 1e-6
    cases = [
        (shape_name, latent_dim, topk, num_local_tokens)
        for shape_name, _, _, latent_dim, _, _, topk, num_local_tokens in latent_shapes(world_size)
    ] + list(latent_norm_row_counts())
    for shape_name, latent_dim, topk, num_local_tokens in cases:
        generator = torch.Generator(device=device).manual_seed(5678 + rank)
        projected = torch.randn(
            num_local_tokens, latent_dim, generator=generator, device=device, dtype=torch.bfloat16)
        norm_weight = 1.0 + 0.1 * torch.randn(
            latent_dim, generator=generator, device=device, dtype=torch.float32)
        d_routed_buffer = torch.randn(
            num_local_tokens * topk, latent_dim,
            generator=generator, device=device, dtype=torch.bfloat16) * latent_dim**-0.5

        out = torch.empty_like(projected)
        rstd = latent_rmsnorm_fwd(out, projected, norm_weight, eps)
        reference_out, reference_rstd = run_latent_rmsnorm_fwd_reference(projected, norm_weight, eps)
        check_correctness(f"{shape_name}/rmsnorm-fwd", reference_out, out, BF16_TOLERANCE,
                          print_stats=rank == 0)
        check_correctness(f"{shape_name}/rmsnorm-rstd", reference_rstd, rstd, BF16_TOLERANCE,
                          print_stats=rank == 0)

        d_projected, d_norm_weight = latent_rmsnorm_bwd(
            d_routed_buffer, projected, rstd, norm_weight, topk)
        reference_d_projected, reference_d_norm_weight = run_latent_rmsnorm_bwd_reference(
            d_routed_buffer, projected, norm_weight, topk, eps)
        check_correctness(f"{shape_name}/rmsnorm-bwd-d_projected", reference_d_projected,
                          d_projected, BF16_TOLERANCE, print_stats=rank == 0)
        check_correctness(f"{shape_name}/rmsnorm-bwd-d_norm_weight", reference_d_norm_weight,
                          d_norm_weight, BF16_TOLERANCE, print_stats=rank == 0)


def test_latent_projections_autograd(context: tuple[int, int, torch.device]) -> None:
    """The fused prologue and epilogue composed exactly as `functional` composes them, against autograd.

    This is the gradient check that matters: a small torch model does the same down-projection, norm,
    router-weighted reduce and up-projection, torch differentiates it, and every gradient the fused
    kernels produce is compared to what autograd says. The routed experts are replaced by an identity
    so that only the two projections are under test.
    """
    rank, world_size, device = context
    eps = 1e-6
    for shape_name, _, hidden_dim, latent_dim, _, _, topk, num_local_tokens in latent_shapes(world_size):
        generator = torch.Generator(device=device).manual_seed(2468 + rank)
        x = torch.randn(num_local_tokens, hidden_dim, generator=generator, device=device, dtype=torch.bfloat16)
        w_down = torch.randn(latent_dim, hidden_dim, generator=generator, device=device, dtype=torch.bfloat16) * hidden_dim**-0.5
        norm_weight = 1.0 + 0.1 * torch.randn(latent_dim, generator=generator, device=device, dtype=torch.float32)
        w_up = torch.randn(hidden_dim, latent_dim, generator=generator, device=device, dtype=torch.bfloat16) * latent_dim**-0.5
        # Stands in for the routed experts' output, which the fused path never sees at hidden width.
        combine_buffer = torch.randn(
            num_local_tokens * topk, latent_dim,
            generator=generator, device=device, dtype=torch.bfloat16) * latent_dim**-0.5
        topk_weights = torch.softmax(
            torch.randn(num_local_tokens, topk, generator=generator, device=device), dim=-1)
        y_shared = torch.randn(
            num_local_tokens, hidden_dim, generator=generator, device=device, dtype=torch.bfloat16)
        d_output = torch.randn(
            num_local_tokens, hidden_dim, generator=generator, device=device, dtype=torch.bfloat16) * hidden_dim**-0.5
        # The gradient the routed experts would send back, one row per route.
        d_x_routed_buffer = torch.randn(
            num_local_tokens * topk, latent_dim,
            generator=generator, device=device, dtype=torch.bfloat16) * latent_dim**-0.5

        # Fused forward: prologue, then epilogue on top of the shared experts' output in place.
        projected = latent_gemm(x, w_down, LATENT_GEMM_ABT)
        routed_x = torch.empty_like(projected)
        rstd = latent_rmsnorm_fwd(routed_x, projected, norm_weight, eps)
        combined = fwd_epilogue_routed(combine_buffer, topk_weights)
        output = y_shared.clone()
        latent_gemm_out(output, combined, w_up, LATENT_GEMM_ABT, True)

        # Fused backward.
        d_combined = latent_gemm(d_output, w_up, LATENT_GEMM_AB)
        d_w_up = latent_gemm(d_output, combined, LATENT_GEMM_ATB)
        d_projected, d_norm_weight = latent_rmsnorm_bwd(
            d_x_routed_buffer, projected, rstd, norm_weight, topk)
        d_w_down = latent_gemm(d_projected, x, LATENT_GEMM_ATB)
        d_x = torch.zeros_like(x)
        latent_gemm_out(d_x, d_projected, w_down, LATENT_GEMM_AB, True)

        # Autograd reference over the same composition.
        x_leaf = x.detach().requires_grad_()
        w_down_leaf = w_down.detach().requires_grad_()
        norm_weight_leaf = norm_weight.detach().requires_grad_()
        w_up_leaf = w_up.detach().requires_grad_()
        combined_leaf = combined.detach().requires_grad_()

        reference_projected = x_leaf @ w_down_leaf.T
        reference_rstd = torch.rsqrt(reference_projected.float().pow(2).mean(-1, keepdim=True) + eps)
        reference_normalized = reference_projected.float() * reference_rstd * norm_weight_leaf
        reference_expanded = combined_leaf @ w_up_leaf.T
        reference_output = (y_shared.float() + reference_expanded.float()).to(torch.bfloat16)
        reference_combined = run_fwd_epilogue_routed_reference(combine_buffer, topk_weights)

        reference_d_combined, reference_d_w_up = torch.autograd.grad(
            reference_expanded, (combined_leaf, w_up_leaf), d_output)
        reference_d_normalized = d_x_routed_buffer.view(
            num_local_tokens, topk, latent_dim).float().sum(dim=1)
        reference_d_x, reference_d_w_down, reference_d_norm_weight = torch.autograd.grad(
            reference_normalized, (x_leaf, w_down_leaf, norm_weight_leaf), reference_d_normalized)

        for name, reference, actual, tolerance in (
            ("projected", reference_projected, projected, BF16_TOLERANCE),
            ("routed_x", reference_normalized.to(torch.bfloat16), routed_x, BF16_TOLERANCE),
            ("rstd", reference_rstd.squeeze(1), rstd, BF16_TOLERANCE),
            ("combined", reference_combined, combined, BF16_TOLERANCE),
            ("output", reference_output, output, BF16_TOLERANCE),
            ("d_combined", reference_d_combined, d_combined, BF16_TOLERANCE),
            ("d_w_up", reference_d_w_up, d_w_up, BF16_TOLERANCE),
            ("d_w_down", reference_d_w_down, d_w_down, BF16_TOLERANCE),
            ("d_norm_weight", reference_d_norm_weight, d_norm_weight, BF16_TOLERANCE),
            ("d_x", reference_d_x, d_x, BF16_TOLERANCE),
        ):
            check_correctness(f"{shape_name}/{name}", reference, actual, tolerance,
                              print_stats=rank == 0)
