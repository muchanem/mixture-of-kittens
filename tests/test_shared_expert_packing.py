import torch
import torch.nn.functional as F


def _shared_expert(
    x: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    return (F.silu(x @ gate.T) * (x @ up.T)) @ down.T


def test_two_shared_experts_pack_into_one_wide_branch() -> None:
    generator = torch.Generator().manual_seed(1234)
    x = torch.randn(
        7, 12, generator=generator, dtype=torch.float64, requires_grad=True
    )
    gates = tuple(
        torch.randn(
            5, 12, generator=generator, dtype=torch.float64, requires_grad=True
        )
        for _ in range(2)
    )
    ups = tuple(
        torch.randn(
            5, 12, generator=generator, dtype=torch.float64, requires_grad=True
        )
        for _ in range(2)
    )
    downs = tuple(
        torch.randn(
            12, 5, generator=generator, dtype=torch.float64, requires_grad=True
        )
        for _ in range(2)
    )

    separate = sum(
        _shared_expert(x, gate, up, down)
        for gate, up, down in zip(gates, ups, downs, strict=True)
    )
    packed = _shared_expert(
        x,
        torch.cat(gates, dim=0),
        torch.cat(ups, dim=0),
        torch.cat(downs, dim=1),
    )

    torch.testing.assert_close(packed, separate, rtol=1e-12, atol=1e-12)

    grad_output = torch.randn(
        packed.shape, generator=generator, dtype=torch.float64
    )
    leaves = (x, *gates, *ups, *downs)
    separate_grads = torch.autograd.grad(
        separate, leaves, grad_output, retain_graph=True
    )
    packed_grads = torch.autograd.grad(packed, leaves, grad_output)
    for packed_grad, separate_grad in zip(
        packed_grads, separate_grads, strict=True
    ):
        torch.testing.assert_close(
            packed_grad, separate_grad, rtol=1e-12, atol=1e-12
        )
