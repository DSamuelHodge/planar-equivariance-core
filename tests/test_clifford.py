"""Equivariance, autograd, and Triton-vs-PyTorch parity tests for PlanarCliffordBlock & SphericalDyT."""

import pytest
import torch

from planar_eq import (
    EquivariantCliffordInteraction,
    PlanarCliffordBlock,
    SphericalDyT,
)
from planar_eq.core.triton_kernels import (
    HAS_TRITON,
    triton_clifford_interact,
    triton_spherical_dyt,
)


def _rand_orth(n: int, det_sign: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    if (torch.det(Q).item() > 0) != (det_sign > 0):
        Q[:, 0] *= -1
    return Q


def _apply_action(x: torch.Tensor, g: torch.Tensor, order: int) -> torch.Tensor:
    h = x
    for ax in range(order):
        h = torch.tensordot(h, g, dims=([ax + 2], [1]))
        ndim = h.ndim
        perm = list(range(ax + 2)) + [ndim - 1] + list(range(ax + 2, ndim - 1))
        h = h.permute(*perm).contiguous()
    return h


@pytest.mark.parametrize("order,dim_n", [(1, 3), (2, 3), (2, 4)])
def test_spherical_dyt_equivariance(order, dim_n):
    torch.manual_seed(0)
    dyt = SphericalDyT(channels=8, order=order, group="O(n)").double()
    Q = _rand_orth(dim_n, det_sign=-1, seed=3)
    x = torch.randn((4, 8) + (dim_n,) * order, dtype=torch.float64)
    lhs = dyt(_apply_action(x, Q, order))
    rhs = _apply_action(dyt(x), Q, order)
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("norm_type,safe_svd", [("dyt", True), ("rms", False)])
def test_planar_clifford_o3_reflection_equivariance(norm_type, safe_svd):
    torch.manual_seed(1)
    blk = PlanarCliffordBlock(
        channels=8, order=2, dim_n=3, group="O(n)", shifts=(1, 2), norm_type=norm_type, safe_svd=safe_svd
    ).double()
    Q = _rand_orth(3, det_sign=-1, seed=7)
    x = torch.randn(4, 8, 3, 3, dtype=torch.float64)
    lhs = blk(Q @ x @ Q.T)
    rhs = Q @ blk(x) @ Q.T
    assert torch.allclose(lhs, rhs, atol=1e-9, rtol=1e-9)


def test_planar_clifford_sn_permutation_equivariance():
    torch.manual_seed(2)
    blk = PlanarCliffordBlock(channels=8, order=2, dim_n=4, group="S_n", shifts=(1, 2), norm_type="dyt", safe_svd=True).double()
    P = torch.eye(4, dtype=torch.float64)[torch.tensor([2, 0, 3, 1])]
    x = torch.randn(4, 8, 4, 4, dtype=torch.float64)
    lhs = blk(P @ x @ P.T)
    rhs = P @ blk(x) @ P.T
    assert torch.allclose(lhs, rhs, atol=1e-9, rtol=1e-9)


def test_planar_clifford_autograd():
    torch.manual_seed(3)
    blk = PlanarCliffordBlock(channels=6, order=2, dim_n=3, group="O(n)", norm_type="dyt", safe_svd=True)
    x = torch.randn(3, 6, 3, 3, requires_grad=True)
    y = blk(x)
    y.pow(2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in blk.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="CUDA + Triton required")
def test_triton_spherical_dyt_fwd_bwd_parity():
    torch.manual_seed(10)
    B, C, P = 8, 16, 9
    x = torch.randn(B, C, P, device="cuda", requires_grad=True)
    alpha = torch.randn(C, device="cuda", requires_grad=True)
    gamma = torch.randn(C, device="cuda", requires_grad=True)
    g_out = torch.randn(B, C, P, device="cuda")

    # Triton
    y_tr = triton_spherical_dyt(x, alpha, gamma, 1e-6)
    gx_tr, ga_tr, gg_tr = torch.autograd.grad(y_tr, (x, alpha, gamma), g_out)

    # PyTorch reference
    r = (x.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
    y_pt = (gamma.view(1, C, 1) * torch.tanh(alpha.view(1, C, 1) * r) / r) * x
    gx_pt, ga_pt, gg_pt = torch.autograd.grad(y_pt, (x, alpha, gamma), g_out)

    assert torch.allclose(y_tr, y_pt, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gx_tr, gx_pt, atol=1e-4, rtol=1e-4)
    assert torch.allclose(ga_tr, ga_pt, atol=1e-4, rtol=1e-4)
    assert torch.allclose(gg_tr, gg_pt, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="CUDA + Triton required")
@pytest.mark.parametrize(
    "is_sn,use_comm,n,order",
    [
        (False, True, 3, 2),
        (False, False, 3, 4),
        (True, False, 4, 2),
    ],
)
def test_triton_clifford_interact_fwd_bwd_parity(is_sn, use_comm, n, order):
    torch.manual_seed(11)
    B, C = 4, 12
    P = n ** order
    shifts = (1, 2)
    shifts_t = torch.tensor(shifts, dtype=torch.int32, device="cuda")
    scale = float(P) ** -0.5

    z1 = torch.randn(B, C, P, device="cuda", requires_grad=True)
    z2 = torch.randn(B, C, P, device="cuda", requires_grad=True)

    y_tr = triton_clifford_interact(z1, z2, shifts_t, True, is_sn, use_comm, n, scale)
    g_out = torch.randn_like(y_tr)
    gz1_tr, gz2_tr = torch.autograd.grad(y_tr, (z1, z2), g_out)

    # PyTorch reference
    z1_sp = z1.reshape(B, C, *([n] * order))
    z2_sp = z2.reshape(B, C, *([n] * order))
    C_ctx = z2_sp - z1_sp
    sp_dims = tuple(range(2, 2 + order))
    feats = []
    for s in shifts:
        C_s = torch.roll(C_ctx, shifts=s, dims=1)
        z1_s = torch.roll(z1_sp, shifts=s, dims=1)
        if is_sn:
            feats.append(z1_sp * C_s - C_ctx * z1_s)
            feats.append(torch.nn.functional.silu(z1_sp * C_s))
        else:
            dot_uc = (z1_sp * C_s).sum(dim=sp_dims, keepdim=True) * scale
            dot_cu = (C_ctx * z1_s).sum(dim=sp_dims, keepdim=True) * scale
            feats.append(dot_uc * z1_s - dot_cu * z1_sp)
            feats.append(torch.nn.functional.silu(dot_uc) * z1_sp)
            if use_comm:
                feats.append(torch.matmul(z1_sp, C_s) - torch.matmul(C_s, z1_sp))
    y_pt = torch.cat(feats, dim=1).reshape(B, -1, P)
    gz1_pt, gz2_pt = torch.autograd.grad(y_pt, (z1, z2), g_out)

    assert torch.allclose(y_tr, y_pt, atol=1e-4, rtol=1e-4)
    assert torch.allclose(gz1_tr, gz1_pt, atol=1e-4, rtol=1e-4)
    assert torch.allclose(gz2_tr, gz2_pt, atol=1e-4, rtol=1e-4)
