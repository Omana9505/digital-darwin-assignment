"""Tests for scratch.apply_rope. Run: pytest -q test_scratch.py"""
import math

import pytest
import torch

from scratch import apply_rope


def reference_rope(x, positions, base=10000.0):
    """Slow, explicit per-pair reference: rotate (x[i], x[i + D/2]) by pos * base^(-2i/D)."""
    B, H, S, D = x.shape
    pos = positions if positions.dim() == 2 else positions[None].expand(B, S)
    out = torch.empty_like(x, dtype=torch.float64)
    xd = x.double()
    for b in range(B):
        for s in range(S):
            for i in range(D // 2):
                theta = pos[b, s].item() * base ** (-2 * i / D)
                c, sn = math.cos(theta), math.sin(theta)
                a, d = xd[b, :, s, i], xd[b, :, s, i + D // 2]
                out[b, :, s, i] = a * c - d * sn
                out[b, :, s, i + D // 2] = d * c + a * sn
    return out


def test_shape_and_dtype_preserved():
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(2, 4, 7, 16).to(dt)
        y = apply_rope(x, torch.arange(7))
        assert y.shape == x.shape and y.dtype == dt


def test_matches_explicit_reference_1d_positions():
    x = torch.randn(2, 3, 5, 8)
    pos = torch.tensor([0, 1, 5, 17, 100])
    assert torch.allclose(apply_rope(x, pos).double(), reference_rope(x, pos), atol=1e-4)


def test_matches_explicit_reference_2d_positions():
    x = torch.randn(2, 3, 4, 8)
    pos = torch.tensor([[0, 1, 2, 3], [10, 20, 30, 40]])
    assert torch.allclose(apply_rope(x, pos).double(), reference_rope(x, pos), atol=1e-4)


def test_1d_and_2d_positions_agree():
    x = torch.randn(3, 2, 6, 32)
    pos = torch.arange(6)
    assert torch.allclose(apply_rope(x, pos), apply_rope(x, pos[None].expand(3, 6)))


def test_position_zero_is_identity():
    x = torch.randn(1, 2, 3, 16)
    assert torch.allclose(apply_rope(x, torch.zeros(3, dtype=torch.long)), x)


def test_rotation_preserves_norm():
    x = torch.randn(2, 4, 9, 64)
    y = apply_rope(x, torch.arange(9) * 37)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-4)


def test_relative_position_property():
    """q_m . k_n depends only on (m - n)."""
    q, k = torch.randn(1, 1, 1, 64), torch.randn(1, 1, 1, 64)

    def score(m, n):
        return (apply_rope(q, torch.tensor([m])) * apply_rope(k, torch.tensor([n]))).sum()

    assert torch.allclose(score(5, 2), score(105, 102), atol=1e-3)
    assert torch.allclose(score(7, 7), score(0, 0), atol=1e-4)


def test_pairing_layout_is_rotate_half():
    """With D=4 and position 1: pairs are (0,2) with freq 1 and (1,3) with freq base^-0.5."""
    x = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]])
    y = apply_rope(x, torch.tensor([1]))
    assert torch.allclose(y.flatten(), torch.tensor([math.cos(1.0), 0.0, math.sin(1.0), 0.0]), atol=1e-6)


def test_custom_base_and_odd_dim_error():
    x = torch.randn(1, 1, 2, 8)
    assert not torch.allclose(apply_rope(x, torch.arange(2), base=10000), apply_rope(x, torch.arange(2), base=500000))
    with pytest.raises(ValueError):
        apply_rope(torch.randn(1, 1, 2, 7), torch.arange(2))
