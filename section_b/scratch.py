"""Rotary position embedding (RoPE), plain PyTorch, rotate-half layout (Hugging Face Llama style)."""
import torch


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """(x1, x2) -> (-x2, x1), where x1/x2 are the first/second halves of the last dim."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x: torch.Tensor, positions: torch.Tensor, base: float = 10000) -> torch.Tensor:
    """Apply RoPE.

    x:         (batch, heads, seq, head_dim), head_dim even.
    positions: integer tensor, (seq,) or (batch, seq).
    Dimension i is paired with i + head_dim/2 and rotated by angle pos * base**(-2i/head_dim).
    Returns a tensor with the same shape and dtype as x.
    """
    head_dim = x.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even")
    # Frequencies and angles in float32 for accuracy, regardless of x's dtype.
    i = torch.arange(0, head_dim // 2, device=x.device, dtype=torch.float32)
    inv_freq = float(base) ** (-2.0 * i / head_dim)                    # (head_dim/2,)
    angles = positions.to(device=x.device, dtype=torch.float32)[..., None] * inv_freq
    angles = torch.cat((angles, angles), dim=-1)                       # (seq, D) or (batch, seq, D)
    cos, sin = angles.cos(), angles.sin()
    if positions.dim() == 2:                                           # add the heads axis
        cos, sin = cos[:, None], sin[:, None]                          # (batch, 1, seq, D)
    out = x.float() * cos + _rotate_half(x.float()) * sin
    return out.to(x.dtype)
