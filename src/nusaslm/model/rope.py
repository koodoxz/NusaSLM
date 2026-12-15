"""REQ-SLM-003: Interleaved Rotary Positional Embeddings (RoPE) matching llama.cpp."""

from typing import Tuple
import torch


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0, device: torch.device | None = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables of shape (max_seq_len, head_dim // 2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rope_interleaved(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply interleaved (even, odd) RoPE matching llama.cpp's standard layout.

    q, k: (batch, n_heads, seq_len, head_dim)
    cos, sin: (seq_len, head_dim // 2)
    """
    seq_len = q.shape[2]
    c = cos[:seq_len].unsqueeze(0).unsqueeze(0)
    s = sin[:seq_len].unsqueeze(0).unsqueeze(0)

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        x_even = x_f32[..., 0::2]
        x_odd = x_f32[..., 1::2]
        out_even = x_even * c - x_odd * s
        out_odd = x_even * s + x_odd * c
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2).type_as(x)

    return _rotate(q), _rotate(k)
