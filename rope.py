                         
import torch 

import torch

class ROPE:
    def __init__(self, base=10000):
        self.base = base
         
    def build_cache(self, seq_len, head_dim, device="cpu"):
        assert head_dim % 2 == 0

        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, head_dim, 2, device=device) / head_dim)
        )

        positions = torch.arange(seq_len, device=device)
        theta = torch.einsum("p,i->p i", positions, inv_freq)

        sin = torch.sin(theta)
        cos = torch.cos(theta)

        sin = torch.repeat_interleave(sin, 2, dim=-1)
        cos = torch.repeat_interleave(cos, 2, dim=-1)

        return sin[None, None, :, :], cos[None, None, :, :]

    def rotate_half(self, x):
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def apply_rope(self, x, sin, cos):
        return (x * cos) + (self.rotate_half(x) * sin)

