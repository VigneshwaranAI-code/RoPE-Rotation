# Rotary Positional Embedding (RoPE) — From PyTorch Code to Math


<p align="center">
  <img src="ROPE+Math.png" width="900"/>
</p>

<p align="center">
  <b>Figure:</b> PyTorch RoPE implementation mapped directly to mathematical rotation
</p>
<a href="https://arxiv.org/abs/2104.09864">
  <button align="center">📄 View Research Paper</button>
</a>



This repository provides a **from-scratch PyTorch implementation of Rotary Positional Embeddings (RoPE)** and a **clear mathematical walkthrough** proving that the code is *exactly equivalent* to the underlying rotation geometry.

RoPE is used in most modern LLMs such as **LLaMA, GPT-NeoX, Mistral, Qwen**, and others to encode **relative positional information** efficiently.

---

## 🧠 What is RoPE?

Transformers do not have an inherent notion of sequence order.  
RoPE injects positional information by **rotating Query and Key vectors** in embedding space using **position-dependent angles**.

Key idea:
- Treat every pair of dimensions `(2i, 2i+1)` as a **2D vector**
- Rotate it by an angle proportional to token position

This preserves:
- Vector magnitude
- Dot-product structure
- Relative distances between tokens

---

## 📐 Mathematical Formulation

### Frequency Definition
For head dimension `d`:

\[
\omega_i = 10000^{-2i/d}
\]

---

### Rotation Angle
For token position `p`:

\[
\theta_{p,i} = p \cdot \omega_i
\]

---

### 2D Rotation (Core Equation)

For each embedding pair `(q_{2i}, q_{2i+1})`:

\[
\begin{aligned}
q'_{2i} &= q_{2i}\cos(\theta_{p,i}) - q_{2i+1}\sin(\theta_{p,i}) \\
q'_{2i+1} &= q_{2i}\sin(\theta_{p,i}) + q_{2i+1}\cos(\theta_{p,i})
\end{aligned}
\]

This is a **standard rotation matrix** applied independently to each dimension pair.

---

## 🧩 PyTorch Implementation

### Complete RoPE Class

```python
import torch

class ROPE:
    def UseRope(self, tokens, head_dim, device=None):
        # Step 1: Compute frequencies
        self.Frequence = 1.0 / (
            10000 ** (torch.arange(0, head_dim, 2, device=device) / head_dim)
        )

        # Step 2: Token positions
        self.position = torch.arange(tokens, device=device)

        # Step 3: Compute rotation angles (theta)
        self.theta = torch.einsum("p,i->p i", self.position, self.Frequence)

        # Step 4: Precompute sin & cos
        sin = torch.sin(self.theta)
        cos = torch.cos(self.theta)

        # Step 5: Duplicate for dimension pairs
        self.sin = torch.repeat_interleave(sin, 2, dim=-1)
        self.cos = torch.repeat_interleave(cos, 2, dim=-1)

        # Step 6: Expand for attention shape
        self.sin1 = self.sin[None, None, :, :]
        self.cos1 = self.cos[None, None, :, :]

        return self.sin1, self.cos1

    def rotate_half(self, x):
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def apply_rope(self, x, sin, cos):
        return (x * cos) + (self.rotate_half(x) * sin)
