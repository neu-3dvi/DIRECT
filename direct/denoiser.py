"""DIRECT denoiser: the denoising Transformer D_theta over a noisy motion window (direct/motion_repr.py) and the
closed-loop proprioceptive action head A_psi. With the world model (direct/networks.py) they form the composite motion
denoiser of the paper.

Tokens of D_theta (one token = d):
    tau         noise level, sinusoidal embedding -> MLP                                 1 token
    text        LLM2Vec sentence vector (or the learned null vector, for CFG)           1 token
    motion      x_tau = (1 - tau) x0 + tau eps over the L <= W frames of the window     L tokens, time 0..L-1
Every motion token gets a fixed sinusoidal encoding of its time plus a learned type vector. Windows of a batch are
padded to the longest one and the padded frames are masked out of attention, so the window length is given. The
action head A_psi (act_mlp) maps the denoised feature h_k of frame k and the robot's last H proprioceptive observations
to the 29 joint PD targets of control step k. The features of a window are computed once (features), the action head
runs every control step (act), so the actions are always conditioned on the current observations (closed loop).

Mixed precision: matmuls inside attention and MLP run in bf16; the residual stream, LayerNorms, the tau embedding and
the input projections stay fp32.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mdp import NUM_J
from .networks import RunningNorm, mlp, run_mlp


def sincos(pos: torch.Tensor, d: int) -> torch.Tensor:
    """(n,) positions -> (n, d) sinusoidal encoding."""
    freq = torch.exp(-math.log(10000.0) * torch.arange(d // 2, dtype=torch.float32, device=pos.device) / (d // 2))
    ang = pos.float().unsqueeze(-1) * freq
    return torch.cat((ang.sin(), ang.cos()), -1)


class Block(nn.Module):
    """Pre-norm transformer block with an fp32 residual stream and bf16 matmuls."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, h: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """mask (B,1,1,L) bool: the keys each token may attend to (None = all)."""
        B, L, d = h.shape
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q, k, v = self.qkv(self.ln1(h)).view(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            a = self.proj(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, L, d))
        h = h + a.float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m = self.fc2(F.gelu(self.fc1(self.ln2(h))))
        return h + m.float()


class DirectDenoiser(nn.Module):
    def __init__(self, W: int = 500, obs_H: int = 10, obs_dim: int = 0, frame_dim: int = 73, text_dim: int = 4096,
                 d: int = 768, layers: int = 12, heads: int = 6, head_hidden=(2048, 1024, 512, 256)):
        super().__init__()
        self.W, self.obs_H = W, obs_H
        self.x_norm, self.obs_norm = RunningNorm(frame_dim), RunningNorm(obs_dim)  # per feature, shared over time
        self.s_emb = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.text_proj = nn.Linear(text_dim, d)
        self.null_text = nn.Parameter(torch.zeros(text_dim))
        self.x_in = nn.Linear(frame_dim, d)
        self.tok_type = nn.Parameter(0.02 * torch.randn(3, d))  # tau, text, motion
        # (s_emb embeds the noise level tau)
        self.register_buffer("pe_x", sincos(torch.arange(0, W), d), persistent=False)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.act_mlp = mlp(d + obs_H * obs_dim, list(head_hidden), NUM_J)  # ELU, default init as SuperMimic
        with torch.no_grad():
            self.act_mlp[-1].weight.mul_(0.01)
            self.act_mlp[-1].bias.zero_()

    def norm_x(self, X):
        return self.x_norm(X)

    def features(self, x_s, s, text, drop, length) -> torch.Tensor:
        """Denoising Transformer D_theta: x_s (B,Lmax,73) normalized noisy windows x_tau, padded to the longest; s (B,)
        noise levels tau; text (B,4096); drop (B,) bool: use the null text; length (B,) valid frames per window.
        Returns the denoised per-frame features h (B,Lmax,d) (padded frames: unused)."""
        text = torch.where(drop.unsqueeze(-1), self.null_text.expand_as(text), text)
        Lx = x_s.shape[1]
        h = torch.cat((
            (self.s_emb(sincos(1000 * s, 256)) + self.tok_type[0]).unsqueeze(1),
            (self.text_proj(text) + self.tok_type[1]).unsqueeze(1),
            self.x_in(x_s) + self.pe_x[:Lx] + self.tok_type[2],
        ), 1)
        keep = torch.arange(-2, Lx, device=h.device) < length.unsqueeze(-1)  # the tau and text tokens are always kept
        for blk in self.blocks:
            h = blk(h, keep[:, None, None])
        return self.ln(h[:, 2:])

    def act(self, h_t, obs) -> torch.Tensor:
        """Action head A_psi for one control step: h_t (B,d) denoised feature of the frame; obs (B,obs_H,obs_dim) raw
        proprioceptive observation history. Returns the joint PD targets (B,29)."""
        return run_mlp(self.act_mlp, torch.cat((h_t, self.obs_norm(obs).flatten(-2)), -1))
