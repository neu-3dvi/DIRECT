from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .kinematics import G1Kinematics
from .rotations import mat_to_6d, quat_slerp, quat_to_mat, yaw_mat

NFEATS = 107


def resample(root_p, root_q, q, lengths, fps_in: float, fps_out: float):
    """Linear interpolation of positions and joint angles, slerp of the root quaternion (wxyz), of a padded batch
    (N, T, .) with lengths (N,) -> (N, T', .) and the resampled lengths (N,); frames past a motion's length repeat its
    last frame."""
    n = torch.floor((lengths - 1).float() * (fps_out / fps_in)).long() + 1
    t = torch.arange(int(n.max()), device=root_p.device, dtype=torch.float32) * (fps_in / fps_out)
    last = (lengths - 1).unsqueeze(1)
    i0 = torch.minimum(t.floor().long().unsqueeze(0), last)
    i1 = torch.minimum(i0 + 1, last)
    a = (t - t.floor()).unsqueeze(0).expand_as(i0)
    a = torch.where(i0 == last, torch.zeros_like(a), a).unsqueeze(-1)
    g = lambda x, i: torch.gather(x, 1, i.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    p = g(root_p, i0) * (1 - a) + g(root_p, i1) * a
    qq = g(q, i0) * (1 - a) + g(q, i1) * a
    rq = quat_slerp(g(root_q, i0), g(root_q, i1), a.squeeze(-1))
    return p, rq, qq, n


def g1_features(kin: G1Kinematics, root_p, root_q, q, lengths, fps_in: float = 50.0, fps_out: float = 20.0):
    """Padded batch: (N, T, 3) root position [m], (N, T, 4) root quaternion wxyz, (N, T, 29) joint angles [rad],
    (N,) lengths -> (N, T' - 1, 107) features and their lengths (N,)."""
    p, rq, qq, n = resample(root_p.float(), root_q.float(), q.float(), lengths, fps_in, fps_out)
    dt = 1.0 / fps_out
    R = quat_to_mat(rq)
    H = yaw_mat(R)
    Ht = H.transpose(-1, -2)
    yaw = torch.atan2(H[..., 1, 0], H[..., 0, 0])
    dyaw = torch.remainder(yaw[:, 1:] - yaw[:, :-1] + math.pi, 2 * math.pi) - math.pi
    v_loc = (Ht[:, :-1] @ (p[:, 1:] - p[:, :-1]).unsqueeze(-1)).squeeze(-1) / dt
    tilt = mat_to_6d(Ht @ R)
    zeros = torch.zeros_like(p)
    bp = kin.forward(p, R, zeros, zeros, qq, torch.zeros_like(qq))[0]  # (N, T', 14, 3), pelvis first
    rel = (Ht.unsqueeze(2) @ (bp[:, :, 1:] - p.unsqueeze(2)).unsqueeze(-1)).squeeze(-1)  # (N, T', 13, 3)
    f = torch.cat(((dyaw / dt).unsqueeze(-1), v_loc[..., :2], p[:, :-1, 2:3], tilt[:, :-1], qq[:, :-1],
                   (qq[:, 1:] - qq[:, :-1]) / dt, rel[:, :-1].flatten(2)), -1)
    return f, n - 1


class no_tf32:
    """TMR-G1 features divide by per-feature stds, some tiny: TF32 matmul errors (e.g. in the forward kinematics) blow
    up and the latents become noise, so every TMR path runs in full fp32."""

    def __enter__(self):
        self.m, self.c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.m, self.c


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.shape[1]]


class ACTORStyleEncoder(nn.Module):
    """TMR's encoder (VAE: two output tokens, mu and logvar); parameter names match TMR's checkpoints."""

    def __init__(self, nfeats: int, vae: bool = True, latent_dim: int = 256, ff_size: int = 1024, num_layers: int = 6,
                 num_heads: int = 4, activation: str = "gelu", **_):
        super().__init__()
        self.projection = nn.Linear(nfeats, latent_dim)
        self.nbtokens = 2 if vae else 1
        self.tokens = nn.Parameter(torch.randn(self.nbtokens, latent_dim))
        self.sequence_pos_encoding = PositionalEncoding(latent_dim)
        layer = nn.TransformerEncoderLayer(latent_dim, num_heads, ff_size, dropout=0.0, activation=activation, batch_first=True)
        self.seqTransEncoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)

    def forward(self, x, mask):
        """x (B, T, nfeats), mask (B, T) True = frame -> mu (B, latent_dim)."""
        x = self.projection(x)
        B = len(x)
        xseq = torch.cat((self.tokens.unsqueeze(0).expand(B, -1, -1), x), 1)
        aug_mask = torch.cat((torch.ones(B, self.nbtokens, dtype=torch.bool, device=x.device), mask), 1)
        return self.seqTransEncoder(self.sequence_pos_encoding(xseq), src_key_padding_mask=~aug_mask)[:, 0]


class TMREvaluator:
    def __init__(self, path: str, kin: G1Kinematics, device: str):
        b = torch.load(path, map_location=device)
        self.kin, self.device = kin, device
        self.fps, self.max_frames = b["fps"], b["max_frames"]
        self.motion_enc = ACTORStyleEncoder(**b["motion_encoder_cfg"]).to(device).eval()
        self.text_enc = ACTORStyleEncoder(**b["text_encoder_cfg"]).to(device).eval()
        self.motion_enc.load_state_dict(b["motion_encoder"])
        self.text_enc.load_state_dict(b["text_encoder"])
        self.mean, self.std = b["mean"].to(device), b["std"].to(device)
        self.text_row = {t: i for i, t in enumerate(b["texts"])}
        self.text_emb = b["text_emb"].to(device).float()  # (n, 4096) raw LLM2Vec vectors (encoded with batch size 1)

    @torch.no_grad()
    def encode_motions(self, root_p, root_q, q, lengths, batch: int = 512) -> torch.Tensor:
        """Padded batch at 50 Hz: root_p (N,T,3), root_q wxyz (N,T,4), q (N,T,29), lengths (N,) -> (N, 256) latent
        means."""
        out = []
        for i in range(0, len(lengths), batch):
            s = slice(i, i + batch)
            x, n = g1_features(self.kin, root_p[s], root_q[s], q[s], lengths[s], 50.0, self.fps)
            x, n = x[:, : self.max_frames], n.clamp(max=self.max_frames)
            mask = torch.arange(x.shape[1], device=self.device) < n.unsqueeze(1)
            out.append(self.motion_enc(torch.where(mask.unsqueeze(-1), (x - self.mean) / (self.std + 1e-12), 0.0), mask))
        return torch.cat(out)

    def prompt_vectors(self, texts: list[str]) -> torch.Tensor:
        missing = [t for t in texts if t not in self.text_row]
        assert not missing, f"{len(missing)} prompts are not in the evaluator file, e.g. {missing[0]!r}"
        return self.text_emb[[self.text_row[t] for t in texts]]

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        e = self.prompt_vectors(texts).unsqueeze(1)
        return self.text_enc(e, torch.ones(len(texts), 1, dtype=torch.bool, device=self.device))

    @torch.no_grad()
    def text_latents(self, emb: torch.Tensor) -> torch.Tensor:
        """Raw LLM2Vec vectors (B, 4096) -> (B, 256) text latents, in full fp32."""
        with no_tf32():
            return self.text_enc(emb.float().unsqueeze(1), torch.ones(len(emb), 1, dtype=torch.bool, device=self.device))

    def motion_latents_diff(self, p, R, q, n) -> torch.Tensor:
        """Differentiable motion latents (B, 256) of a padded 50 Hz batch given by rotation matrices: p (B,T,3),
        R (B,T,3,3), q (B,T,29), lengths n (B,). Same features as g1_features, with the root rotation resampled
        linearly + Gram-Schmidt instead of slerp; identically-zero features (std ~1e-8) pass no gradient through
        1/std. Runs in full fp32."""
        with no_tf32():
            fo = self.fps
            m = torch.floor((n - 1).float() * (fo / 50.0)).long() + 1
            t = torch.arange(int(m.max()), device=p.device, dtype=torch.float32) * (50.0 / fo)
            last = (n - 1).unsqueeze(1)
            i0 = torch.minimum(t.floor().long().unsqueeze(0), last)
            i1 = torch.minimum(i0 + 1, last)
            a = torch.where(i0 == last, torch.zeros_like(i0, dtype=torch.float32), (t - t.floor()).unsqueeze(0))
            g = lambda x, i: torch.gather(x, 1, i.view(*i.shape, *([1] * (x.dim() - 2))).expand(-1, -1, *x.shape[2:]))
            a2, a3 = a.unsqueeze(-1), a.unsqueeze(-1).unsqueeze(-1)
            pp, qq = g(p, i0) * (1 - a2) + g(p, i1) * a2, g(q, i0) * (1 - a2) + g(q, i1) * a2
            Rl = g(R, i0) * (1 - a3) + g(R, i1) * a3
            c0 = nn.functional.normalize(Rl[..., 0], dim=-1)
            c1 = nn.functional.normalize(Rl[..., 1] - (c0 * Rl[..., 1]).sum(-1, keepdim=True) * c0, dim=-1)
            Rr = torch.stack((c0, c1, torch.cross(c0, c1, dim=-1)), -1)
            dt = 1.0 / fo
            H = yaw_mat(Rr)
            Ht = H.transpose(-1, -2)
            yaw = torch.atan2(H[..., 1, 0], H[..., 0, 0])
            dyaw = torch.remainder(yaw[:, 1:] - yaw[:, :-1] + math.pi, 2 * math.pi) - math.pi
            v_loc = (Ht[:, :-1] @ (pp[:, 1:] - pp[:, :-1]).unsqueeze(-1)).squeeze(-1) / dt
            tilt = mat_to_6d(Ht @ Rr)
            z = torch.zeros_like(pp)
            bp = self.kin.forward(pp, Rr, z, z, qq, torch.zeros_like(qq))[0]
            rel = (Ht.unsqueeze(2) @ (bp[:, :, 1:] - pp.unsqueeze(2)).unsqueeze(-1)).squeeze(-1)
            f = torch.cat(((dyaw / dt).unsqueeze(-1), v_loc[..., :2], pp[:, :-1, 2:3], tilt[:, :-1], qq[:, :-1],
                           (qq[:, 1:] - qq[:, :-1]) / dt, rel[:, :-1].flatten(2)), -1)
            mm = (m - 1).clamp(max=self.max_frames)
            f = f[:, : self.max_frames]
            mask = torch.arange(f.shape[1], device=p.device) < mm.unsqueeze(1)
            x = (f - self.mean) / (self.std + 1e-12)
            x = torch.where(self.std < 1e-6, x.detach(), x)
            return self.motion_enc(torch.where(mask.unsqueeze(-1), x, 0.0), mask)
