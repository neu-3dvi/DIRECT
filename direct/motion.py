"""BONES-SEED reference library: the converted 50 Hz file (root + 29 joints) kept on the GPU, with
velocities and tracked-body FK computed per lookup instead of stored for all frames.

Attributes: root_p, root_R, body_p, ..., ref_state, bins (indexed by env/mdp); derived fields are lazy indexers
evaluated for the frames asked for.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from .kinematics import G1Kinematics
from .rotations import quat_to_mat, so3_log

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling


class _Lazy:
    """m.field[f] -> fn(f); the last frame tensor's full evaluation is cached (fields share it)."""

    def __init__(self, lib, key):
        self.lib, self.key = lib, key

    def __getitem__(self, f):
        if isinstance(f, slice):
            f = torch.arange(*f.indices(self.lib.num_frames), device=self.lib.device)
        return self.lib._fields(f, body=self.key.startswith("body_"))[self.key]


class MotionLib:
    def __init__(self, npz: str, index: str, kin: G1Kinematics, device: str, splits=("train",), keep_only: bool = True,
                 max_clips: int = 0, seed: int = 0, min_remain: int = 32):
        self.device, self.kin = device, kin
        recs = [json.loads(x) for x in open(index)]
        sel = [i for i, r in enumerate(recs) if r["split"] in splits and (r["keep"] or not keep_only)]
        if max_clips and len(sel) > max_clips:
            sel = sorted(np.random.default_rng(seed).choice(sel, max_clips, replace=False).tolist())
        d = np.load(npz)
        cs, cl = d["clip_start"][sel], d["clip_len"][sel]
        rows = np.concatenate([np.arange(s, s + n) for s, n in zip(cs, cl)])
        t = lambda x: torch.tensor(x, device=device)
        self.root_p, self.root_q, self.q = t(d["root_p"][rows]), t(d["root_q"][rows]), t(d["q"][rows])
        self.recs = [recs[i] for i in sel]  # index records (name, overview, events, ...), read by text.TextBank
        self.names = [r["name"] for r in self.recs]
        self.clip_len = t(cl.astype(np.int64))
        self.clip_start = t(np.concatenate(([0], np.cumsum(cl)[:-1])).astype(np.int64))
        self.clip_end = self.clip_start + self.clip_len - 1
        self.num_frames = int(cl.sum())
        self.clip_id = torch.repeat_interleave(torch.arange(len(sel), device=device), self.clip_len)
        # 1 s bins over the frames an episode may start from: at least min_remain frames before the clip end.
        # (BONES clips are short; a bin at the very end gives 1-step episodes whose low return makes the
        # return-weighted reset sampler pick it ever more often.)
        start_len = np.maximum(cl - min_remain, 1)
        nb = np.ceil(start_len / BIN_FRAMES).astype(np.int64)
        self.bin_clip = torch.repeat_interleave(torch.arange(len(sel), device=device), t(nb))
        bin_off = t(np.concatenate(([0], np.cumsum(nb)[:-1])))
        within = torch.arange(int(nb.sum()), device=device) - torch.repeat_interleave(bin_off, t(nb))
        self.bin_start = self.clip_start[self.bin_clip] + within * BIN_FRAMES
        self.bin_end = torch.minimum(self.bin_start + BIN_FRAMES, self.clip_start[self.bin_clip] + t(start_len)[self.bin_clip])  # exclusive
        self.num_bins = int(nb.sum())
        off = torch.arange(self.num_frames, device=device) - self.clip_start[self.clip_id]
        self.frame_bin = bin_off[self.clip_id] + torch.minimum(off // BIN_FRAMES, t(nb)[self.clip_id] - 1)
        self._last_f, self._last = None, None
        for k in ("root_R", "root_v", "root_w", "qd", "root_v_local", "root_w_local", "root_gz",
                  "body_p", "body_R", "body_v", "body_w"):
            setattr(self, k, _Lazy(self, k))

    def _fields(self, f: torch.Tensor, body: bool = False) -> dict:
        if f is self._last_f and (not body or "body_p" in self._last):
            return self._last
        shape, f1 = f.shape, f.reshape(-1)
        c = self.clip_id[f1]
        fp = torch.minimum(f1 + 1, self.clip_end[c])
        fm = torch.maximum(f1 - 1, self.clip_start[c])
        dt = ((fp - fm).clamp(min=1) * CONTROL_DT).unsqueeze(-1)  # central inside, one-sided at clip ends
        R = quat_to_mat(self.root_q[f1])
        v = (self.root_p[fp] - self.root_p[fm]) / dt
        w = so3_log(quat_to_mat(self.root_q[fp]) @ quat_to_mat(self.root_q[fm]).transpose(-1, -2)) / dt
        qd = (self.q[fp] - self.q[fm]) / dt
        Rt = R.transpose(-1, -2)
        out = {"root_R": R, "root_v": v, "root_w": w, "qd": qd,
               "root_v_local": (Rt @ v.unsqueeze(-1)).squeeze(-1), "root_w_local": (Rt @ w.unsqueeze(-1)).squeeze(-1),
               "root_gz": R[:, 2, 2]}
        if body:  # tracked-body FK only when a body field is asked for
            out["body_p"], out["body_R"], out["body_v"], out["body_w"] = self.kin.forward(self.root_p[f1], R, v, w, self.q[f1], qd)
        out = {k: x.reshape(*shape, *x.shape[1:]) for k, x in out.items()}
        self._last_f, self._last = f, out
        return out

    def ref_state(self, f: torch.Tensor):
        F = self._fields(f)
        return self.root_p[f], F["root_R"], F["root_v"], F["root_w"], self.q[f], F["qd"]
