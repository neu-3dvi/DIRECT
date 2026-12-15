"""The motion representation DIRECT diffuses (motion space, not action space): D = 15 + 2 x 29 = 73 values per frame,
for the diffusion target (a GT motion window x0) and for the motion the denoiser realizes in the world model (the
clean-motion prediction x0_hat), so both live in one space.

Per frame: root position (xy relative to the anchor, absolute z) and rotation 6D in the heading frame of the anchor
(the frame before the window), root linear / angular velocity in the root frame, joint positions, joint velocities *
0.1; a motion reads the same whatever direction the robot faces.
"""

from __future__ import annotations

import torch

from .rotations import mat_to_6d, yaw_mat

FRAME_DIM = 73


def _feats(p, R, v_loc, w_loc, q, qd, p0, R0) -> torch.Tensor:
    """(B, n, 73) frame features in the heading frame of the anchor pose (p0, R0): xy relative, z absolute."""
    H0t = yaw_mat(R0).transpose(-1, -2).unsqueeze(1)
    rel = (H0t @ (p - p0.unsqueeze(1)).unsqueeze(-1)).squeeze(-1)
    pos = torch.cat((rel[..., :2], p[..., 2:3]), -1)
    return torch.cat((pos, mat_to_6d(H0t @ R), v_loc, w_loc, q, qd * 0.1), -1)


def gt_motion(motion, f: torch.Tensor, K: int) -> torch.Tensor:
    """GT motion: reference frames f+1..f+K in the heading frame of frame f, (B, K, 73). Past the clip end the
    last pose is held with zero velocity."""
    end = motion.clip_end[motion.clip_id[f]]
    req = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
    fr = torch.minimum(req, end.unsqueeze(-1))
    moving = (req <= end.unsqueeze(-1)).unsqueeze(-1).float()
    X = _feats(motion.root_p[fr], motion.root_R[fr], motion.root_v_local[fr], motion.root_w_local[fr], motion.q[fr],
               motion.qd[fr], motion.root_p[f], motion.root_R[f])
    return torch.cat((X[..., :9], X[..., 9:15] * moving, X[..., 15:44], X[..., 44:] * moving), -1)


def wm_motion(S_traj, S0) -> torch.Tensor:
    """Motion the denoiser realizes: states s_1..s_K (tuple of (B, K, ...), e.g. a closed-loop world-model rollout) in
    the heading frame of the start state S0, (B, K, 73); the clean-motion prediction x0_hat of multi-step sampling."""
    p, R, v, w, q, qd = S_traj
    Rt = R.transpose(-1, -2)
    v_loc, w_loc = (Rt @ v.unsqueeze(-1)).squeeze(-1), (Rt @ w.unsqueeze(-1)).squeeze(-1)
    return _feats(p, R, v_loc, w_loc, q, qd, S0[0], S0[1])
