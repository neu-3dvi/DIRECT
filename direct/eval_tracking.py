"""Zero-shot tracking metrics of a zero-noise recording (direct/infer.py --zero_noise 1: the base model tracks the GT clip)

    Success         share of clips completed without a root-height or tilt termination (the training rule of
                    SuperMimic / BeyondMimic: root height off the reference by more than 0.25 m, or
                    |R_zz - R_zz,ref| > 0.8)
    Reward          the per-step tracking reward of training (mdp.MDP.reward: body pos / ori / lin vel / ang vel,
                    root pos / ori; reference bodies re-anchored to the robot root's xy and yaw; velocities by finite
                    differences), summed up to the termination and divided by its maximum over the clip (1 = perfect)
    g-MPJPE         body position error in world coordinates, mm
    MPJPE           body position error, each side in its own root heading frame, mm
    MPJPE-L         body positions minus the root position, no rotation (PHC / SONIC), mm
    Vel., Acc.      body velocity / acceleration errors, mm/frame and mm/frame^2 (PHC / SONIC)
    Joint           mean absolute joint angle error, rad
    Root pos.       root position error, m
    Root rot.       relative 3D root rotation angle error, deg
Bodies: the tracked bodies of the reward (robot.TRACKED_BODIES). Both trajectories are shifted so that their first root
xy is the origin (recordings of other trackers may start off the reference). Errors are means over each clip's frames up
to its termination, then over all clips.
Usage: python direct/eval_tracking.py rec.npz [rec2.npz ...]   (writes rec_track.json)
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from direct.kinematics import G1Kinematics
from direct.mdp import RewardCfg
from direct.rotations import quat_to_mat, yaw_mat

DT = 0.02

parser = argparse.ArgumentParser()
parser.add_argument("recs", nargs="+")
parser.add_argument("--batch", type=int, default=256, help="clips per batch")
args = parser.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
kin = G1Kinematics(dev)
RC = RewardCfg()
ERRS = ("g-MPJPE (mm)", "MPJPE (mm)", "MPJPE-L (mm)", "Vel. (mm/frame)", "Acc. (mm/frame^2)", "Joint (rad)", "Root pos. (m)",
        "Root rot. (deg)")


def rot_angle(Ra, Rb):
    return ((Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1) - 1).div(2).clamp(-1, 1).acos()


def ang_vel(R):
    """(n, T, B, 3, 3) -> world angular velocity (n, T, B, 3) by finite differences (last step repeated)."""
    dR = R[:, 1:] @ R[:, :-1].transpose(-1, -2)
    th = rot_angle(torch.eye(3, device=R.device).expand_as(dR), dR)
    ax = torch.stack((dR[..., 2, 1] - dR[..., 1, 2], dR[..., 0, 2] - dR[..., 2, 0], dR[..., 1, 0] - dR[..., 0, 1]), -1)
    w = ax * (th / (2 * th.sin()).clamp(min=1e-6)).unsqueeze(-1) / DT
    return torch.cat((w, w[:, -1:]), 1)


def side(p, R, q):
    """Root position / rotation and joints (n, T, ..) -> body positions, rotations, velocities, angular velocities,
    and positions in the root heading frame."""
    z = torch.zeros_like(p)
    bp, bR = kin.forward(p, R, z, z, q, torch.zeros_like(q))[:2]  # (n, T, B, 3), (n, T, B, 3, 3)
    bv = torch.cat(((bp[:, 1:] - bp[:, :-1]) / DT, (bp[:, -1:] - bp[:, -2:-1]) / DT), 1)
    loc = (yaw_mat(R).transpose(-1, -2).unsqueeze(-3) @ (bp - p.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    return bp, bR, bv, ang_vel(bR), loc


def score(path):
    d = np.load(path)
    n_steps = torch.tensor(d["n_steps"], device=dev)
    N, T = len(n_steps), d["root_p"].shape[0]
    t = torch.arange(T, device=dev)
    acc = {k: [] for k in ("Reward",) + ERRS}
    fails = []
    for b0 in range(0, N, args.batch):
        sl = slice(b0, min(b0 + args.batch, N))
        g = lambda k: torch.tensor(d[k][:, sl], device=dev).transpose(0, 1).float()  # (n, T, ...)
        pr, Rr, qr = g("root_p"), quat_to_mat(g("root_quat")), g("q")
        pg, Rg, qg = g("g_root_p"), quat_to_mat(g("g_root_quat")), g("g_q")
        pr, pg = (p - torch.cat((p[:, :1, :2], torch.zeros_like(p[:, :1, :1])), -1) for p in (pr, pg))  # start xy at 0
        br, bRr, bvr, bwr, lr = side(pr, Rr, qr)
        bg, bRg, bvg, bwg, lg = side(pg, Rg, qg)

        valid = t < n_steps[sl, None]  # (n, T)
        term = (((pg[..., 2] - pr[..., 2]).abs() > 0.25) | ((Rg[..., 2, 2] - Rr[..., 2, 2]).abs() > 0.8)) & valid
        m = valid & (term.long().cumsum(1) - term.long() == 0)  # frames up to and including the termination
        fails.append(term.any(1))

        dR = yaw_mat(Rr @ Rg.transpose(-1, -2))  # reference re-anchored to the robot root (xy + yaw), as in training
        anchor = torch.cat((pr[..., :2], pg[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + (dR.unsqueeze(-3) @ (bg - pg.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
        ref_bR = dR.unsqueeze(-3) @ bRg
        r_track = (torch.exp(-((ref_bp - br) ** 2).sum(-1).mean(-1) / RC.body_pos_std**2)
                   + torch.exp(-(rot_angle(ref_bR, bRr) ** 2).mean(-1) / RC.body_ori_std**2)
                   + torch.exp(-((bvg - bvr) ** 2).sum(-1).mean(-1) / RC.body_linvel_std**2)
                   + torch.exp(-((bwg - bwr) ** 2).sum(-1).mean(-1) / RC.body_angvel_std**2)
                   + 0.5 * torch.exp(-((pg - pr) ** 2).sum(-1) / RC.root_pos_std**2)
                   + 0.5 * torch.exp(-(rot_angle(Rg, Rr) ** 2) / RC.root_ori_std**2))  # (n, T), max 5
        acc["Reward"].append(torch.where(m, r_track, 0.0).sum(1) / (5 * n_steps[sl]))

        vr, vg = (br[:, 1:] - br[:, :-1]) / DT, (bg[:, 1:] - bg[:, :-1]) / DT
        ar, ag = (vr[:, 1:] - vr[:, :-1]) / DT, (vg[:, 1:] - vg[:, :-1]) / DT
        m1, m2 = m[:, 1:] & m[:, :-1], m[:, 2:] & m[:, 1:-1] & m[:, :-2]
        per_frame = {
            "g-MPJPE (mm)": (1e3 * (br - bg).norm(dim=-1).mean(-1), m),
            "MPJPE (mm)": (1e3 * (lr - lg).norm(dim=-1).mean(-1), m),
            "MPJPE-L (mm)": (1e3 * ((br - pr.unsqueeze(-2)) - (bg - pg.unsqueeze(-2))).norm(dim=-1).mean(-1), m),
            "Vel. (mm/frame)": (1e3 * DT * (vr - vg).norm(dim=-1).mean(-1), m1),
            "Acc. (mm/frame^2)": (1e3 * DT**2 * (ar - ag).norm(dim=-1).mean(-1), m2),
            "Joint (rad)": ((qr - qg).abs().mean(-1), m),
            "Root pos. (m)": ((pr - pg).norm(dim=-1), m),
            "Root rot. (deg)": (rot_angle(Rg, Rr) * 180 / np.pi, m),
        }
        for k, (x, mk) in per_frame.items():
            acc[k].append(torch.where(mk, x, 0.0).sum(1) / mk.sum(1).clamp(min=1))

    res = {"rec": path, "n_clips": N, "Success (%)": 100 * (~torch.cat(fails)).float().mean().item()}
    for k, v in acc.items():
        res[k] = torch.cat(v).mean().item()
    return res


for path in args.recs:
    res = score(path)
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(path.replace(".npz", "_track.json"), "w"), indent=1)
