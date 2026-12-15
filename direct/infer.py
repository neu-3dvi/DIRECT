"""Rollouts of a DIRECT checkpoint (base or Motion RDM) in the simulator from a text prompt (or, with --zero_noise 1,
from the clean GT motion window): a recording that tools/render.py renders, direct/eval_generation.py scores with a
TMR-G1 evaluator (text metrics and physics) and, for --zero_noise 1, direct/eval_tracking.py scores against the GT clip.

The robot starts from the clip's first GT state (--start stand: the default standing pose). The whole motion window is
denoised before execution (no re-planning), given its length (the clip's scored steps, min(clip, 10 s)), from the
prompt's overview; the action head then gives the action of every step from that frame's denoised feature and the
robot's own observations, closed loop in the simulator. Sampling modes:
    --steps 1          one pass at tau = 1 from pure noise (Motion RDM checkpoints; also the base model's one-step mode)
    --steps n > 1      n Euler steps on x_tau (base checkpoints); x0_hat at each step = the motion of the closed-loop
                       world-model rollout of the window's actions; the features of the last step are executed
    --zero_noise 1     zero-shot tracking: the clean GT window at tau = 0 (starts from the GT state)
--cfg g applies classifier-free guidance on the actions (the action head on text and null-text features).
Weights: the checkpoint's EMA weights when it has them (base), else its weights (Motion RDM). Test set: --n_clips random
clips of --split (0 = all of them); each clip runs for its own length, min(clip, 10 s). Usage:
  python direct/infer.py --ckpt checkpoints/direct_motion_rdm.pt --split test_content --n_clips 0 --seeds 1 --start gt --record out.npz
  python direct/infer.py --ckpt checkpoints/direct_base.pt --steps 10 --split test_content --n_clips 0 --seeds 1 --start gt --record out.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", type=str, required=True)
parser.add_argument("--data_dir", type=str, default=os.path.join(REPO, "data", "bones"))
parser.add_argument("--text_emb", type=str, default=None, help="default: <data_dir>/bones_llm2vec.npz")
parser.add_argument("--split", type=str, default="test_content")
parser.add_argument("--n_clips", type=int, default=0, help="random clips of --split; 0 = all")
parser.add_argument("--clips", nargs="*", default=None, help="clip names (instead of --n_clips)")
parser.add_argument("--seeds", type=int, default=1, help="noise seeds per clip")
parser.add_argument("--start", type=str, default="gt", choices=["gt", "stand"])
parser.add_argument("--steps", type=int, default=1, help="denoising steps of the motion window")
parser.add_argument("--cfg", type=float, default=1.0, help="classifier-free guidance weight on the actions")
parser.add_argument("--zero_noise", type=int, default=0, help="1: zero-shot tracking of the GT window at tau = 0")
parser.add_argument("--self_collisions", type=int, default=1)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--record", type=str, default=None)
add_launcher_args(parser)
args = parser.parse_args()

import numpy as np
import torch

import direct.networks as networks
from direct.env import TrackingSim, make_sim
from direct.kinematics import G1Kinematics
from direct.mdp import MDP, OBS_DIM, normalize_xi
from direct.motion import MotionLib
from direct.networks import WorldModel
from direct.motion_repr import gt_motion, wm_motion
from direct.denoiser import DirectDenoiser
from direct.robot import default_joint_pos_list
from direct.rotations import mat_to_quat, yaw_mat
from direct.text import TextBank

dev = "cuda:0"
ck = torch.load(args.ckpt, map_location=dev)
a_ = ck["args"]["model"]  # architecture
W, Hh = a_["window"], a_["obs_hist"]
networks.AMP_DTYPE = torch.bfloat16
kin = G1Kinematics(dev)
dd = args.data_dir
motion = MotionLib(f"{dd}/bones_g1_50hz.npz", f"{dd}/bones_index.jsonl", kin, dev, splits=(args.split,))
bank = TextBank(motion, args.text_emb or f"{dd}/bones_llm2vec.npz", dev)
mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev))
mdp.no_ref_obs = True

if args.clips:
    clips = [motion.names.index(c) for c in args.clips]
else:
    clips = np.random.default_rng(args.seed).permutation(len(motion.names)).tolist()[: args.n_clips or None]
lens = [min(int(motion.clip_len[c]), W) for c in clips]  # steps scored per clip: min(clip, window)
C, KS = len(clips), args.seeds
env_clip = torch.tensor(clips, device=dev).repeat_interleave(KS)  # env = clip * KS + seed
env_len = torch.tensor(lens, device=dev).repeat_interleave(KS)
N, T_steps = len(env_clip), max(lens)

pi = DirectDenoiser(W, Hh, OBS_DIM, d=a_["d"], layers=a_["layers"], heads=a_["heads"]).to(dev)
pi.load_state_dict(ck["pi_ema"] if "pi_ema" in ck else ck["pi"])
pi.eval()
if args.steps > 1:  # multi-step sampling rolls the window's actions out in the world model (base checkpoints hold one)
    assert "wm" in ck, f"{args.ckpt} has no world model: --steps > 1 needs a base checkpoint"
    wm = WorldModel().to(dev)
    wm.load_state_dict(ck["wm"])
    wm.eval()
gen = torch.Generator(device=dev).manual_seed(args.seed)
start = "gt" if args.zero_noise else args.start

sim_cfg = make_sim(dev, args)
with launch_simulation(sim_cfg, args), torch.no_grad():
    env = TrackingSim(sim_cfg, N, motion, mdp, eval_mode=True, self_collisions=bool(args.self_collisions))
    ids = torch.arange(N, device=dev)
    f0 = motion.clip_start[env_clip].clone()
    env.reset(ids, f0)
    if start == "stand":  # default standing pose at the origin, facing +x
        q0 = env.default_q.expand(N, -1).clone()
        pose = torch.cat((env.scene.env_origins + torch.tensor([0.0, 0.0, 0.76], device=dev),
                          torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev).expand(N, -1)), -1)  # xyzw
        env.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        env.robot.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev), env_ids=ids)
        env.robot.write_joint_position_to_sim_index(position=q0, env_ids=ids)
        env.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q0), env_ids=ids)
        env.robot.set_joint_position_target_index(target=q0, env_ids=ids)
        env.scene.reset(ids)
        env.refresh()
    clip_end = motion.clip_end[env_clip]
    S0 = env.state()
    p0, H0 = S0[0].clone(), yaw_mat(S0[1])
    Href0t = yaw_mat(motion.root_R[f0]).transpose(-1, -2)
    keep_t, null_t = torch.zeros(N, dtype=torch.bool, device=dev), torch.ones(N, dtype=torch.bool, device=dev)
    xi_n = normalize_xi(env.xi)
    tid = bank.ids(f0)  # overview prompt of each env's clip
    text = bank.emb[tid].float()
    o = mdp.obs(S0, env.a_prev, env.xi, env.f).unsqueeze(1)
    ohist = o.repeat(1, Hh, 1)
    rec = {k: [] for k in ("root_p", "root_quat", "q", "g_root_p", "g_root_quat", "g_q", "text")}

    def features(x, s_, L):  # denoised features of the window (bf16, in chunks of 512 envs), and the null-text ones for CFG
        s_ = torch.full((N,), s_, device=dev)
        run = lambda drop: torch.cat([pi.features(x[c], s_[c], text[c], drop[c], L[c]).to(torch.bfloat16)
                                      for c in torch.arange(N, device=dev).split(512)])
        return run(keep_t), (run(null_t) if args.cfg != 1.0 else None)

    def act(feat, feat_u, j, o_h):
        a = pi.act(feat[:, j].float(), o_h)
        if feat_u is None:
            return a
        a_u = pi.act(feat_u[:, j].float(), o_h)
        return a_u + args.cfg * (a - a_u)

    def rollout_x0(S, feat, feat_u):  # closed-loop world-model rollout of the window -> x0_hat in the frame of S, normalized
        St, o_h, traj = S, ohist, []
        for j in range(feat.shape[1]):
            a = act(feat, feat_u, j, o_h)
            St = wm.step(St, a, xi_n)
            traj.append(St)
            o_h = torch.cat((o_h[:, 1:], mdp.obs(St, a, env.xi, env.f).unsqueeze(1)), 1)
        return pi.norm_x(wm_motion(tuple(torch.stack([x[i] for x in traj], 1) for i in range(6)), S))

    # denoise the whole motion window once
    L, Lmax = env_len, T_steps
    x = pi.norm_x(gt_motion(motion, env.f, Lmax)) if args.zero_noise else torch.randn(N, Lmax, 73, device=dev, generator=gen)
    sched = [0.0] if args.zero_noise else [1.0 - k / args.steps for k in range(args.steps)]  # noise levels tau
    for k, s_ in enumerate(sched):
        feat, feat_u = features(x, s_, L)
        if k + 1 < len(sched):
            x0 = rollout_x0(S0, feat, feat_u)
            x = x + (sched[k + 1] - s_) * (x - x0) / s_

    for t in range(T_steps):
        S = env.state()
        if t > 0:
            o = mdp.obs(S, env.a_prev, env.xi, env.f).unsqueeze(1)
            ohist = torch.cat((ohist[:, 1:], o), 1)
        a = act(feat, feat_u, t, ohist)
        fr = torch.minimum(f0 + t, clip_end)  # GT ghost, anchored at the robot's start pose
        rel = (Href0t @ (motion.root_p[fr] - motion.root_p[f0]).unsqueeze(-1)).squeeze(-1)
        gp = p0 + (H0 @ torch.cat((rel[:, :2], torch.zeros_like(rel[:, :1])), -1).unsqueeze(-1)).squeeze(-1)
        gp[:, 2] = motion.root_p[fr][:, 2]
        for k, v in (("root_p", S[0]), ("root_quat", mat_to_quat(S[1])), ("q", S[4]), ("g_root_p", gp),
                     ("g_root_quat", mat_to_quat(H0 @ Href0t @ motion.root_R[fr])), ("g_q", motion.q[fr]), ("text", tid)):
            rec[k].append(v.cpu())
        env.step(a)
        env.f = torch.minimum(env.f, clip_end - 1)
    res = {
        "ckpt": args.ckpt, "steps": args.steps, "cfg": args.cfg, "zero_noise": args.zero_noise, "start": start,
        "split": args.split, "n_clips": C, "seeds": KS,
    }
    print(json.dumps(res, indent=1), flush=True)
    if args.record:
        os.makedirs(os.path.dirname(os.path.abspath(args.record)), exist_ok=True)
        tags = [f"{motion.names[int(c)]} | seed {i % KS}" for i, c in enumerate(env_clip)]
        np.savez_compressed(args.record, tags=np.array(tags), texts=np.array(bank.texts),
                            clips=np.array([motion.names[int(c)] for c in env_clip]), n_steps=env_len.cpu().numpy(),
                            **{k: torch.stack(v).numpy() for k, v in rec.items()})
        json.dump(res, open(args.record.replace(".npz", ".json"), "w"), indent=1)
