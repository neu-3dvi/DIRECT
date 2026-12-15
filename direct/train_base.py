"""DIRECT base training: the composite motion denoiser (denoising Transformer D_theta + action head A_psi in
direct/denoiser.py, world model W_phi in direct/networks.py) trained as an x0-prediction motion diffusion model.

Window: the window of a frame f is the L = min(frames left in the clip, W) frames after its start w0 (the clip's first
frame when the clip fits in W frames, else f). D_theta reads the noisy motion window x_tau once (windows padded to the
longest of the batch, the padding masked out of attention); A_psi, conditioned on the last --obs_hist proprioceptive
observations, gives the action of each step. Each iteration alternates:
  collect      --num_envs simulator envs run the current denoiser (tau ~ U(0, --tau_max) per window, actions
               + N(0, --action_noise^2)) into the replay buffer
  world model  W_phi fit on --wm_window-step windows of the replay buffer
  denoiser     W_phi frozen; --pi_batch train clips drawn prompt-uniformly (a uniform overview prompt, then a uniform
               clip of it), each rolled out from its GT first state through the whole window: A_psi acts on the
               features of the noisy window and the observations, W_phi advances the state. The realized motion is
               the clean-motion prediction x0_hat, trained with
                 L_base = L_raw + lambda_perc L_perc + lambda_align L_align
               L_raw: negative survival-weighted, discounted BeyondMimic tracking reward vs the GT clip (soft
               termination on root height / tilt), with truncated BPTT (the state is detached every --bptt_len steps
               and carried on); L_perc = lambda_feat x (normalized L1 of the frame tokens of every TMR encoder layer)
               + (1 - cos of the TMR motion embeddings); L_align: symmetric text-motion InfoNCE on the TMR embeddings
               (temperature --align_temp). The TMR encoders (--tmr, the train-only evaluator) are frozen.
               A --text_drop fraction of the windows uses the null text (CFG). EMA of the weights.
Warmup (stabilizes early training): for the first --warmup_iters
iterations the simulator resets at adaptively sampled frames of the clips (--start0_frac of them at the first frame) and
the denoiser update rolls out --bptt_len-step chunks of whole buffer episodes from their real states, with L_raw only.
At --warmup_iters the update switches to the rollouts above, the resets to prompt-uniform clips at their first frame
(every episode starts as at inference), the Adam moments restart and the representation terms ramp in linearly over
--tmr_ramp iterations. --raw_motion_only trains with L_raw alone (the raw-motion baseline, no TMR).
lr: cosine decay to 3% over --lr_decay_iters. Matmuls of the Transformer and the MLPs run in bf16; state integration,
kinematics and rewards stay fp32.
Usage: python direct/train_base.py --log_dir logs/direct_base
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--iterations", type=int, default=50_000)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--window", type=int, default=500, help="W: most frames the transformer reads at once (10 s)")
parser.add_argument("--bptt_len", type=int, default=32, help="imagined steps per gradient segment (truncated BPTT)")
parser.add_argument("--obs_hist", type=int, default=10, help="past observations the action head is conditioned on (0.2 s)")
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=10)
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--pi_batch", type=int, default=64, help="rollouts per denoiser update")
parser.add_argument("--warmup_iters", type=int, default=5000, help="iterations of buffer-chunk updates with L_raw only and "
                    "adaptive resets before the switch to rollouts from the GT first state")
parser.add_argument("--tmr", type=str, default=os.path.join(REPO, "data", "tmr_g1_trainonly.pt"),
                    help="frozen TMR model of L_perc / L_align (the train-only TMR-G1 evaluator)")
parser.add_argument("--lambda_perc", type=float, default=1.0, help="weight of L_perc")
parser.add_argument("--lambda_feat", type=float, default=0.2, help="weight of the layerwise frame-token term inside L_perc")
parser.add_argument("--lambda_align", type=float, default=0.2, help="weight of L_align")
parser.add_argument("--align_temp", type=float, default=0.1, help="temperature eta of L_align")
parser.add_argument("--tmr_ramp", type=int, default=1000, help="iterations over which L_perc / L_align ramp in after the warmup")
parser.add_argument("--raw_motion_only", type=int, default=0, help="1: L_raw alone (lambda_perc = lambda_align = 0, no TMR)")
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--lr_decay_iters", type=int, default=100_000, help="cosine decay to 3% of --lr over this many iterations")
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--action_noise", type=float, default=0.1)
parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
parser.add_argument("--wm_only_iters", type=int, default=500, help="world-model-only iterations at the start")
parser.add_argument("--d", type=int, default=768)
parser.add_argument("--layers", type=int, default=12)
parser.add_argument("--heads", type=int, default=6)
parser.add_argument("--ema", type=float, default=0.9995)
parser.add_argument("--tau_max", type=float, default=1.0, help="noise level tau ~ U(0, tau_max) of the motion window")
parser.add_argument("--start0_frac", type=float, default=0.2, help="warmup: fraction of the adaptive resets at the clip's first frame")
parser.add_argument("--data_dir", type=str, default=os.path.join(REPO, "data", "bones"))
parser.add_argument("--text_emb", type=str, default=None, help="default: <data_dir>/bones_llm2vec.npz")
parser.add_argument("--text_drop", type=float, default=0.1, help="null-text fraction (classifier-free guidance)")
parser.add_argument("--max_clips", type=int, default=0, help="random subset of the train split (0 = all)")
parser.add_argument("--self_collisions", type=int, default=1)
parser.add_argument("--ckpt_every", type=int, default=5000)
parser.add_argument("--ckpt_keep", type=int, default=0, help="keep the newest N numbered checkpoints (0 = all)")
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--log_dir", type=str, default=os.path.join(REPO, "logs", "direct_base"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None)
add_launcher_args(parser)
args = parser.parse_args()
if args.raw_motion_only:
    args.lambda_perc = args.lambda_align = 0.0

import torch
import torch.nn as nn

from direct.buffer import ReplayBuffer
from direct.ema import EMA
from direct.env import TrackingSim, make_sim
from direct.kinematics import G1Kinematics
from direct.mdp import MDP, NUM_J, OBS_DIM, normalize_xi, unflatten_state
from direct.motion import MotionLib
import direct.networks as networks
from direct.networks import WorldModel
from direct.motion_repr import gt_motion
from direct.denoiser import DirectDenoiser
from direct.robot import default_joint_pos_list
from direct.text import TextBank

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
networks.AMP_DTYPE = torch.bfloat16
dev = "cuda:0"
os.makedirs(args.log_dir, exist_ok=True)
json.dump(vars(args), open(os.path.join(args.log_dir, "args.json"), "w"), indent=2)
# checkpoint args: the architecture (read by Motion RDM and inference) and a record of the base-training settings
# (no paths, logging or launcher options)
MODEL_KEYS = ("window", "obs_hist", "d", "layers", "heads")
BASE_KEYS = ("iterations", "num_envs", "buffer_steps", "utd", "bptt_len", "wm_window", "wm_batches", "wm_batch",
             "pi_batch", "lr", "lr_decay_iters", "gamma", "action_noise", "warmup_steps", "wm_only_iters", "ema", "tau_max",
             "start0_frac", "text_drop", "self_collisions", "max_clips", "seed", "warmup_iters", "lambda_perc", "lambda_feat",
             "lambda_align", "align_temp", "tmr_ramp", "raw_motion_only")
CKPT_ARGS = {"model": {k: vars(args)[k] for k in MODEL_KEYS}, "base": {k: vars(args)[k] for k in BASE_KEYS}}

kin = G1Kinematics(dev)
dd = args.data_dir
motion = MotionLib(f"{dd}/bones_g1_50hz.npz", f"{dd}/bones_index.jsonl", kin, dev, max_clips=args.max_clips, seed=args.seed)
bank = TextBank(motion, args.text_emb or f"{dd}/bones_llm2vec.npz", dev)
print(f"BONES-SEED: {len(motion.names)} clips, {motion.num_frames / 50 / 3600:.1f} h, {len(bank.texts)} prompts", flush=True)
mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev))
mdp.no_ref_obs = True
W, SEG, Hh = args.window, args.bptt_len, args.obs_hist
tmr, _TMR_CAP = None, {}
if args.lambda_perc > 0 or args.lambda_align > 0:
    from direct.tmr_eval import TMREvaluator
    tmr = TMREvaluator(args.tmr, kin, dev)
    tmr.motion_enc.requires_grad_(False), tmr.text_enc.requires_grad_(False)
    _enc = tmr.motion_enc

    def _enc_forward(x, mask):
        """The TMR motion encoder layer by layer, keeping every layer's tokens (for the layerwise term of L_perc)."""
        x = _enc.projection(x)
        B_ = len(x)
        h = torch.cat((_enc.tokens.unsqueeze(0).expand(B_, -1, -1), x), 1)
        aug = torch.cat((torch.ones(B_, _enc.nbtokens, dtype=torch.bool, device=x.device), mask), 1)
        h = _enc.sequence_pos_encoding(h)
        outs = []
        for layer in _enc.seqTransEncoder.layers:
            h = layer(h, src_key_padding_mask=~aug)
            outs.append(h)
        if _enc.seqTransEncoder.norm is not None:
            h = _enc.seqTransEncoder.norm(h)
        _TMR_CAP["layers"], _TMR_CAP["mask"] = outs, mask
        return h[:, 0]
    _enc.forward = _enc_forward
    print(f"TMR for L_perc / L_align: {args.tmr}", flush=True)

wm = WorldModel().to(dev)
pi = DirectDenoiser(W, Hh, OBS_DIM, d=args.d, layers=args.layers, heads=args.heads).to(dev)
opt_wm = torch.optim.Adam(wm.parameters(), lr=args.lr)
opt_pi = torch.optim.Adam(pi.parameters(), lr=args.lr, betas=(0.9, 0.95))
ema = EMA(pi, args.ema)
for blk in pi.blocks:  # fuse the norms and activations of each block (parameter names unchanged)
    blk.compile(dynamic=True)
start_it, wall_offset, sim_steps = 0, 0.0, 0
if args.resume:
    ck = torch.load(args.resume, map_location=dev)
    wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck["pi"]), ema.load_state_dict(ck["pi_ema"])
    opt_wm.load_state_dict(ck["opt_wm"]), opt_pi.load_state_dict(ck["opt_pi"])
    start_it = ck["iteration"]  # wall_h and sim_steps of the log count from the resume
print(f"denoiser: {sum(p.numel() for p in pi.parameters()) / 1e6:.1f} M parameters "
      f"(action head {sum(p.numel() for p in pi.act_mlp.parameters()) / 1e6:.1f} M)", flush=True)

# per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                       torch.full((29,), 3e-3), torch.full((29,), 5e-2))).to(dev)


def lr_at(it: int) -> float:
    if it >= args.lr_decay_iters:
        return args.lr * 0.03
    return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))


def window_start(f: torch.Tensor) -> torch.Tensor:
    """Start w0 of the window holding frame f: the clip's first frame when the clip fits in W frames, else f."""
    c = motion.clip_id[f]
    cs, ce = motion.clip_start[c], motion.clip_end[c]
    return torch.where(ce - cs <= W, cs, f)


def window_len(w0: torch.Tensor) -> torch.Tensor:
    """Valid frames L of the window after w0: up to the clip end, at most W."""
    return (motion.clip_end[motion.clip_id[w0]] - w0).clamp(1, W)


def noised_window(model, w0, s_, Lmax: int):
    """Normalized noisy GT windows after w0, x_tau = (1 - tau) x0 + tau eps, (B, Lmax, 73)."""
    x0n = model.norm_x(gt_motion(motion, w0, Lmax))
    s3 = s_.view(-1, 1, 1)
    return (1 - s3) * x0n + s3 * torch.randn_like(x0n)


def _wm_rollout(s, a, xi):
    S = unflatten_state(s[:, 0])
    preds = []
    for j in range(args.wm_window):
        S = wm.step(S, a[:, j], normalize_xi(xi[:, j]))
        preds.append(S)
    return tuple(torch.stack([P_[i] for P_ in preds], 1) for i in range(6))  # (B, k, ...)


def _wm_err(S_hat, s1, mask):
    std = torch.maximum(wm.out_norm.std(), ERR_FLOOR)
    e = (wm.state_error(S_hat, unflatten_state(s1)) / std) ** 2  # (B, k, D)
    e = e.mean(-1)
    return (e * mask).sum() / s1.shape[0], e[:, -1]


def _seg_rollout(St, oh, a_prev, h_seg, xi, xi_n, fr, valid):
    """One closed-loop segment in the WM: a_t = A_psi(h_t, observations), S_{t+1} = W_phi(S_t, a_t). Returns the
    discounted, soft-terminated tracking return per sample (only valid steps count), the final state, observation
    history and action, the undiscounted reward sum, the survival at the segment end and the imagined states."""
    acts, traj = [], []
    for j in range(SEG):
        a = pi.act(h_seg[:, j], oh)
        St = wm.step(St, a, xi_n)
        o = mdp.add_noise(mdp.obs(St, a, xi, fr[:, j]))
        oh = torch.cat((oh[:, 1:], o.unsqueeze(1)), 1)
        acts.append(a), traj.append(St)
    a_seg = torch.stack(acts, 1)
    S_tr = tuple(torch.stack([x[i] for x in traj], 1) for i in range(6))
    a_prevs = torch.cat((a_prev.unsqueeze(1), a_seg[:, :-1]), 1)
    B = fr.shape[0]
    r = mdp.reward(tuple(x.flatten(0, 1) for x in S_tr), fr.flatten(), a_seg.flatten(0, 1), a_prevs.flatten(0, 1))
    d = mdp.soft_termination(tuple(x.flatten(0, 1) for x in S_tr), fr.flatten())
    r, d, v = r.view(B, SEG).T, d.view(B, SEG).T, valid.T.float()  # (SEG, B)
    alive = torch.cumprod(1 - d, 0)
    c_t = torch.cat((torch.ones(1, B, device=fr.device), alive[:-1]), 0)
    disc = args.gamma ** torch.arange(SEG, device=fr.device, dtype=torch.float32).unsqueeze(-1)
    J = (disc * c_t * r * v).sum(0)
    return J, St, oh, a_seg[:, -1], (c_t * r * v).sum(0), alive[-1], S_tr


wm_rollout = torch.compile(_wm_rollout)
wm_err = torch.compile(_wm_err)
# static shapes: after the warmup the segment runs on --pi_batch rows instead of pi_batch x ceil(W / SEG) chunks, and a
# dynamic-shape recompile of the unrolled segment at the switch takes far longer than a second static graph
seg_rollout = torch.compile(_seg_rollout, dynamic=False)


# ------------------------------------------------------------------------------------------------
def wm_update():
    w = buffer.sample_windows(args.wm_batch, args.wm_window)
    S_hat = wm_rollout(w["s"], w["a"], w["xi"])
    loss, e_last = wm_err(S_hat, w["s1"], w["mask"])
    opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
    opt_wm.step()
    m = w["mask"][:, -1]
    return loss.detach() / args.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)


def policy_update_buffer():
    """Warmup update (L_raw only): --pi_batch whole real episodes of the buffer (from their first step) and their windows (one
    Transformer pass each, with grad); the episode's real states every SEG steps (same episode, inside the window)
    start chunks with their real observation history and previous action; all chunks roll out SEG steps closed loop
    in the WM in parallel (rows padded to pi_batch x ceil(W / SEG): one shape), one backward pass."""
    B = args.pi_batch
    bd, size = buffer.data, buffer.size
    cand = (bd["ep_step"][buffer._row(torch.arange(size, device=dev))] == 0).nonzero()  # (M, 2): age, env of episode starts
    pick = cand[torch.randint(len(cand), (B,), device=dev)]
    age, env = pick[:, 0], pick[:, 1]
    r0 = buffer._row(age)
    f, ep0 = bd["f"][r0, env], bd["ep_step"][r0, env].long()
    w0 = window_start(f)
    L = window_len(w0)
    Lmax = int(L.max())
    s_ = torch.rand(B, device=dev) * args.tau_max
    with torch.no_grad():
        text, drop = bank.sample(w0), torch.rand(B, device=dev) < args.text_drop
        x_s = noised_window(pi, w0, s_, Lmax)
    hd = pi.features(x_s, s_, text, drop, L)  # (B, Lmax, d); the chunk graphs are short, so it keeps its graph
    NC = (W + SEG - 1) // SEG
    bi = torch.arange(B, device=dev).repeat_interleave(NC)  # episode of each row
    cc = torch.arange(NC, device=dev).repeat(B)  # chunk index of each row
    agek = age[bi] + cc * SEG
    rk, ek = buffer._row(agek.clamp(max=size - 1)), env[bi]
    fk = bd["f"][rk, ek]
    row_ok = (agek < size) & (bd["ep_step"][rk, ek].long() == ep0[bi] + cc * SEG) & (fk - w0[bi] < L[bi])
    S0 = unflatten_state(bd["s"][rk, ek])
    xi, a_prev = bd["xi"][rk, ek], bd["a_prev"][rk, ek]
    xi_n = normalize_xi(xi)
    back = torch.arange(Hh - 1, -1, -1, device=dev).unsqueeze(0)
    back = torch.minimum(torch.minimum(back, (ep0[bi] + cc * SEG).unsqueeze(1)), agek.clamp(max=size - 1).unsqueeze(1))
    hrows = buffer._row(agek.clamp(max=size - 1).unsqueeze(1) - back)  # inside the episode and the buffer
    he = ek.unsqueeze(1).expand_as(hrows)
    with torch.no_grad():
        oh = mdp.add_noise(mdp.obs(unflatten_state(bd["s"][hrows, he]), bd["a_prev"][hrows, he], bd["xi"][hrows, he], bd["f"][hrows, he]))
    t = torch.arange(SEG, device=dev)
    pos = (fk - w0[bi]).unsqueeze(1) + t  # frame of the window
    valid = (pos < L[bi].unsqueeze(1)) & row_ok.unsqueeze(1)
    h_seg = hd[bi.unsqueeze(1), pos.clamp(0, Lmax - 1)]
    fr = torch.minimum(fk.unsqueeze(1) + t + 1, motion.clip_end[motion.clip_id[fk]].unsqueeze(1))
    nrow = row_ok.sum().clamp(min=1)
    wm.requires_grad_(False)
    opt_pi.zero_grad(set_to_none=True)
    J, _, _, _, rs, al, _ = seg_rollout(S0, oh, a_prev, h_seg, xi, xi_n, fr, valid)
    (-(J * row_ok).sum() / nrow).backward()
    gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
    nn.utils.clip_grad_value_(pi.parameters(), 0.1)
    if torch.isfinite(gn):
        opt_pi.step()
        ema.update(pi)
    wm.requires_grad_(True)
    ir = rs.detach()[row_ok].sum() / valid.sum().clamp(min=1) / 0.1
    return (-(J.detach() * row_ok).sum() / nrow, ir, gn.detach(), al.detach()[row_ok].mean(), ir, L.float().mean())


_, _OV_INV, _OV_N = torch.unique(bank.clip_ov, return_inverse=True, return_counts=True)
_OV_ORDER, _OV_START = torch.argsort(_OV_INV), torch.cumsum(_OV_N, 0) - _OV_N
TMR_LOG = {"cos": [], "feat": [], "align": []}  # the terms of L_perc (1 - cos, layerwise nL1) and L_align


def sample_clips_prompt_uniform(n: int) -> torch.Tensor:
    """n train clips: a uniform overview prompt, then a uniform clip of it (as in Motion RDM)."""
    g = torch.randint(len(_OV_N), (n,), device=dev)
    return _OV_ORDER[_OV_START[g] + (torch.rand(n, device=dev) * _OV_N[g]).long().clamp(max=_OV_N[g] - 1)]


def policy_update_window(it: int):
    """Denoiser update after the warmup: --pi_batch prompt-uniform clips from their GT first frame (observation history =
    the start observation repeated, previous action 0, xi of a random buffer step); one closed-loop WM rollout over the
    clip's first window in --bptt_len segments, the state passed on detached (L_raw); plus L_perc and L_align of the
    realized window x0_hat (start state included) vs the GT window and the prompt, ramped in over --tmr_ramp iterations."""
    B = args.pi_batch
    c = sample_clips_prompt_uniform(B)
    f = motion.clip_start[c]
    w0 = window_start(f)
    L = window_len(w0)
    Lmax = int(L.max())
    bd, size = buffer.data, buffer.size
    xi = bd["xi"][buffer._row(torch.randint(size, (B,), device=dev)), torch.randint(buffer.N, (B,), device=dev)]
    xi_n = normalize_xi(xi)
    St = motion.ref_state(f)
    a_prev = torch.zeros(B, NUM_J, device=dev)
    with torch.no_grad():
        oh = mdp.add_noise(mdp.obs(St, a_prev, xi, f)).unsqueeze(1).repeat(1, Hh, 1)
        s_ = torch.rand(B, device=dev) * args.tau_max
        text, drop = bank.sample(w0), torch.rand(B, device=dev) < args.text_drop
        x_s = noised_window(pi, w0, s_, Lmax)
    hd = pi.features(x_s, s_, text, drop, L)
    wm.requires_grad_(False)
    opt_pi.zero_grad(set_to_none=True)
    t = torch.arange(SEG, device=dev)
    ce = motion.clip_end[c].unsqueeze(1)
    Jt, rsum, vsum, als, nseg = 0.0, 0.0, 0.0, [], 0
    Ps, Rs, Qs = [St[0].unsqueeze(1)], [St[1].unsqueeze(1)], [St[4].unsqueeze(1)]
    for k in range((Lmax + SEG - 1) // SEG):
        pos = k * SEG + t
        valid = (pos < L.unsqueeze(1)).expand(B, SEG)
        h_seg = hd[:, pos.clamp(max=Lmax - 1)]
        fr = torch.minimum(f.unsqueeze(1) + pos + 1, ce)
        J, St, oh, a_prev, rs, al, S_tr = seg_rollout(St, oh, a_prev, h_seg, xi, xi_n, fr, valid)
        ok = valid[:, 0]
        Jt = Jt + (J * ok).sum()
        nseg = nseg + ok.sum()
        rsum, vsum = rsum + rs.detach().sum(), vsum + valid.sum()
        als.append(al.detach()[ok])
        if tmr is not None:
            Ps.append(S_tr[0]), Rs.append(S_tr[1]), Qs.append(S_tr[4])
        St, oh, a_prev = tuple(x.detach() for x in St), oh.detach(), a_prev.detach()
    loss = -Jt / nseg.clamp(min=1)
    w_tmr = min(max((it - args.warmup_iters) / max(args.tmr_ramp, 1), 0.0), 1.0)
    if tmr is not None and w_tmr > 0:
        nf = L + 1  # frames incl. the start state
        P, R, Q = torch.cat(Ps, 1), torch.cat(Rs, 1), torch.cat(Qs, 1)
        z_gen = tmr.motion_latents_diff(P, R, Q, nf)
        lay_gen, m_gen = _TMR_CAP["layers"], _TMR_CAP["mask"]
        with torch.no_grad():
            gf = torch.minimum(f.unsqueeze(1) + torch.arange(P.shape[1], device=dev), ce)
            z_gt = tmr.motion_latents_diff(motion.root_p[gf], motion.root_R[gf], motion.q[gf], nf)
            lay_gt = _TMR_CAP["layers"]
        if args.lambda_perc > 0:  # L_perc = lambda_feat x layerwise nL1 of the frame tokens + (1 - cos) of the embeddings
            cos_d = (1 - nn.functional.cosine_similarity(z_gen, z_gt, dim=-1)).mean()
            m3 = m_gen.unsqueeze(-1).float()
            fl = []
            for hg, ht in zip(lay_gen, lay_gt):  # every layer's frame tokens (the 2 summary tokens dropped)
                hg, ht = hg[:, 2:], ht[:, 2:]
                fl.append(((hg - ht).abs() * m3).sum() / ((ht.abs() * m3).sum() + 1e-6))
            feat = torch.stack(fl).mean()
            loss = loss + w_tmr * args.lambda_perc * (args.lambda_feat * feat + cos_d)
            TMR_LOG["cos"].append(float(cos_d.detach())), TMR_LOG["feat"].append(float(feat.detach()))
        if args.lambda_align > 0:  # symmetric InfoNCE; other prompts that are near duplicates (LLM2Vec cos > 0.95) are masked
            ids = bank.ids(w0)
            tl = tmr.text_latents(bank.emb[ids].float())
            logits = nn.functional.normalize(tl, dim=-1) @ nn.functional.normalize(z_gen, dim=-1).T / args.align_temp
            e = nn.functional.normalize(bank.emb[ids].float(), dim=-1)
            eye = torch.eye(B, dtype=torch.bool, device=dev)
            logits = logits.masked_fill(((e @ e.T) > 0.95) & ~eye, float("-inf"))
            tgt = torch.arange(B, device=dev)
            align = 0.5 * (nn.functional.cross_entropy(logits, tgt) + nn.functional.cross_entropy(logits.T, tgt))
            loss = loss + w_tmr * args.lambda_align * align
            TMR_LOG["align"].append(float(align.detach()))
    loss.backward()
    gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
    nn.utils.clip_grad_value_(pi.parameters(), 0.1)
    if torch.isfinite(gn):
        opt_pi.step()
        ema.update(pi)
    wm.requires_grad_(True)
    ir = rsum / vsum.clamp(min=1) / 0.1
    return -Jt.detach() / nseg.clamp(min=1), ir, gn.detach(), torch.cat(als).mean(), ir, L.float().mean()


def save(it: int):
    ck = {"wm": wm.state_dict(), "pi": pi.state_dict(), "pi_ema": ema.state_dict(), "opt_wm": opt_wm.state_dict(),
          "opt_pi": opt_pi.state_dict(), "iteration": it, "args": CKPT_ARGS}
    last = os.path.join(args.log_dir, "last.pt")
    torch.save(ck, last + ".tmp")
    os.replace(last + ".tmp", last)
    small = {k: ck[k] for k in ("pi", "pi_ema", "wm", "args")}
    path = os.path.join(args.log_dir, f"ckpt_{it:06d}.pt")
    torch.save(small, path + ".tmp")
    os.replace(path + ".tmp", path)
    if args.ckpt_keep:
        olds = sorted(f for f in os.listdir(args.log_dir) if f.startswith("ckpt_") and f.endswith(".pt"))
        for f in olds[: -args.ckpt_keep]:
            os.remove(os.path.join(args.log_dir, f))


# ------------------------------------------------------------------------------------------------
sim_cfg = make_sim(dev, args)
with launch_simulation(sim_cfg, args):
    env = TrackingSim(sim_cfg, args.num_envs, motion, mdp, gamma=args.gamma, self_collisions=bool(args.self_collisions))
    env.start0_frac = args.start0_frac
    IT = [start_it]  # current iteration, read by the reset sampler
    _adaptive_frames = env.sample_frames

    def _reset_frames(n: int):
        """Warmup: adaptive resets; after it, a prompt-uniform train clip at its GT first frame."""
        if IT[0] < args.warmup_iters:
            return _adaptive_frames(n)
        f_ = motion.clip_start[sample_clips_prompt_uniform(n)]
        return f_, motion.frame_bin[f_]
    env.sample_frames = _reset_frames
    buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev)
    N = args.num_envs
    obs_hist = torch.zeros(N, Hh, OBS_DIM, device=dev)
    env_feat = torch.zeros(N, W, args.d, dtype=torch.bfloat16, device=dev)
    env_w0 = torch.zeros(N, dtype=torch.long, device=dev)
    ar_N = torch.arange(N, device=dev)

    @torch.no_grad()
    def collect(n_steps: int, stats: dict):
        global obs_hist, sim_steps
        for _ in range(n_steps):
            S = env.state()
            o = mdp.add_noise(mdp.obs(S, env.a_prev, env.xi, env.f))
            fresh = env.ep_step == 0
            obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
            pi.obs_norm.update(o)
            re = (fresh | (env.f >= env_w0 + W)).nonzero(as_tuple=False).squeeze(-1)
            for idx in re.split(1024) if len(re) else ():  # new window: episode start, or the window ran out
                w0 = torch.where(fresh[idx], window_start(env.f[idx]), env.f[idx])
                L = window_len(w0)
                Lmax = int(L.max())
                pi.x_norm.update(gt_motion(motion, w0, Lmax)[torch.arange(Lmax, device=dev) < L.unsqueeze(-1)])
                s_r = torch.rand(len(idx), device=dev) * args.tau_max
                drop = torch.rand(len(idx), device=dev) < args.text_drop
                feat = pi.features(noised_window(pi, w0, s_r, Lmax), s_r, bank.sample(w0), drop, L)
                env_feat[idx, :Lmax] = feat.to(torch.bfloat16)
                env_w0[idx] = w0
            a = pi.act(env_feat[ar_N, (env.f - env_w0).clamp(0, W - 1)].float(), obs_hist)
            a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
            out = env.step(a)
            buffer.add(out)
            S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
            wm.in_norm.update(wm.inputs(S0, out["a"], normalize_xi(out["xi"])))
            wm.out_norm.update(wm.targets(S0, S1))
            sim_steps += N
            stats["r"].append(out["r"].mean() / 0.1)
            if "ep_len" in out:
                stats["ep_len"].append(out["ep_len"].mean())
                stats["ep_ret"].append(out["ep_ret_norm"].mean())
                stats["term"].append(out["term"].float().sum())
                stats["done"].append(out["done"].float().sum())

    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    collect(max(args.warmup_steps, args.wm_window), stats)  # also on --resume: the replay buffer is not checkpointed
    log_f = open(os.path.join(args.log_dir, "train_log.csv"), "a")
    if start_it == 0:
        log_f.write("iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,imag_rew,imag_rew_late,pi_gradnorm,imag_survival,"
                    "imag_len,sim_rew,ep_len,ep_ret_norm,term_frac,it_per_s,lr,perc_cos,perc_feat,align\n")
    t_start = time.time() - wall_offset
    t_log = time.time()
    step_acc = 0.0
    agg = {"wm": [], "wm8": [], "pi": [], "ir": [], "irl": [], "gn": [], "surv": [], "len": []}
    for it in range(start_it, args.iterations):
        IT[0] = it
        if it == args.warmup_iters:  # end of the warmup: new objective, fresh Adam moments
            opt_pi.state.clear(), opt_wm.state.clear()
            print(f"it {it}: warmup done; rollouts from the GT first state, clip-start resets"
                  + (f", L_perc / L_align ramped in over {args.tmr_ramp} iterations" if tmr is not None else ""), flush=True)
        lr = lr_at(it)
        for o in (opt_wm, opt_pi):
            for gparam in o.param_groups:
                gparam["lr"] = lr
        step_acc += 1.0 / args.utd
        n = int(step_acc)
        step_acc -= n
        collect(n, stats)
        for _ in range(args.wm_batches):
            l, e8 = wm_update()
        agg["wm"].append(l), agg["wm8"].append(e8)
        if it >= args.wm_only_iters:
            if it >= args.warmup_iters:
                pl, ir, gn, surv, irl, ln = policy_update_window(it)
            else:
                pl, ir, gn, surv, irl, ln = policy_update_buffer()
            for k, v in zip(("pi", "ir", "gn", "surv", "irl", "len"), (pl, ir, gn, surv, irl, ln)):
                agg[k].append(v)
        if (it + 1) % args.log_every == 0:
            mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))
            ips = args.log_every / (time.time() - t_log)
            t_log = time.time()
            wall_h = (time.time() - t_start) / 3600
            term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
            tmr_m = [sum(v) / len(v) if v else float("nan") for v in TMR_LOG.values()]
            row = [it + 1, wall_h, sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["ir"]), mean(agg["irl"]),
                   mean(agg["gn"]), mean(agg["surv"]), mean(agg["len"]), mean(stats["r"]), mean(stats["ep_len"]), mean(stats["ep_ret"]),
                   term_frac, ips, lr, *tmr_m]
            log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
            log_f.flush()
            print(f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f} | pi {row[5]:.3f} imag_r {row[6]:.3f} late {row[7]:.3f} "
                  f"surv {row[9]:.3f} len {row[10]:.0f} | sim_r {row[11]:.3f} ep_len {row[12]:.1f} ep_ret {row[13]:.3f} term {term_frac:.2f} "
                  f"| {ips:.2f} it/s" + (f" | cos {tmr_m[0]:.3f} feat {tmr_m[1]:.3f} align {tmr_m[2]:.3f}"
                                         if any(TMR_LOG.values()) else ""), flush=True)
            for v in TMR_LOG.values():
                v.clear()
            stats = {k: [] for k in stats}
            agg = {k: [] for k in agg}
        if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations:
            save(it + 1)
