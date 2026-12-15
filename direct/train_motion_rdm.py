"""DIRECT Motion RDM post-training: teacher-free Representation Distribution Matching for direct one-step generation.

From a base checkpoint (--init; denoiser = its EMA weights, WM = its world model), each update rolls out --batch train
clips exactly as one-step inference does (GT first state, pure-noise window at tau = 1, no CFG, the action head acting
closed loop in the world model over the whole window <= 10 s) and encodes the realized motions with the frozen TMR
motion encoder (--tmr, the train-only TMR-G1 evaluator). Clips are drawn prompt-uniform (a uniform prompt, then a
uniform clip of it); every reference statistic weighs a train clip by 1 / (clips of its prompt) accordingly. The loss is
  L_post = L_MMD / (sg(|L_MMD|) + delta) + --align_w x L_align
  L_MMD    biased squared MMD (Gaussian kernel, bandwidth 0.5 x the median motion-embedding distance of the train clips)
           between the rollouts' motion embeddings and all train clips (exact attraction), self-normalized by its
           stop-gradient value
  L_align  TMR's symmetric in-batch contrastive loss between the rollouts' motion embeddings and the TMR text
           embeddings of their prompts (temperature --align_temp; prompts with LLM2Vec cosine > 0.95 are not negatives)
Collection (pure-noise windows) and world-model training continue as in base training. The rollout state is detached
every --bptt_len steps.
Usage: python direct/train_motion_rdm.py --init logs/direct_base/ckpt_050000.pt --log_dir logs/direct_motion_rdm
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--init", type=str, required=True, help="base checkpoint (direct/train_base.py)")
parser.add_argument("--align_w", type=float, default=1.0, help="weight of L_align (0 = L_MMD only)")
parser.add_argument("--align_temp", type=float, default=0.1, help="temperature of the alignment softmax (as TMR-G1 training)")
parser.add_argument("--batch", type=int, default=64, help="rollouts per update")
parser.add_argument("--micro_batch", type=int, default=0, help="rollouts per backward pass (0 = --batch); smaller runs "
                    "an exact two-pass replay: the loss gradient w.r.t. every motion embedding first, then chunked backward")
parser.add_argument("--bptt_len", type=int, default=32, help="detach the rollout state every this many steps")
parser.add_argument("--grad_clip", type=float, default=10.0, help="denoiser gradient-norm clip")
parser.add_argument("--lr", type=float, default=2e-6, help="constant learning rate (denoiser and world model)")
parser.add_argument("--iterations", type=int, default=1000)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=10)
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--action_noise", type=float, default=0.1)
parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
parser.add_argument("--start0_frac", type=float, default=0.2, help="fraction of resets at the clip's first frame")
parser.add_argument("--data_dir", type=str, default=os.path.join(REPO, "data", "bones"))
parser.add_argument("--text_emb", type=str, default=None, help="default: <data_dir>/bones_llm2vec.npz")
parser.add_argument("--tmr", type=str, default=os.path.join(REPO, "data", "tmr_g1_trainonly.pt"))
parser.add_argument("--rdm_ref", type=str, default=os.path.join(REPO, "data", "rdm_ref_dist.pt"), help="tools/build_rdm_ref.py")
parser.add_argument("--self_collisions", type=int, default=1)
parser.add_argument("--ckpt_every", type=int, default=1000)
parser.add_argument("--ckpt_keep", type=int, default=0, help="keep the newest N numbered checkpoints (0 = all)")
parser.add_argument("--log_every", type=int, default=5)
parser.add_argument("--log_dir", type=str, default=os.path.join(REPO, "logs", "direct_motion_rdm"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None)
add_launcher_args(parser)
args = parser.parse_args()

import torch
import torch.nn as nn

from direct.buffer import ReplayBuffer
from direct.env import TrackingSim, make_sim
from direct.kinematics import G1Kinematics
from direct.mdp import MDP, OBS_DIM, normalize_xi, unflatten_state
from direct.motion import MotionLib
import direct.networks as networks
from direct.networks import WorldModel
from direct.denoiser import DirectDenoiser
from direct.robot import default_joint_pos_list
from direct.text import TextBank
from direct.tmr_eval import TMREvaluator, no_tf32

SIGMA_SCALE = 0.5  # MMD kernel bandwidth = this x the median motion-embedding distance of the train clips
DUP_COS = 0.95  # alignment: prompts with LLM2Vec cosine above this are not negatives of each other

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
networks.AMP_DTYPE = torch.bfloat16
dev = "cuda:0"
os.makedirs(args.log_dir, exist_ok=True)
json.dump(vars(args), open(os.path.join(args.log_dir, "args.json"), "w"), indent=2)

ck0 = torch.load(args.init, map_location=dev)
a1 = ck0["args"]  # {"model": architecture, "base": base-training settings}
arch = a1["model"]
W, Hh, SEG = arch["window"], arch["obs_hist"], args.bptt_len
RDM_KEYS = ("align_w", "align_temp", "batch", "iterations", "lr", "bptt_len", "grad_clip", "num_envs", "buffer_steps", "utd",
            "wm_window", "wm_batches", "wm_batch", "gamma", "action_noise", "warmup_steps", "start0_frac", "self_collisions",
            "seed")
CKPT_ARGS = {"model": arch, "base": a1["base"], "motion_rdm": {k: vars(args)[k] for k in RDM_KEYS}}  # no paths
B, MB = args.batch, args.micro_batch or args.batch

kin = G1Kinematics(dev)
dd = args.data_dir
motion = MotionLib(f"{dd}/bones_g1_50hz.npz", f"{dd}/bones_index.jsonl", kin, dev, seed=args.seed)
bank = TextBank(motion, args.text_emb or f"{dd}/bones_llm2vec.npz", dev)
print(f"BONES-SEED: {len(motion.names)} clips, {motion.num_frames / 50 / 3600:.1f} h, {len(bank.texts)} prompts", flush=True)
mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev))
mdp.no_ref_obs = True

wm = WorldModel().to(dev)
pi = DirectDenoiser(W, Hh, OBS_DIM, d=arch["d"], layers=arch["layers"], heads=arch["heads"]).to(dev)
opt_wm = torch.optim.Adam(wm.parameters(), lr=args.lr)
opt_pi = torch.optim.Adam(pi.parameters(), lr=args.lr, betas=(0.9, 0.95))
for blk in pi.blocks:  # fuse the norms and activations of each block (parameter names unchanged)
    blk.compile(dynamic=True)
start_it, wall_offset, sim_steps, ck = 0, 0.0, 0, None
if args.resume:
    ck = torch.load(args.resume, map_location=dev)
    wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck["pi"])
    opt_wm.load_state_dict(ck["opt_wm"]), opt_pi.load_state_dict(ck["opt_pi"])
    start_it = ck["iteration"]  # wall_h and sim_steps of the log count from the resume
else:
    wm.load_state_dict(ck0["wm"]), pi.load_state_dict(ck0["pi_ema"])
    print(f"init {args.init}, denoiser = its EMA weights", flush=True)
del ck0
print(f"denoiser: {sum(p.numel() for p in pi.parameters()) / 1e6:.1f} M parameters", flush=True)
tmr = TMREvaluator(args.tmr, kin, dev)
tmr.motion_enc.requires_grad_(False), tmr.text_enc.requires_grad_(False)

# ---- prompts, prompt-uniform sampling and reference statistics ----
C_ALL = len(motion.names)
n_all = motion.clip_len.clamp(max=W)  # steps scored per clip at inference: min(clip, 10 s)
text_lat = torch.cat([tmr.text_latents(bank.emb[bank.clip_ov[i : i + 4096]]) for i in range(0, C_ALL, 4096)])
_, OV_INV, OV_N = torch.unique(bank.clip_ov, return_inverse=True, return_counts=True)
OV_ORDER, OV_START = torch.argsort(OV_INV), torch.cumsum(OV_N, 0) - OV_N  # clips grouped by prompt
REF_W = (1.0 / OV_N[OV_INV]).double()
REF_W = REF_W / REF_W.sum()  # every prompt weighs the same, its clips share the weight


def sample_clips(n: int) -> torch.Tensor:
    """n train clips: a uniform prompt, then a uniform clip of it."""
    g = torch.randint(len(OV_N), (n,), device=dev)
    return OV_ORDER[OV_START[g] + (torch.rand(n, device=dev) * OV_N[g]).long().clamp(max=OV_N[g] - 1)]


REF = torch.load(args.rdm_ref, map_location=dev)
assert REF["n_clips"] == C_ALL, f"{args.rdm_ref} holds {REF['n_clips']} clips, the library {C_ALL}: rerun tools/build_rdm_ref.py"
REF_M = REF["Z"][:, :256].contiguous()  # motion embeddings of the train clips
R_GAMMA = 1.0 / (2 * (SIGMA_SCALE * REF["sigma"]) ** 2)
REF_M2 = (REF_M**2).sum(-1)
MMD_W = REF_W.float()
with torch.no_grad(), no_tf32():  # weighted mean kernel over all reference pairs
    K_RR = sum(float(REF_W[i : i + 4096] @ (torch.exp(-R_GAMMA * (REF_M2[i : i + 4096, None] + REF_M2[None] - 2 * REF_M[i : i + 4096] @ REF_M.T).clamp(min=0)).double() @ REF_W))
               for i in range(0, C_ALL, 4096))
print(f"MMD on the motion embedding: bandwidth {SIGMA_SCALE} x {REF['sigma']:.3f}, k_rr {K_RR:.4f}", flush=True)
del ck

# per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                       torch.full((29,), 3e-3), torch.full((29,), 5e-2))).to(dev)


def window_start(f: torch.Tensor) -> torch.Tensor:
    """Start w0 of the window holding frame f: the clip's first frame when the clip fits in W frames, else f."""
    c = motion.clip_id[f]
    cs, ce = motion.clip_start[c], motion.clip_end[c]
    return torch.where(ce - cs <= W, cs, f)


def window_len(w0: torch.Tensor) -> torch.Tensor:
    """Valid frames L of the window after w0: up to the clip end, at most W."""
    return (motion.clip_end[motion.clip_id[w0]] - w0).clamp(1, W)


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


wm_rollout = torch.compile(_wm_rollout)
wm_err = torch.compile(_wm_err)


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


def rollout(c, noise):
    """One-step rollouts of clips c as at inference (GT first state, pure-noise window, no CFG, closed loop in the
    world model over min(clip, 10 s)); returns the TMR motion embeddings (B, 256)."""
    n_ = len(c)
    f0, ce, n = motion.clip_start[c], motion.clip_end[c], n_all[c]
    Lmax = int(n.max())
    St = motion.ref_state(f0)
    xi = torch.zeros(n_, 33, device=dev)
    xi[:, 0] = 1.0  # eval-mode sim context
    xi_n = normalize_xi(xi)
    a = torch.zeros(n_, 29, device=dev)
    oh = mdp.obs(St, a, xi, f0).unsqueeze(1).repeat(1, Hh, 1)
    hd = pi.features(noise[:, :Lmax], torch.ones(n_, device=dev), bank.sample(f0), torch.zeros(n_, dtype=torch.bool, device=dev), n)
    P, R, Q = [St[0]], [St[1]], [St[4]]
    for t in range(Lmax - 1):
        a = pi.act(hd[:, t], oh)
        St = wm.step(St, a, xi_n)
        if (t + 1) % SEG == 0:
            St, a, oh = tuple(x.detach() for x in St), a.detach(), oh.detach()
        oh = torch.cat((oh[:, 1:], mdp.obs(St, a, xi, torch.minimum(f0 + t + 1, ce)).unsqueeze(1)), 1)
        P.append(St[0]), R.append(St[1]), Q.append(St[4])
    return tmr.motion_latents_diff(torch.stack(P, 1), torch.stack(R, 1), torch.stack(Q, 1), n)


def update():
    """One step on --batch rollouts. With --micro_batch < --batch, pass 1 rolls out all rows and gives the exact
    gradient of the loss w.r.t. each row's embedding; pass 2 replays the rows in chunks with the same clips and noise and
    backpropagates that gradient (the rollout is deterministic), so the update equals one backward pass over the batch."""
    wm.requires_grad_(False)
    c = sample_clips(B)
    noise = torch.randn(B, W, 73, device=dev)
    chunks = torch.arange(B, device=dev).split(MB)
    if MB < B:
        # same chunks and the same (grad-enabled) kernels as the replay, or bf16 differences grow along the closed loop
        mlat = torch.cat([rollout(c[k], noise[k]).detach() for k in chunks]).requires_grad_()
    else:
        mlat = rollout(c, noise)
    align = torch.zeros((), device=dev)
    z2 = (mlat**2).sum(-1)
    d_gg = (z2.unsqueeze(1) + z2.unsqueeze(0) - 2 * mlat @ mlat.T).clamp(min=0)
    d_gr = (z2.unsqueeze(1) + REF_M2.unsqueeze(0) - 2 * mlat @ REF_M.T).clamp(min=0)
    k_gg, k_gr = torch.exp(-R_GAMMA * d_gg).mean(), (torch.exp(-R_GAMMA * d_gr) @ MMD_W).mean()
    mmd = k_gg - 2 * k_gr + K_RR
    loss = mmd / (mmd.detach().abs() + 1e-7)  # L_MMD / (sg(|L_MMD|) + delta)
    if args.align_w > 0:
        logits = nn.functional.normalize(text_lat[c], dim=-1) @ nn.functional.normalize(mlat, dim=-1).T / args.align_temp
        e = nn.functional.normalize(bank.emb[bank.clip_ov[c]].float(), dim=-1)
        eye = torch.eye(B, dtype=torch.bool, device=dev)
        logits = logits.masked_fill(((e @ e.T) > DUP_COS) & ~eye, float("-inf"))
        tgt = torch.arange(B, device=dev)
        align = 0.5 * (nn.functional.cross_entropy(logits, tgt) + nn.functional.cross_entropy(logits.T, tgt))
        loss = loss + args.align_w * align
    opt_pi.zero_grad(set_to_none=True)
    if MB < B:
        (g,) = torch.autograd.grad(loss, mlat)
        for k in chunks:
            (rollout(c[k], noise[k]) * g[k]).sum().backward()
    else:
        loss.backward()
    wm.requires_grad_(True)
    gn = nn.utils.clip_grad_norm_(pi.parameters(), args.grad_clip)
    if torch.isfinite(gn):
        opt_pi.step()
    return mmd.detach().float(), align.detach(), k_gg.detach(), k_gr.detach(), gn.detach(), n_all[c].float().mean()


def save(it: int):
    ck = {"wm": wm.state_dict(), "pi": pi.state_dict(), "opt_wm": opt_wm.state_dict(), "opt_pi": opt_pi.state_dict(),
          "iteration": it, "args": CKPT_ARGS}
    last = os.path.join(args.log_dir, "last.pt")
    torch.save(ck, last + ".tmp")
    os.replace(last + ".tmp", last)
    small = {k: ck[k] for k in ("pi", "args")}  # one-step inference needs no WM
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
    buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev)
    N = args.num_envs
    obs_hist = torch.zeros(N, Hh, OBS_DIM, device=dev)
    env_feat = torch.zeros(N, W, arch["d"], dtype=torch.bfloat16, device=dev)
    env_w0 = torch.zeros(N, dtype=torch.long, device=dev)
    ar_N = torch.arange(N, device=dev)

    @torch.no_grad()
    def collect(n_steps: int, stats: dict):
        """Simulator steps with the current one-step denoiser (pure-noise windows), for the world model."""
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
                ones = torch.ones(len(idx), device=dev)
                feat = pi.features(torch.randn(len(idx), int(L.max()), 73, device=dev), ones, bank.sample(w0),
                               torch.zeros(len(idx), dtype=torch.bool, device=dev), L)
                env_feat[idx, : feat.shape[1]] = feat.to(torch.bfloat16)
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
        log_f.write("iteration,wall_h,sim_steps,wm_loss,wm_err8,mmd,align,k_gg,k_gr,pi_gradnorm,rollout_len,sim_rew,"
                    "ep_len,ep_ret_norm,term_frac,it_per_s\n")
    t_start = time.time() - wall_offset
    t_log = time.time()
    step_acc = 0.0
    agg = {"wm": [], "wm8": [], "mmd": [], "align": [], "kgg": [], "kgr": [], "gn": [], "len": []}
    for it in range(start_it, args.iterations):
        step_acc += 1.0 / args.utd
        n = int(step_acc)
        step_acc -= n
        collect(n, stats)
        for _ in range(args.wm_batches):
            l, e8 = wm_update()
        agg["wm"].append(l), agg["wm8"].append(e8)
        for k, v in zip(("mmd", "align", "kgg", "kgr", "gn", "len"), update()):
            agg[k].append(v)
        if (it + 1) % args.log_every == 0:
            mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))
            ips = args.log_every / (time.time() - t_log)
            t_log = time.time()
            wall_h = (time.time() - t_start) / 3600
            term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
            row = [it + 1, wall_h, sim_steps] + [mean(agg[k]) for k in ("wm", "wm8", "mmd", "align", "kgg", "kgr", "gn", "len")]
            row += [mean(stats["r"]), mean(stats["ep_len"]), mean(stats["ep_ret"]), term_frac, ips]
            log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
            log_f.flush()
            print(f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f} | mmd {row[5]:.4f} align {row[6]:.3f} "
                  f"k_gg {row[7]:.4f} k_gr {row[8]:.4f} gn {row[9]:.2f} len {row[10]:.0f} | sim_r {row[11]:.3f} "
                  f"ep_len {row[12]:.1f} term {term_frac:.2f} | {ips:.2f} it/s", flush=True)
            stats = {k: [] for k in stats}
            agg = {k: [] for k in agg}
        if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations:
            save(it + 1)
