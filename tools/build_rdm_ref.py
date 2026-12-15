"""Build the reference distribution of the train split for Motion RDM post-training (direct/train_motion_rdm.py).

Every train clip (its first <= --window frames, as one-step inference scores it) goes through the evaluator's own
no-grad path in full fp32; the output holds
    Z        (C, 512) [motion latent, beta * text latent] per clip, in the motion library's clip order
    sigma    median pairwise distance of the motion latents (MMD kernel bandwidth before Motion RDM's 0.5 scale),
             estimated on 4096 x 4096 pairs of 8192 clips drawn with a fixed seed
    beta     sigma / median pairwise distance of the text latents (same pairs)
    k_rr     mean Gaussian kernel over all pairs of Z at sigma (unweighted; Motion RDM recomputes its own)
    n_clips  C
Motion RDM reads Z[:, :256] (the motion embeddings), sigma and n_clips; the text half, beta and k_rr are kept so the
file matches the released ref_dist/rdm_ref_dist.pt.
Usage: python tools/build_rdm_ref.py --out data/rdm_ref_dist.pt
"""

from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch

from direct.kinematics import G1Kinematics
from direct.motion import MotionLib
from direct.text import TextBank
from direct.tmr_eval import TMREvaluator, no_tf32

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default=os.path.join(REPO, "data", "bones"))
ap.add_argument("--text_emb", default=None, help="default: <data_dir>/bones_llm2vec.npz")
ap.add_argument("--tmr", default=os.path.join(REPO, "data", "tmr_g1_trainonly.pt"))
ap.add_argument("--window", type=int, default=500, help="frames scored per clip (the model's window, 10 s)")
ap.add_argument("--out", default=os.path.join(REPO, "data", "rdm_ref_dist.pt"))
args = ap.parse_args()

dev = "cuda:0"
kin = G1Kinematics(dev)
dd = args.data_dir
motion = MotionLib(f"{dd}/bones_g1_50hz.npz", f"{dd}/bones_index.jsonl", kin, dev)
bank = TextBank(motion, args.text_emb or f"{dd}/bones_llm2vec.npz", dev)
tmr = TMREvaluator(args.tmr, kin, dev)
C = len(motion.names)
n_all = motion.clip_len.clamp(max=args.window)

with torch.no_grad(), no_tf32():
    text_lat = torch.cat([tmr.text_latents(bank.emb[bank.clip_ov[i : i + 4096]]) for i in range(0, C, 4096)])
    Tm = int(n_all.max())
    mlat = []
    for i in range(0, C, 512):
        cs, nn_ = motion.clip_start[i : i + 512], n_all[i : i + 512]
        ix = cs.unsqueeze(1) + torch.minimum(torch.arange(Tm, device=dev).unsqueeze(0), (nn_ - 1).unsqueeze(1))
        mlat.append(tmr.encode_motions(motion.root_p[ix].float(), motion.root_q[ix].float(), motion.q[ix].float(), nn_))
    mlat = torch.cat(mlat)
    sub = torch.randperm(C, device=dev, generator=torch.Generator(device=dev).manual_seed(0))[:8192]
    med = lambda x: torch.cdist(x[sub[:4096]], x[sub[4096:]]).median()
    sigma = float(med(mlat))
    beta = sigma / float(med(text_lat))
    Z = torch.cat((mlat, beta * text_lat), -1)
    gamma = 1.0 / (2 * sigma**2)
    Zs2 = (Z**2).sum(-1)
    k_rr = sum(float(torch.exp(-gamma * (Zs2[i : i + 4096, None] + Zs2[None] - 2 * Z[i : i + 4096] @ Z.T).clamp(min=0)).double().sum())
               for i in range(0, C, 4096)) / C**2
torch.save({"Z": Z, "sigma": sigma, "beta": beta, "k_rr": k_rr, "n_clips": C}, args.out)
print(f"{args.out}: {C} clips, sigma {sigma:.3f}, beta {beta:.3f}, k_rr {k_rr:.4f}")
