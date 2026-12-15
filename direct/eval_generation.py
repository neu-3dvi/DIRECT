"""Generation metrics of rollouts (direct/infer.py --record) under one TMR-G1 evaluator (--tmr: the train-only
data/tmr_g1_trainonly.pt by default; data/tmr_g1_fulldata.pt and data/tmr_g1_testonly.pt are the held-out ones)

    R@1, R@2, R@3   text-to-motion retrieval among 32 candidates: one random split into groups of 32 (HumanML3D
                    protocol, the split drawn with --seed)
    Whole R@3       every prompt against every motion of the recording; prompts whose LLM2Vec cosine > --dup_cos count
                    as the same prompt (Kimodo's rule; the seeds of one clip share their prompt)
    FID             Frechet distance between Gaussians fitted to the rollout and GT motion features; FID_unit on the
                    L2-normalized features (Kimodo's TMR FID)
    MM-Dist         mean distance between each prompt's text feature and its motion feature
    Div.            mean feature distance of 300 random motion pairs (drawn with --seed); closer to GT is better
    physics         Penetration, Floating, Skating and Jerk (direct/motion_metrics.py), independent of the evaluator
Rows: "rollout" and "gt" (the GT clips, cropped to the rollout length min(clip, 10 s)). One call is one draw of the
32-way groups and of the diversity pairs, shared by both rows; run it with several --seed values to average them.
Usage: python direct/eval_generation.py rec.npz [rec2.npz ...] [--tmr data/tmr_g1_fulldata.pt --out rec_fulldata.json]
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy import linalg

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from direct.kinematics import G1Kinematics
from direct.motion_metrics import MotionMetrics
from direct.tmr_eval import TMREvaluator, no_tf32

ap = argparse.ArgumentParser()
ap.add_argument("recs", nargs="+")
ap.add_argument("--tmr", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tmr_g1_trainonly.pt"))
ap.add_argument("--dup_cos", type=float, default=0.99)
ap.add_argument("--seed", type=int, default=0, help="draw of the 32-way groups and of the diversity pairs")
ap.add_argument("--out", default=None, help="json path (default: next to the first recording)")
a = ap.parse_args()


def ranks(sims: np.ndarray, same: np.ndarray) -> np.ndarray:
    """0-based rank of each query's GT among all candidates (rows = queries); the GT score is the best score over the
    candidates whose prompt counts as the same; ties averaged (TMR's contrastive_metrics)."""
    d = -sims
    gt = np.where(same, d, np.inf).min(1, keepdims=True)
    return (d < gt).sum(1) + ((d == gt).sum(1) - 1) / 2


def fid(x: np.ndarray, y: np.ndarray) -> float:
    mx, my = x.mean(0), y.mean(0)
    cx, cy = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    covmean = linalg.sqrtm(cx @ cy).real
    return float(((mx - my) ** 2).sum() + np.trace(cx + cy - 2 * covmean))


def scores(lt, lm, same, idx, i, j) -> dict:
    """lt, lm (n, 256) text / motion latents of n pairs; same (n, n) bool; idx the 32-way split, (i, j) the diversity
    pairs (shared by the rollout and GT rows)."""
    ltn, lmn = torch.nn.functional.normalize(lt, dim=-1), torch.nn.functional.normalize(lm, dim=-1)
    sims = (ltn @ lmn.T).cpu().numpy()
    rk = np.concatenate([ranks(sims[np.ix_(b, b)], same[np.ix_(b, b)]) for b in idx[: len(idx) // 32 * 32].reshape(-1, 32)])
    out = {f"R@{k}": round(100 * float((rk < k).mean()), 2) if len(rk) else None for k in (1, 2, 3)}
    out["Whole R@3"] = round(100 * float((ranks(sims, same) < 3).mean()), 2)
    out["MM-Dist"] = round(float((lt - lm).norm(dim=-1).mean()), 3)
    out["Div."] = round(float((lm[i] - lm[j]).norm(dim=-1).mean()), 3)
    return out


dev = "cuda"
kin = G1Kinematics(dev)
ev = TMREvaluator(a.tmr, kin, dev)
gen, gt, lengths, prompts = [], [], [], []
for path in a.recs:
    d = np.load(path)
    texts, tid = list(d["texts"]), d["text"]
    T, N = d["root_p"].shape[:2]
    lengths.append(d["n_steps"] if "n_steps" in d else np.full(N, T))
    gen.append([d[k].swapaxes(0, 1) for k in ("root_p", "root_quat", "q")])  # (N, T, .)
    gt.append([d[k].swapaxes(0, 1) for k in ("g_root_p", "g_root_quat", "g_q")])
    prompts += [texts[int(i)] for i in tid[0]]
T = max(x[0].shape[1] for x in gen)
pad = lambda x: np.pad(x, ((0, 0), (0, T - x.shape[1]), (0, 0)))
gen, gt = ([torch.from_numpy(np.concatenate([pad(r[k]) for r in m])).to(dev) for k in range(3)] for m in (gen, gt))
lengths = torch.from_numpy(np.concatenate(lengths)).long().to(dev)
rng = np.random.default_rng(a.seed)
idx = rng.permutation(len(prompts))  # one 32-way split and one set of diversity pairs for both rows
i, j = rng.integers(0, len(prompts), 300), rng.integers(0, len(prompts), 300)
with no_tf32():  # TMR features divide by tiny stds: TF32 would turn the latents into noise
    lt, lm, lg = ev.encode_texts(prompts), ev.encode_motions(*gen, lengths), ev.encode_motions(*gt, lengths)
pv = torch.nn.functional.normalize(ev.prompt_vectors(prompts), dim=-1)
same = (pv @ pv.T).cpu().numpy() > a.dup_cos
unit = lambda x: torch.nn.functional.normalize(x, dim=-1).cpu().numpy().astype(np.float64)
mm = MotionMetrics(kin)
avg = lambda ms: {k: round(float(np.mean([m[k] for m in ms])), 4) for k in ms[0]}
phys = lambda m: avg([r for i in range(0, len(lengths), 128) for r in mm(*(x[i : i + 128] for x in (*m, lengths)))])
rollout, gt_row = scores(lt, lm, same, idx, i, j), scores(lt, lg, same, idx, i, j)
rollout["FID"] = round(fid(lm.cpu().numpy().astype(np.float64), lg.cpu().numpy().astype(np.float64)), 3)
rollout["FID_unit"] = round(fid(unit(lm), unit(lg)), 5)
rollout.update(phys(gen)), gt_row.update(phys(gt))
res = {"recs": a.recs, "tmr": os.path.basename(a.tmr), "n": len(prompts), "unique_prompts": len(set(prompts)),
       "rollout": rollout, "gt": gt_row}
print(json.dumps(res, indent=1))
json.dump(res, open(a.out or a.recs[0].replace(".npz", "_tmr.json"), "w"), indent=1)
