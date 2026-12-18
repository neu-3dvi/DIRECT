<h1 align="center">DIRECT</h1>
<h3 align="center">Direct Text-Driven Humanoid Control as Motion Diffusion</h3>

<p align="center">Zichong Meng, Zeyu Han, Huaizu Jiang</p>
<p align="center">Northeastern University</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.22772"><img src="https://img.shields.io/badge/arXiv-2612.22772-A42C25?style=flat&amp;logo=arxiv&amp;logoColor=white" alt="arXiv"></a>
  <a href="https://neu-3dvi.github.io/DIRECT/"><img src="https://img.shields.io/badge/Project-Page-orange?style=flat&amp;logo=googlechrome&amp;logoColor=white" alt="Project page"></a>
  <a href="https://github.com/neu-3dvi/DIRECT"><img src="https://img.shields.io/badge/GitHub-Code-black?style=flat&amp;logo=github&amp;logoColor=white" alt="GitHub code"></a>
  <a href="https://huggingface.co/cr8br0ze/DIRECT"><img src="https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?style=flat&amp;logo=huggingface&amp;logoColor=white" alt="Hugging Face models"></a>
  <img src="https://visitor-badge.laobi.icu/badge?page_id=neu-3dvi.direct&amp;left_color=gray&amp;right_color=blue" alt="Visitors">
  <br>
  <a href="https://x.com/Cr8Br0ze_MZC/status/2132817242303942700"><img src="https://img.shields.io/badge/X-Thread-111111?style=flat" alt="X thread"></a>
  <a href="https://www.linkedin.com/feed/update/urn:li:activity:7539128834001059840/"><img src="https://img.shields.io/badge/LinkedIn-Post-0A66C2?style=flat" alt="LinkedIn post"></a>
  <a href="https://xhslink.com/o/7dsVEP0aFwV"><img src="https://img.shields.io/badge/%E5%B0%8F%E7%BA%A2%E4%B9%A6-%E7%AC%94%E8%AE%B0-FF2442?style=flat" alt="小红书笔记"></a>
  <a href="https://daily.leanrobo.com/2026-12-15/#p5"><img src="https://daily.leanrobo.com/badge.svg" alt="Featured in RoboDaily"></a>
</p>

## ⚙️ Installation

<details>

Tested on Ubuntu 24.04 with Python 3.12 on one NVIDIA RTX PRO 6000 Blackwell (96 GB).

```bash
bash tools/setup.sh             # Isaac Lab 3 (pinned, kit-less) in .venv, the LLM2Vec env in .text_venv, env.sh
source env.sh                   # in every new shell
bash tools/prepare_assets.sh    # G1 description, MJCF / USD, ground asset -> data/
bash tools/download_weights.sh  # models, evaluators, prompt vectors, Motion RDM reference -> checkpoints/, data/
bash tools/prepare_bones.sh     # BONES-SEED G1 at 50 Hz and the clip index -> data/bones/
```

- `tools/setup.sh` also runs without root (it then lists the system packages to install); `PYTHON=` selects the
  Python 3.12 interpreter.
- Before `tools/prepare_bones.sh`, accept the terms of `bones-studio/seed` and `nvidia/SEED-Timeline-Annotations` on
  Hugging Face and log in (`hf auth login`, or `huggingface-cli login` with an older huggingface_hub).
- Splits: Kimodo's `train` (116,931 clips) and `test_content` (6,587 clips), after SONIC's keyword filter.

</details>

## 📦 Models

<details>

| Model | Checkpoint | Sampling | Paper |
|---|---|---|---|
| DIRECT + Motion RDM | `checkpoints/direct_motion_rdm.pt` | 1 step | Tables 1, 2, 3 |
| DIRECT | `checkpoints/direct_base.pt` | 1 step, 10 steps, zero-shot tracking | Tables 1, 2, 3, 4 |
| Raw motion supervision only + Motion RDM | `checkpoints/raw_motion_rdm.pt` | 1 step | Table 3 |
| Raw motion supervision only | `checkpoints/raw_motion_base.pt` | 1 step, 10 steps, zero-shot tracking | Table 3 |

| TMR-G1 evaluator | File | Trained on |
|---|---|---|
| Train-only | `data/tmr_g1_trainonly.pt` | the train split (also the frozen TMR used in training) |
| Full-data | `data/tmr_g1_fulldata.pt` | the full dataset |
| Test-only | `data/tmr_g1_testonly.pt` | `test_content` |

The release also includes the LLM2Vec embeddings of the prompts (`data/bones/bones_llm2vec.npz`), which are the text
input of the models, and the Motion RDM reference distribution (`data/rdm_ref_dist.pt`).

</details>

## 🏋️ Training

<details>

### 1. DIRECT
```bash
# Base training (50k iterations)
python direct/train_base.py --log_dir logs/direct_base
# Motion RDM post-training for 1-step generation (1k iterations)
python direct/train_motion_rdm.py --init logs/direct_base/ckpt_050000.pt --log_dir logs/direct_motion_rdm
```

### 2. Raw motion supervision only
```bash
# Base training with raw motion supervision only (50k iterations)
python direct/train_base.py --raw_motion_only 1 --log_dir logs/raw_motion_base
# Motion RDM post-training for 1-step generation (1k iterations)
python direct/train_motion_rdm.py --init logs/raw_motion_base/ckpt_050000.pt --log_dir logs/raw_motion_rdm
# We recommend training Motion RDM longer for raw motion supervision only (10k iterations)
python direct/train_motion_rdm.py --init logs/raw_motion_base/ckpt_050000.pt --iterations 10000 --log_dir logs/raw_motion_rdm_10k
```

An interrupted run continues with `--resume logs/<run>/last.pt`. To lower the GPU memory of Motion RDM, enable gradient accumulation
with `--micro_batch N` (N rollouts per backward pass).

</details>

## 📊 Evaluation

<details>

The commands below evaluate the released checkpoints in `checkpoints/`. To evaluate your own model, pass
`--ckpt logs/<run>/ckpt_XXXXXX.pt` instead.

### 1. Text-driven humanoid control
```bash
# DIRECT, 1 step
python direct/infer.py --ckpt checkpoints/direct_base.pt --record out/direct_base_1step.npz
# DIRECT, 10 steps
python direct/infer.py --ckpt checkpoints/direct_base.pt --steps 10 --record out/direct_base_10step.npz
# DIRECT + Motion RDM, 1 step
python direct/infer.py --ckpt checkpoints/direct_motion_rdm.pt --record out/direct_rdm.npz
# Raw motion supervision only, 1 step
python direct/infer.py --ckpt checkpoints/raw_motion_base.pt --record out/raw_base_1step.npz
# Raw motion supervision only, 10 steps
python direct/infer.py --ckpt checkpoints/raw_motion_base.pt --steps 10 --cfg 3 --record out/raw_base_10step.npz
# Raw motion supervision only + Motion RDM, 1 step
python direct/infer.py --ckpt checkpoints/raw_motion_rdm.pt --record out/raw_rdm.npz
# Text alignment, motion quality and physical plausibility under the three TMR-G1 evaluators
for r in direct_base_1step direct_base_10step direct_rdm raw_base_1step raw_base_10step raw_rdm; do
  for e in trainonly fulldata testonly; do
    python direct/eval_generation.py out/$r.npz --tmr data/tmr_g1_$e.pt --out out/${r}_$e.json
  done
done
```

### 2. Zero-shot motion tracking
```bash
# DIRECT at zero noise tracks the reference motions
python direct/infer.py --ckpt checkpoints/direct_base.pt --zero_noise 1 --record out/direct_track.npz
# Raw motion supervision only at zero noise tracks the reference motions
python direct/infer.py --ckpt checkpoints/raw_motion_base.pt --zero_noise 1 --record out/raw_track.npz
# Tracking metrics
python direct/eval_tracking.py out/direct_track.npz out/raw_track.npz
```

By default, `direct/infer.py` follows the paper's protocol: all 6,587 `test_content` clips, one seed each, from each
clip's first frame for the clip's length (at most 10 s).

</details>

## 🍀 Acknowledgments

We thank the authors of [BeyondMimic](https://beyondmimic.github.io/), [SuperMimic](https://supermimic.github.io/) ([official code](https://github.com/HybridRobotics/supermimic)),
[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed), [RDM](https://alan-lanfeng.github.io/rdm/),
[ViRDM](https://neu-3dvi.github.io/ViRDM/), [TMR](https://mathis.petrovich.fr/tmr/),
[MARDM](https://neu-3dvi.github.io/MARDM/), [ACMDM](https://neu-3dvi.github.io/ACMDM/), [Kimodo](https://research.nvidia.com/labs/sil/projects/kimodo/), [SONIC](https://nvlabs.github.io/GEAR-SONIC/),
[LLM2Vec](https://mcgill-nlp.github.io/llm2vec/) and [HumanML3D](https://ericguo5513.github.io/text-to-motion) for
making their work publicly available.

Training data includes Motion Data by Bones Studio ([bones.studio](https://bones.studio/)). Use of the underlying
dataset is subject to the BONES Motion Capture Dataset License Agreement; the data is not redistributed here.

The Unitree G1 description (URDF and meshes) is from [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)
by Unitree Robotics, licensed under the BSD 3-Clause License.

The text prompts in the released evaluator and prompt-vector files are the clip overview descriptions of
[NVIDIA SEED-Timeline-Annotations](https://huggingface.co/datasets/nvidia/SEED-Timeline-Annotations), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The prompt vectors are computed with LLM2Vec on
Meta Llama 3 8B Instruct.

The code is released under the MIT License (`LICENSE`); the licenses of the reused code are in `LICENSES/`.

## 🤝 Citation

If you find this repository useful for your work, please consider citing it as follows:

```bibtex
@article{meng2026direct,
  title={Direct Text-Driven Humanoid Control as Motion Diffusion},
  author={Meng, Zichong and Han, Zeyu and Jiang, Huaizu},
  journal={arXiv preprint arXiv:2612.22772},
  year={2026}
}
```

## Star History

<a href="https://www.star-history.com/?repos=neu-3dvi%2Fdirect&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=neu-3dvi/direct&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=neu-3dvi/direct&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=neu-3dvi/direct&type=date&legend=top-left" />
 </picture>
</a>
