#!/bin/bash
# Released files from Hugging Face (default cr8br0ze/DIRECT, pinned revision):
#   evaluator/tmr_g1_trainonly.pt      -> data/tmr_g1_trainonly.pt       TMR-G1 evaluator trained on the train split
#                                                                        (motion / text encoders, feature mean / std,
#                                                                        LLM2Vec vectors of the overview prompts);
#                                                                        also the frozen TMR of training
#   evaluator/tmr_g1_fulldata.pt       -> data/tmr_g1_fulldata.pt        the same evaluator trained on the full dataset
#   evaluator/tmr_g1_testonly.pt       -> data/tmr_g1_testonly.pt        the same evaluator trained on test_content only
#   texts/bones_llm2vec_overview.npz   -> data/bones/bones_llm2vec.npz   LLM2Vec vectors of the clip overviews, the text
#                                                                        input of training and inference
#                                                                        (tools/prepare_bones.sh then skips LLM2Vec)
#   checkpoints/direct_base.pt         -> checkpoints/                   DIRECT base model, 50k (EMA weights + world model)
#   checkpoints/direct_motion_rdm.pt   -> checkpoints/                   DIRECT + Motion RDM, 1k (one-step)
#   checkpoints/raw_motion_base.pt     -> checkpoints/                   raw-motion-only base model (EMA + world model)
#   checkpoints/raw_motion_rdm.pt      -> checkpoints/                   raw-motion-only + Motion RDM (one-step)
#   ref_dist/rdm_ref_dist.pt           -> data/rdm_ref_dist.pt           Motion RDM reference (as tools/build_rdm_ref.py)
set -euo pipefail
cd "$(dirname "$0")/.."
HF_REPO=${HF_REPO:-cr8br0ze/DIRECT}
mkdir -p data/bones checkpoints
python - "$HF_REPO" <<"PY"
import shutil
import sys

from huggingface_hub import hf_hub_download

REV = "97075e139011e1cb499b606e72e920de17b4bf42"
FILES = {
    "evaluator/tmr_g1_trainonly.pt": "data/tmr_g1_trainonly.pt",
    "evaluator/tmr_g1_fulldata.pt": "data/tmr_g1_fulldata.pt",
    "evaluator/tmr_g1_testonly.pt": "data/tmr_g1_testonly.pt",
    "texts/bones_llm2vec_overview.npz": "data/bones/bones_llm2vec.npz",
    "checkpoints/direct_base.pt": "checkpoints/direct_base.pt",
    "checkpoints/direct_motion_rdm.pt": "checkpoints/direct_motion_rdm.pt",
    "checkpoints/raw_motion_base.pt": "checkpoints/raw_motion_base.pt",
    "checkpoints/raw_motion_rdm.pt": "checkpoints/raw_motion_rdm.pt",
    "ref_dist/rdm_ref_dist.pt": "data/rdm_ref_dist.pt",
}
for src, dst in FILES.items():
    shutil.copyfile(hf_hub_download(sys.argv[1], src, revision=REV), dst)
    print(dst, flush=True)
PY
