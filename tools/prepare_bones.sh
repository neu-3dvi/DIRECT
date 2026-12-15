#!/bin/bash
# BONES-SEED for text-to-humanoid, into $BONES (default data/bones):
#   1. download from Hugging Face (pinned revisions):
#      bones-studio/seed                      metadata + the G1 archive g1.tar.gz (gated)
#      nvidia/SEED-Timeline-Annotations       per-clip event timelines (gated)
#      nvidia/Kimodo-Motion-Gen-Benchmark     Kimodo's train / test_content / test_repetition split files
#   2. convert the G1 CSVs to one 50 Hz file (bones_g1_50hz.npz)
#   3. clip index with the Kimodo splits and the SONIC filter (bones_index.jsonl)
#   4. LLM2Vec vectors of every clip overview (bones_llm2vec.npz; Meta Llama 3 weights, gated), skipped when
#      tools/download_weights.sh already put the released bones_llm2vec.npz here
# Accept the terms of the gated repositories on Hugging Face and log in first (`hf auth login`, or
# `huggingface-cli login` with an older huggingface_hub).
# Run with env.sh sourced.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
BONES=${BONES:-$REPO/data/bones}
mkdir -p "$BONES" && cd "$BONES"
python - <<"PY"
from huggingface_hub import hf_hub_download, snapshot_download

SEED = "2f59b2077b9da34dd4e43618e705c7cb962c9a66"
KIMODO = "2727f526a0c543001d5332b6eabf72d7e3acf14a"
TIMELINE = "b2cf916d8ef7a1e49fc4f0ce9e00c1981d3b9d8f"
for f in ["metadata/seed_metadata_v004.parquet", "LICENSE.md", "README.md", "g1.tar.gz"]:
    print(hf_hub_download("bones-studio/seed", f, repo_type="dataset", revision=SEED, local_dir="seed"), flush=True)
print(snapshot_download("nvidia/SEED-Timeline-Annotations", repo_type="dataset", revision=TIMELINE, local_dir="timeline"), flush=True)
for s in ["train", "test_content", "test_repetition"]:
    print(hf_hub_download("nvidia/Kimodo-Motion-Gen-Benchmark", f"splits/{s}_split_paths.txt", repo_type="dataset",
                          revision=KIMODO, local_dir="kimodo"), flush=True)
PY
pigz -dc seed/g1.tar.gz | python "$REPO/tools/convert_bones.py" bones_g1_50hz.npz
python "$REPO/tools/build_bones_index.py" --npz bones_g1_50hz.npz --out bones_index
if [ -f bones_llm2vec.npz ]; then
  echo "bones_llm2vec.npz present: LLM2Vec step skipped"
else
  $TEXT_PYTHON "$REPO/tools/embed_text_llm2vec.py" --index bones_index.jsonl --out bones_llm2vec
fi
echo "done: $BONES"
