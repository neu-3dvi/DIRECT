"""LLM2Vec sentence vectors of every BONES-SEED prompt (the clip overviews), as Kimodo
encodes prompts: Meta-Llama-3-8B-Instruct mntp + supervised adapter, mean pooling, bfloat16, no instruction.

Writes <out>.npz {texts, emb (N, 4096) float16}, read by direct.text.TextBank: the model's text input for training
and inference. Needs the llm2vec package and access to the gated Llama 3 weights (`hf auth login`, or
`huggingface-cli login` with an older huggingface_hub). The TMR-G1 evaluators carry their own LLM2Vec vectors of the
prompts, encoded with batch size 1 as Kimodo does; for this file a larger --bs only changes the padding.
Usage: $TEXT_PYTHON tools/embed_text_llm2vec.py --index data/bones/bones_index.jsonl --out data/bones/bones_llm2vec
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from llm2vec import LLM2Vec
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "direct"))
from text import clip_texts  # only the string helpers; no simulator imports

ap = argparse.ArgumentParser()
ap.add_argument("--index", default="bones_index.jsonl")
ap.add_argument("--out", default="bones_llm2vec")
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--chunk", type=int, default=2048, help="texts per encode() call")
a = ap.parse_args()

texts = set()
for line in open(a.index):
    texts.update(clip_texts(json.loads(line)))
texts = sorted(t for t in texts if t)
print("unique prompts", len(texts), flush=True)
model = LLM2Vec.from_pretrained(
    base_model_name_or_path="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
    peft_model_name_or_path="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
    torch_dtype=torch.bfloat16,
).to("cuda").eval()
embs = []
with torch.no_grad():
    for i in tqdm(range(0, len(texts), a.chunk)):
        e = model.encode(texts[i : i + a.chunk], batch_size=a.bs, show_progress_bar=False, device="cuda")
        embs.append(np.asarray(e, dtype=np.float32))
emb = np.concatenate(embs)
assert emb.shape == (len(texts), 4096) and np.isfinite(emb).all()
np.savez(a.out, texts=np.array(texts), emb=emb.astype(np.float16))
print("saved", a.out + ".npz", emb.shape)
