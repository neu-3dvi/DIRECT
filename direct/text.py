"""Text conditioning: one LLM2Vec sentence vector (4096-d) per clip, precomputed by tools/embed_text_llm2vec.py.

Every clip is conditioned on its overview prompt (Kimodo's main benchmark prompt).
"""

from __future__ import annotations

import numpy as np
import torch


def clip_overview(rec: dict) -> str:
    if not rec["overview"]:
        raise ValueError(f"clip {rec['name']} has no overview prompt in the index")
    return rec["overview"]


def clip_texts(rec: dict) -> list[str]:
    """The prompt strings of a clip (what the embedding tool encodes)."""
    return [clip_overview(rec)]


class TextBank:
    def __init__(self, motion, emb_npz: str, device: str):
        self.motion = motion
        d = np.load(emb_npz)
        row = {t: i for i, t in enumerate(d["texts"].tolist())}
        used, idx = {}, lambda s: used.setdefault(s, len(used))
        ov = [idx(clip_overview(r)) for r in motion.recs]
        self.texts = list(used)
        missing = [t for t in self.texts if t not in row]
        assert not missing, f"{len(missing)} prompts have no embedding (rerun tools/embed_text_llm2vec.py), e.g. {missing[0]!r}"
        self.emb = torch.tensor(d["emb"][[row[t] for t in self.texts]], device=device)  # (n_texts, 4096) fp16
        self.clip_ov = torch.tensor(ov, device=device)  # prompt id of each clip

    def ids(self, f: torch.Tensor) -> torch.Tensor:
        """Prompt ids of the clips holding frames f."""
        return self.clip_ov[self.motion.clip_id[f]]

    def sample(self, f: torch.Tensor) -> torch.Tensor:
        """Text vectors of the clips holding frames f, (B, 4096) float."""
        return self.emb[self.ids(f)].float()
