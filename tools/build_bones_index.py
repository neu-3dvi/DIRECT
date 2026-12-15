"""Clip index for the converted BONES-SEED file: metadata + NVIDIA timeline text + Kimodo split + filter flags.

Writes <out>.jsonl, one line per clip in the npz order:
{name, path, split, keep, filt, overview, events:[[t0,t1,text],...], desc:[natural_desc_1..4], category}
"""

import argparse
import json

import numpy as np
import pandas as pd

# SONIC filter_and_copy_bones_data.py defaults (scene interaction / infeasible for a free-standing G1)
SONIC_KW = ["bed", "bike", "chair", "climb", "com_up_50cm", "sitting", "step_on", "seat", "table", "_sit_", "sit_",
            "ladder", "crutch", "_bed_", "_ride_", "scooter", "stepdown", "acrobatics_", "box_HSPU", "cartwheel",
            "50cm_box_", "on_box", "fall_from", "handstand_ff_", "on_1m", "form_box", "off_1m", "230m",
            "jump_over_obstacle_", "lift_crate_come_up_", "jump_to_shoulder_roll", "kozak_dance", "stair", "handstand",
            "box_jump", "monkey_jump", "safety_roll", "box_dips", "walking_on_edge", "push_obstacle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="bones_g1_50hz.npz")
    ap.add_argument("--meta", default="seed/metadata/seed_metadata_v004.parquet")
    ap.add_argument("--timeline", default="timeline/timelines.jsonl")
    ap.add_argument("--splits", default="kimodo/splits")
    ap.add_argument("--out", default="bones_index")
    a = ap.parse_args()
    d = np.load(a.npz)
    names = [str(n) for n in d["names"]]
    key = lambda s: s.split("/")[-1].replace(".csv", "").lower()
    md = pd.read_parquet(a.meta)
    md["k"] = md.move_g1_path.map(key)
    assert md.k.is_unique
    md = md.set_index("k")
    tl = {}
    for line in open(a.timeline):
        r = json.loads(line)
        tl[r["filename"].lower()] = r
    split = {}
    for s in ["train", "test_content", "test_repetition"]:
        for line in open(f"{a.splits}/{s}_split_paths.txt"):
            if line.strip():
                split[key(line.strip())] = s
    n_miss = {"meta": 0, "tl": 0, "split": 0}
    with open(a.out + ".jsonl", "w") as f:
        for n in names:
            k = n.lower()
            m = md.loc[k] if k in md.index else None
            t = tl.get(k)
            n_miss["meta"] += m is None
            n_miss["tl"] += t is None
            n_miss["split"] += k not in split
            filt = [w for w in SONIC_KW if w.lower() in k]
            rec = {
                "name": n, "path": None if m is None else m.move_g1_path, "split": split.get(k, "none"),
                "keep": not filt, "filt": filt,
                "overview": None if t is None else t["overview_description"],
                "events": [] if t is None else [[e["start_time"], e["end_time"], e["description"]] for e in t["events"]],
                "desc": [] if m is None else [m[f"content_natural_desc_{i}"] for i in range(1, 5) if isinstance(m[f"content_natural_desc_{i}"], str)],
                "category": None if m is None else m.category,
            }
            f.write(json.dumps(rec) + "\n")
    recs = [json.loads(x) for x in open(a.out + ".jsonl")]
    df = pd.DataFrame(recs)
    print("clips", len(df), "missing", n_miss)
    print(pd.crosstab(df.split, df.keep))


if __name__ == "__main__":
    main()
