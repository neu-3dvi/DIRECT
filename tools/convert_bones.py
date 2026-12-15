"""Stream BONES-SEED G1 CSVs out of g1.tar.gz into one compact 50 Hz file (no extraction).

CSV: Frame, root_translate{X,Y,Z} (cm), root_rotate{X,Y,Z} (deg, scipy "xyz" as in SONIC), one "<joint>_dof" column
per joint (deg); the joints are read by name in the order of robot.G1_JOINT_NAMES (a CSV lacking one is skipped).
Output npz: root_p (N,3) m, root_q (N,4) wxyz, q (N,29) rad, clip_start/clip_len, names.
Usage: pigz -dc g1.tar.gz | python convert_bones.py out.npz [--limit N] [--src_fps 120]
"""

import argparse
import io
import os
import sys
import tarfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

DT = 0.02
# robot.G1_JOINT_NAMES (repeated here so the converter needs no simulator imports)
JOINTS = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
          "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
          "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
          "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
          "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
          "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
          "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
          "right_wrist_yaw_joint"]
JOINT_COLS = [j + "_dof" for j in JOINTS]


def convert(item):
    name, raw, src_fps = item
    d = pd.read_csv(io.BytesIO(raw))
    p = d[["root_translateX", "root_translateY", "root_translateZ"]].values.astype(np.float64) / 100.0
    eul = d[["root_rotateX", "root_rotateY", "root_rotateZ"]].values.astype(np.float64)
    T = len(d)
    if T < 2 or not set(JOINT_COLS) <= set(d.columns):
        return name, None
    j = np.deg2rad(d[JOINT_COLS].values.astype(np.float64))
    R = Rotation.from_euler("xyz", eul, degrees=True)
    t_src = np.arange(T) / src_fps
    t = np.minimum(np.arange(int(np.floor(t_src[-1] / DT + 1e-6)) + 1) * DT, t_src[-1])
    p = np.stack([np.interp(t, t_src, p[:, k]) for k in range(3)], 1)
    j = np.stack([np.interp(t, t_src, j[:, k]) for k in range(29)], 1)
    q = Slerp(t_src, R)(t).as_quat()[:, [3, 0, 1, 2]]
    return name, (p.astype(np.float32), q.astype(np.float32), j.astype(np.float32), T)


def members(tf, limit, src_fps):
    n = 0
    for m in tf:
        if not (m.isfile() and m.name.endswith(".csv")):
            continue
        yield os.path.splitext(os.path.basename(m.name))[0], tf.extractfile(m).read(), src_fps
        n += 1
        if limit and n >= limit:
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--src_fps", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    tf = tarfile.open(fileobj=sys.stdin.buffer, mode="r|")
    names, P, Q, J, lens, src_len = [], [], [], [], [], []
    with Pool(a.workers) as pool:
        for i, (name, r) in enumerate(pool.imap(convert, members(tf, a.limit, a.src_fps), chunksize=8)):
            if r is None:
                print("skip", name, flush=True)
                continue
            names.append(name), P.append(r[0]), Q.append(r[1]), J.append(r[2]), lens.append(len(r[0])), src_len.append(r[3])
            if i % 5000 == 0:
                print(i, name, flush=True)
    lens = np.array(lens)
    np.savez(a.out, root_p=np.concatenate(P), root_q=np.concatenate(Q), q=np.concatenate(J),
             clip_len=lens, clip_start=np.concatenate(([0], np.cumsum(lens)[:-1])), src_len=np.array(src_len),
             names=np.array(names))
    print("done", len(names), "clips", int(lens.sum()), "frames", flush=True)


if __name__ == "__main__":
    main()
