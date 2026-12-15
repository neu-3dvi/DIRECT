"""Physical plausibility of a motion (a simulated rollout or a GT clip) from its 50 Hz root pose and joint angles.

Body shape: the robot's collision geometry, i.e. what touches the ground in the simulator (the MJCF geoms with
contact enabled, merged into their moving link): convex hulls of the collision meshes, the shoulder cylinders and the
sole spheres (4 per foot, radius 5 mm). The visual meshes and the hands have no collision geometry and are left out.
The lowest point of the body is the lowest point of these shapes (z = 0 is the ground); a foot's height is the lowest
point of its sole spheres.
    Penetration  mean depth of the body's lowest point below the ground (0 above it), mm
    Floating     mean height of the body's lowest point above a 5 mm tolerance (0 below it), mm
    Skating      mean horizontal displacement per frame of a foot in contact (height <= 5 mm) in two consecutive
                 frames, over those frame pairs, mm per frame at 50 Hz
    Jerk         mean norm of the third time derivative of the tracked body positions, m/s^3
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull

from .kinematics import G1Kinematics
from .robot import MJCF_PATH
from .rotations import quat_to_mat

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
CONTACT_H = 0.005  # m
VOXEL = 0.005  # m, downsampling of the hull points


def _quat_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def body_points():
    """Collision geometry as points in each moving body's frame: {body name: (n, 4)} with columns x, y, z and the
    radius to subtract (the sole spheres are their centers; hull and cylinder points are surface points)."""
    m = mujoco.MjModel.from_xml_path(MJCF_PATH)
    moving = lambda b: m.body_jntnum[b] > 0
    G = mujoco.mjtGeom
    ring = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    pts = {}
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        a, R, p = m.geom_bodyid[g], np.eye(3), np.zeros(3)  # transform from the geom's body to its moving ancestor a
        while not moving(a):
            R, p = _quat_mat(m.body_quat[a]) @ R, _quat_mat(m.body_quat[a]) @ p + m.body_pos[a]
            a = m.body_parentid[a]
        s, r = m.geom_size[g], 0.0
        if m.geom_type[g] == G.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            v = v[ConvexHull(v).vertices]
        elif m.geom_type[g] == G.mjGEOM_SPHERE:
            v, r = np.zeros((1, 3)), s[0]
        elif m.geom_type[g] == G.mjGEOM_CYLINDER:  # two rims (radius s[0], half length s[1] along z)
            c = np.stack((s[0] * np.cos(ring), s[0] * np.sin(ring)), 1)
            v = np.concatenate([np.concatenate((c, np.full((16, 1), h)), 1) for h in (-s[1], s[1])])
        else:
            raise ValueError(f"unhandled collision geom type {m.geom_type[g]}")
        w = (R @ (v @ _quat_mat(m.geom_quat[g]).T + m.geom_pos[g]).T).T + p
        pts.setdefault(m.body(a).name, []).append(np.concatenate((w, np.full((len(w), 1), r)), 1))
    for k, v in pts.items():  # one point per 5 mm voxel (the hulls are finely meshed)
        v = np.concatenate(v)
        pts[k] = v[np.unique(np.floor(v[:, :3] / VOXEL).astype(np.int64), axis=0, return_index=True)[1]]
    return pts


class MotionMetrics:
    def __init__(self, kin: G1Kinematics, dt: float = 0.02):
        self.dev, self.dt = kin.device, dt
        self.kin = kin
        pts = body_points()
        self.names = list(pts)
        self.kin_all = G1Kinematics(kin.device, tracked=self.names)
        self.pts = [torch.tensor(pts[n], dtype=torch.float32, device=self.dev) for n in self.names]
        self.feet = [self.names.index(f) for f in FEET]

    @torch.no_grad()
    def __call__(self, root_p, root_q, q, lengths) -> list[dict]:
        """Padded batch at 50 Hz: (N, T, 3) root position, (N, T, 4) root quaternion wxyz, (N, T, 29) joint angles,
        (N,) lengths -> metrics of each motion."""
        T = root_p.shape[1]
        t = torch.arange(T, device=self.dev)
        valid = t < lengths.unsqueeze(1)  # (N, T)
        i = torch.minimum(t.unsqueeze(0), (lengths - 1).unsqueeze(1))  # padding repeats the last frame
        g = lambda x: torch.gather(x.float(), 1, i.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        p, q, R = g(root_p), g(q), quat_to_mat(g(root_q))
        z = torch.zeros_like(p)
        bp, bR = self.kin_all.forward(p, R, z, z, q, torch.zeros_like(q))[:2]  # (N, T, B, 3), (N, T, B, 3, 3)
        world = [bp[:, :, b, None] + (bR[:, :, b, None] @ x[:, :3].unsqueeze(-1)).squeeze(-1) for b, x in enumerate(self.pts)]
        bottom = [w[..., 2].min(-1).values if x[:, 3].max() == 0 else (w[..., 2] - x[:, 3]).min(-1).values
                  for w, x in zip(world, self.pts)]  # (N, T) per link: lowest surface point
        foot_h = torch.stack([bottom[b] for b in self.feet], -1)  # (N, T, 2)
        low = torch.stack(bottom, -1).min(-1).values  # (N, T) the body's lowest point
        foot_xy = [world[b][..., :2].mean(-2) for b in self.feet]
        contact = foot_h <= CONTACT_H
        step = torch.stack([(x[:, 1:] - x[:, :-1]).norm(dim=-1) for x in foot_xy], -1)  # (N, T-1, 2)
        both = contact[:, 1:] & contact[:, :-1] & valid[:, 1:, None]
        tp = self.kin.forward(p, R, z, z, q, torch.zeros_like(q))[0]  # tracked bodies, for jerk
        jerk = (tp[:, 3:] - 3 * tp[:, 2:-1] + 3 * tp[:, 1:-2] - tp[:, :-3]).norm(dim=-1).mean(-1) / self.dt**3  # (N, T-3)
        nf, nb, nj = valid.sum(1), both.sum((1, 2)), valid[:, 3:].sum(1)
        mean = lambda x, m, n: torch.where(m, x, 0.0).flatten(1).sum(1) / n.clamp(min=1)
        out = {
            "Penetration (mm)": 1e3 * mean(torch.relu(-low), valid, nf),
            "Floating (mm)": 1e3 * mean(torch.relu(low - CONTACT_H), valid, nf),
            "Skating (mm/frame)": 1e3 * mean(step, both, nb),
            "Jerk (m/s^3)": mean(jerk, valid[:, 3:], nj),
        }
        out = {k: v.tolist() for k, v in out.items()}
        return [{k: v[e] for k, v in out.items()} for e in range(len(lengths))]
