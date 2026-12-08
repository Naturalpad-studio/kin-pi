"""Batched differentiable forward kinematics of anatomic_soma bodies.

Every world can be a different body: the segment offsets (``body_pos``), orientations (``body_quat``) and
joint anchors come per world from :class:`BodyParams`, the tree and the hinge axes are shared. MuJoCo's
convention: a body's frame is its parent's frame moved by body_pos/body_quat, then rotated by its joint
about the joint anchor. One joint per body (a free joint on Hips, a hinge everywhere else).

Velocities are propagated with the positions: world linear velocity of each body origin and world
angular velocity of each body, from qvel = [root linear (world), root angular (root frame), hinges].
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco as mj
import numpy as np
import torch


def mm3(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Batched 3x3 @ 3x3 as elementwise products (cuBLAS batched GEMM is very slow on tiny matrices)."""
    return (A[..., :, :, None] * B[..., None, :, :]).sum(-2)


def mv3(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Batched 3x3 @ 3-vector."""
    return (A * x[..., None, :]).sum(-1)


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """[..., 4] wxyz -> [..., 3, 3]."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """[..., 3, 3] -> [..., 4] wxyz (w >= 0), numerically safe branch selection."""
    m = R
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    cand = torch.stack([
        torch.stack([1 + t, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1),
        torch.stack([m[..., 2, 1] - m[..., 1, 2], 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0]], -1),
        torch.stack([m[..., 0, 2] - m[..., 2, 0], m[..., 0, 1] + m[..., 1, 0], 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], m[..., 1, 2] + m[..., 2, 1]], -1),
        torch.stack([m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1),
    ], -2)  # [..., 4, 4]; row i is 4 * q_i * q
    diag = torch.stack([1 + t, 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
                        1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1)
    i = diag.argmax(-1)
    q = torch.gather(cand, -2, i[..., None, None].expand(*i.shape, 1, 4)).squeeze(-2)
    q = q / q.norm(dim=-1, keepdim=True)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues: unit axis [..., 3], angle [...] -> [..., 3, 3]."""
    x, y, z = axis.unbind(-1)
    c, s = torch.cos(angle), torch.sin(angle)
    C = 1 - c
    return torch.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s,
                        y * x * C + z * s, c + y * y * C, y * z * C - x * s,
                        z * x * C - y * s, z * y * C + x * s, c + z * z * C], -1).reshape(*angle.shape, 3, 3)


@dataclass
class Tree:
    """Topology shared by every body of the pool."""
    nbody: int
    parent: np.ndarray  # [nbody]
    hinge_of_body: np.ndarray  # [nbody] hinge index (qpos[7 + i]) of the body's joint; -1 for world and root
    axis: torch.Tensor  # [nbody, 3] hinge axis in the body frame (zeros for world/root)
    levels: list  # list of LongTensor body ids per tree depth >= 2 (depth 1 is the root)
    body_names: list
    segments: np.ndarray  # body ids of the 23 mass-carrying segments (helper _x/_y links excluded)
    feet: dict  # {"LeftFoot": id, ...} for Foot and ToeBase bodies
    jumps: list  # pointer-jumping schedule (LongTensor [nbody] per round)
    ancestors: torch.Tensor  # [nbody, nbody] 1 where column j is a hinge ancestor-or-self of row b
    hinge_index: torch.Tensor  # [nbody] hinge index (0 where none)
    is_hinge: torch.Tensor  # [nbody] 1.0 for hinge bodies
    below_root: torch.Tensor  # [nbody] 1.0 except the world body

    @staticmethod
    def from_model(m: mj.MjModel, device="cpu") -> "Tree":
        if set(m.body_jntnum[1:]) != {1} or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE or m.body_jntadr[1] != 0:
            raise ValueError("expected one joint per body and a free root joint on body 1")
        names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]
        hinge = np.full(m.nbody, -1)
        axis = np.zeros((m.nbody, 3))
        for b in range(2, m.nbody):
            j = m.body_jntadr[b]
            if m.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"body {names[b]}: joint is not a hinge")
            hinge[b] = m.jnt_qposadr[j] - 7
            axis[b] = m.jnt_axis[j] / np.linalg.norm(m.jnt_axis[j])
        depth = np.zeros(m.nbody, int)
        for b in range(1, m.nbody):
            depth[b] = depth[m.body_parentid[b]] + 1
        levels = [torch.tensor(np.flatnonzero(depth == k), device=device) for k in range(2, depth.max() + 1)]
        # pointer-jumping schedule: after round r, anc(b) is b's ancestor 2^(r+1) levels up (the world above the root)
        anc, jumps = m.body_parentid.copy(), []
        anc[0] = 0
        while True:
            jumps.append(torch.tensor(anc.copy(), device=device))
            if (anc == 0).all():
                break
            anc = anc[anc]
        ancestors = np.zeros((m.nbody, m.nbody))
        for b in range(1, m.nbody):
            j = b
            while j > 1:
                ancestors[b, j] = 1.0
                j = m.body_parentid[j]
        segs = np.array([b for b in range(1, m.nbody) if not names[b].endswith(("_x_link", "_y_link"))])
        feet = {n: names.index(n) for n in ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")}
        hinge_index = torch.tensor(np.maximum(hinge, 0), device=device)
        is_hinge = torch.tensor(hinge >= 0, dtype=torch.float32, device=device)
        below_root = torch.tensor(np.arange(m.nbody) >= 1, dtype=torch.float32, device=device)
        return Tree(m.nbody, m.body_parentid.copy(), hinge, torch.tensor(axis, dtype=torch.float32, device=device), levels, names, segs, feet,
                    jumps, torch.tensor(ancestors, dtype=torch.float32, device=device), hinge_index, is_hinge, below_root)


@dataclass
class BodyParams:
    """Per-world kinematic parameters [W, nbody, ...] (one row per world, possibly different bodies)."""
    body_pos: torch.Tensor  # [W, nbody, 3]
    body_rot: torch.Tensor  # [W, nbody, 3, 3]
    jnt_pos: torch.Tensor  # [W, nbody, 3] anchor of each body's joint in its frame

    @staticmethod
    def from_models(models: list[mj.MjModel], device="cpu") -> "BodyParams":
        t = lambda x: torch.tensor(np.stack(x), dtype=torch.float32, device=device)  # noqa: E731
        jp = [np.array([m.jnt_pos[m.body_jntadr[b]] if b > 0 else np.zeros(3) for b in range(m.nbody)]) for m in models]
        return BodyParams(t([m.body_pos for m in models]), quat_to_mat(t([m.body_quat for m in models])), t(jp))

    def index(self, idx: torch.Tensor) -> "BodyParams":
        idx = idx.to(self.body_pos.device)
        return BodyParams(self.body_pos[idx], self.body_rot[idx], self.jnt_pos[idx])

    def to_device(self, device) -> "BodyParams":
        return BodyParams(self.body_pos.to(device), self.body_rot.to(device), self.jnt_pos.to(device))


@dataclass
class Kinematics:
    xpos: torch.Tensor  # [W, nbody, 3] body origins (world)
    xmat: torch.Tensor  # [W, nbody, 3, 3] body orientations (world)
    vel: torch.Tensor | None  # [W, nbody, 3] linear velocity of body origins (world)
    angvel: torch.Tensor | None  # [W, nbody, 3] angular velocity (world)


def _ancestor_sum(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """[W, nb, 3] sums of x over each body's hinge ancestors: one dense GEMM (nb x nb) @ (nb x 3W)."""
    W, nb, _ = x.shape
    return (A @ x.permute(1, 0, 2).reshape(nb, W * 3)).reshape(nb, W, 3).permute(1, 0, 2)


def forward_kinematics(tree: Tree, p: BodyParams, qpos: torch.Tensor, qvel: torch.Tensor | None = None) -> Kinematics:
    """MuJoCo FK on every world. qpos [W, 59] (root xyz, root wxyz, hinges), qvel [W, 58] optional.

    Parallel over bodies: each body's transform relative to its parent is built at once, then composed to the
    world by pointer jumping (ceil(log2(depth)) rounds instead of one step per tree level). Velocities are sums
    over ancestors (one matrix product each): with c_j = hinge j's world axis * qd_j and a_j its anchor,
    omega_b = omega_root + sum_j c_j and v_b = v_root + omega_root x (x_b - x_root) + (sum_j c_j) x x_b - sum_j c_j x a_j."""
    W, dev, dt = qpos.shape[0], qpos.device, qpos.dtype
    nb = tree.nbody
    hid = tree.hinge_index.to(dev)  # [nb] hinge index, 0 for world/root (masked)
    is_h = tree.is_hinge.to(dev, dt)  # [nb]
    q = qpos[:, 7:][:, hid] * is_h  # [W, nb]
    axis = tree.axis.to(dev, dt)
    Rj = axis_angle_to_mat(axis.expand(W, -1, -1), q)  # joint rotation (identity for world/root: angle 0)
    R_loc = mm3(p.body_rot.to(dt), Rj)
    jp = p.jnt_pos.to(dt)
    p_loc = p.body_pos.to(dt) + mv3(p.body_rot.to(dt), jp) - mv3(R_loc, jp)
    # root: free joint relative to the world; world: identity
    R_root = quat_to_mat(qpos[:, 3:7])
    eye = torch.eye(3, device=dev, dtype=dt).expand(W, 1, 3, 3)
    R = torch.cat([eye, R_root[:, None], R_loc[:, 2:]], 1)
    P = torch.cat([torch.zeros(W, 1, 3, device=dev, dtype=dt), qpos[:, None, :3], p_loc[:, 2:]], 1)
    for anc in tree.jumps:  # T_b <- T_anc(b) o T_b
        a = anc.to(dev)
        Ra, Pa = R[:, a], P[:, a]
        P = Pa + mv3(Ra, P)
        R = mm3(Ra, R)
    if qvel is None:
        return Kinematics(P, R, None, None)
    qd = qvel[:, 6:][:, hid] * is_h
    xaxis = mv3(R, axis[None].expand(W, -1, -1))  # rotation about the axis keeps it: R_b axis = R_b' axis
    c = xaxis * qd[..., None]  # [W, nb, 3]
    anchor = P + mv3(R, jp)
    A = tree.ancestors.to(dev, dt)  # [nb, nb] 1 where j is a hinge ancestor-or-self of b
    S1 = _ancestor_sum(A, c)
    S2 = _ancestor_sum(A, torch.cross(c, anchor, dim=-1))
    w_root = mv3(R_root, qvel[:, 3:6])
    v_root = qvel[:, :3]
    has_root = tree.below_root.to(dev, dt)[None, :, None]  # 0 for the world body
    ang = (w_root[:, None] + S1) * has_root
    vel = (v_root[:, None] + torch.cross(w_root[:, None].expand_as(P), P - qpos[:, None, :3], dim=-1)
           + torch.cross(S1, P, dim=-1) - S2) * has_root
    return Kinematics(P, R, vel, ang)
