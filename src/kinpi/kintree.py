"""KinTree-Pi: universal kinematic-tree representation, dimensionless Buckingham-Pi per-joint tokens,
and arbitrary-tree batched differentiable forward kinematics for cross-embodiment humanoid control.

Works uniformly across any floating-base humanoid MJCF (52-DoF anatomic_soma humans, 29-DoF Unitree G1,
26/29-DoF R1, 27-DoF H1-2, 19-DoF H1, 23-DoF Booster T1 / Fourier N1, 32-DoF Apollo / Talos,
20-DoF Robotis OP3, 12-DoF Berkeley Humanoid, biomechanical SkeletonTorque, etc.) with ZERO robot IDs,
ZERO canonical mapping tables, and ZERO SI scale leakage.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import mujoco as mj
import numpy as np
import torch

from kinpi.kinematics import axis_angle_to_mat, mat_to_quat, mm3, mv3, quat_to_mat
from kinpi.state import G, heading_rot, rot6, so3_exp, so3_log

DT = 1.0 / 30.0  # 30 Hz control period

PHYS_DIM = 20  # strictly dimensionless per-joint physical token dimension
BODY_COND_COLS = (9, 10, 11, 12, 13, 14, 15, 17)  # sub_mass, sub_com(3), eff_I, armature, kp0, tau_max
BODY_COND_PER_ACT = len(BODY_COND_COLS)
MAX_TREE_DIST = 12  # clamped shortest-path distance bucket count (0..MAX_TREE_DIST)
NUM_TREE_RELS = 6  # 0: self, 1: root-joint, 2: ancestor, 3: descendant, 4: same-branch, 5: cross-branch
SUBSTEP_COEFF = 33.0 / 64.0  # exact 32-substep semi-implicit Euler composition


def _diag_inertia_with_armature(m: mj.MjModel) -> np.ndarray:
    """Joint-space mass matrix diagonal M_jj (including rotor armature) at qpos0."""
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv), dtype=np.float64)
    mj.mj_fullM(m, d, M)
    return np.maximum(np.diag(M), 1e-6)


def floor_collidable_geoms(m: mj.MjModel) -> set[int]:
    """Return geom IDs on non-world bodies that can collide with the floor (via <pair> or contype/conaffinity)."""
    out: set[int] = set()
    for k in range(m.npair):
        g1, g2 = int(m.pair_geom1[k]), int(m.pair_geom2[k])
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if b1 == 0 and b2 > 0:
            out.add(g2)
        elif b2 == 0 and b1 > 0:
            out.add(g1)
    has_world_geom = False
    floor_ct, floor_ca = 0, 0
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) == 0:
            has_world_geom = True
            floor_ct |= int(m.geom_contype[g])
            floor_ca |= int(m.geom_conaffinity[g])
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) > 0:
            ct, ca = int(m.geom_contype[g]), int(m.geom_conaffinity[g])
            if has_world_geom:
                if (ct & floor_ca) or (floor_ct & ca):
                    out.add(g)
            elif ct != 0 or ca != 0:
                out.add(g)
    return out


def _detect_feet(m: mj.MjModel, d: mj.MjData, foot_bodies: tuple[str, str] | None = None) -> tuple[int, int]:
    """Return (left_foot_body_id, right_foot_body_id). Auto-detects lowest left/right contact bodies if omitted."""
    names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or f"body_{b}" for b in range(m.nbody)]
    if foot_bodies is not None:
        return names.index(foot_bodies[0]), names.index(foot_bodies[1])
    # If canonical LeftFoot / RightFoot exist, use them directly
    if "LeftFoot" in names and "RightFoot" in names:
        return names.index("LeftFoot"), names.index("RightFoot")
    # Prefer bodies with floor-collidable geoms (including explicit <pair>s); fall back to all collidable, then all
    floor_geoms = floor_collidable_geoms(m)
    cand = []
    for mode in ("floor", "coll", "all"):
        for b in range(2, m.nbody):
            if mode == "floor":
                gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and g in floor_geoms]
            elif mode == "coll":
                gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b
                      and (m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0)]
            else:
                gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
            if not gs:
                continue
            min_z = min(_geom_bottom_z(m, d, g) for g in gs)
            cand.append((min_z, b, float(d.xpos[b, 1]), names[b]))
        if cand:
            break
    if not cand:
        # Fallback: lowest bodies by xpos
        for b in range(2, m.nbody):
            cand.append((float(d.xpos[b, 2]), b, float(d.xpos[b, 1]), names[b]))
    cand.sort(key=lambda x: x[0])
    z_floor = cand[0][0]
    near = [c for c in cand if c[0] <= z_floor + 0.08]
    left = [c for c in near if c[2] > 0.005] or [c for c in cand if c[2] > 0.005]
    right = [c for c in near if c[2] < -0.005] or [c for c in cand if c[2] < -0.005]
    if not left or not right:
        # Purely symmetric fallback by name
        left = [c for c in cand if "left" in c[3].lower() or c[3].lower().startswith(("l_", "ll_"))]
        right = [c for c in cand if "right" in c[3].lower() or c[3].lower().startswith(("r_", "lr_"))]
    return left[0][1], right[0][1]


def _foot_box(m: mj.MjModel, d: mj.MjData, body_id: int, L: float, root_body: int = 1) -> np.ndarray:
    """[5] foot contact extent (x_min, x_max, y_min, y_max, z_min) in the neutral root-aligned frame
    centered at the foot body origin, divided by L."""
    floor_geoms = floor_collidable_geoms(m)
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body_id and g in floor_geoms]
    if not gs:
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body_id
              and (m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0)]
    if not gs:
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body_id]
    if not gs:
        return np.zeros(5, dtype=np.float32)
    R_root = d.xmat[root_body].reshape(3, 3)
    p_body = d.xpos[body_id]
    chunks = []
    for g in gs:
        pos = R_root.T @ (d.geom_xpos[g] - p_body)
        R = R_root.T @ d.geom_xmat[g].reshape(3, 3)
        gt = int(m.geom_type[g])
        sz = m.geom_size[g].astype(np.float64)
        if gt == int(mj.mjtGeom.mjGEOM_SPHERE):
            r = sz[0]
            chunks.append(np.stack([pos - r, pos + r], 0))
        elif gt == int(mj.mjtGeom.mjGEOM_CAPSULE):
            axis = R[:, 2] * sz[1]
            r = sz[0]
            e1, e2 = pos + axis, pos - axis
            chunks.append(np.stack([e1 - r, e1 + r, e2 - r, e2 + r], 0))
        elif gt == int(mj.mjtGeom.mjGEOM_CYLINDER):
            ax = R[:, 2]
            half = np.abs(ax) * sz[1] + sz[0] * np.sqrt(np.maximum(0.0, 1.0 - ax * ax))
            chunks.append(np.stack([pos - half, pos + half], 0))
        elif gt == int(mj.mjtGeom.mjGEOM_BOX):
            corners = [
                pos + R @ (np.array([sx, sy, sz_s]) * sz)
                for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz_s in (-1.0, 1.0)
            ]
            chunks.append(np.stack(corners, 0))
        elif gt == int(mj.mjtGeom.mjGEOM_MESH) and int(m.geom_dataid[g]) >= 0:
            mid = int(m.geom_dataid[g])
            v0, nv = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            verts = m.mesh_vert[v0:v0 + nv].astype(np.float64)
            chunks.append(pos[None, :] + verts @ R.T)
        else:
            r = max(float(m.geom_rbound[g]), 0.02)
            chunks.append(np.stack([pos - r, pos + r], 0))
    P = np.concatenate(chunks, 0)
    return np.array([P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max(), P[:, 2].min()], dtype=np.float32) / L


@dataclass
class KinTreeSpec:
    """Morphology specification and Buckingham-Pi physical tokens for ANY floating-base humanoid MJCF."""

    name: str
    nbody: int
    nq: int
    nv: int
    n_act: int  # number of actuated hinge joints (= number of joint tokens)
    root_body: int  # body id carrying the free joint (usually 1)
    mass: float  # total mass M (kg)
    leg_length: float  # Froude length scale L (m): root-to-ground standing height
    foot_l: int
    foot_r: int
    foot_boxes: torch.Tensor  # [10] L/R foot box extents / L
    # Body tree structure (for batched arbitrary-tree differentiable FK)
    parent: np.ndarray  # [nbody]
    body_names: list[str]
    body_pos: torch.Tensor  # [nbody, 3]
    body_rot: torch.Tensor  # [nbody, 3, 3]
    body_jnt_start: np.ndarray  # [nbody]
    body_jnt_num: np.ndarray  # [nbody]
    levels: list[list[int]]  # topological levels (body ids at depth >= 2)
    # Per-hinge (all hinges in model, and subset that are actuated)
    jnt_qposadr: np.ndarray  # [njnt]
    jnt_dofadr: np.ndarray  # [njnt]
    jnt_type: np.ndarray  # [njnt]
    jnt_pos: torch.Tensor  # [njnt, 3]
    jnt_axis: torch.Tensor  # [njnt, 3]
    # Actuated hinge mapping (order = actuator index 0..n_act-1)
    act_jnt: np.ndarray  # [n_act] joint id for each actuator
    act_body: torch.Tensor  # [n_act] body id for each actuated joint
    act_qpos_idx: torch.Tensor  # [n_act] index into qpos (7 + ...)
    act_dof_idx: torch.Tensor  # [n_act] index into qvel (6 + ...)
    act_names: list[str]
    # Graphormer / KinTree attention structure over [1 + n_act] tokens (token 0 = Root)
    tree_dist: torch.Tensor  # [1 + n_act, 1 + n_act] long in [0, MAX_TREE_DIST]
    tree_rel: torch.Tensor  # [1 + n_act, 1 + n_act] long in [0, NUM_TREE_RELS - 1]
    # Dimensionless Buckingham-Pi per-joint physical tokens [n_act, PHYS_DIM]
    phys_tokens: torch.Tensor
    # Actuator physical parameters (SI) for PD & universal absolute-zeta impedance
    kp0: torch.Tensor  # [n_act]
    kd0: torch.Tensor  # [n_act]
    tau_max: torch.Tensor  # [n_act]
    armature: torch.Tensor  # [n_act]
    eff_inertia: torch.Tensor  # [n_act]
    zeta0: torch.Tensor  # [n_act]
    q_lo: torch.Tensor  # [n_act]
    q_hi: torch.Tensor  # [n_act]
    qpos0: torch.Tensor  # [nq]
    # Fast pointer-jumping + ancestor-GEMM FK tables (used when every non-root body has <= 1 hinge)
    fk_fast: bool
    fk_jumps: list[torch.Tensor]  # pointer-jumping rounds [nbody]
    fk_b_qpos: torch.Tensor  # [nbody] long
    fk_b_dof: torch.Tensor  # [nbody] long
    fk_b_has_hinge: torch.Tensor  # [nbody] float32 (1.0 if body has 1 hinge)
    fk_b_axis: torch.Tensor  # [nbody, 3] float32
    fk_b_jpos: torch.Tensor  # [nbody, 3] float32
    fk_anc: torch.Tensor  # [nbody, nbody] float32 (1 where col j is a hinge ancestor-or-self of row b)
    fk_below_root: torch.Tensor  # [nbody] float32 (1 for root_body and its descendants)
    # Physical body / head / limb-gravity / rig-neutral action-cap metadata (Step 1 fixes)
    body_mass: torch.Tensor  # [nbody] float32
    body_ipos: torch.Tensor  # [nbody, 3] float32
    phys_body_idx: torch.Tensor  # [n_phys] long: non-world bodies with mass >= 0.01 kg (excludes dummy links)
    head_body: int  # body id of head (>=1) or -1 if absent
    is_foot_chain: torch.Tensor  # [n_act] float32 (1.0 if actuator is an ancestor of foot_l or foot_r)
    limb_gravity_mask: torch.Tensor  # [n_act] float32 (1.0 on non-load-bearing limbs: arms, wrists, neck, head)
    alpha_cap: torch.Tensor  # [n_act] float32 (rig-neutral per-joint PD target residual cap in rad)
    act_subtree: torch.Tensor  # [nbody, n_act] float32 (1.0 if body b is in actuator j's kinematic subtree)
    act_jnt_pos: torch.Tensor  # [n_act, 3] float32 (local joint anchor in act_body frame)
    act_jnt_axis: torch.Tensor  # [n_act, 3] float32 (local joint axis in act_body frame)
    # Pelvis-canonical policy view (pelvis_body = LCA(foot_l, foot_r); identical to root_* when pelvis_body == root_body)
    pelvis_body: int
    pol_leg_length: float
    pol_foot_boxes: torch.Tensor  # [10]
    pol_tree_dist: torch.Tensor  # [1 + n_act, 1 + n_act]
    pol_tree_rel: torch.Tensor  # [1 + n_act, 1 + n_act]
    pol_phys_tokens: torch.Tensor  # [n_act, PHYS_DIM]
    pol_act_body: torch.Tensor  # [n_act] long
    pol_act_axis_sign: torch.Tensor  # [n_act] float32 (+1 normal, -1 reversed edge)
    pol_is_foot_chain: torch.Tensor  # [n_act] float32

    @property
    def V(self) -> float:
        return float(np.sqrt(G * self.leg_length))

    @property
    def T(self) -> float:
        return float(np.sqrt(self.leg_length / G))

    @property
    def mgl(self) -> float:
        return float(self.mass * G * self.leg_length)

    def to(self, device) -> "KinTreeSpec":
        dev = torch.device(device)
        return KinTreeSpec(
            self.name, self.nbody, self.nq, self.nv, self.n_act, self.root_body, self.mass, self.leg_length,
            self.foot_l, self.foot_r, self.foot_boxes.to(dev), self.parent, self.body_names,
            self.body_pos.to(dev), self.body_rot.to(dev), self.body_jnt_start, self.body_jnt_num, self.levels,
            self.jnt_qposadr, self.jnt_dofadr, self.jnt_type, self.jnt_pos.to(dev), self.jnt_axis.to(dev),
            self.act_jnt, self.act_body.to(dev), self.act_qpos_idx.to(dev), self.act_dof_idx.to(dev), self.act_names,
            self.tree_dist.to(dev), self.tree_rel.to(dev), self.phys_tokens.to(dev),
            self.kp0.to(dev), self.kd0.to(dev), self.tau_max.to(dev), self.armature.to(dev),
            self.eff_inertia.to(dev), self.zeta0.to(dev), self.q_lo.to(dev), self.q_hi.to(dev), self.qpos0.to(dev),
            self.fk_fast, [j.to(dev) for j in self.fk_jumps], self.fk_b_qpos.to(dev), self.fk_b_dof.to(dev),
            self.fk_b_has_hinge.to(dev), self.fk_b_axis.to(dev), self.fk_b_jpos.to(dev),
            self.fk_anc.to(dev), self.fk_below_root.to(dev),
            self.body_mass.to(dev), self.body_ipos.to(dev), self.phys_body_idx.to(dev), self.head_body,
            self.is_foot_chain.to(dev), self.limb_gravity_mask.to(dev), self.alpha_cap.to(dev),
            self.act_subtree.to(dev), self.act_jnt_pos.to(dev), self.act_jnt_axis.to(dev),
            self.pelvis_body, self.pol_leg_length, self.pol_foot_boxes.to(dev),
            self.pol_tree_dist.to(dev), self.pol_tree_rel.to(dev), self.pol_phys_tokens.to(dev),
            self.pol_act_body.to(dev), self.pol_act_axis_sign.to(dev), self.pol_is_foot_chain.to(dev),
        )

    @staticmethod
    def from_model(m: mj.MjModel, name: str = "robot", foot_bodies: tuple[str, str] | None = None,
                   device="cpu") -> "KinTreeSpec":
        d = mj.MjData(m)
        mj.mj_resetData(m, d)
        mj.mj_forward(m, d)
        # Find root body with free joint
        free_jnts = [j for j in range(m.njnt) if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE]
        if len(free_jnts) != 1 or free_jnts[0] != 0:
            raise ValueError(f"{name}: expected single free root joint at jnt 0, got {free_jnts}")
        root_body = int(m.jnt_bodyid[0])
        body_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or f"body_{b}" for b in range(m.nbody)]
        mass = float(m.body_mass[1:].sum())
        foot_l, foot_r = _detect_feet(m, d, foot_bodies)

        # Standing leg length L: vertical distance from lowest floor-collidable foot contact point to root at neutral pose
        floor_geoms = floor_collidable_geoms(m)
        foot_z = []
        for fb in (foot_l, foot_r):
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == fb and g in floor_geoms]
            if not gs:
                gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == fb]
            if gs:
                foot_z.append(min(_geom_bottom_z(m, d, g) for g in gs))
            else:
                foot_z.append(float(d.xpos[fb, 2]))
        leg_length = float(d.xpos[root_body, 2] - min(foot_z))
        if leg_length < 0.10:  # safety fallback
            leg_length = max(float(d.xpos[root_body, 2]), 0.30)

        foot_boxes = np.concatenate([
            _foot_box(m, d, foot_l, leg_length, root_body=root_body),
            _foot_box(m, d, foot_r, leg_length, root_body=root_body),
        ], 0)

        # Actuated hinges (skip non-joint actuators if any)
        act_jnt, act_names = [], []
        for a in range(m.nu):
            if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT:
                j = int(m.actuator_trnid[a, 0])
                if m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE:
                    act_jnt.append(j)
                    act_names.append(mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a)
                                     or mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) or f"act_{a}")
        if not act_jnt:
            raise ValueError(f"{name}: no actuated hinge joints found")
        n_act = len(act_jnt)
        act_jnt_arr = np.array(act_jnt, dtype=np.int64)
        act_body_arr = np.array([int(m.jnt_bodyid[j]) for j in act_jnt], dtype=np.int64)
        act_qpos_arr = np.array([int(m.jnt_qposadr[j]) for j in act_jnt], dtype=np.int64)
        act_dof_arr = np.array([int(m.jnt_dofadr[j]) for j in act_jnt], dtype=np.int64)

        # Subtree mass & CoM per body in neutral pose
        sub_mass = m.body_mass.astype(np.float64).copy()
        sub_mpos = (m.body_mass[:, None] * d.xipos).astype(np.float64)
        for b in range(m.nbody - 1, 0, -1):
            p = int(m.body_parentid[b])
            if p > 0:
                sub_mass[p] += sub_mass[b]
                sub_mpos[p] += sub_mpos[b]
        sub_com = sub_mpos / np.maximum(sub_mass[:, None], 1e-8)

        # Effective joint-space inertia M_jj (limb + armature)
        M_diag = _diag_inertia_with_armature(m)
        root_R = d.xmat[root_body].reshape(3, 3)
        root_p = d.xpos[root_body]

        # Build actuator-level parent pointer in the kinematic tree (nearest actuated ancestor, or -1 for root)
        body_to_act = {}
        for idx, b in enumerate(act_body_arr):
            body_to_act.setdefault(int(b), []).append(idx)
        act_parent = np.full(n_act, -1, dtype=np.int64)
        for idx, j in enumerate(act_jnt_arr):
            b = int(m.jnt_bodyid[j])
            same = body_to_act[b]
            pos_in_b = same.index(idx)
            if pos_in_b > 0:
                act_parent[idx] = same[pos_in_b - 1]
            else:
                p = int(m.body_parentid[b])
                while p > root_body and p not in body_to_act:
                    p = int(m.body_parentid[p])
                act_parent[idx] = body_to_act[p][-1] if p in body_to_act else -1

        # Shortest-path distance and topological relation over [1 + n_act] tokens (token 0 = Root)
        n_tok = 1 + n_act
        adj = [[] for _ in range(n_tok)]
        anc_sets = [set() for _ in range(n_tok)]
        branch_id = np.full(n_tok, -1, dtype=np.int64)
        for idx in range(n_act):
            t_i = idx + 1
            t_p = 0 if act_parent[idx] < 0 else int(act_parent[idx]) + 1
            adj[t_i].append(t_p)
            adj[t_p].append(t_i)
        # Ancestor sets and root-branch (limb) id
        for idx in range(n_act):
            t_i = idx + 1
            cur = t_i
            while cur > 0:
                p = 0 if act_parent[cur - 1] < 0 else int(act_parent[cur - 1]) + 1
                anc_sets[t_i].add(p)
                if p == 0:
                    branch_id[t_i] = cur
                cur = p
        dist = np.full((n_tok, n_tok), MAX_TREE_DIST, dtype=np.int64)
        for s in range(n_tok):
            dist[s, s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if dist[s, v] > dist[s, u] + 1:
                        dist[s, v] = dist[s, u] + 1
                        q.append(v)
        dist = np.minimum(dist, MAX_TREE_DIST)
        rel = np.full((n_tok, n_tok), 5, dtype=np.int64)  # default: cross-branch
        for i in range(n_tok):
            for j in range(n_tok):
                if i == j:
                    rel[i, j] = 0
                elif i == 0 or j == 0:
                    rel[i, j] = 1
                elif j in anc_sets[i]:
                    rel[i, j] = 2  # j is ancestor of i
                elif i in anc_sets[j]:
                    rel[i, j] = 3  # j is descendant of i
                elif branch_id[i] == branch_id[j]:
                    rel[i, j] = 4  # same limb/branch
                else:
                    rel[i, j] = 5  # cross-limb

        # Extract actuator gains & limits
        kp0 = np.zeros(n_act, dtype=np.float32)
        kd0 = np.zeros(n_act, dtype=np.float32)
        tau_max = np.zeros(n_act, dtype=np.float32)
        armature = np.zeros(n_act, dtype=np.float32)
        eff_I = np.zeros(n_act, dtype=np.float32)
        zeta0 = np.zeros(n_act, dtype=np.float32)
        q_lo = np.zeros(n_act, dtype=np.float32)
        q_hi = np.zeros(n_act, dtype=np.float32)

        act_indices = [a for a in range(m.nu)
                       if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT
                       and m.jnt_type[int(m.actuator_trnid[a, 0])] == mj.mjtJoint.mjJNT_HINGE]
        for idx, (a, j) in enumerate(zip(act_indices, act_jnt_arr)):
            dof = int(m.jnt_dofadr[j])
            eff_I[idx] = float(M_diag[dof])
            armature[idx] = float(m.dof_armature[dof])
            # Position servo (affine bias) vs motor
            if int(m.actuator_biastype[a]) == int(mj.mjtBias.mjBIAS_AFFINE):
                kp = float(m.actuator_gainprm[a, 0])
                kd = float(-m.actuator_biasprm[a, 2]) + float(m.dof_damping[dof])
            else:
                # Fallback natural frequency 10 Hz if a raw motor model is inspected directly
                w0 = 2.0 * np.pi * 10.0
                kp = float(eff_I[idx] * w0 * w0)
                kd = float(2.0 * eff_I[idx] * w0)
            kp0[idx] = max(kp, 1e-3)
            kd0[idx] = max(kd, 1e-4)
            zeta0[idx] = kd0[idx] / (2.0 * np.sqrt(kp0[idx] * eff_I[idx]))
            if m.actuator_forcelimited[a]:
                tmax = max(abs(float(m.actuator_forcerange[a, 0])), abs(float(m.actuator_forcerange[a, 1])))
            elif m.actuator_ctrllimited[a] and int(m.actuator_biastype[a]) != int(mj.mjtBias.mjBIAS_AFFINE):
                tmax = max(abs(float(m.actuator_ctrlrange[a, 0])), abs(float(m.actuator_ctrlrange[a, 1]))) * abs(float(m.actuator_gear[a, 0]))
            else:
                tmax = 0.5 * mass * G * leg_length
            tau_max[idx] = max(tmax, 1e-2)
            if m.jnt_limited[j]:
                q_lo[idx], q_hi[idx] = float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1])
            else:
                q_lo[idx], q_hi[idx] = -np.pi, np.pi

        # Physical bodies (mass >= 0.01 kg AND descendants of root_body, excluding massless dummy
        # hinge bodies, world-attached phantom bodies like unitree_r1's z=20m dummies, and bodies whose
        # own joints are exclusively unactuated equality-locked passive hinges such as pal_talos grippers),
        # head body, foot-chain indicator, limb-gravity mask, and rig-neutral per-joint action caps.
        def _body_ancestors(b_id: int) -> set[int]:
            out = set()
            cur = int(b_id)
            while cur > 0:
                out.add(cur)
                cur = int(m.body_parentid[cur])
            return out

        act_jnt_set = set(act_jnt_arr.tolist())
        eq_locked_jnts: set[int] = set()
        for e in range(m.neq):
            if int(m.eq_type[e]) == int(mj.mjtEq.mjEQ_JOINT) and bool(m.eq_active0[e]):
                eq_locked_jnts.add(int(m.eq_obj1id[e]))
                if int(m.eq_obj2id[e]) >= 0:
                    eq_locked_jnts.add(int(m.eq_obj2id[e]))
        passive_locked_bodies: set[int] = set()
        for b in range(1, m.nbody):
            if b == root_body:
                continue
            j0, jn = int(m.body_jntadr[b]), int(m.body_jntnum[b])
            if jn <= 0:
                continue
            if all(
                int(m.jnt_type[j0 + k]) == int(mj.mjtJoint.mjJNT_HINGE)
                and (j0 + k) not in act_jnt_set
                and (j0 + k) in eq_locked_jnts
                for k in range(jn)
            ):
                passive_locked_bodies.add(b)

        phys_bodies = [
            b for b in range(1, m.nbody)
            if float(m.body_mass[b]) >= 0.01
            and (root_body in _body_ancestors(b))
            and not (_body_ancestors(b) & passive_locked_bodies)
        ]
        if not phys_bodies:
            phys_bodies = list(range(1, m.nbody))
        head_cands = [b for b in phys_bodies if "head" in body_names[b].lower()
                      and not any(k in body_names[b].lower() for k in ("camera", "lidar", "imu"))]
        head_body = max(head_cands, key=lambda b: float(d.xpos[b, 2])) if head_cands else -1

        foot_anc = _body_ancestors(foot_l) | _body_ancestors(foot_r)
        # Body-to-actuator subtree matrix [nbody, n_act]: 1 if body b is in actuator idx's subtree
        act_subtree = np.zeros((m.nbody, n_act), dtype=np.float32)
        for b in range(1, m.nbody):
            anc_b = _body_ancestors(b)
            for idx in range(n_act):
                if int(act_body_arr[idx]) in anc_b:
                    act_subtree[b, idx] = 1.0

        is_foot_chain = np.zeros(n_act, dtype=np.float32)
        limb_grav_mask = np.zeros(n_act, dtype=np.float32)
        alpha_cap = np.full(n_act, 2.0, dtype=np.float32)
        for idx, j in enumerate(act_jnt_arr):
            b = int(act_body_arr[idx])
            on_foot = b in foot_anc
            # Also include child toe bodies below the foot as foot chain
            if not on_foot:
                anc_b = _body_ancestors(b)
                on_foot = (foot_l in anc_b) or (foot_r in anc_b)
            is_foot_chain[idx] = 1.0 if on_foot else 0.0
            axis_root = root_R.T @ (d.xaxis[j])
            nm = (act_names[idx] + " " + body_names[b]).lower()
            is_head_neck = ("neck" in nm) or ("head" in nm)
            # Load-bearing torso/spine carries > 20% of total body mass (and is central, not an arm)
            off_root_y = abs(float((root_R.T @ (d.xanchor[j] - root_p))[1])) / leg_length
            is_spine_load = (not on_foot) and (not is_head_neck) and (off_root_y < 0.08) and (sub_mass[b] / mass > 0.20)
            if on_foot:
                # Hip yaw (vertical axis near root on leg chain) gets 1.0 rad cap; load-bearing legs keep 2.0 rad
                if abs(float(axis_root[2])) > 0.85 and int(dist[0, idx + 1]) <= 3 and ("foot" not in nm and "ankle" not in nm and "toe" not in nm):
                    alpha_cap[idx] = 1.0
                else:
                    alpha_cap[idx] = 2.0
            elif is_spine_load:
                alpha_cap[idx] = 2.0
            else:
                limb_grav_mask[idx] = 1.0
                alpha_cap[idx] = 0.5 if is_head_neck else 1.2

        # Assemble strictly dimensionless Buckingham-Pi physical tokens [n_act, PHYS_DIM]
        mgl = mass * G * leg_length
        ml2 = mass * leg_length * leg_length
        anchor_w = np.stack([d.xanchor[j] for j in act_jnt_arr], 0)
        axis_w = np.stack([d.xaxis[j] for j in act_jnt_arr], 0)
        phys = np.zeros((n_act, PHYS_DIM), dtype=np.float32)
        for idx, j in enumerate(act_jnt_arr):
            b = int(m.jnt_bodyid[j])
            p_idx = int(act_parent[idx])
            p_anchor = root_p if p_idx < 0 else anchor_w[p_idx]
            axis_root = root_R.T @ axis_w[idx]
            off_root = (root_R.T @ (anchor_w[idx] - root_p)) / leg_length
            off_parent = (root_R.T @ (anchor_w[idx] - p_anchor)) / leg_length
            com_local = (root_R.T @ (sub_com[b] - anchor_w[idx])) / leg_length
            phys[idx, 0:3] = axis_root
            phys[idx, 3:6] = off_root
            phys[idx, 6:9] = off_parent
            # Strictly-positive dimensionless scale ratios use log-space so order-of-magnitude shifts
            # across joints (wrist vs hip) or robots (3 kg OP3 vs 115 kg human, soft vs stiff kp0/mgl)
            # stay smooth O(1) instead of producing +50 sigma linear OOD explosions!
            phys[idx, 9] = np.log(max(sub_mass[b] / mass, 1e-4))
            phys[idx, 10:13] = com_local
            phys[idx, 13] = np.log(max(eff_I[idx] / ml2, 1e-6))
            phys[idx, 14] = np.log1p(max(armature[idx] / ml2, 0.0) * 1e3)
            phys[idx, 15] = np.log(max(kp0[idx] / mgl, 1e-4))
            # Slot 16: topology-derived load-bearing foot-chain indicator (replaces dead baked log(zeta0)
            # which universal abs_zeta overrides and which previously leaked human vs robot identity!)
            phys[idx, 16] = is_foot_chain[idx]
            phys[idx, 17] = np.log(max(tau_max[idx] / mgl, 1e-4))
            phys[idx, 18] = q_lo[idx]
            phys[idx, 19] = q_hi[idx]

        # Pelvis-canonical policy view (pelvis_body = LCA(foot_l, foot_r)).
        # When pelvis_body == root_body (all humans, all training robots, and standard pelvis-rooted robots),
        # keep the exact tensors above (100% bit-identical fast path). When an unseen robot mounts its freejoint
        # on an upper-body link (e.g. booster_t1: root=Trunk, pelvis=Waist), build a virtual pelvis-rooted tree
        # and Buckingham-Pi tokens without editing the MJCF or simulator.
        anc_r = _body_ancestors(foot_r)
        pelvis_body = root_body
        cur_l = int(foot_l)
        while cur_l > 0:
            if cur_l in anc_r:
                pelvis_body = cur_l
                break
            cur_l = int(m.body_parentid[cur_l])

        if pelvis_body == root_body:
            pol_leg_length = leg_length
            pol_foot_boxes_arr = foot_boxes
            pol_dist = dist
            pol_rel = rel
            pol_phys = phys
            pol_act_body_arr = act_body_arr
            pol_act_axis_sign_arr = np.ones(n_act, dtype=np.float32)
            pol_is_foot_chain = is_foot_chain
        else:
            # Undirected adjacency on connected body subtree under root_body, re-rooted at pelvis_body via BFS
            connected = [b for b in range(1, m.nbody) if root_body in _body_ancestors(b)]
            conn_set = set(connected)
            b_adj: dict[int, list[int]] = {b: [] for b in connected}
            for b in connected:
                p = int(m.body_parentid[b])
                if p in conn_set:
                    b_adj[b].append(p)
                    b_adj[p].append(b)
            v_parent = np.zeros(m.nbody, dtype=np.int64)
            v_order: list[int] = [pelvis_body]
            seen = {pelvis_body}
            q_bfs = deque([pelvis_body])
            while q_bfs:
                u = q_bfs.popleft()
                for v in b_adj[u]:
                    if v not in seen:
                        seen.add(v)
                        v_parent[v] = u
                        v_order.append(v)
                        q_bfs.append(v)

            def _v_ancestors(b_id: int) -> set[int]:
                out = set()
                cur = int(b_id)
                while cur > 0:
                    out.add(cur)
                    cur = int(v_parent[cur])
                return out

            # Re-assign reversed hinge edges (orig_parent -> b reversed to b -> orig_parent)
            pol_act_body_arr = np.zeros(n_act, dtype=np.int64)
            pol_act_axis_sign_arr = np.ones(n_act, dtype=np.float32)
            for idx, j in enumerate(act_jnt_arr):
                b = int(m.jnt_bodyid[j])
                op = int(m.body_parentid[b])
                if op > 0 and int(v_parent[op]) == b:
                    pol_act_body_arr[idx] = op
                    pol_act_axis_sign_arr[idx] = -1.0
                else:
                    pol_act_body_arr[idx] = b
                    pol_act_axis_sign_arr[idx] = 1.0

            # Virtual subtree mass & CoM rooted at pelvis_body
            pol_sub_mass = np.zeros(m.nbody, dtype=np.float64)
            pol_sub_mpos = np.zeros((m.nbody, 3), dtype=np.float64)
            for b in v_order:
                pol_sub_mass[b] = float(m.body_mass[b])
                pol_sub_mpos[b] = float(m.body_mass[b]) * d.xipos[b]
            for b in reversed(v_order):
                vp = int(v_parent[b])
                if vp > 0:
                    pol_sub_mass[vp] += pol_sub_mass[b]
                    pol_sub_mpos[vp] += pol_sub_mpos[b]
            pol_sub_com = pol_sub_mpos / np.maximum(pol_sub_mass[:, None], 1e-8)

            # Virtual actuator parent pointers, shortest-path distances, and branch relations
            pol_body_to_act: dict[int, list[int]] = {}
            for idx, b_p in enumerate(pol_act_body_arr):
                pol_body_to_act.setdefault(int(b_p), []).append(idx)
            pol_act_parent = np.full(n_act, -1, dtype=np.int64)
            for idx in range(n_act):
                b_p = int(pol_act_body_arr[idx])
                same = pol_body_to_act[b_p]
                pos_in_b = same.index(idx)
                if pos_in_b > 0:
                    pol_act_parent[idx] = same[pos_in_b - 1]
                else:
                    vp = int(v_parent[b_p])
                    while vp > 0 and vp != pelvis_body and vp not in pol_body_to_act:
                        vp = int(v_parent[vp])
                    pol_act_parent[idx] = pol_body_to_act[vp][-1] if (vp != pelvis_body and vp in pol_body_to_act) else -1

            pol_adj = [[] for _ in range(n_tok)]
            pol_anc_sets = [set() for _ in range(n_tok)]
            pol_branch_id = np.full(n_tok, -1, dtype=np.int64)
            for idx in range(n_act):
                t_i = idx + 1
                t_p = 0 if pol_act_parent[idx] < 0 else int(pol_act_parent[idx]) + 1
                pol_adj[t_i].append(t_p)
                pol_adj[t_p].append(t_i)
            for idx in range(n_act):
                t_i = idx + 1
                cur = t_i
                while cur > 0:
                    p = 0 if pol_act_parent[cur - 1] < 0 else int(pol_act_parent[cur - 1]) + 1
                    pol_anc_sets[t_i].add(p)
                    if p == 0:
                        pol_branch_id[t_i] = cur
                    cur = p
            pol_dist = np.full((n_tok, n_tok), MAX_TREE_DIST, dtype=np.int64)
            for s in range(n_tok):
                pol_dist[s, s] = 0
                q = deque([s])
                while q:
                    u = q.popleft()
                    for v in pol_adj[u]:
                        if pol_dist[s, v] > pol_dist[s, u] + 1:
                            pol_dist[s, v] = pol_dist[s, u] + 1
                            q.append(v)
            pol_dist = np.minimum(pol_dist, MAX_TREE_DIST)
            pol_rel = np.full((n_tok, n_tok), 5, dtype=np.int64)
            for i in range(n_tok):
                for j_i in range(n_tok):
                    if i == j_i:
                        pol_rel[i, j_i] = 0
                    elif i == 0 or j_i == 0:
                        pol_rel[i, j_i] = 1
                    elif j_i in pol_anc_sets[i]:
                        pol_rel[i, j_i] = 2
                    elif i in pol_anc_sets[j_i]:
                        pol_rel[i, j_i] = 3
                    elif pol_branch_id[i] == pol_branch_id[j_i]:
                        pol_rel[i, j_i] = 4
                    else:
                        pol_rel[i, j_i] = 5

            pol_leg_length = float(d.xpos[pelvis_body, 2] - min(foot_z))
            if pol_leg_length < 0.10:
                pol_leg_length = max(float(d.xpos[pelvis_body, 2]), 0.30)
            pol_foot_boxes_arr = np.concatenate([
                _foot_box(m, d, foot_l, pol_leg_length, root_body=pelvis_body),
                _foot_box(m, d, foot_r, pol_leg_length, root_body=pelvis_body),
            ], 0)

            foot_anc_pol = _v_ancestors(foot_l) | _v_ancestors(foot_r)
            pol_is_foot_chain = np.zeros(n_act, dtype=np.float32)
            v_anc_map = {b: _v_ancestors(b) for b in v_order}
            for idx in range(n_act):
                b_p = int(pol_act_body_arr[idx])
                on_f = (b_p in foot_anc_pol) or (foot_l in v_anc_map.get(b_p, set())) or (foot_r in v_anc_map.get(b_p, set()))
                pol_is_foot_chain[idx] = 1.0 if on_f else 0.0

            pelvis_R = d.xmat[pelvis_body].reshape(3, 3)
            pelvis_p = d.xpos[pelvis_body]
            pol_mgl = mass * G * pol_leg_length
            pol_ml2 = mass * pol_leg_length * pol_leg_length
            pol_phys = np.zeros((n_act, PHYS_DIM), dtype=np.float32)
            for idx in range(n_act):
                b_p = int(pol_act_body_arr[idx])
                p_idx = int(pol_act_parent[idx])
                p_anchor = pelvis_p if p_idx < 0 else anchor_w[p_idx]
                s_ax = float(pol_act_axis_sign_arr[idx])
                a_w_pol = s_ax * axis_w[idx]
                if s_ax < 0.0:
                    # Exact child-subtree composite rotational inertia around the reversed joint axis
                    a_u = a_w_pol / max(float(np.linalg.norm(a_w_pol)), 1e-8)
                    i_axis = float(armature[idx])
                    for bk in v_order:
                        if b_p in v_anc_map[bk]:
                            Rk = d.ximat[bk].reshape(3, 3)
                            Ik_w = Rk @ np.diag(m.body_inertia[bk]) @ Rk.T
                            rk = d.xipos[bk] - anchor_w[idx]
                            cr = np.cross(rk, a_u)
                            i_axis += float(a_u @ Ik_w @ a_u + float(m.body_mass[bk]) * float(np.dot(cr, cr)))
                    eff_i_pol = max(i_axis, 1e-6)
                else:
                    eff_i_pol = float(eff_I[idx])

                pol_phys[idx, 0:3] = pelvis_R.T @ a_w_pol
                pol_phys[idx, 3:6] = (pelvis_R.T @ (anchor_w[idx] - pelvis_p)) / pol_leg_length
                pol_phys[idx, 6:9] = (pelvis_R.T @ (anchor_w[idx] - p_anchor)) / pol_leg_length
                pol_phys[idx, 9] = np.log(max(pol_sub_mass[b_p] / mass, 1e-4))
                pol_phys[idx, 10:13] = (pelvis_R.T @ (pol_sub_com[b_p] - anchor_w[idx])) / pol_leg_length
                pol_phys[idx, 13] = np.log(max(eff_i_pol / pol_ml2, 1e-6))
                pol_phys[idx, 14] = np.log1p(max(armature[idx] / pol_ml2, 0.0) * 1e3)
                pol_phys[idx, 15] = np.log(max(kp0[idx] / pol_mgl, 1e-4))
                pol_phys[idx, 16] = pol_is_foot_chain[idx]
                pol_phys[idx, 17] = np.log(max(tau_max[idx] / pol_mgl, 1e-4))
                pol_phys[idx, 18] = q_lo[idx]
                pol_phys[idx, 19] = q_hi[idx]

        # Topological depth levels for arbitrary-tree FK (supports jntnum == 0, 1, or >1, and extra depth-1 bodies!)
        depth = np.zeros(m.nbody, dtype=np.int64)
        for b in range(1, m.nbody):
            depth[b] = depth[m.body_parentid[b]] + 1
        d1_extra = [int(b) for b in np.flatnonzero(depth == 1) if int(b) != root_body]
        levels = ([d1_extra] if d1_extra else []) + [
            np.flatnonzero(depth == lv).tolist() for lv in range(2, int(depth.max()) + 1)
        ]

        dev = torch.device(device)
        j_axes = m.jnt_axis.astype(np.float32).copy()
        norms = np.linalg.norm(j_axes, axis=-1, keepdims=True)
        j_axes = np.where(norms > 1e-8, j_axes / np.maximum(norms, 1e-8), j_axes)
        body_rot = quat_to_mat(torch.tensor(m.body_quat, dtype=torch.float32, device=dev))

        # Precompute pointer-jumping + ancestor-GEMM FK tables (O(log depth) parallel GPU FK)
        fk_b_qpos = np.zeros(m.nbody, dtype=np.int64)
        fk_b_dof = np.zeros(m.nbody, dtype=np.int64)
        fk_b_has_hinge = np.zeros(m.nbody, dtype=np.float32)
        fk_b_axis = np.zeros((m.nbody, 3), dtype=np.float32)
        fk_b_axis[:, 0] = 1.0  # safe unit axis on non-hinge bodies (angle=0 -> I)
        fk_b_jpos = np.zeros((m.nbody, 3), dtype=np.float32)
        fk_fast = True
        for b in range(1, m.nbody):
            if b == root_body:
                continue
            j0, jn = int(m.body_jntadr[b]), int(m.body_jntnum[b])
            hinges = [j0 + k for k in range(jn) if int(m.jnt_type[j0 + k]) == int(mj.mjtJoint.mjJNT_HINGE)]
            if len(hinges) > 1:
                fk_fast = False
            elif len(hinges) == 1:
                hj = hinges[0]
                fk_b_qpos[b] = int(m.jnt_qposadr[hj])
                fk_b_dof[b] = int(m.jnt_dofadr[hj])
                fk_b_has_hinge[b] = 1.0
                fk_b_axis[b] = j_axes[hj]
                fk_b_jpos[b] = m.jnt_pos[hj]
        anc = m.body_parentid.copy()
        anc[0] = 0
        fk_jumps = []
        while True:
            fk_jumps.append(torch.tensor(anc.copy(), dtype=torch.long, device=dev))
            if (anc == 0).all():
                break
            anc = anc[anc]
        fk_anc = np.zeros((m.nbody, m.nbody), dtype=np.float32)
        fk_below_root = np.zeros(m.nbody, dtype=np.float32)
        for b in range(1, m.nbody):
            cur = b
            while cur > 0:
                if cur == root_body:
                    fk_below_root[b] = 1.0
                if fk_b_has_hinge[cur] > 0.5:
                    fk_anc[b, cur] = 1.0
                cur = int(m.body_parentid[cur])

        act_jpos = np.stack([m.jnt_pos[j] for j in act_jnt_arr], 0).astype(np.float32)
        act_jaxis = np.stack([j_axes[j] for j in act_jnt_arr], 0).astype(np.float32)

        return KinTreeSpec(
            name=name, nbody=m.nbody, nq=m.nq, nv=m.nv, n_act=n_act, root_body=root_body,
            mass=mass, leg_length=leg_length, foot_l=foot_l, foot_r=foot_r,
            foot_boxes=torch.tensor(foot_boxes, dtype=torch.float32, device=dev),
            parent=m.body_parentid.copy(), body_names=body_names,
            body_pos=torch.tensor(m.body_pos, dtype=torch.float32, device=dev),
            body_rot=body_rot,
            body_jnt_start=m.body_jntadr.copy(), body_jnt_num=m.body_jntnum.copy(), levels=levels,
            jnt_qposadr=m.jnt_qposadr.copy(), jnt_dofadr=m.jnt_dofadr.copy(), jnt_type=m.jnt_type.copy(),
            jnt_pos=torch.tensor(m.jnt_pos, dtype=torch.float32, device=dev),
            jnt_axis=torch.tensor(j_axes, dtype=torch.float32, device=dev),
            act_jnt=act_jnt_arr,
            act_body=torch.tensor(act_body_arr, dtype=torch.long, device=dev),
            act_qpos_idx=torch.tensor(act_qpos_arr, dtype=torch.long, device=dev),
            act_dof_idx=torch.tensor(act_dof_arr, dtype=torch.long, device=dev),
            act_names=act_names,
            tree_dist=torch.tensor(dist, dtype=torch.long, device=dev),
            tree_rel=torch.tensor(rel, dtype=torch.long, device=dev),
            phys_tokens=torch.tensor(phys, dtype=torch.float32, device=dev),
            kp0=torch.tensor(kp0, dtype=torch.float32, device=dev),
            kd0=torch.tensor(kd0, dtype=torch.float32, device=dev),
            tau_max=torch.tensor(tau_max, dtype=torch.float32, device=dev),
            armature=torch.tensor(armature, dtype=torch.float32, device=dev),
            eff_inertia=torch.tensor(eff_I, dtype=torch.float32, device=dev),
            zeta0=torch.tensor(zeta0, dtype=torch.float32, device=dev),
            q_lo=torch.tensor(q_lo, dtype=torch.float32, device=dev),
            q_hi=torch.tensor(q_hi, dtype=torch.float32, device=dev),
            qpos0=torch.tensor(m.qpos0, dtype=torch.float32, device=dev),
            fk_fast=fk_fast, fk_jumps=fk_jumps,
            fk_b_qpos=torch.tensor(fk_b_qpos, dtype=torch.long, device=dev),
            fk_b_dof=torch.tensor(fk_b_dof, dtype=torch.long, device=dev),
            fk_b_has_hinge=torch.tensor(fk_b_has_hinge, dtype=torch.float32, device=dev),
            fk_b_axis=torch.tensor(fk_b_axis, dtype=torch.float32, device=dev),
            fk_b_jpos=torch.tensor(fk_b_jpos, dtype=torch.float32, device=dev),
            fk_anc=torch.tensor(fk_anc, dtype=torch.float32, device=dev),
            fk_below_root=torch.tensor(fk_below_root, dtype=torch.float32, device=dev),
            body_mass=torch.tensor(m.body_mass, dtype=torch.float32, device=dev),
            body_ipos=torch.tensor(m.body_ipos, dtype=torch.float32, device=dev),
            phys_body_idx=torch.tensor(phys_bodies, dtype=torch.long, device=dev),
            head_body=head_body,
            is_foot_chain=torch.tensor(is_foot_chain, dtype=torch.float32, device=dev),
            limb_gravity_mask=torch.tensor(limb_grav_mask, dtype=torch.float32, device=dev),
            alpha_cap=torch.tensor(alpha_cap, dtype=torch.float32, device=dev),
            act_subtree=torch.tensor(act_subtree, dtype=torch.float32, device=dev),
            act_jnt_pos=torch.tensor(act_jpos, dtype=torch.float32, device=dev),
            act_jnt_axis=torch.tensor(act_jaxis, dtype=torch.float32, device=dev),
            pelvis_body=pelvis_body,
            pol_leg_length=pol_leg_length,
            pol_foot_boxes=torch.tensor(pol_foot_boxes_arr, dtype=torch.float32, device=dev),
            pol_tree_dist=torch.tensor(pol_dist, dtype=torch.long, device=dev),
            pol_tree_rel=torch.tensor(pol_rel, dtype=torch.long, device=dev),
            pol_phys_tokens=torch.tensor(pol_phys, dtype=torch.float32, device=dev),
            pol_act_body=torch.tensor(pol_act_body_arr, dtype=torch.long, device=dev),
            pol_act_axis_sign=torch.tensor(pol_act_axis_sign_arr, dtype=torch.float32, device=dev),
            pol_is_foot_chain=torch.tensor(pol_is_foot_chain, dtype=torch.float32, device=dev),
        )


def _geom_bottom_z(m: mj.MjModel, d: mj.MjData, g: int) -> float:
    """Exact lowest world z coordinate of geom ``g`` at current ``d``."""
    gt = int(m.geom_type[g])
    sz = m.geom_size[g]
    R = d.geom_xmat[g].reshape(3, 3)
    if gt == int(mj.mjtGeom.mjGEOM_SPHERE):
        return float(d.geom_xpos[g, 2] - sz[0])
    if gt == int(mj.mjtGeom.mjGEOM_CAPSULE):
        return float(d.geom_xpos[g, 2] - (abs(R[2, 2]) * sz[1] + sz[0]))
    if gt == int(mj.mjtGeom.mjGEOM_CYLINDER):
        sin_t = float(np.sqrt(max(0.0, 1.0 - float(R[2, 2]) ** 2)))
        return float(d.geom_xpos[g, 2] - (abs(R[2, 2]) * sz[1] + sin_t * sz[0]))
    if gt == int(mj.mjtGeom.mjGEOM_BOX):
        return float(d.geom_xpos[g, 2] - float(np.abs(R[2, :]) @ sz))
    if gt == int(mj.mjtGeom.mjGEOM_MESH) and int(m.geom_dataid[g]) >= 0:
        mid = int(m.geom_dataid[g])
        v0, nv = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        verts = m.mesh_vert[v0:v0 + nv]
        return float((d.geom_xpos[g, 2] + verts @ R[2, :]).min())
    return float(d.geom_xpos[g, 2])


def _geom_half_z(m: mj.MjModel, d: mj.MjData, g: int) -> float:
    return float(d.geom_xpos[g, 2] - _geom_bottom_z(m, d, g))


def _anc_sum(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """[W, nb, 3] sums of x over each body's hinge ancestors via one dense GEMM."""
    W, nb, _ = x.shape
    return (A @ x.permute(1, 0, 2).reshape(nb, W * 3)).reshape(nb, W, 3).permute(1, 0, 2)


def kintree_fk(spec: KinTreeSpec, qpos: torch.Tensor, qvel: torch.Tensor | None = None,
               body_pos: torch.Tensor | None = None, body_rot: torch.Tensor | None = None,
               fk_b_jpos: torch.Tensor | None = None):
    """Batched differentiable forward kinematics for ANY MuJoCo humanoid tree (0, 1, or multiple hinges per body,
    arbitrary non-zero joint anchors jnt_pos). Uses O(log depth) pointer-jumping + dense ancestor GEMM when
    each non-root body has <= 1 hinge (~25x faster on GPU), falling back to general multi-hinge recursion.

    Optional per-sample ``body_pos [W, nbody, 3]``, ``body_rot [W, nbody, 3, 3]``, ``fk_b_jpos [W, nbody, 3]``
    enable mixed multi-body pools (e.g. 40 different humans in one batch).

    Args:
        qpos: [W, spec.nq]
        qvel: optional [W, spec.nv]
    Returns:
        xpos [W, nbody, 3], xmat [W, nbody, 3, 3], vel [W, nbody, 3] or None, angvel [W, nbody, 3] or None
    """
    W, dev, dt = qpos.shape[0], qpos.device, qpos.dtype
    rb = spec.root_body
    R_root = quat_to_mat(qpos[:, 3:7])

    if spec.fk_fast:
        q_b = qpos[:, spec.fk_b_qpos] * spec.fk_b_has_hinge.to(dt)
        axis = spec.fk_b_axis.to(dt)
        jp = spec.fk_b_jpos.to(dt)[None] if fk_b_jpos is None else fk_b_jpos.to(dt)
        brot = spec.body_rot.to(dt)[None] if body_rot is None else body_rot.to(dt)
        bpos = spec.body_pos.to(dt)[None] if body_pos is None else body_pos.to(dt)
        Rj = axis_angle_to_mat(axis[None].expand(W, -1, -1), q_b)
        R_loc = mm3(brot, Rj)
        p_loc = bpos + mv3(brot, jp) - mv3(R_loc, jp)
        eye = torch.eye(3, device=dev, dtype=dt).expand(W, 1, 3, 3)
        z3 = torch.zeros(W, 1, 3, device=dev, dtype=dt)
        if rb == 1:
            R = torch.cat([eye, R_root[:, None], R_loc[:, 2:]], 1)
            P = torch.cat([z3, qpos[:, None, :3], p_loc[:, 2:]], 1)
        else:
            R = torch.cat([eye, R_loc[:, 1:rb], R_root[:, None], R_loc[:, rb + 1:]], 1)
            P = torch.cat([z3, p_loc[:, 1:rb], qpos[:, None, :3], p_loc[:, rb + 1:]], 1)
        for a in spec.fk_jumps:
            Ra, Pa = R[:, a], P[:, a]
            P = Pa + mv3(Ra, P)
            R = mm3(Ra, R)
        if qvel is None:
            return P, R, None, None
        qd_b = qvel[:, spec.fk_b_dof] * spec.fk_b_has_hinge.to(dt)
        c = mv3(R, axis[None].expand(W, -1, -1)) * qd_b[..., None]
        anchor = P + mv3(R, jp)
        A = spec.fk_anc.to(dt)
        S1 = _anc_sum(A, c)
        S2 = _anc_sum(A, torch.linalg.cross(c, anchor, dim=-1))
        w_root = mv3(R_root, qvel[:, 3:6])
        v_root = qvel[:, :3]
        has_r = spec.fk_below_root.to(dt)[None, :, None]
        ang = w_root[:, None] * has_r + S1
        vel = ((v_root[:, None] + torch.linalg.cross(w_root[:, None].expand_as(P), P - qpos[:, None, :3], dim=-1)) * has_r
               + torch.linalg.cross(S1, P, dim=-1) - S2)
        return P, R, vel, ang

    xpos = [None] * spec.nbody
    xmat = [None] * spec.nbody
    vel = [None] * spec.nbody if qvel is not None else None
    ang = [None] * spec.nbody if qvel is not None else None

    xpos[0] = torch.zeros(W, 3, device=dev, dtype=dt)
    xmat[0] = torch.eye(3, device=dev, dtype=dt).expand(W, 3, 3)
    if qvel is not None:
        vel[0] = torch.zeros(W, 3, device=dev, dtype=dt)
        ang[0] = torch.zeros(W, 3, device=dev, dtype=dt)

    xpos[rb] = qpos[:, :3]
    xmat[rb] = R_root
    if qvel is not None:
        vel[rb] = qvel[:, :3]
        ang[rb] = mv3(R_root, qvel[:, 3:6])

    for lv in spec.levels:
        for b in lv:
            p = int(spec.parent[b])
            Rp, pp = xmat[p], xpos[p]
            R = mm3(Rp, spec.body_rot[b][None].expand(W, 3, 3))
            pos = pp + mv3(Rp, spec.body_pos[b][None].expand(W, 3))
            if qvel is not None:
                vp = vel[p] + torch.linalg.cross(ang[p], pos - pp, dim=-1)
                wp = ang[p]
            j0, jn = int(spec.body_jnt_start[b]), int(spec.body_jnt_num[b])
            for k in range(jn):
                j = j0 + k
                if int(spec.jnt_type[j]) != int(mj.mjtJoint.mjJNT_HINGE):
                    continue
                qa = int(spec.jnt_qposadr[j])
                anchor_w = pos + mv3(R, spec.jnt_pos[j][None].expand(W, 3))
                axis_l = spec.jnt_axis[j][None].expand(W, 3)
                Rj = axis_angle_to_mat(axis_l, qpos[:, qa])
                if qvel is not None:
                    da = int(spec.jnt_dofadr[j])
                    w_j = mv3(R, axis_l) * qvel[:, da:da + 1]
                    wp = wp + w_j
                R = mm3(R, Rj)
                pos = anchor_w - mv3(R, spec.jnt_pos[j][None].expand(W, 3))
                if qvel is not None:
                    vp = vp + torch.linalg.cross(w_j, pos - anchor_w, dim=-1)
            xmat[b], xpos[b] = R, pos
            if qvel is not None:
                vel[b], ang[b] = vp, wp

    xpos_t = torch.stack(xpos, 1)
    xmat_t = torch.stack(xmat, 1)
    vel_t = torch.stack(vel, 1) if qvel is not None else None
    ang_t = torch.stack(ang, 1) if qvel is not None else None
    return xpos_t, xmat_t, vel_t, ang_t


def _scales_for(spec: KinTreeSpec, leg_length: torch.Tensor | float | None = None):
    if leg_length is None:
        return spec.leg_length, spec.V, spec.T
    if isinstance(leg_length, (int, float)):
        L = float(leg_length)
        return L, float(np.sqrt(G * L)), float(np.sqrt(L / G))
    L = leg_length.reshape(-1, 1)
    return L, torch.sqrt(G * L), torch.sqrt(L / G)


def kt_limb_gravity_offset(spec: KinTreeSpec, xpos: torch.Tensor, xmat: torch.Tensor,
                           kp0: torch.Tensor | None = None,
                           body_mass: torch.Tensor | None = None,
                           body_ipos: torch.Tensor | None = None,
                           act_jnt_pos: torch.Tensor | None = None,
                           joint_mask: torch.Tensor | None = None,
                           kp: torch.Tensor | None = None) -> torch.Tensor:
    """[W, n_act] PD-target offset (rad) holding non-load-bearing limbs (arms, neck, head) against gravity.

    Divides each joint's exact subtree static gravity torque by its active servo stiffness ``kp``
    (falling back to ``kp0`` / ``spec.kp0`` when omitted) so impedance stiffness modulation never
    under- or over-compensates limb gravity; zero on load-bearing legs/spine and locked joints.
    """
    m = spec.body_mass[None].expand(xpos.shape[0], -1) if body_mass is None else body_mass
    ipos = spec.body_ipos[None] if body_ipos is None else body_ipos
    com = xpos + mv3(xmat, ipos)  # [W, nbody, 3]
    mc = m[..., None] * com
    S = spec.act_subtree  # [nbody, n_act]
    mc_sub = torch.einsum("bj,nbk->njk", S, mc)  # [W, n_act, 3]
    m_sub = m @ S  # [W, n_act]
    jb = spec.act_body
    jpos = spec.act_jnt_pos[None] if act_jnt_pos is None else act_jnt_pos
    p = xpos[:, jb] + mv3(xmat[:, jb], jpos)  # [W, n_act, 3]
    a = mv3(xmat[:, jb], spec.act_jnt_axis[None].expand_as(p))  # [W, n_act, 3]
    r = mc_sub - m_sub[..., None] * p
    g_vec = xpos.new_tensor([0.0, 0.0, -G]).expand_as(r)
    tau_g = (a * torch.linalg.cross(r, g_vec, dim=-1)).sum(-1)
    mask = spec.limb_gravity_mask[None]
    if joint_mask is not None:
        mask = mask * joint_mask.to(tau_g.dtype)
    kp_eff = kp if kp is not None else (spec.kp0[None] if kp0 is None else kp0)
    return (-tau_g * mask) / kp_eff.clamp_min(1e-3)


def kt_com_velocity(
    spec: KinTreeSpec,
    xmat: torch.Tensor,
    vel: torch.Tensor,
    ang: torch.Tensor,
    body_mass: torch.Tensor | None = None,
    body_ipos: torch.Tensor | None = None,
) -> torch.Tensor:
    """[W, 3] whole-body centre-of-mass velocity in world coordinates: sum m_b (v_b + w_b x R_b c_b) / M.

    Uses per-variant ``body_mass`` and ``body_ipos`` when provided (exact under Buckingham-Pi mass/CoM jitter)
    and masks out non-root bodies via ``spec.fk_below_root``.
    """
    m = spec.body_mass[None].expand(xmat.shape[0], -1) if body_mass is None else body_mass
    m = m * spec.fk_below_root[None]
    ipos = spec.body_ipos[None].expand(xmat.shape[0], -1, -1) if body_ipos is None else body_ipos
    c = mv3(xmat, ipos)
    v = vel + torch.cross(ang, c, dim=-1)
    return (m[..., None] * v).sum(1) / m.sum(1, keepdim=True).clamp_min(1e-6)


def kt_root_features(spec: KinTreeSpec, qpos: torch.Tensor, qvel: torch.Tensor,
                     leg_length: torch.Tensor | None = None,
                     foot_boxes: torch.Tensor | None = None) -> torch.Tensor:
    """[W, 23] normalized root proprioception + L/R foot contact boxes (13 + 10)."""
    R = quat_to_mat(qpos[:, 3:7])
    RhT = heading_rot(R).transpose(-1, -2)
    L, V, T = _scales_for(spec, leg_length)
    root = torch.cat([
        qpos[:, 2:3] / L,
        rot6(mm3(RhT, R)),
        mv3(RhT, qvel[:, :3]) / V,
        qvel[:, 3:6] * T,
    ], 1)
    fb = spec.foot_boxes[None].expand(qpos.shape[0], -1) if foot_boxes is None else foot_boxes
    return torch.cat([root, fb], 1)


def kt_joint_features(spec: KinTreeSpec, qpos: torch.Tensor, qvel: torch.Tensor,
                      xpos: torch.Tensor | None = None, vel: torch.Tensor | None = None,
                      imp_state: torch.Tensor | None = None,
                      leg_length: torch.Tensor | None = None) -> torch.Tensor:
    """[W, n_act, 10] normalized per-hinge dynamic state: (q, qd*T, body_rel/L [3], body_vel/V [3], imp [2])."""
    if xpos is None or vel is None:
        xpos, _, vel, _ = kintree_fk(spec, qpos, qvel)
    W = qpos.shape[0]
    R = quat_to_mat(qpos[:, 3:7])
    RhT = heading_rot(R).transpose(-1, -2)[:, None]
    L, V, T = _scales_for(spec, leg_length)
    L3 = L[..., None] if isinstance(L, torch.Tensor) else L
    V3 = V[..., None] if isinstance(V, torch.Tensor) else V
    q = qpos[:, spec.act_qpos_idx]  # [W, n_act]
    qd = qvel[:, spec.act_dof_idx] * T  # [W, n_act]
    rel = mv3(RhT, xpos[:, spec.act_body] - qpos[:, None, :3]) / L3  # [W, n_act, 3]
    bvel = mv3(RhT, vel[:, spec.act_body]) / V3  # [W, n_act, 3]
    if imp_state is None:
        imp_state = torch.zeros(W, spec.n_act, 2, device=qpos.device, dtype=qpos.dtype)
    return torch.cat([q[..., None], qd[..., None], rel, bvel, imp_state], -1)


def kt_goal_tokens(spec: KinTreeSpec, qpos: torch.Tensor, ref_qpos: torch.Tensor, ref_qvel: torch.Tensor,
                   leg_length: torch.Tensor | None = None):
    """Build morphology-agnostic future goal tensors for root and each actuated joint.

    Args:
        qpos: [W, nq] current state
        ref_qpos: [W, K, nq], ref_qvel: [W, K, nv]
    Returns:
        root_goal: [W, K, 12] (rel pos/L, rot6, rel vel/V)
        joint_goal: [W, n_act, K, 2] (q_ref - q_cur, qd_ref * T)
    """
    R = quat_to_mat(qpos[:, 3:7])
    RhT = heading_rot(R).transpose(-1, -2)[:, None]
    Rr = quat_to_mat(ref_qpos[..., 3:7])
    L, V, T = _scales_for(spec, leg_length)
    L3 = L[..., None] if isinstance(L, torch.Tensor) else L
    V3 = V[..., None] if isinstance(V, torch.Tensor) else V
    T3 = T[..., None] if isinstance(T, torch.Tensor) else T
    pos = mv3(RhT, ref_qpos[..., :3] - qpos[:, None, :3]) / L3
    rot = rot6(mm3(RhT, Rr))
    vel = mv3(RhT, ref_qvel[..., :3]) / V3
    root_goal = torch.cat([pos, rot, vel], -1)  # [W, K, 12]

    q_cur = qpos[:, spec.act_qpos_idx][:, None, :]  # [W, 1, n_act]
    dq = (ref_qpos[..., spec.act_qpos_idx] - q_cur).transpose(1, 2)  # [W, n_act, K]
    qd = (ref_qvel[..., spec.act_dof_idx] * T3).transpose(1, 2)  # [W, n_act, K]
    joint_goal = torch.stack([dq, qd], -1)  # [W, n_act, K, 2]
    return root_goal, joint_goal


def kt_policy_tokens(
    spec: KinTreeSpec,
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    ref_qpos: torch.Tensor,
    ref_qvel: torch.Tensor,
    imp_state: torch.Tensor | None = None,
    xpos: torch.Tensor | None = None,
    xmat: torch.Tensor | None = None,
    vel: torch.Tensor | None = None,
    angvel: torch.Tensor | None = None,
    leg_length: torch.Tensor | None = None,
    foot_boxes: torch.Tensor | None = None,
):
    """Build pelvis-canonical (root_feat, joint_feat, root_goal, joint_goal) for ``KinTreePolicy``.

    When ``spec.pelvis_body == spec.root_body`` (all humans, all training robots, and standard
    pelvis-rooted robots), executes the exact existing fast path (0.0 diff). When an unseen robot
    mounts its freejoint on an upper-body body (e.g. Booster T1 Trunk -> Waist pelvis), computes
    pelvis-frame proprioception, joint kinematics, and reference goals via FK with zero XML edits.
    """
    if spec.pelvis_body == spec.root_body:
        rf = kt_root_features(spec, qpos, qvel, leg_length=leg_length, foot_boxes=foot_boxes)
        jf = kt_joint_features(spec, qpos, qvel, xpos=xpos, vel=vel, imp_state=imp_state, leg_length=leg_length)
        rg, jg = kt_goal_tokens(spec, qpos, ref_qpos, ref_qvel, leg_length=leg_length)
        return rf, jf, rg, jg

    if xpos is None or xmat is None or vel is None or angvel is None:
        xpos, xmat, vel, angvel = kintree_fk(spec, qpos, qvel)
    W = qpos.shape[0]
    pb = spec.pelvis_body
    p_pel = xpos[:, pb]  # [W, 3]
    R_pel = xmat[:, pb]  # [W, 3, 3]
    v_pel = vel[:, pb]  # [W, 3]
    w_pel_local = mv3(R_pel.transpose(-1, -2), angvel[:, pb])  # [W, 3]
    RhT = heading_rot(R_pel).transpose(-1, -2)  # [W, 3, 3]

    L_eff = spec.pol_leg_length if leg_length is None else leg_length
    L, V, T = _scales_for(spec, L_eff)
    L3 = L[..., None] if isinstance(L, torch.Tensor) else L
    V3 = V[..., None] if isinstance(V, torch.Tensor) else V
    T3 = T[..., None] if isinstance(T, torch.Tensor) else T

    root = torch.cat([
        p_pel[:, 2:3] / L,
        rot6(mm3(RhT, R_pel)),
        mv3(RhT, v_pel) / V,
        w_pel_local * T,
    ], 1)
    fb = spec.pol_foot_boxes[None].expand(W, -1) if foot_boxes is None else foot_boxes
    rf = torch.cat([root, fb], 1)

    q = qpos[:, spec.act_qpos_idx]
    qd = qvel[:, spec.act_dof_idx] * T
    rel = mv3(RhT[:, None], xpos[:, spec.pol_act_body] - p_pel[:, None, :]) / L3
    bvel = mv3(RhT[:, None], vel[:, spec.pol_act_body]) / V3
    if imp_state is None:
        imp_state = torch.zeros(W, spec.n_act, 2, device=qpos.device, dtype=qpos.dtype)
    jf = torch.cat([q[..., None], qd[..., None], rel, bvel, imp_state], -1)

    K = ref_qpos.shape[1]
    r_xpos, r_xmat, r_vel, _ = kintree_fk(
        spec, ref_qpos.reshape(W * K, -1), ref_qvel.reshape(W * K, -1)
    )
    p_ref = r_xpos[:, pb].reshape(W, K, 3)
    R_ref = r_xmat[:, pb].reshape(W, K, 3, 3)
    v_ref = r_vel[:, pb].reshape(W, K, 3)
    pos_g = mv3(RhT[:, None], p_ref - p_pel[:, None, :]) / L3
    rot_g = rot6(mm3(RhT[:, None], R_ref))
    vel_g = mv3(RhT[:, None], v_ref) / V3
    rg = torch.cat([pos_g, rot_g, vel_g], -1)

    q_cur = q[:, None, :]
    dq = (ref_qpos[..., spec.act_qpos_idx] - q_cur).transpose(1, 2)
    qd_g = (ref_qvel[..., spec.act_dof_idx] * T3).transpose(1, 2)
    jg = torch.stack([dq, qd_g], -1)
    return rf, jf, rg, jg


def kt_pd_features(spec: KinTreeSpec, qpos: torch.Tensor, qvel: torch.Tensor,
                   ctrl: torch.Tensor, ctrl_prev: torch.Tensor,
                   kp: torch.Tensor | None = None, kd: torch.Tensor | None = None,
                   kp0_ref: torch.Tensor | None = None, tau_max: torch.Tensor | None = None) -> torch.Tensor:
    """[W, n_act, 6] per-hinge dimensionless PD ramp errors & servo torques (spring, damp, clipped net) / tau_max."""
    q = qpos[:, spec.act_qpos_idx]
    qd = qvel[:, spec.act_dof_idx]
    kp_base = spec.kp0[None] if kp0_ref is None else kp0_ref
    kp_t = kp_base.expand_as(q) if kp is None else kp
    kd_t = spec.kd0[None].expand_as(q) if kd is None else kd
    tmax = spec.tau_max[None] if tau_max is None else tau_max
    err1, err0 = ctrl - q, ctrl_prev - q
    tau_s = (kp_t * 0.5 * (err1 + err0)) / tmax
    tau_d = (-kd_t * qd) / tmax
    tau_net = (tau_s + tau_d).clamp(-1.0, 1.0)
    return torch.stack([err1, err0, tau_s, tau_d, tau_net, (kp_t / kp_base.clamp_min(1e-3)).clamp_min(1e-3).log()], -1)


def kt_pd_ramp_features(spec: KinTreeSpec, qpos: torch.Tensor, qvel: torch.Tensor,
                        ctrl: torch.Tensor, ctrl_prev: torch.Tensor,
                        kp0: torch.Tensor, kd0: torch.Tensor, kp1: torch.Tensor, kd1: torch.Tensor,
                        tau_max: torch.Tensor | None = None) -> torch.Tensor:
    """[W, n_act, 8] per-hinge PD ramp features at BOTH start (ctrl_prev, kp0, kd0) and end (ctrl, kp1, kd1)
    of the 32-substep ramp: (err0, err1, tau_s0, tau_d0, tau_net0, tau_s1, tau_d1, tau_net1) / tau_max.
    Matches clipped PD features without duplicating log(kp) inside a standardized block."""
    q = qpos[:, spec.act_qpos_idx]
    qd = qvel[:, spec.act_dof_idx]
    tmax = (spec.tau_max[None] if tau_max is None else tau_max).clamp_min(1e-3)
    err0, err1 = ctrl_prev - q, ctrl - q
    ts0, td0 = (kp0 * err0) / tmax, (-kd0 * qd) / tmax
    tn0 = (ts0 + td0).clamp(-1.0, 1.0)
    ts1, td1 = (kp1 * err1) / tmax, (-kd1 * qd) / tmax
    tn1 = (ts1 + td1).clamp(-1.0, 1.0)
    return torch.stack([err0, err1, ts0, td0, tn0, ts1, td1, tn1], -1)


def kt_delta(spec: KinTreeSpec, qpos: torch.Tensor, qvel: torch.Tensor,
             qpos1: torch.Tensor, qvel1: torch.Tensor, semi_implicit: bool = True,
             leg_length: torch.Tensor | None = None):
    """Variable-DoF normalized state delta: (root_d [W, 12], joint_d [W, n_act, 2]).
    With semi_implicit=True, position terms are residuals on top of exact 32-substep semi-implicit Euler (33/64)."""
    R, R1 = quat_to_mat(qpos[:, 3:7]), quat_to_mat(qpos1[:, 3:7])
    RhT = heading_rot(R).transpose(-1, -2)
    L, V, T = _scales_for(spec, leg_length)
    dvel = mv3(RhT, qvel1[:, :3] - qvel[:, :3]) / V
    dang = (qvel1[:, 3:6] - qvel[:, 3:6]) * T
    q0, q1 = qpos[:, spec.act_qpos_idx], qpos1[:, spec.act_qpos_idx]
    v0, v1 = qvel[:, spec.act_dof_idx], qvel1[:, spec.act_dof_idx]
    dqd = (v1 - v0) * T
    if not semi_implicit:
        dpos = mv3(RhT, qpos1[:, :3] - qpos[:, :3]) / L
        drot = so3_log(mm3(R.transpose(-1, -2), R1))
        dq = q1 - q0
    else:
        c = SUBSTEP_COEFF
        v_eff = qvel[:, :3] + c * (qvel1[:, :3] - qvel[:, :3])
        w_eff = qvel[:, 3:6] + c * (qvel1[:, 3:6] - qvel[:, 3:6])
        qd_eff = v0 + c * (v1 - v0)
        dpos = mv3(RhT, qpos1[:, :3] - qpos[:, :3] - DT * v_eff) / L
        R_kin = mm3(R, so3_exp(DT * w_eff))
        drot = so3_log(mm3(R_kin.transpose(-1, -2), R1))
        dq = q1 - q0 - DT * qd_eff
    root_d = torch.cat([dpos, drot, dvel, dang], 1)  # [W, 12]
    joint_d = torch.stack([dq, dqd], -1)  # [W, n_act, 2]
    return root_d, joint_d


def kt_integrate(spec: KinTreeSpec, qpos: torch.Tensor, qvel: torch.Tensor,
                 root_d: torch.Tensor, joint_d: torch.Tensor, semi_implicit: bool = True,
                 leg_length: torch.Tensor | None = None):
    """Inverse of kt_delta: integrate (root_d [W, 12], joint_d [W, n_act, 2]) onto (qpos, qvel)."""
    R = quat_to_mat(qpos[:, 3:7])
    Rh = heading_rot(R)
    L, V, T = _scales_for(spec, leg_length)
    vel = qvel[:, :3] + mv3(Rh, root_d[:, 6:9] * V)
    ang = qvel[:, 3:6] + root_d[:, 9:12] / T
    qd_act = qvel[:, spec.act_dof_idx] + joint_d[..., 1] / T
    if not semi_implicit:
        pos = qpos[:, :3] + mv3(Rh, root_d[:, 0:3] * L)
        R1 = mm3(R, so3_exp(root_d[:, 3:6]))
        q_act = qpos[:, spec.act_qpos_idx] + joint_d[..., 0]
    else:
        c = SUBSTEP_COEFF
        v_eff = qvel[:, :3] + c * (vel - qvel[:, :3])
        w_eff = qvel[:, 3:6] + c * (ang - qvel[:, 3:6])
        qd_eff = qvel[:, spec.act_dof_idx] + c * (qd_act - qvel[:, spec.act_dof_idx])
        pos = qpos[:, :3] + DT * v_eff + mv3(Rh, root_d[:, 0:3] * L)
        R1 = mm3(mm3(R, so3_exp(DT * w_eff)), so3_exp(root_d[:, 3:6]))
        q_act = qpos[:, spec.act_qpos_idx] + DT * qd_eff + joint_d[..., 0]
    qpos1 = qpos.clone()
    qpos1[:, :3] = pos
    qpos1[:, 3:7] = mat_to_quat(R1)
    qpos1[:, spec.act_qpos_idx] = q_act
    qvel1 = qvel.clone()
    qvel1[:, :3] = vel
    qvel1[:, 3:6] = ang
    qvel1[:, spec.act_dof_idx] = qd_act
    return qpos1, qvel1
