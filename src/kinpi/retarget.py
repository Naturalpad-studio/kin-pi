"""Universal GMR + OmniRetarget Froude-time kinematic retargeter for ANY floating-base humanoid.

Combines key principles from GMR (arXiv:2510.02252, ICRA 2026) and OmniRetarget (arXiv:2509.26633)
with zero per-robot hand-coded joint-mapping tables:
  1. Scales clip time by Froude ratio sqrt(L_robot / L_human) and root translation by L_robot / L_human.
  2. Automatically extracts semantic chains (pelvis, chest, head, thighs, shins, feet, shoulders, elbows,
     hands — including virtual distal forearm tips on 4-DoF arms like Unitree H1 and Booster T1, and
     inverted-root topologies like Booster T1 where root=Trunk and Waist=pelvis).
  3. Computes exact rest-pose SO(3) orientation alignment ``R_delta = h_R0.T @ r_R0`` for pelvis, chest,
     head, thighs, shins, and feet (handling arbitrary body frame conventions such as OpenSim/SkeletonTorque)
     and T-pose-invariant per-segment arm bone-length vectors + pelvis-relative non-uniform leg scaling.
  4. Runs a fast two-stage sequential frame-by-frame analytic-Jacobian Levenberg-Marquardt solver directly
     on MuJoCo (``mj_jacBody`` / ``mj_jac`` / ``mj_collision``):
       - Stage 1: full SO(3) trunk/limb orientation matching + pelvis-relative foot placement + decoupled
         arm IK (zeroing root/waist Jacobian columns so arm swings never twist the torso).
       - Stage 2: stance floor-contact placement, world-XY anti-skate pinning, and OmniRetarget
         self-collision repulsion (both MuJoCo ``d.contact`` and visual-geom arm-vs-body clearance).
     Warm-starting frame ``t`` from ``t - 1`` with bent-limb frame-0 seeding prevents straight-knee squat
     singularities and Euler branch flips.
  5. Audits every retargeted clip with 6 biomechanical quality metrics (chest 3D/pitch/yaw error, knee
     flexion MAE & correlation, upper-arm & elbow flexion error, stance foot skate & height, peak joint
     speed, and self-collision depth/share) and returns ``quality_pass`` + ``fail_reasons``.
"""

from __future__ import annotations

import math
import re

import mujoco as mj
import numpy as np
import torch

from kinpi.kinematics import quat_to_mat
from kinpi.kintree import DT, KinTreeSpec, floor_collidable_geoms, kintree_fk
from kinpi.state import so3_log


# ---------------------------------------------------------------------------
# Pure-NumPy SO(3) utilities (fast per-frame inner loop)
# ---------------------------------------------------------------------------

def _so3_log_np(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3) rotation vector [3] (float64)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    cos_a = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(cos_a)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if theta < 1e-6:
        return 0.5 * v
    sin_t = math.sin(theta)
    if abs(sin_t) < 1e-6:
        # Near pi: extract unit axis from diagonal of (R + I) / 2
        diag = np.maximum(0.0, 0.5 * (np.diag(R) + 1.0))
        k = int(np.argmax(diag))
        axis = np.zeros(3, dtype=np.float64)
        axis[k] = math.sqrt(max(diag[k], 1e-12))
        for j in range(3):
            if j != k:
                axis[j] = 0.5 * (R[k, j] + R[j, k]) / max(2.0 * axis[k], 1e-12)
        n = float(np.linalg.norm(axis))
        return (theta / max(n, 1e-12)) * axis
    return (0.5 * theta / sin_t) * v


def _mat_to_quat_np(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
    q = np.zeros(4, dtype=np.float64)
    mj.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).ravel())
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _rot_pitch_yaw_np(R: np.ndarray) -> tuple[float, float]:
    """Extract intrinsic ZYX yaw and pitch (rad) of a neutral-aligned world rotation matrix."""
    # Forward axis x_w = R[:, 0]: yaw = atan2(x_w[1], x_w[0]), pitch = atan2(-x_w[2], hypot(x_w[0], x_w[1]))
    # Note: +pitch tilts torso forward (top +Z toward +X, forward +X toward -Z), matching right-hand rule around +Y.
    xf = R[:, 0]
    yaw = math.atan2(float(xf[1]), float(xf[0]))
    pitch = math.atan2(-float(xf[2]), math.hypot(float(xf[0]), float(xf[1])))
    return pitch, yaw


def _wrap_angle(a: np.ndarray | float) -> np.ndarray | float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ---------------------------------------------------------------------------
# Foot sole support geometry
# ---------------------------------------------------------------------------

def _foot_sole_support_np(
    spec: KinTreeSpec,
    model: mj.MjModel | None,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Extract local sole support elements ``(pts [K, 3], rads [K])`` in each foot's body frame (float64)."""
    if model is not None:
        d = mj.MjData(model)
        mj.mj_resetData(model, d)
        mj.mj_forward(model, d)
        floor_geoms = floor_collidable_geoms(model)
        k_dir = 48
        idx = np.arange(k_dir, dtype=np.float64) + 0.5
        phi = np.arccos(1.0 - 2.0 * idx / k_dir)
        theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
        fib_dirs = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], 1)

        out = []
        for fb in (spec.foot_l, spec.foot_r):
            R_f = d.xmat[fb].reshape(3, 3)
            p_f = d.xpos[fb]
            bset = set()
            for b in range(1, model.nbody):
                cur = b
                while cur > 0:
                    if cur == fb:
                        bset.add(b)
                        break
                    cur = int(model.body_parentid[cur])
            gs = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bset and g in floor_geoms]
            if not gs:
                gs = [
                    g for g in range(model.ngeom)
                    if int(model.geom_bodyid[g]) in bset
                    and (model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0)
                ]
            if not gs:
                gs = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bset]
            pts_list: list[np.ndarray] = []
            rad_list: list[float] = []
            for g in gs:
                gt = int(model.geom_type[g])
                sz = model.geom_size[g].astype(np.float64)
                pg = d.geom_xpos[g]
                Rg = d.geom_xmat[g].reshape(3, 3)
                c_loc = R_f.T @ (pg - p_f)
                R_loc = R_f.T @ Rg
                if gt == int(mj.mjtGeom.mjGEOM_SPHERE):
                    pts_list.append(c_loc)
                    rad_list.append(float(sz[0]))
                elif gt == int(mj.mjtGeom.mjGEOM_CAPSULE):
                    ax = R_loc[:, 2] * sz[1]
                    pts_list.append(c_loc + ax)
                    rad_list.append(float(sz[0]))
                    pts_list.append(c_loc - ax)
                    rad_list.append(float(sz[0]))
                elif gt == int(mj.mjtGeom.mjGEOM_BOX):
                    for sx in (-1.0, 1.0):
                        for sy in (-1.0, 1.0):
                            for sz_s in (-1.0, 1.0):
                                pts_list.append(c_loc + R_loc @ (np.array([sx, sy, sz_s]) * sz))
                                rad_list.append(0.0)
                elif gt == int(mj.mjtGeom.mjGEOM_CYLINDER):
                    angs = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
                    for s_end in (-1.0, 1.0):
                        base = c_loc + R_loc[:, 2] * (s_end * sz[1])
                        for a in angs:
                            pts_list.append(base + (math.cos(a) * R_loc[:, 0] + math.sin(a) * R_loc[:, 1]) * sz[0])
                            rad_list.append(0.0)
                elif gt == int(mj.mjtGeom.mjGEOM_MESH) and int(model.geom_dataid[g]) >= 0:
                    mid = int(model.geom_dataid[g])
                    v0, nv = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
                    verts = c_loc[None, :] + model.mesh_vert[v0:v0 + nv].astype(np.float64) @ R_loc.T
                    sel = np.unique(np.argmax(verts @ fib_dirs.T, axis=0))
                    for v in verts[sel]:
                        pts_list.append(v)
                        rad_list.append(0.0)
                else:
                    pts_list.append(c_loc)
                    rad_list.append(max(float(model.geom_rbound[g]), 0.01))
            if not pts_list:
                pts_list.append(np.zeros(3, dtype=np.float64))
                rad_list.append(0.0)
            out.append((np.asarray(pts_list, dtype=np.float64), np.asarray(rad_list, dtype=np.float64)))
        return out[0], out[1]

    # Fallback without MjModel: 4 sole corners from spec.foot_boxes
    with torch.no_grad():
        _, R0, _, _ = kintree_fk(spec, spec.qpos0[None])
        R_root0 = R0[0, spec.root_body].cpu().numpy().astype(np.float64)
        fb_np = spec.foot_boxes.detach().cpu().numpy().astype(np.float64) * float(spec.leg_length)
        out = []
        for s, fb in enumerate((spec.foot_l, spec.foot_r)):
            R_f0 = R0[0, fb].cpu().numpy().astype(np.float64)
            R_r2f = R_f0.T @ R_root0
            x0, x1, y0, y1, z0 = fb_np[5 * s:5 * (s + 1)]
            corners = np.array([
                [x0, y0, z0], [x0, y1, z0], [x1, y0, z0], [x1, y1, z0],
            ], dtype=np.float64) @ R_r2f.T
            out.append((corners, np.zeros(4, dtype=np.float64)))
        return out[0], out[1]


def _foot_sole_support(
    spec: KinTreeSpec,
    model: mj.MjModel | None,
    device: torch.device,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    (pl, rl), (pr, rr) = _foot_sole_support_np(spec, model)
    return (
        (torch.tensor(pl, dtype=torch.float32, device=device), torch.tensor(rl, dtype=torch.float32, device=device)),
        (torch.tensor(pr, dtype=torch.float32, device=device), torch.tensor(rr, dtype=torch.float32, device=device)),
    )


# ---------------------------------------------------------------------------
# Automatic semantic landmark & chain detection (zero per-robot tables)
# ---------------------------------------------------------------------------

def detect_landmarks(spec: KinTreeSpec) -> dict[str, int]:
    """Automatically identify key semantic body IDs on ANY humanoid MJCF from its tree & neutral pose."""
    q0 = spec.qpos0[None]
    xpos, _, _, _ = kintree_fk(spec, q0)
    p = xpos[0].cpu().numpy()
    root_p = p[spec.root_body]
    L = spec.leg_length
    names = spec.body_names

    children: dict[int, list[int]] = {b: [] for b in range(spec.nbody)}
    for b in range(1, spec.nbody):
        children[int(spec.parent[b])].append(b)

    def ancestors(b: int) -> list[int]:
        out, cur = [], b
        while cur > spec.root_body:
            out.append(cur)
            cur = int(spec.parent[cur])
        return out

    lm: dict[str, int] = {"root": spec.root_body, "left_foot": spec.foot_l, "right_foot": spec.foot_r}

    for side, fb in (("left", spec.foot_l), ("right", spec.foot_r)):
        chain = ancestors(fb)
        if len(chain) >= 2:
            target_z = root_p[2] - 0.50 * L
            named = [b for b in chain if any(k in names[b].lower() for k in ("knee", "shin", "shank", "kfe", "calf"))]
            lm[f"{side}_knee"] = named[0] if named else min(chain[1:], key=lambda b: abs(p[b, 2] - target_z))

    def is_root_descendant(b: int) -> bool:
        cur = b
        while cur > 0:
            if cur == spec.root_body:
                return True
            cur = int(spec.parent[cur])
        return False

    def descendants(root_b: int) -> set[int]:
        out, stack = {root_b}, [root_b]
        while stack:
            cur = stack.pop()
            for ch in children[cur]:
                if ch not in out:
                    out.add(ch)
                    stack.append(ch)
        return out

    _SENSOR_KEYS = ("camera", "lidar", "imu", "oak", "frame", "sensor", "optical", "depth", "world_link")
    leg_set = (
        set(ancestors(spec.foot_l))
        | set(ancestors(spec.foot_r))
        | descendants(spec.foot_l)
        | descendants(spec.foot_r)
        | {0, spec.root_body}
    )
    upper = [
        b for b in range(1, spec.nbody)
        if b not in leg_set and is_root_descendant(b)
        and not any(k in names[b].lower() for k in _SENSOR_KEYS)
    ]
    if upper:
        _DISTAL_SKIP = ("finger", "thumb", "palm", "gripper", "tip", "head", "neck")
        _ELBOW_RE = re.compile(r"(?:elbow|forearm|lower_arm|larm|ulna|(?:^|_)el(?:_|$))")
        arm_ancestors: dict[str, set[int]] = {}
        for side, sign in (("left", 1.0), ("right", -1.0)):
            side_b = [
                b for b in upper
                if sign * (p[b, 1] - root_p[1]) > 0.10 * L
                and not any(k in names[b].lower() for k in _DISTAL_SKIP)
            ]
            if not side_b:
                continue
            distal = max(side_b, key=lambda b: (len(ancestors(b)), float(np.linalg.norm(p[b] - root_p))))
            arm_ancestors[side] = set(ancestors(distal))
            arm_chain = [b for b in ancestors(distal) if b in side_b and b != distal]
            named_el = [b for b in arm_chain if _ELBOW_RE.search(names[b].lower())]
            if _ELBOW_RE.search(names[distal].lower()) and not named_el:
                lm[f"{side}_elbow"] = distal
            else:
                lm[f"{side}_hand"] = distal
                if arm_chain:
                    if named_el:
                        # Prefer the most proximal elbow-named ancestor (e.g. elbow_pitch before elbow_yaw)
                        lm[f"{side}_elbow"] = named_el[-1]
                    else:
                        mid_pt = 0.5 * (p[arm_chain[-1]] + p[distal])
                        lm[f"{side}_elbow"] = min(arm_chain, key=lambda b: float(np.linalg.norm(p[b] - mid_pt)))

        central = [b for b in upper if abs(p[b, 1] - root_p[1]) < 0.08 * L]
        both_arm_anc = (
            arm_ancestors["left"] & arm_ancestors["right"]
            if ("left" in arm_ancestors and "right" in arm_ancestors) else set()
        )
        _TORSO_SKIP = ("head", "neck", "shoulder", "clavicle", "arm")
        torso_cand = [
            b for b in central
            if not any(k in names[b].lower() for k in _TORSO_SKIP)
            and (b in both_arm_anc or any(k in names[b].lower() for k in ("chest", "torso", "spine", "waist")))
        ]
        if torso_cand:
            lm["chest"] = max(torso_cand, key=lambda b: (round(float(p[b, 2]), 4), len(ancestors(b))))

        head_cand = [b for b in central if any(k in names[b].lower() for k in ("head",))]
        if not head_cand:
            head_cand = [
                b for b in central
                if b not in torso_cand and b not in both_arm_anc
                and not any(k in names[b].lower() for k in ("shoulder", "clavicle", "arm", "neck"))
                and p[b, 2] > root_p[2] + 0.25 * L
            ]
        if head_cand:
            lm["head"] = max(head_cand, key=lambda b: (round(float(p[b, 2]), 4), len(ancestors(b))))
    return lm


def _body_distal_geom_tip(model: mj.MjModel | None, d0: mj.MjData | None, body_id: int,
                          fallback_dir: np.ndarray, fallback_len: float) -> np.ndarray:
    """Return a local-frame point at ~85% of the farthest geom extent on ``body_id`` (for 4-DoF forearm tips)."""
    if model is not None and d0 is not None:
        R = d0.xmat[body_id].reshape(3, 3)
        p = d0.xpos[body_id]
        pts: list[np.ndarray] = []
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) != body_id:
                continue
            gt = int(model.geom_type[g])
            sz = model.geom_size[g].astype(np.float64)
            c = R.T @ (d0.geom_xpos[g] - p)
            Rg = R.T @ d0.geom_xmat[g].reshape(3, 3)
            if gt == int(mj.mjtGeom.mjGEOM_MESH) and int(model.geom_dataid[g]) >= 0:
                mid = int(model.geom_dataid[g])
                v0, nv = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
                verts = c[None, :] + model.mesh_vert[v0:v0 + nv].astype(np.float64) @ Rg.T
                pts.append(verts)
            elif gt == int(mj.mjtGeom.mjGEOM_CAPSULE):
                ax = Rg[:, 2] * (sz[1] + sz[0])
                pts.append(np.array([c + ax, c - ax]))
            elif gt == int(mj.mjtGeom.mjGEOM_BOX):
                for sx in (-1.0, 1.0):
                    for sy in (-1.0, 1.0):
                        for sz_s in (-1.0, 1.0):
                            pts.append((c + Rg @ (np.array([sx, sy, sz_s]) * sz))[None, :])
            else:
                pts.append(c[None, :])
        if pts:
            allp = np.vstack(pts)
            norms = np.linalg.norm(allp, axis=1)
            k = int(np.argmax(norms))
            if norms[k] > 0.05:
                return 0.85 * allp[k]
    n = float(np.linalg.norm(fallback_dir))
    return (fallback_dir / max(n, 1e-8)) * fallback_len


def _build_body_spheres(model: mj.MjModel, d0: mj.MjData) -> dict[int, list[tuple[np.ndarray, float]]]:
    """Build 1-3 bounding spheres per body in body-local coordinates from ALL geoms (visual + collision).

    Used for OmniRetarget-style arm-vs-torso/pelvis/thigh visual+physical clearance even on
    ``mesh_floor_only`` robots whose arm meshes don't generate MuJoCo self-contacts.
    """
    out: dict[int, list[tuple[np.ndarray, float]]] = {}
    for b in range(1, model.nbody):
        R = d0.xmat[b].reshape(3, 3)
        p = d0.xpos[b]
        pts: list[np.ndarray] = []
        rads: list[float] = []
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) != b:
                continue
            gt = int(model.geom_type[g])
            sz = model.geom_size[g].astype(np.float64)
            c = R.T @ (d0.geom_xpos[g] - p)
            Rg = R.T @ d0.geom_xmat[g].reshape(3, 3)
            if gt == int(mj.mjtGeom.mjGEOM_MESH) and int(model.geom_dataid[g]) >= 0:
                mid = int(model.geom_dataid[g])
                v0, nv = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
                verts = c[None, :] + model.mesh_vert[v0:v0 + nv].astype(np.float64) @ Rg.T
                pts.append(verts)
            elif gt == int(mj.mjtGeom.mjGEOM_CAPSULE):
                ax = Rg[:, 2] * sz[1]
                pts.append(np.array([c - ax, c, c + ax]))
                rads.append(float(sz[0]))
            elif gt == int(mj.mjtGeom.mjGEOM_BOX):
                corners = []
                for sx in (-1.0, 1.0):
                    for sy in (-1.0, 1.0):
                        for sz_s in (-1.0, 1.0):
                            corners.append(c + Rg @ (np.array([sx, sy, sz_s]) * sz))
                pts.append(np.asarray(corners))
            elif gt == int(mj.mjtGeom.mjGEOM_SPHERE):
                pts.append(c[None, :])
                rads.append(float(sz[0]))
            elif gt == int(mj.mjtGeom.mjGEOM_CYLINDER):
                ax = Rg[:, 2] * sz[1]
                pts.append(np.array([c - ax, c + ax]))
                rads.append(float(sz[0]))
        if not pts:
            continue
        allp = np.vstack(pts)
        bmin, bmax = allp.min(axis=0), allp.max(axis=0)
        ext = bmax - bmin
        center = 0.5 * (bmin + bmax)
        # Approximate body as 2 spheres along its principal axis (matches limb capsules and torso boxes tightly)
        axis_i = int(np.argmax(ext))
        other_ext = [ext[i] for i in range(3) if i != axis_i]
        # Effective cross-section radius (tightened slightly to avoid over-repelling shoulders/hips)
        r_cross = max(0.5 * min(other_ext) * 0.85, max(rads) if rads else 0.0, 0.025)
        r_cross = min(r_cross, 0.14)
        half_len = 0.5 * ext[axis_i]
        if half_len > 1.35 * r_cross:
            off = np.zeros(3, dtype=np.float64)
            off[axis_i] = half_len - r_cross
            out[b] = [(center - off, r_cross), (center, r_cross), (center + off, r_cross)]
        else:
            out[b] = [(center, r_cross)]
    return out


def detect_chains(
    spec: KinTreeSpec,
    model: mj.MjModel | None = None,
    landmarks: dict[str, str] | None = None,
    fixed_joints: dict[int, float] | None = None,
) -> dict:
    """Extract complete semantic chains, joint DoF sets, and segment lengths on ANY humanoid."""
    q0 = spec.qpos0[None]
    with torch.no_grad():
        p0_t, R0_t, _, _ = kintree_fk(spec, q0)
    p0 = p0_t[0].cpu().numpy().astype(np.float64)
    R0 = R0_t[0].cpu().numpy().astype(np.float64)
    d0 = None
    if model is not None:
        d0 = mj.MjData(model)
        mj.mj_resetData(model, d0)
        mj.mj_forward(model, d0)

    if landmarks is None:
        lm = detect_landmarks(spec)
    else:
        lm = {"root": spec.root_body, **{k: spec.body_names.index(v) for k, v in landmarks.items()}}

    root_b = spec.root_body
    L = float(spec.leg_length)

    def anc_list(b: int) -> list[int]:
        out, cur = [], b
        while cur > 0:
            out.append(cur)
            cur = int(spec.parent[cur])
        return out

    def anc_between(b_child: int, b_anc: int) -> list[int]:
        out, cur = [], b_child
        while cur > 0 and cur != b_anc:
            out.append(cur)
            cur = int(spec.parent[cur])
        return list(reversed(out))

    # Map actuator index -> (qpos_idx, dof_idx, body_id, world_axis_0, lo, hi)
    act_qpos = spec.act_qpos_idx.cpu().numpy().astype(int)
    act_dof = spec.act_dof_idx.cpu().numpy().astype(int)
    q_lo = spec.q_lo.cpu().numpy().astype(np.float64)
    q_hi = spec.q_hi.cpu().numpy().astype(np.float64)
    fixed_set = set((fixed_joints or {}).keys())

    # Map each body -> list of actuator indices attached to that body
    body_to_acts: dict[int, list[int]] = {b: [] for b in range(spec.nbody)}
    act_axis_w0: dict[int, np.ndarray] = {}
    jnt_axis_np = spec.jnt_axis.cpu().numpy().astype(np.float64)
    for ai in range(spec.n_act):
        b = int(spec.act_body[ai])
        body_to_acts[b].append(ai)
        jid = int(spec.act_jnt[ai])
        act_axis_w0[ai] = R0[b] @ jnt_axis_np[jid]

    # Lowest common ancestor of both feet = pelvis (Waist on Booster T1, root on all others)
    l_anc = set(anc_list(spec.foot_l))
    r_anc = set(anc_list(spec.foot_r))
    common_leg_anc = l_anc & r_anc
    pelvis_b = max(common_leg_anc, key=lambda b: len(anc_list(b))) if common_leg_anc else root_b

    if "chest" in lm:
        chest_b = lm["chest"]
    elif pelvis_b != root_b:
        # Inverted-root rig (e.g. Booster T1: root=Trunk is chest, child Waist is pelvis)
        chest_b = root_b
    else:
        chest_b = root_b

    head_b = lm.get("head")

    # Waist bodies & free waist DoFs between pelvis and chest (works regardless of which is ancestor!)
    if chest_b == pelvis_b:
        waist_bodies: list[int] = []
    elif pelvis_b in anc_list(chest_b):
        waist_bodies = anc_between(chest_b, pelvis_b)
    else:
        waist_bodies = anc_between(pelvis_b, chest_b)

    waist_acts = [ai for b in waist_bodies for ai in body_to_acts[b] if ai not in fixed_set]
    waist_dofs = [int(act_dof[ai]) for ai in waist_acts]
    has_waist_pitch = any(abs(float(act_axis_w0[ai][1])) > 0.5 for ai in waist_acts)
    has_waist_roll = any(abs(float(act_axis_w0[ai][0])) > 0.5 for ai in waist_acts)
    has_waist_yaw = any(abs(float(act_axis_w0[ai][2])) > 0.5 for ai in waist_acts)

    head_bodies = anc_between(head_b, chest_b) if (head_b is not None and chest_b in anc_list(head_b)) else []
    head_dofs = [int(act_dof[ai]) for b in head_bodies for ai in body_to_acts[b] if ai not in fixed_set]

    # Legs: ALWAYS anchor feet to spec.foot_l/foot_r (the actual sole-carrying foot bodies,
    # e.g. calcn_l/calcn_r on skeleton_torque, not legacy talus_l overrides).
    legs: dict[str, dict] = {}
    for side, spec_fb in (("left", spec.foot_l), ("right", spec.foot_r)):
        fb = spec_fb
        lm[f"{side}_foot"] = fb
        kb = lm[f"{side}_knee"]
        tb = int(spec.parent[kb])
        leg_bodies = anc_between(fb, pelvis_b)
        leg_acts = [ai for b in leg_bodies for ai in body_to_acts[b] if ai not in fixed_set]
        # Knee flexion joint: actuator on kb with largest |axis_y|
        k_acts = body_to_acts[kb]
        if k_acts:
            k_ai = max(k_acts, key=lambda ai: abs(float(act_axis_w0[ai][1])))
            k_sign = 1.0 if float(act_axis_w0[k_ai][1]) >= 0.0 else -1.0
            k_qpos = int(act_qpos[k_ai])
            k_dof = int(act_dof[k_ai])
            k_lo, k_hi = float(q_lo[k_ai]), float(q_hi[k_ai])
        else:
            k_ai, k_sign, k_qpos, k_dof, k_lo, k_hi = -1, 1.0, -1, -1, 0.0, 2.5
        legs[side] = {
            "thigh": tb,
            "shin": kb,
            "foot": fb,
            "bodies": leg_bodies,
            "dofs": [int(act_dof[ai]) for ai in leg_acts],
            "knee_act": k_ai,
            "knee_qpos": k_qpos,
            "knee_dof": k_dof,
            "knee_flex_sign": k_sign,
            "knee_lo": k_lo,
            "knee_hi": k_hi,
            "v0_pelvis_to_foot": p0[fb] - p0[pelvis_b],
        }

    # Arms (handle both 5-7 DoF wristed arms AND 4-DoF short arms like Unitree H1 and Booster T1)
    arms: dict[str, dict] = {}
    for side, sign in (("left", 1.0), ("right", -1.0)):
        tip = lm.get(f"{side}_hand", lm.get(f"{side}_elbow"))
        if tip is None or chest_b not in anc_list(tip):
            continue
        full_chain = anc_between(tip, chest_b)
        # Skip central clavicles (human LeftShoulder at |y| ~ 0.02)
        arm_chain = [b for b in full_chain if sign * (p0[b, 1] - p0[root_b, 1]) > 0.08 * L]
        if not arm_chain:
            arm_chain = full_chain
        arm_acts = [ai for b in arm_chain for ai in body_to_acts[b]]
        free_arm_dofs = [int(act_dof[ai]) for ai in arm_acts if ai not in fixed_set]
        if not arm_acts:
            continue

        # 4-DoF short arm check (e.g. Unitree H1, Booster T1): terminal actuated body IS the elbow/forearm!
        act_bodies_in_chain = [b for b in arm_chain if body_to_acts[b]]
        if len(arm_acts) <= 4:
            elbow_b = act_bodies_in_chain[-1]
            hand_b = elbow_b
            # Estimate forearm tip in elbow_b local frame from geom extents
            prev_b = act_bodies_in_chain[-2] if len(act_bodies_in_chain) >= 2 else chest_b
            fb_dir_w = p0[elbow_b] - p0[prev_b]
            fb_dir_loc = R0[elbow_b].T @ fb_dir_w
            hand_loc = _body_distal_geom_tip(model, d0, elbow_b, fb_dir_loc, 0.25 * L)
        else:
            elbow_b = lm.get(f"{side}_elbow", act_bodies_in_chain[min(3, len(act_bodies_in_chain) - 1)])
            hand_b = lm.get(f"{side}_hand", arm_chain[-1])
            if float(np.linalg.norm(p0[hand_b] - p0[elbow_b])) < 0.14 * L:
                # Mid-forearm terminal joint (e.g. PND Adam Lite wristYaw at 0.088 L below elbow):
                # anchor hand at the distal geom tip rather than the near-elbow motor origin.
                fb_dir_w = p0[hand_b] - p0[elbow_b]
                if float(np.linalg.norm(fb_dir_w)) < 1e-4:
                    prev_b = act_bodies_in_chain[-2] if len(act_bodies_in_chain) >= 2 else chest_b
                    fb_dir_w = p0[elbow_b] - p0[prev_b]
                hand_loc = _body_distal_geom_tip(model, d0, hand_b, R0[hand_b].T @ fb_dir_w, 0.25 * L)
            else:
                hand_loc = np.zeros(3, dtype=np.float64)

        # Shoulder ball center: last body strictly before elbow_b whose origin sits near shoulder top
        pre_elbow = [b for b in arm_chain if b != elbow_b and elbow_b in anc_list(hand_b) and b in anc_list(elbow_b)]
        if not pre_elbow:
            pre_elbow = [arm_chain[0]]
        if len(pre_elbow) >= 2:
            # Prefer 2nd shoulder joint body if it's still near shoulder height (within 10% L of 1st),
            # e.g. G1 shoulder_roll, Talos arm_2, T1 AL2, Apollo shoulder_fe, human LeftArm.
            sh_top_z = float(p0[pre_elbow[0], 2])
            cand_sh = [b for b in pre_elbow if abs(float(p0[b, 2]) - sh_top_z) < 0.08 * L]
            shoulder_b = cand_sh[-1] if cand_sh else pre_elbow[0]
        else:
            shoulder_b = pre_elbow[0]

        sh_loc_in_chest = R0[chest_b].T @ (p0[shoulder_b] - p0[chest_b])
        p_hand0 = p0[hand_b] + R0[hand_b] @ hand_loc
        L_ua = float(np.linalg.norm(p0[elbow_b] - p0[shoulder_b]))
        L_fa = float(np.linalg.norm(p_hand0 - p0[elbow_b]))
        if L_ua < 0.04 * L or L_fa < 0.04 * L:
            continue

        # Elbow joint & flexion interior direction for frame-0 anti-singularity seed
        el_acts = [ai for ai in body_to_acts[elbow_b] if ai not in fixed_set]
        if el_acts:
            el_ai = el_acts[0]
            el_q0 = float(spec.qpos0[int(act_qpos[el_ai])])
            el_dir = 1.0 if (float(q_hi[el_ai]) - el_q0) >= (el_q0 - float(q_lo[el_ai])) else -1.0
            el_qpos = int(act_qpos[el_ai])
            el_lo, el_hi = float(q_lo[el_ai]), float(q_hi[el_ai])
        else:
            el_ai, el_dir, el_qpos, el_lo, el_hi = -1, 1.0, -1, -2.0, 2.0

        # Wrist DoFs strictly downstream of elbow_b
        wrist_bodies = anc_between(hand_b, elbow_b) if hand_b != elbow_b else []
        wrist_dofs = [int(act_dof[ai]) for b in wrist_bodies for ai in body_to_acts[b] if ai not in fixed_set]

        # Bodies below elbow (plus elbow itself) checked for visual+physical self-collision against trunk/legs
        check_bodies = sorted(set([elbow_b, hand_b] + wrist_bodies))

        arms[side] = {
            "shoulder": shoulder_b,
            "sh_loc_in_chest": sh_loc_in_chest,
            "elbow": elbow_b,
            "hand": hand_b,
            "hand_loc": hand_loc,
            "L_ua": L_ua,
            "L_fa": L_fa,
            "bodies": arm_chain,
            "dofs": free_arm_dofs,
            "wrist_dofs": wrist_dofs,
            "elbow_act": el_ai,
            "elbow_qpos": el_qpos,
            "elbow_flex_dir": el_dir,
            "elbow_lo": el_lo,
            "elbow_hi": el_hi,
            "check_bodies": check_bodies,
        }

    return {
        "lm": lm,
        "root": root_b,
        "pelvis": pelvis_b,
        "chest": chest_b,
        "head": head_b,
        "waist_bodies": waist_bodies,
        "waist_dofs": waist_dofs,
        "has_waist_pitch": has_waist_pitch,
        "has_waist_roll": has_waist_roll,
        "has_waist_yaw": has_waist_yaw,
        "head_dofs": head_dofs,
        "legs": legs,
        "arms": arms,
        "p0": p0,
        "R0": R0,
    }


# ---------------------------------------------------------------------------
# Temporal interpolation & Froude resampling
# ---------------------------------------------------------------------------

def _slerp_batch(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Vectorized unit-quaternion SLERP (wxyz)."""
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    w0 = np.where(sin_t > 1e-5, np.sin((1.0 - alpha) * theta) / np.maximum(sin_t, 1e-5), 1.0 - alpha)
    w1 = np.where(sin_t > 1e-5, np.sin(alpha * theta) / np.maximum(sin_t, 1e-5), alpha)
    q = w0 * q0 + w1 * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _cubic_interp(arr: np.ndarray, u: np.ndarray) -> np.ndarray:
    """C1-smooth Catmull-Rom cubic interpolation of ``arr [T, ...]`` at fractional indices ``u [T_out]``."""
    T = len(arr)
    if T <= 2:
        i0 = np.floor(u).astype(int)
        i1 = np.minimum(i0 + 1, T - 1)
        a = (u - i0).reshape((-1,) + (1,) * (arr.ndim - 1))
        return (1.0 - a) * arr[i0] + a * arr[i1]
    i1 = np.clip(np.floor(u).astype(int), 0, T - 2)
    t = (u - i1).reshape((-1,) + (1,) * (arr.ndim - 1))
    i0 = np.maximum(i1 - 1, 0)
    i2 = np.minimum(i1 + 1, T - 1)
    i3 = np.minimum(i1 + 2, T - 1)
    p0, p1, p2, p3 = arr[i0], arr[i1], arr[i2], arr[i3]
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def froude_resample(qpos: np.ndarray, L_src: float, L_dst: float) -> np.ndarray:
    """Resample reference qpos [T, nq] in Froude time sqrt(L_dst / L_src) and scale root pos by L_dst / L_src."""
    T = len(qpos)
    t_scale = math.sqrt(L_dst / L_src)
    T_out = max(2, int(round((T - 1) * t_scale)) + 1)
    u = np.linspace(0.0, T - 1.0, T_out)
    i0 = np.floor(u).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    a = (u - i0)[:, None]
    out = _cubic_interp(qpos.astype(np.float64), u)
    out[:, :3] *= (L_dst / L_src)
    out[:, 3:7] = _slerp_batch(qpos[i0, 3:7], qpos[i1, 3:7], a)
    return out.astype(np.float32)


def _time_only_resample(qpos: np.ndarray, T_out: int) -> np.ndarray:
    T = len(qpos)
    u = np.linspace(0.0, T - 1.0, T_out)
    i0 = np.floor(u).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    a = (u - i0)[:, None]
    out = _cubic_interp(qpos.astype(np.float64), u)
    out[:, 3:7] = _slerp_batch(qpos[i0, 3:7], qpos[i1, 3:7], a)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Biomechanical helper calculations (knee/elbow angles, human source audit)
# ---------------------------------------------------------------------------

def _segment_bend_deg(p_prox: np.ndarray, p_mid: np.ndarray, p_dist: np.ndarray) -> np.ndarray:
    """Angle in degrees [T] by which distal segment bends away from straight continuation of proximal."""
    v1 = p_mid - p_prox
    v2 = p_dist - p_mid
    n1 = np.maximum(np.linalg.norm(v1, axis=-1), 1e-8)
    n2 = np.maximum(np.linalg.norm(v2, axis=-1), 1e-8)
    cos_a = np.clip(np.sum(v1 * v2, axis=-1) / (n1 * n2), -1.0, 1.0)
    return np.degrees(np.arccos(cos_a))


def audit_human_source_clip(human_spec: KinTreeSpec, human_qpos: np.ndarray) -> dict:
    """Audit a source human clip for broken treadmill-belt foot skate, extreme tilt, or velocity glitches."""
    hs = human_spec.to(torch.device("cpu"))
    hc = detect_chains(hs)
    q = torch.tensor(human_qpos, dtype=torch.float32)
    with torch.no_grad():
        xp, xm, _, _ = kintree_fk(hs, q)
    p = xp.numpy().astype(np.float64)
    R = xm.numpy().astype(np.float64)
    T = len(p)

    # Grounded stance foot XY speed & consecutive both-feet-planted slide burst
    fl, fr = hs.foot_l, hs.foot_r
    zl = p[:, fl, 2] - float(np.quantile(p[:, fl, 2], 0.05))
    zr = p[:, fr, 2] - float(np.quantile(p[:, fr, 2], 0.05))
    vl = np.linalg.norm(p[1:, fl, :2] - p[:-1, fl, :2], axis=-1) / DT if T > 1 else np.zeros(1)
    vr = np.linalg.norm(p[1:, fr, :2] - p[:-1, fr, :2], axis=-1) / DT if T > 1 else np.zeros(1)
    on_l = (zl[:-1] < 0.03) & (zl[1:] < 0.03)
    on_r = (zr[:-1] < 0.03) & (zr[1:] < 0.03)
    either = on_l | on_r
    both = on_l & on_r
    v_st = np.where(both, np.minimum(vl, vr), np.where(on_l, vl, vr))
    v_g = v_st[either] if either.any() else np.array([0.0])
    slide_both = both & (np.minimum(vl, vr) > 0.35)
    both_slide_run, cur_run = 0, 0
    for flag in slide_both:
        cur_run = cur_run + 1 if flag else 0
        if cur_run > both_slide_run:
            both_slide_run = cur_run
    both_v = np.minimum(vl[both], vr[both]) if both.any() else np.array([0.0])

    # Knee flexion range
    kl = _segment_bend_deg(p[:, hc["legs"]["left"]["thigh"]], p[:, hc["legs"]["left"]["shin"]], p[:, fl])
    kr = _segment_bend_deg(p[:, hc["legs"]["right"]["thigh"]], p[:, hc["legs"]["right"]["shin"]], p[:, fr])
    knee_max = float(max(np.max(kl), np.max(kr)))
    knee_range = float(max(np.percentile(kl, 95) - np.percentile(kl, 5), np.percentile(kr, 95) - np.percentile(kr, 5)))

    # Chest tilt at frame 0 and max joint speed
    R_ch_rel0 = R[0, hc["chest"]] @ hc["R0"][hc["chest"]].T
    start_tilt_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, float(R_ch_rel0[2, 2]))))))
    max_qd = float(np.abs(np.diff(human_qpos[:, 7:], axis=0)).max() / DT) if T > 1 else 0.0

    skate_p50 = float(np.median(v_g)) * 100.0
    skate_p90 = float(np.percentile(v_g, 90)) * 100.0
    both_skate_p50 = float(np.median(both_v)) * 100.0 if both.any() else 0.0

    reasons = []
    if both_slide_run >= 8:
        reasons.append(f"both_feet_slide_run={both_slide_run}f")
    if both.sum() >= 15 and both_skate_p50 > 30.0:
        reasons.append(f"both_feet_skate={both_skate_p50:.0f}cm/s")
    if skate_p50 > 45.0:
        reasons.append(f"grounded_skate_p50={skate_p50:.0f}cm/s")
    if start_tilt_deg > 45.0:
        reasons.append(f"start_tilt={start_tilt_deg:.0f}deg")
    if max_qd > 35.0:
        reasons.append(f"human_max_qd={max_qd:.0f}")
    return {
        "human_skate_p50_cm_s": round(skate_p50, 2),
        "human_skate_p90_cm_s": round(skate_p90, 2),
        "human_both_skate_cm_s": round(both_skate_p50, 2),
        "human_both_slide_run": int(both_slide_run),
        "human_knee_max_deg": round(knee_max, 1),
        "human_knee_range_deg": round(knee_range, 1),
        "human_start_tilt_deg": round(start_tilt_deg, 1),
        "human_max_qd": round(max_qd, 2),
        "source_clean": len(reasons) == 0,
        "source_fail_reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Fast MuJoCo Two-Stage Sequential Analytic-Jacobian LM Solver
# ---------------------------------------------------------------------------

def _extract_human_targets(
    hs: KinTreeSpec,
    rs: KinTreeSpec,
    hc: dict,
    rc: dict,
    human_qpos: np.ndarray,
) -> dict:
    """Compute Froude-resampled human FK and GMR per-segment targets for all T frames (float64 NumPy)."""
    hq = froude_resample(human_qpos, hs.leg_length, rs.leg_length)
    T = len(hq)
    hq_time = (
        froude_resample(human_qpos, 1.0, 1.0)
        if abs(hs.leg_length - rs.leg_length) < 1e-6
        else _time_only_resample(human_qpos, T)
    )
    with torch.no_grad():
        h_xp_t, h_xm_t, _, _ = kintree_fk(hs, torch.tensor(hq_time, dtype=torch.float32))
    h_p = h_xp_t.numpy().astype(np.float64)  # [T, nbody_h, 3]
    h_R = h_xm_t.numpy().astype(np.float64)  # [T, nbody_h, 3, 3]

    scale = float(rs.leg_length) / float(hs.leg_length)
    h_pel = hc["pelvis"]
    h_ch = hc["chest"]

    # Rest-pose orientation alignment offsets R_delta = h_R0.T @ r_R0
    R_delta = {
        "pelvis": hc["R0"][h_pel].T @ rc["R0"][rc["pelvis"]],
        "chest": hc["R0"][h_ch].T @ rc["R0"][rc["chest"]],
    }
    if hc["head"] is not None and rc["head"] is not None:
        R_delta["head"] = hc["R0"][hc["head"]].T @ rc["R0"][rc["head"]]
    for side in ("left", "right"):
        for part in ("thigh", "shin", "foot"):
            R_delta[f"{side}_{part}"] = hc["R0"][hc["legs"][side][part]].T @ rc["R0"][rc["legs"][side][part]]

    # Target orientations [T, 3, 3]
    R_tgt = {
        "pelvis": h_R[:, h_pel] @ R_delta["pelvis"][None],
        "chest": h_R[:, h_ch] @ R_delta["chest"][None],
    }
    if "head" in R_delta:
        R_tgt["head"] = h_R[:, hc["head"]] @ R_delta["head"][None]
    for side in ("left", "right"):
        for part in ("thigh", "shin", "foot"):
            R_tgt[f"{side}_{part}"] = h_R[:, hc["legs"][side][part]] @ R_delta[f"{side}_{part}"][None]

    # Pelvis-relative non-uniformly scaled foot targets (preserves each robot's natural hip width!)
    R_pel_rot_h = h_R[:, h_pel] @ hc["R0"][h_pel].T[None]  # [T, 3, 3] rotation of human pelvis from neutral
    v_foot_rel_tgt: dict[str, np.ndarray] = {}
    h_knee_flex_rad: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        hf = hc["legs"][side]["foot"]
        v0_h = hc["legs"][side]["v0_pelvis_to_foot"]
        v0_r = rc["legs"][side]["v0_pelvis_to_foot"]
        v_h_world = h_p[:, hf] - h_p[:, h_pel]
        # Express displacement in neutral-aligned pelvis frame, scale by L_r/L_h, add robot neutral offset
        v_h_local = np.einsum("tji,tj->ti", R_pel_rot_h, v_h_world)
        dv_h = v_h_local - v0_h[None]
        v_foot_rel_tgt[side] = np.einsum("tij,tj->ti", R_pel_rot_h, v0_r[None] + dv_h * scale)
        # Human knee flexion angle (exact hinge angle in rad, invariant to URDF body origin offsets)
        h_li = hc["legs"][side]
        if h_li["knee_qpos"] >= 7:
            h_knee_flex_rad[side] = np.maximum(
                0.0,
                h_li["knee_flex_sign"] * (hq_time[:, h_li["knee_qpos"]].astype(np.float64) - float(hs.qpos0[h_li["knee_qpos"]])),
            )
        else:
            h_knee_flex_rad[side] = np.radians(
                _segment_bend_deg(h_p[:, h_li["thigh"]], h_p[:, h_li["shin"]], h_p[:, hf])
            )

    # T-pose-invariant arm bone-length unit vectors [T, 3]
    u_ua_h: dict[str, np.ndarray] = {}
    u_fa_h: dict[str, np.ndarray] = {}
    h_elbow_flex_deg: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        if side in hc["arms"]:
            ha = hc["arms"][side]
            p_sh = h_p[:, ha["shoulder"]]
            p_el = h_p[:, ha["elbow"]]
            p_hd = h_p[:, ha["hand"]] + np.einsum("tij,j->ti", h_R[:, ha["hand"]], ha["hand_loc"])
            v_ua = p_el - p_sh
            v_fa = p_hd - p_el
            u_ua_h[side] = v_ua / np.maximum(np.linalg.norm(v_ua, axis=-1, keepdims=True), 1e-8)
            u_fa_h[side] = v_fa / np.maximum(np.linalg.norm(v_fa, axis=-1, keepdims=True), 1e-8)
            h_elbow_flex_deg[side] = _segment_bend_deg(p_sh, p_el, p_hd)

    # World pelvis target (handles Booster T1 where pelvis=Waist sits below root=Trunk!)
    pelvis_z_offset = float(rc["p0"][rc["pelvis"], 2]) - float(rs.leg_length)
    pelvis_xy_tgt = h_p[:, h_pel, :2] * scale
    pelvis_z_tgt = h_p[:, h_pel, 2] * scale + pelvis_z_offset

    # Human stance flags for Stage-2 contact & anti-skate
    stance: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        hf = hc["legs"][side]["foot"]
        z_floor = float(np.quantile(h_p[:, hf, 2], 0.05))
        if T > 1:
            v_xy = np.linalg.norm(h_p[1:, hf, :2] - h_p[:-1, hf, :2], axis=-1) / DT
            v_xy_full = np.concatenate([[v_xy[0]], v_xy])
        else:
            v_xy_full = np.zeros(1)
        stance[side] = (h_p[:, hf, 2] < z_floor + 0.045) & (v_xy_full < 0.30)

    # Legacy common landmark targets (for backward-compatible landmark_err_cm)
    common = [
        k for k in ("left_foot", "right_foot", "left_knee", "right_knee", "chest",
                    "left_elbow", "right_elbow", "left_hand", "right_hand", "head")
        if k in hc["lm"] and k in rc["lm"]
    ]
    h_rel_legacy = {k: (h_p[:, hc["lm"][k]] - h_p[:, hs.root_body]) * scale for k in common}

    return {
        "T": T,
        "scale": scale,
        "hq": hq,
        "h_p": h_p,
        "h_R": h_R,
        "R_delta": R_delta,
        "R_tgt": R_tgt,
        "v_foot_rel_tgt": v_foot_rel_tgt,
        "h_knee_flex_rad": h_knee_flex_rad,
        "u_ua_h": u_ua_h,
        "u_fa_h": u_fa_h,
        "h_elbow_flex_deg": h_elbow_flex_deg,
        "pelvis_xy_tgt": pelvis_xy_tgt,
        "pelvis_z_tgt": pelvis_z_tgt,
        "stance": stance,
        "common": common,
        "h_rel_legacy": h_rel_legacy,
    }


def _solve_box_qp(H: np.ndarray, g: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Exact active-set solver for min 0.5 x^T H x - g^T x  s.t.  lo <= x <= hi (SPD H, small n)."""
    n = len(g)
    x = np.zeros(n, dtype=np.float64)
    fixed = np.zeros(n, dtype=bool)
    # Pre-lock zero-width bounds
    tight = (hi - lo) < 1e-10
    if tight.any():
        x[tight] = 0.5 * (lo[tight] + hi[tight])
        fixed[tight] = True
    for _ in range(8):
        free = ~fixed
        if not free.any():
            break
        rhs = g[free] - (H[np.ix_(free, fixed)] @ x[fixed] if fixed.any() else 0.0)
        Hf = H[np.ix_(free, free)]
        try:
            xf = np.linalg.solve(Hf, rhs)
        except np.linalg.LinAlgError:
            xf = np.linalg.lstsq(Hf, rhs, rcond=1e-6)[0]
        viol_lo = xf < lo[free]
        viol_hi = xf > hi[free]
        if not (viol_lo.any() or viol_hi.any()):
            x[free] = xf
            if not fixed.any():
                break
            fix_idx = np.flatnonzero(fixed & ~tight)
            if len(fix_idx) == 0:
                break
            grad_fix = H[fix_idx, :] @ x - g[fix_idx]
            at_lo = x[fix_idx] <= lo[fix_idx] + 1e-9
            at_hi = x[fix_idx] >= hi[fix_idx] - 1e-9
            release = (at_lo & (grad_fix < -1e-6)) | (at_hi & (grad_fix > 1e-6))
            if not release.any():
                break
            fixed[fix_idx[release]] = False
        else:
            free_idx = np.flatnonzero(free)
            lo_idx = free_idx[viol_lo]
            hi_idx = free_idx[viol_hi]
            x[lo_idx] = lo[lo_idx]
            x[hi_idx] = hi[hi_idx]
            fixed[lo_idx] = True
            fixed[hi_idx] = True
    return np.clip(x, lo, hi)


def _solve_lm_mujoco(
    rs: KinTreeSpec,
    rc: dict,
    targets: dict,
    model: mj.MjModel,
    sole_pts: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    fixed_joints: dict[int, float] | None,
    iters: int,
) -> np.ndarray:
    """Two-stage sequential analytic-Jacobian LM IK directly in MuJoCo C."""
    T = targets["T"]
    L = float(rs.leg_length)
    nv = int(model.nv)
    nq = int(model.nq)
    d = mj.MjData(model)

    # Active DoF mask & joint limits (locks passive gripper joints on Talos AND fixed_joints!)
    act_qpos = rs.act_qpos_idx.cpu().numpy().astype(int)
    act_dof = rs.act_dof_idx.cpu().numpy().astype(int)
    q_lo_act = rs.q_lo.cpu().numpy().astype(np.float64)
    q_hi_act = rs.q_hi.cpu().numpy().astype(np.float64)
    q0_full = model.qpos0.astype(np.float64).copy()

    q_lo_full = q0_full.copy()
    q_hi_full = q0_full.copy()
    free_dof_mask = np.zeros(nv, dtype=bool)
    free_dof_mask[:6] = True  # floating base freejoint
    fixed_map = fixed_joints or {}
    for ai in range(rs.n_act):
        qp = int(act_qpos[ai])
        df = int(act_dof[ai])
        if ai in fixed_map:
            v = float(fixed_map[ai])
            q0_full[qp] = v
            q_lo_full[qp] = v
            q_hi_full[qp] = v
        else:
            q_lo_full[qp] = float(q_lo_act[ai])
            q_hi_full[qp] = float(q_hi_act[ai])
            free_dof_mask[df] = True

    free_dofs = np.flatnonzero(free_dof_mask)
    dof_to_qpos = np.full(nv, -1, dtype=int)
    for j in range(model.njnt):
        if int(model.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)):
            dof_to_qpos[int(model.jnt_dofadr[j])] = int(model.jnt_qposadr[j])

    # Precompute body-sphere proxies for visual+physical arm-vs-(torso/pelvis/thigh) repulsion
    d0 = mj.MjData(model)
    mj.mj_resetData(model, d0)
    mj.mj_forward(model, d0)
    body_spheres = _build_body_spheres(model, d0)
    # Include pelvis, chest, waist, AND all proximal hip/thigh bodies (e.g. G1 left_hip_roll_link)
    hip_thigh_bodies = []
    for side in ("left", "right"):
        th_b = rc["legs"][side]["thigh"]
        for b in rc["legs"][side]["bodies"]:
            hip_thigh_bodies.append(b)
            if b == th_b:
                break
    trunk_leg_bodies = sorted(set(
        [rc["pelvis"], rc["chest"]] + rc["waist_bodies"] + hip_thigh_bodies
    ))
    all_arm_bodies: set[int] = set()
    arm_body_to_side: dict[int, str] = {}
    for side, ainfo in rc["arms"].items():
        for b in ainfo["bodies"]:
            all_arm_bodies.add(b)
            arm_body_to_side[b] = side

    # Preallocate Jacobians (reused every step — zero allocation churn)
    jp_a = np.zeros((3, nv), dtype=np.float64)
    jr_a = np.zeros((3, nv), dtype=np.float64)
    jp_b = np.zeros((3, nv), dtype=np.float64)
    jr_b = np.zeros((3, nv), dtype=np.float64)

    def _clamp_q(q: np.ndarray) -> None:
        q[7:] = np.clip(q[7:], q_lo_full[7:], q_hi_full[7:])
        qn = float(np.linalg.norm(q[3:7]))
        q[3:7] = q[3:7] / qn if qn > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])

    def _sole_min(side_i: int) -> tuple[float, np.ndarray, int]:
        fb = rs.foot_l if side_i == 0 else rs.foot_r
        pts_loc, rads = sole_pts[side_i]
        R_f = d.xmat[fb].reshape(3, 3)
        p_f = d.xpos[fb]
        zs = p_f[2] + (R_f[2, :] @ pts_loc.T) - rads
        k = int(np.argmin(zs))
        p_w = p_f + R_f @ pts_loc[k]
        return float(zs[k]), p_w, fb

    # Iteration budget scales smoothly with `iters` (default iters=100 -> s1=10, s2=7 per frame, 2x on frame 0)
    s1_steps = max(6, min(14, int(round(iters * 0.10))))
    s2_steps = max(4, min(10, int(round(iters * 0.07))))

    pel_b = rc["pelvis"]
    ch_b = rc["chest"]
    head_b = rc["head"] if "head" in targets["R_tgt"] else None
    has_wp = rc["has_waist_pitch"]
    has_wy = rc["has_waist_yaw"]
    waist_dofs_arr = np.array(rc["waist_dofs"], dtype=int)
    head_dofs_arr = np.array(rc["head_dofs"], dtype=int)

    # Precompute side-specific arm masks
    arm_masks: dict[str, np.ndarray] = {}
    for side, ainfo in rc["arms"].items():
        m_arm = np.zeros(nv, dtype=bool)
        for df in ainfo["dofs"]:
            m_arm[df] = True
        arm_masks[side] = m_arm

    # Velocity regularization weights per DoF (higher on arms/wrists to suppress jitter)
    vel_w = np.zeros(nv, dtype=np.float64)
    vel_w[6:] = 0.35
    for side, ainfo in rc["arms"].items():
        for df in ainfo["dofs"]:
            vel_w[df] = 0.65
        for df in ainfo["wrist_dofs"]:
            vel_w[df] = 1.10
    for df in rc["waist_dofs"]:
        vel_w[df] = 0.55

    # Vectorized index tables for fast per-iteration diagonal updates & box bounds
    free_jnt_mask = (free_dofs >= 6) & (dof_to_qpos[free_dofs] >= 7)
    free_jnt_sub = np.flatnonzero(free_jnt_mask)  # indices inside free_dofs
    free_jnt_dofs = free_dofs[free_jnt_mask]
    free_jnt_qpos = dof_to_qpos[free_jnt_dofs]
    neutral_w = np.full(len(free_jnt_dofs), 0.015, dtype=np.float64)
    waist_set = set(rc["waist_dofs"])
    for k_i, df in enumerate(free_jnt_dofs):
        if int(df) in waist_set:
            neutral_w[k_i] = 0.04
    vel_w_jnt = vel_w[free_jnt_dofs]
    # Build natural wrist/forearm prior targets: anatomical OpenSim models (e.g. SkeletonTorque) define
    # pro_sup = 0 as fully supinated (palms forward, range [-0.6, +1.57]), whereas natural palms-inward
    # posture sits at mid-pronation (~0.85 * hi).
    q_prior_full = q0_full.copy()
    wrist_dofs_list: list[int] = []
    for ainfo in rc["arms"].values():
        hand_b = ainfo["hand"]
        for df in ainfo["wrist_dofs"]:
            qp = int(dof_to_qpos[df])
            if qp < 7:
                continue
            wrist_dofs_list.append(int(df))
            # Find owning body of this wrist/forearm joint
            j_match = [j for j in range(model.njnt) if int(model.jnt_dofadr[j]) == int(df)]
            j_body = int(model.jnt_bodyid[j_match[0]]) if j_match else hand_b
            lo_w, hi_w = float(q_lo_full[qp]), float(q_hi_full[qp])
            if j_body != hand_b and lo_w < 0.0 and hi_w > 1.2 and hi_w > 2.0 * abs(lo_w):
                q_prior_full[qp] = 0.85 * hi_w
    wrist_dofs_all = np.array(wrist_dofs_list, dtype=int)
    wrist_qpos_all = dof_to_qpos[wrist_dofs_all] if len(wrist_dofs_all) > 0 else np.zeros(0, dtype=int)

    # Pre-pack arm vs trunk/leg sphere pairs as compact arrays for fast vectorized checks
    arm_sphere_packs: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    for side, ainfo in rc["arms"].items():
        pack = []
        for ab in ainfo["check_bodies"]:
            sph = body_spheres.get(ab)
            if sph:
                pack.append((ab, np.asarray([c for c, _ in sph]), np.asarray([r for _, r in sph])))
        arm_sphere_packs[side] = pack
    tl_sphere_pack: list[tuple[int, np.ndarray, np.ndarray]] = []
    for tb in trunk_leg_bodies:
        sph = body_spheres.get(tb)
        if sph:
            tl_sphere_pack.append((tb, np.asarray([c for c, _ in sph]), np.asarray([r for _, r in sph])))

    q_traj = np.zeros((T, nq), dtype=np.float64)
    prev_foot_xy = [np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)]

    # Frame-0 initialization (bent knees & elbows to avoid straight-limb singularities!)
    q = q0_full.copy()
    q[0] = float(targets["pelvis_xy_tgt"][0, 0])
    q[1] = float(targets["pelvis_xy_tgt"][0, 1])
    # Place root_z so pelvis starts at pelvis_z_tgt[0]
    root_minus_pel_z = float(rc["p0"][rc["root"], 2] - rc["p0"][pel_b, 2])
    q[2] = float(targets["pelvis_z_tgt"][0]) + root_minus_pel_z
    R_root_init = targets["R_tgt"]["pelvis"][0] if (pel_b == rc["root"] and has_wp) else targets["R_tgt"]["chest"][0]
    q[3:7] = _mat_to_quat_np(R_root_init)
    for side in ("left", "right"):
        linfo = rc["legs"][side]
        if linfo["knee_qpos"] >= 7:
            k0_rad = max(0.18, float(targets["h_knee_flex_rad"][side][0]))
            q[linfo["knee_qpos"]] = np.clip(
                q0_full[linfo["knee_qpos"]] + linfo["knee_flex_sign"] * k0_rad,
                linfo["knee_lo"], linfo["knee_hi"],
            )
    for side, ainfo in rc["arms"].items():
        if ainfo["elbow_qpos"] >= 7:
            q[ainfo["elbow_qpos"]] = np.clip(
                q0_full[ainfo["elbow_qpos"]] + ainfo["elbow_flex_dir"] * 0.35,
                ainfo["elbow_lo"], ainfo["elbow_hi"],
            )
    if len(wrist_qpos_all) > 0:
        q[wrist_qpos_all] = q_prior_full[wrist_qpos_all]
    _clamp_q(q)

    def _add_term(H: np.ndarray, g: np.ndarray, J: np.ndarray, r: np.ndarray, w: float) -> None:
        # Normal equations accumulation for min_dq 0.5 * w * ||J dq - r||^2
        H += w * (J.T @ J)
        g += w * (J.T @ r)

    for t in range(T):
        q_prev = q_traj[t - 1] if t > 0 else None
        if q_prev is not None:
            q = q_prev.copy()

        n_s1 = (s1_steps * 2) if t == 0 else s1_steps
        n_s2 = (s2_steps + 4) if t == 0 else s2_steps

        for stage in (1, 2):
            n_it = n_s1 if stage == 1 else n_s2
            for _it in range(n_it):
                d.qpos[:] = q
                mj.mj_kinematics(model, d)
                mj.mj_comPos(model, d)
                if stage == 2:
                    mj.mj_collision(model, d)

                H = np.zeros((nv, nv), dtype=np.float64)
                g = np.zeros(nv, dtype=np.float64)

                # --- 1. Chest 3D orientation (primary upright & heading anchor) ---
                mj.mj_jacBody(model, d, jp_a, jr_a, ch_b)
                R_ch = d.xmat[ch_b].reshape(3, 3)
                e_ch = _so3_log_np(targets["R_tgt"]["chest"][t] @ R_ch.T)
                w_ch = 8.5 if (ch_b != pel_b or not has_wp) else 7.0
                _add_term(H, g, jr_a, e_ch, w_ch)

                # --- 2. Pelvis orientation ---
                mj.mj_jacBody(model, d, jp_b, jr_b, pel_b)
                R_pel = d.xmat[pel_b].reshape(3, 3)
                e_pel = _so3_log_np(targets["R_tgt"]["pelvis"][t] @ R_pel.T)
                if ch_b == pel_b:
                    # Leg-only single-torso rig (Berkeley Humanoid): blend chest (8.5) + pelvis (2.0)
                    _add_term(H, g, jr_b, e_pel, 2.0)
                elif has_wp:
                    _add_term(H, g, jr_b, e_pel, 3.5)
                elif has_wy:
                    # Rigid pitch/roll torso with waist yaw (H1, H1-2, N1, R1, Booster T1):
                    # let chest own pitch/roll, while pelvis tracks human pelvis yaw cleanly!
                    _add_term(H, g, jr_b[:2, :], e_pel[:2], 0.25)
                    _add_term(H, g, jr_b[2:3, :], e_pel[2:3], 3.0)
                else:
                    # Fully locked waist (g1_nowaist): yield pitch/roll/yaw to chest
                    _add_term(H, g, jr_b, e_pel, 0.25)

                # --- 3. Pelvis world XY + soft Z ---
                p_pel = d.xpos[pel_b]
                w_xy = 5.0 if stage == 1 else 4.0
                w_z = 1.5 if stage == 1 else 0.5
                _add_term(H, g, jp_b[:2, :] / L, (targets["pelvis_xy_tgt"][t] - p_pel[:2]) / L, w_xy)
                _add_term(H, g, jp_b[2:3, :] / L, np.array([(targets["pelvis_z_tgt"][t] - p_pel[2]) / L]), w_z)

                # --- 4. Head orientation (decoupled onto head/neck DoFs only!) ---
                if head_b is not None and len(head_dofs_arr) > 0:
                    mj.mj_jacBody(model, d, jp_a, jr_a, head_b)
                    R_hd = d.xmat[head_b].reshape(3, 3)
                    e_hd = _so3_log_np(targets["R_tgt"]["head"][t] @ R_hd.T)
                    J_hd = np.zeros_like(jr_a)
                    J_hd[:, head_dofs_arr] = jr_a[:, head_dofs_arr]
                    _add_term(H, g, J_hd, e_hd, 1.5)

                # --- 5. Legs: thigh, shin, foot SO(3) + pelvis-relative scaled foot pos ---
                for side_i, side in enumerate(("left", "right")):
                    linfo = rc["legs"][side]
                    # Thigh SO(3)
                    tb = linfo["thigh"]
                    mj.mj_jacBody(model, d, jp_a, jr_a, tb)
                    e_th = _so3_log_np(targets["R_tgt"][f"{side}_thigh"][t] @ d.xmat[tb].reshape(3, 3).T)
                    _add_term(H, g, jr_a, e_th, 4.0)
                    # Shin SO(3)
                    sb = linfo["shin"]
                    mj.mj_jacBody(model, d, jp_a, jr_a, sb)
                    e_sh = _so3_log_np(targets["R_tgt"][f"{side}_shin"][t] @ d.xmat[sb].reshape(3, 3).T)
                    _add_term(H, g, jr_a, e_sh, 4.5)
                    # Foot SO(3) + pelvis-relative foot position
                    fb = linfo["foot"]
                    mj.mj_jacBody(model, d, jp_a, jr_a, fb)
                    e_ft = _so3_log_np(targets["R_tgt"][f"{side}_foot"][t] @ d.xmat[fb].reshape(3, 3).T)
                    _add_term(H, g, jr_a, e_ft, 4.0)
                    r_frel = (targets["v_foot_rel_tgt"][side][t] - (d.xpos[fb] - p_pel)) / L
                    _add_term(H, g, (jp_a - jp_b) / L, r_frel, 5.0 if stage == 1 else 3.5)

                    # Stage 2: Exact sole floor contact & world-XY stance anti-skate
                    if stage == 2:
                        z_sole, p_sole_w, _ = _sole_min(side_i)
                        in_st = bool(targets["stance"][side][t])
                        if z_sole < 0.0:
                            # Hard floor penetration barrier (ALL frames; prevents single-frame dip floating clip)
                            mj.mj_jac(model, d, jp_a, None, p_sole_w, fb)
                            _add_term(H, g, jp_a[2:3, :] / L, np.array([-z_sole / L]), 45.0)
                        elif in_st and z_sole > 0.002:
                            # Stance foot floor kiss (prevents floating stance foot)
                            mj.mj_jac(model, d, jp_a, None, p_sole_w, fb)
                            _add_term(H, g, jp_a[2:3, :] / L, np.array([-z_sole / L]), 10.0)

                        if t > 0 and in_st and bool(targets["stance"][side][t - 1]):
                            d_xy = prev_foot_xy[side_i] - d.xpos[fb, :2]
                            dn = float(np.linalg.norm(d_xy))
                            if dn > 0.05 * L:
                                d_xy = d_xy * (0.05 * L / dn)
                            mj.mj_jacBody(model, d, jp_a, None, fb)
                            _add_term(H, g, jp_a[:2, :] / L, d_xy / L, 5.5)

                # --- 6. Arms: T-pose-invariant bone-length vectors, DECOUPLED from root & waist! ---
                # In Stage 2, check which arm sides currently have a physics self-contact so collision
                # clearance strictly outranks an inside-hip hand target (OmniRetarget priority hierarchy).
                coll_arm_sides: set[str] = set()
                if stage == 2:
                    for ci in range(int(d.ncon)):
                        c = d.contact[ci]
                        b1 = int(model.geom_bodyid[c.geom1])
                        b2 = int(model.geom_bodyid[c.geom2])
                        if b1 > 0 and b2 > 0 and b1 != b2 and float(c.dist) < 0.002:
                            if b1 in all_arm_bodies:
                                coll_arm_sides.add(arm_body_to_side[b1])
                            if b2 in all_arm_bodies:
                                coll_arm_sides.add(arm_body_to_side[b2])
                p_ch = d.xpos[ch_b]
                for side, ainfo in rc["arms"].items():
                    if side not in targets["u_ua_h"]:
                        continue
                    m_arm = arm_masks[side]
                    if not m_arm.any():
                        continue
                    arm_scale_w = 0.35 if side in coll_arm_sides else 1.0
                    p_sh_r = p_ch + R_ch @ ainfo["sh_loc_in_chest"]
                    p_el_tgt = p_sh_r + ainfo["L_ua"] * targets["u_ua_h"][side][t]
                    p_hd_tgt = p_el_tgt + ainfo["L_fa"] * targets["u_fa_h"][side][t]

                    # Elbow position residual (only arm DoFs!)
                    eb = ainfo["elbow"]
                    mj.mj_jacBody(model, d, jp_a, None, eb)
                    jp_a[:, ~m_arm] = 0.0
                    _add_term(H, g, jp_a / L, (p_el_tgt - d.xpos[eb]) / L, 4.0 * arm_scale_w)

                    # Hand / virtual forearm-tip position residual (only arm DoFs!)
                    hb = ainfo["hand"]
                    p_hd_w = d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ ainfo["hand_loc"]
                    mj.mj_jac(model, d, jp_a, None, p_hd_w, hb)
                    jp_a[:, ~m_arm] = 0.0
                    _add_term(H, g, jp_a / L, (p_hd_tgt - p_hd_w) / L, 5.5 * arm_scale_w)

                # Vectorized wrist/forearm natural-posture prior
                if len(wrist_dofs_all) > 0:
                    H[wrist_dofs_all, wrist_dofs_all] += 0.35
                    g[wrist_dofs_all] += 0.35 * (q_prior_full[wrist_qpos_all] - q[wrist_qpos_all])

                # --- 7. Stage 2: OmniRetarget Self-Collision Repulsion ---
                if stage == 2:
                    # 7a. Real MuJoCo physics self-contacts (b1 > 0 and b2 > 0)
                    for ci in range(int(d.ncon)):
                        c = d.contact[ci]
                        b1 = int(model.geom_bodyid[c.geom1])
                        b2 = int(model.geom_bodyid[c.geom2])
                        if b1 == 0 or b2 == 0 or b1 == b2:
                            continue
                        if float(c.dist) >= 0.004:
                            continue
                        n_vec = c.frame[:3]
                        mj.mj_jac(model, d, jp_a, None, c.pos, b1)
                        mj.mj_jac(model, d, jp_b, None, c.pos, b2)
                        j_dist = (n_vec @ (jp_b - jp_a)) / L  # [nv]
                        b1_arm = b1 in all_arm_bodies
                        b2_arm = b2 in all_arm_bodies
                        if b1_arm != b2_arm:
                            s_arm = arm_body_to_side[b1 if b1_arm else b2]
                            j_dist[~arm_masks[s_arm]] = 0.0
                        r_push = min(0.025, 0.010 - float(c.dist)) / L
                        H += 30.0 * np.outer(j_dist, j_dist)
                        g += 30.0 * r_push * j_dist

                    # 7b. Vectorized visual+physical sphere clearance (arm distal bodies vs trunk/pelvis/thighs)
                    if tl_sphere_pack:
                        tl_c_list = []
                        tl_r_list = []
                        for tb, cs_loc, rs_loc in tl_sphere_pack:
                            tl_c_list.append(d.xpos[tb][None, :] + cs_loc @ d.xmat[tb].reshape(3, 3).T)
                            tl_r_list.append(rs_loc)
                        tl_c = np.vstack(tl_c_list)  # [M, 3]
                        tl_r = np.concatenate(tl_r_list)  # [M]
                        for side, pack in arm_sphere_packs.items():
                            if not pack:
                                continue
                            m_arm = arm_masks[side]
                            if not m_arm.any():
                                continue
                            for ab, cs_loc, rs_loc in pack:
                                ac = d.xpos[ab][None, :] + cs_loc @ d.xmat[ab].reshape(3, 3).T  # [K, 3]
                                diffs = ac[:, None, :] - tl_c[None, :, :]  # [K, M, 3]
                                dists = np.linalg.norm(diffs, axis=-1)  # [K, M]
                                min_ds = rs_loc[:, None] + tl_r[None, :] + 0.012
                                hit = dists < min_ds
                                if hit.any():
                                    ks, ms = np.nonzero(hit)
                                    for ki, mi in zip(ks, ms):
                                        dist = float(dists[ki, mi])
                                        n_dir = (
                                            diffs[ki, mi] / dist
                                            if dist > 1e-5
                                            else np.array([0.0, 1.0 if side == "left" else -1.0, 0.0])
                                        )
                                        mj.mj_jac(model, d, jp_a, None, ac[ki], ab)
                                        j_row = (n_dir @ jp_a) / L
                                        j_row[~m_arm] = 0.0
                                        r_push = (float(min_ds[ki, mi]) - dist) / L
                                        H += 12.0 * np.outer(j_row, j_row)
                                        g += 12.0 * r_push * j_row

                # --- 8. Vectorized temporal trust-region & neutral tie-breaker ---
                if q_prev is not None:
                    H[free_jnt_dofs, free_jnt_dofs] += vel_w_jnt
                    g[free_jnt_dofs] += vel_w_jnt * (q_prev[free_jnt_qpos] - q[free_jnt_qpos])
                    inv_L2 = 1.0 / (L * L)
                    H[0, 0] += 0.15 * inv_L2
                    H[1, 1] += 0.15 * inv_L2
                    H[2, 2] += 0.20 * inv_L2
                    g[0] += 0.15 * inv_L2 * (q_prev[0] - q[0])
                    g[1] += 0.15 * inv_L2 * (q_prev[1] - q[1])
                    g[2] += 0.20 * inv_L2 * (q_prev[2] - q[2])

                H[free_jnt_dofs, free_jnt_dofs] += neutral_w
                g[free_jnt_dofs] += neutral_w * (q_prior_full[free_jnt_qpos] - q[free_jnt_qpos])

                # --- 9. Exact active-set box-constrained LM QP step (prevents limit-clamp root drift!) ---
                H_sub = H[np.ix_(free_dofs, free_dofs)]
                g_sub = g[free_dofs]
                diag_idx = np.arange(len(free_dofs))
                H_sub[diag_idx, diag_idx] += np.maximum(1e-3, 1e-3 * np.diag(H_sub))

                dq_lo = np.full(len(free_dofs), -0.50, dtype=np.float64)
                dq_hi = np.full(len(free_dofs), 0.50, dtype=np.float64)
                # Freejoint translation & rotation trust-region bounds (first 6 entries of free_dofs are 0..5)
                dq_lo[:3] = -0.25 * L
                dq_hi[:3] = 0.25 * L
                dq_lo[3:6] = -0.45
                dq_hi[3:6] = 0.45
                # Exact joint limit & per-frame anti-flip bounds inside the QP!
                j_lo = q_lo_full[free_jnt_qpos] - q[free_jnt_qpos]
                j_hi = q_hi_full[free_jnt_qpos] - q[free_jnt_qpos]
                if q_prev is not None:
                    j_lo = np.maximum(j_lo, (q_prev[free_jnt_qpos] - 0.55) - q[free_jnt_qpos])
                    j_hi = np.minimum(j_hi, (q_prev[free_jnt_qpos] + 0.55) - q[free_jnt_qpos])
                dq_lo[free_jnt_sub] = np.maximum(-0.50, j_lo)
                dq_hi[free_jnt_sub] = np.minimum(0.50, j_hi)
                # Guarantee feasibility lo <= 0 <= hi against tiny float drift
                dq_lo = np.minimum(dq_lo, 0.0)
                dq_hi = np.maximum(dq_hi, 0.0)

                dq_sub = _solve_box_qp(H_sub, g_sub, dq_lo, dq_hi)

                dq = np.zeros(nv, dtype=np.float64)
                dq[free_dofs] = dq_sub
                mj.mj_integratePos(model, q, dq, 1.0)
                _clamp_q(q)
                if q_prev is not None:
                    q[7:] = np.clip(q[7:], q_prev[7:] - 0.55, q_prev[7:] + 0.55)
                    _clamp_q(q)

                if float(np.max(np.abs(dq_sub))) < 5e-4:
                    break

        q_traj[t] = q
        # Update previous stance foot XY for t + 1 anti-skate
        d.qpos[:] = q
        mj.mj_kinematics(model, d)
        prev_foot_xy[0] = d.xpos[rs.foot_l, :2].copy()
        prev_foot_xy[1] = d.xpos[rs.foot_r, :2].copy()

    # Light conditional smoothing on any residual high-acceleration joint spikes (preserves limits & fixed joints)
    if T >= 5:
        q_j = q_traj[:, 7:].copy()
        qdd = np.abs(q_j[2:] - 2.0 * q_j[1:-1] + q_j[:-2]) / (DT * DT)
        spike_mask = qdd > 180.0
        if spike_mask.any():
            q_sm = q_j.copy()
            q_sm[1:-1] = 0.25 * q_j[:-2] + 0.50 * q_j[1:-1] + 0.25 * q_j[2:]
            # Blend smoothly only around spike frames
            blend = np.zeros_like(q_j)
            blend[1:-1] = spike_mask.astype(np.float64) * 0.75
            q_traj[:, 7:] = np.clip((1.0 - blend) * q_j + blend * q_sm, q_lo_full[7:][None], q_hi_full[7:][None])

    return q_traj


# ---------------------------------------------------------------------------
# Upgraded PyTorch fallback (used ONLY when robot_model is None, e.g. pure-spec unit tests)
# ---------------------------------------------------------------------------

def _solve_torch_fallback(
    rs: KinTreeSpec,
    rc: dict,
    targets: dict,
    sole_pts: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    fixed_joints: dict[int, float] | None,
    iters: int,
    lr: float,
    device: torch.device,
) -> np.ndarray:
    T = targets["T"]
    L = float(rs.leg_length)
    rs_d = rs.to(device)
    pts_l = torch.tensor(sole_pts[0][0], dtype=torch.float32, device=device)
    rad_l = torch.tensor(sole_pts[0][1], dtype=torch.float32, device=device)
    pts_r = torch.tensor(sole_pts[1][0], dtype=torch.float32, device=device)
    rad_r = torch.tensor(sole_pts[1][1], dtype=torch.float32, device=device)

    pel_b, ch_b = rc["pelvis"], rc["chest"]
    root_minus_pel_z = float(rc["p0"][rc["root"], 2] - rc["p0"][pel_b, 2])
    q_init = rs_d.qpos0[None].repeat(T, 1).clone()
    q_init[:, 0] = torch.tensor(targets["pelvis_xy_tgt"][:, 0], dtype=torch.float32, device=device)
    q_init[:, 1] = torch.tensor(targets["pelvis_xy_tgt"][:, 1], dtype=torch.float32, device=device)
    q_init[:, 2] = torch.tensor(targets["pelvis_z_tgt"] + root_minus_pel_z, dtype=torch.float32, device=device)
    R_init_src = targets["R_tgt"]["pelvis"] if (pel_b == rc["root"] and rc["has_waist_pitch"]) else targets["R_tgt"]["chest"]
    q_root0 = np.stack([_mat_to_quat_np(R_init_src[t]) for t in range(T)], axis=0)
    q_init[:, 3:7] = torch.tensor(q_root0, dtype=torch.float32, device=device)

    lo = rs_d.q_lo[None].clone()
    hi = rs_d.q_hi[None].clone()
    for i, v in (fixed_joints or {}).items():
        lo[0, i] = hi[0, i] = float(v)
        q_init[:, rs_d.act_qpos_idx[i]] = float(v)
    # Bent-knee init to avoid straight-leg squat trap
    for side in ("left", "right"):
        li = rc["legs"][side]
        if li["knee_act"] >= 0 and li["knee_act"] not in (fixed_joints or {}):
            k_ang = np.maximum(0.18, targets["h_knee_flex_rad"][side]) * li["knee_flex_sign"]
            q_init[:, li["knee_qpos"]] = torch.tensor(
                np.clip(float(rs.qpos0[li["knee_qpos"]]) + k_ang, li["knee_lo"], li["knee_hi"]),
                dtype=torch.float32, device=device,
            )

    q_act = torch.nn.Parameter(q_init[:, rs_d.act_qpos_idx].clone())
    root_dxyz = torch.nn.Parameter(torch.zeros(T, 3, device=device))
    root_drot = torch.nn.Parameter(torch.zeros(T, 3, device=device))
    q0_act = rs_d.qpos0[rs_d.act_qpos_idx][None]

    R_tgt_t = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in targets["R_tgt"].items()}
    v_frel_t = {s: torch.tensor(v, dtype=torch.float32, device=device) for s, v in targets["v_foot_rel_tgt"].items()}
    u_ua_t = {s: torch.tensor(v, dtype=torch.float32, device=device) for s, v in targets["u_ua_h"].items()}
    u_fa_t = {s: torch.tensor(v, dtype=torch.float32, device=device) for s, v in targets["u_fa_h"].items()}
    stance_l = torch.tensor(targets["stance"]["left"][:-1] & targets["stance"]["left"][1:], dtype=torch.float32, device=device)
    stance_r = torch.tensor(targets["stance"]["right"][:-1] & targets["stance"]["right"][1:], dtype=torch.float32, device=device)

    def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        aw, ax, ay, az = a.unbind(-1)
        bw, bx, by, bz = b.unbind(-1)
        return torch.stack([
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ], dim=-1)

    def _rotvec_to_quat(rv: torch.Tensor) -> torch.Tensor:
        ang = rv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        half = 0.5 * ang
        return torch.cat([torch.cos(half), rv * (torch.sin(half) / ang)], dim=-1)

    opt = torch.optim.Adam([q_act, root_dxyz, root_drot], lr=lr)
    for step in range(iters):
        u = step / max(iters - 1, 1)
        lr_now = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * u)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad()
        q_clamped = q_act.clamp(lo, hi)
        q_full = q_init.clone()
        q_full[:, :3] = q_init[:, :3] + root_dxyz
        dq_r = _rotvec_to_quat(root_drot)
        q_r = _quat_mul(q_init[:, 3:7], dq_r)
        q_full[:, 3:7] = q_r / q_r.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        q_full[:, rs_d.act_qpos_idx] = q_clamped
        r_xpos, r_xmat, _, _ = kintree_fk(rs_d, q_full)

        loss = 4.0 * so3_log(r_xmat[:, ch_b].transpose(-1, -2) @ R_tgt_t["chest"]).pow(2).sum(-1).mean()
        w_p = 1.5 if rc["has_waist_pitch"] else 0.15
        loss = loss + w_p * so3_log(r_xmat[:, pel_b].transpose(-1, -2) @ R_tgt_t["pelvis"]).pow(2).sum(-1).mean()
        for side in ("left", "right"):
            li = rc["legs"][side]
            for part, w_o in (("thigh", 2.0), ("shin", 2.5), ("foot", 2.0)):
                b = li[part]
                loss = loss + w_o * so3_log(r_xmat[:, b].transpose(-1, -2) @ R_tgt_t[f"{side}_{part}"]).pow(2).sum(-1).mean()
            err_f = (r_xpos[:, li["foot"]] - r_xpos[:, pel_b] - v_frel_t[side]) / L
            loss = loss + 4.0 * err_f.pow(2).sum(-1).mean()
        for side, ai in rc["arms"].items():
            if side not in u_ua_t:
                continue
            sh_loc = torch.tensor(ai["sh_loc_in_chest"], dtype=torch.float32, device=device)
            p_sh = r_xpos[:, ch_b].detach() + torch.einsum("tij,j->ti", r_xmat[:, ch_b].detach(), sh_loc)
            p_el_t = p_sh + ai["L_ua"] * u_ua_t[side]
            p_hd_t = p_el_t + ai["L_fa"] * u_fa_t[side]
            hl = torch.tensor(ai["hand_loc"], dtype=torch.float32, device=device)
            p_hd = r_xpos[:, ai["hand"]] + torch.einsum("tij,j->ti", r_xmat[:, ai["hand"]], hl)
            loss = loss + 2.0 * ((r_xpos[:, ai["elbow"]] - p_el_t) / L).pow(2).sum(-1).mean()
            loss = loss + 3.0 * ((p_hd - p_hd_t) / L).pow(2).sum(-1).mean()
        zl = (r_xpos[:, rs_d.foot_l, 2:3] + (r_xmat[:, rs_d.foot_l, 2, :] @ pts_l.T) - rad_l[None]).min(dim=1).values
        zr = (r_xpos[:, rs_d.foot_r, 2:3] + (r_xmat[:, rs_d.foot_r, 2, :] @ pts_r.T) - rad_r[None]).min(dim=1).values
        loss = loss + 12.0 * ((torch.relu(-zl) / L).pow(2).mean() + (torch.relu(-zr) / L).pow(2).mean())
        if T > 1:
            dl = (r_xpos[1:, rs_d.foot_l, :2] - r_xpos[:-1, rs_d.foot_l, :2]) / L
            dr = (r_xpos[1:, rs_d.foot_r, :2] - r_xpos[:-1, rs_d.foot_r, :2]) / L
            loss = loss + 3.0 * ((dl.pow(2).sum(-1) * stance_l).mean() + (dr.pow(2).sum(-1) * stance_r).mean())
            loss = loss + 0.30 * (q_clamped[1:] - q_clamped[:-1]).pow(2).mean()
            loss = loss + 0.80 * ((root_dxyz[1:] - root_dxyz[:-1]) / L).pow(2).sum(-1).mean()
        if T > 2:
            dq2 = q_clamped[2:] - 2.0 * q_clamped[1:-1] + q_clamped[:-2]
            loss = loss + 1.00 * dq2.pow(2).mean()
        loss = loss + 0.40 * (root_dxyz[:, :2] / L).pow(2).sum(-1).mean()
        loss = loss + 0.01 * (q_clamped - q0_act).pow(2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            q_act.clamp_(lo, hi)

    with torch.no_grad():
        q_final = q_init.clone()
        q_final[:, :3] = q_init[:, :3] + root_dxyz
        dq_r = _rotvec_to_quat(root_drot)
        q_r = _quat_mul(q_init[:, 3:7], dq_r)
        q_final[:, 3:7] = q_r / q_r.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        q_final[:, rs_d.act_qpos_idx] = q_act.clamp(lo, hi)
    return q_final.cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# 6-Metric Forensic Retarget Quality Auditor
# ---------------------------------------------------------------------------

def audit_retarget_quality(
    hs: KinTreeSpec,
    rs: KinTreeSpec,
    hc: dict,
    rc: dict,
    targets: dict,
    q_traj: np.ndarray,
    v_traj: np.ndarray,
    sole_pts: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    model: mj.MjModel | None = None,
    fixed_joints: dict[int, float] | None = None,
) -> dict:
    """Compute all 6 biomechanical & physical quality metrics and pass/fail flags."""
    T = len(q_traj)
    q_t = torch.tensor(q_traj, dtype=torch.float32)
    with torch.no_grad():
        r_xp_t, r_xm_t, _, _ = kintree_fk(rs, q_t)
    r_p = r_xp_t.numpy().astype(np.float64)
    r_R = r_xm_t.numpy().astype(np.float64)

    # Sole heights
    (pl, rl), (pr, rr) = sole_pts
    zl = (r_p[:, rs.foot_l, 2:3] + np.einsum("tk,mk->tm", r_R[:, rs.foot_l, 2, :], pl) - rl[None]).min(axis=1)
    zr = (r_p[:, rs.foot_r, 2:3] + np.einsum("tk,mk->tm", r_R[:, rs.foot_r, 2, :], pr) - rr[None]).min(axis=1)
    sole_min = np.minimum(zl, zr)
    min_sole_z_cm = float(sole_min.min()) * 100.0
    float_p50_cm = float(np.median(sole_min)) * 100.0

    # 1. Chest 3D rotation error, signed pitch bias, and yaw RMS
    ch_b = rc["chest"]
    R_ch_tgt = targets["R_tgt"]["chest"]
    R_ch_r0 = rc["R0"][ch_b]
    ch_errs_deg = np.zeros(T, dtype=np.float64)
    pitch_diffs = np.zeros(T, dtype=np.float64)
    yaw_diffs = np.zeros(T, dtype=np.float64)
    for t in range(T):
        ch_errs_deg[t] = math.degrees(float(np.linalg.norm(_so3_log_np(R_ch_tgt[t] @ r_R[t, ch_b].T))))
        # Neutral-aligned world rotations (identity at qpos0)
        R_h_al = R_ch_tgt[t] @ R_ch_r0.T
        R_r_al = r_R[t, ch_b] @ R_ch_r0.T
        ph, yh = _rot_pitch_yaw_np(R_h_al)
        pr_a, yr = _rot_pitch_yaw_np(R_r_al)
        pitch_diffs[t] = math.degrees(pr_a - ph)
        yaw_diffs[t] = math.degrees(float(_wrap_angle(yr - yh)))
    chest_rot_err_deg = float(np.mean(ch_errs_deg))
    chest_rot_p95_deg = float(np.percentile(ch_errs_deg, 95))
    chest_pitch_bias_deg = float(np.mean(pitch_diffs))
    chest_yaw_rms_deg = float(np.sqrt(np.mean(yaw_diffs ** 2)))

    # 2. Knee flexion MAE & correlation (exact hinge angle, invariant to URDF origin offsets!)
    knee_maes = []
    knee_corrs = []
    h_knee_ranges = []
    for side in ("left", "right"):
        li = rc["legs"][side]
        if li["knee_qpos"] >= 7:
            r_knee_deg = np.degrees(
                li["knee_flex_sign"] * (q_traj[:, li["knee_qpos"]] - float(rs.qpos0[li["knee_qpos"]]))
            )
        else:
            r_knee_deg = _segment_bend_deg(r_p[:, li["thigh"]], r_p[:, li["shin"]], r_p[:, li["foot"]])
        h_knee_deg = np.degrees(targets["h_knee_flex_rad"][side])
        knee_maes.append(float(np.mean(np.abs(r_knee_deg - h_knee_deg))))
        h_rng = float(np.percentile(h_knee_deg, 95) - np.percentile(h_knee_deg, 5))
        h_knee_ranges.append(h_rng)
        if h_rng >= 15.0 and np.std(r_knee_deg) > 1e-3 and np.std(h_knee_deg) > 1e-3:
            c = float(np.corrcoef(r_knee_deg, h_knee_deg)[0, 1])
            knee_corrs.append(c if math.isfinite(c) else 0.0)
        elif h_rng >= 15.0:
            knee_corrs.append(0.0)
        else:
            knee_corrs.append(1.0)
    knee_flex_mae_deg = float(np.mean(knee_maes))
    knee_corr = float(np.min(knee_corrs))  # worst leg (catches single-leg failures!)
    h_knee_range_max = float(max(h_knee_ranges))

    # 3. Upper-arm direction error & elbow flexion MAE
    ua_errs = []
    el_maes = []
    for side, ai in rc["arms"].items():
        if side not in targets["u_ua_h"]:
            continue
        p_sh_r = r_p[:, ch_b] + np.einsum("tij,j->ti", r_R[:, ch_b], ai["sh_loc_in_chest"])
        p_el_r = r_p[:, ai["elbow"]]
        p_hd_r = r_p[:, ai["hand"]] + np.einsum("tij,j->ti", r_R[:, ai["hand"]], ai["hand_loc"])
        v_ua = p_el_r - p_sh_r
        u_ua_r = v_ua / np.maximum(np.linalg.norm(v_ua, axis=-1, keepdims=True), 1e-8)
        cos_u = np.clip(np.sum(u_ua_r * targets["u_ua_h"][side], axis=-1), -1.0, 1.0)
        ua_errs.append(float(np.mean(np.degrees(np.arccos(cos_u)))))
        r_el_deg = _segment_bend_deg(p_sh_r, p_el_r, p_hd_r)
        el_maes.append(float(np.mean(np.abs(r_el_deg - targets["h_elbow_flex_deg"][side]))))
    has_arms = len(ua_errs) > 0
    upper_arm_err_deg = float(np.mean(ua_errs)) if has_arms else 0.0
    elbow_flex_mae_deg = float(np.mean(el_maes)) if has_arms else 0.0

    # 4. Stance foot skate (cm/s) measured strictly on human-stance frames (excludes low mid-swing feet!)
    skate_vals = []
    for side, fb, z_sole in (("left", rs.foot_l, zl), ("right", rs.foot_r, zr)):
        if T > 1:
            h_st = targets["stance"][side][:-1] & targets["stance"][side][1:]
            r_st = (z_sole[:-1] < 0.025) & (z_sole[1:] < 0.025)
            mask = h_st & r_st
            if not mask.any():
                mask = h_st if h_st.any() else ((z_sole[:-1] < 0.015) & (z_sole[1:] < 0.015))
            if mask.any():
                v_xy = np.linalg.norm(r_p[1:, fb, :2] - r_p[:-1, fb, :2], axis=-1) / DT
                skate_vals.append(float(np.mean(v_xy[mask])) * 100.0)
    foot_skate_cm_s = float(np.mean(skate_vals)) if skate_vals else 0.0

    # 5. Self-collision check (physics d.contact + visual bounding-sphere arm-vs-body overlap)
    self_coll_max_mm = 0.0
    self_coll_frames = 0
    if model is not None:
        d_c = mj.MjData(model)
        mj.mj_resetData(model, d_c)
        mj.mj_forward(model, d_c)
        body_spheres = _build_body_spheres(model, d_c)
        trunk_leg_bodies = sorted(set(
            [rc["pelvis"], rc["chest"]]
            + rc["waist_bodies"]
            + [rc["legs"]["left"]["thigh"], rc["legs"]["right"]["thigh"]]
        ))
        step_stride = max(1, T // 150)  # check up to 150 evenly spaced frames (fast & dense)
        n_chk = 0
        for t in range(0, T, step_stride):
            n_chk += 1
            d_c.qpos[:] = q_traj[t]
            mj.mj_kinematics(model, d_c)
            mj.mj_comPos(model, d_c)
            mj.mj_collision(model, d_c)
            worst_t_mm = 0.0
            for ci in range(int(d_c.ncon)):
                c = d_c.contact[ci]
                b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
                if b1 > 0 and b2 > 0 and b1 != b2 and float(c.dist) < 0.0:
                    worst_t_mm = max(worst_t_mm, -float(c.dist) * 1000.0)
            # Also check visual arm-vs-trunk/thigh penetration
            for side, ainfo in rc["arms"].items():
                for ab in ainfo["check_bodies"]:
                    a_sph = body_spheres.get(ab)
                    if not a_sph:
                        continue
                    Ra = d_c.xmat[ab].reshape(3, 3)
                    pa = d_c.xpos[ab]
                    for tb in trunk_leg_bodies:
                        t_sph = body_spheres.get(tb)
                        if not t_sph:
                            continue
                        Rt = d_c.xmat[tb].reshape(3, 3)
                        pt = d_c.xpos[tb]
                        for ca_loc, ra in a_sph:
                            ca_w = pa + Ra @ ca_loc
                            for ct_loc, rt in t_sph:
                                ct_w = pt + Rt @ ct_loc
                                pen = (ra + rt) - float(np.linalg.norm(ca_w - ct_w))
                                if pen > 0.0:
                                    worst_t_mm = max(worst_t_mm, pen * 1000.0)
            self_coll_max_mm = max(self_coll_max_mm, worst_t_mm)
            if worst_t_mm > 5.0:
                self_coll_frames += 1
        self_coll_frac = self_coll_frames / max(n_chk, 1)
    else:
        self_coll_frac = 0.0

    # 6. Legacy landmark error, joint limit clip fraction, and peak joint velocity
    common = targets["common"]
    r_root = r_p[:, rs.root_body]
    lm_errs = [
        float(np.mean(np.linalg.norm(r_p[:, rc["lm"][k]] - r_root - targets["h_rel_legacy"][k], axis=-1))) * 100.0
        for k in common
    ]
    landmark_err_cm = float(np.mean(lm_errs)) if lm_errs else 0.0

    act_qpos = rs.act_qpos_idx.cpu().numpy().astype(int)
    q_lo = rs.q_lo.cpu().numpy().astype(np.float64)
    q_hi = rs.q_hi.cpu().numpy().astype(np.float64)
    free_idx = [i for i in range(rs.n_act) if i not in (fixed_joints or {})]
    if free_idx:
        q_act_f = q_traj[:, act_qpos[free_idx]]
        clip_frac = float(np.mean((q_act_f <= q_lo[free_idx][None] + 1e-3) | (q_act_f >= q_hi[free_idx][None] - 1e-3)))
    else:
        clip_frac = 0.0
    max_qd = float(np.abs(v_traj[:, 6:]).max()) if rs.nv > 6 else 0.0

    # Explicit pass/fail gate (detects every class of artifact seen visually!)
    fail_reasons: list[str] = []
    if chest_rot_err_deg > 20.0:
        fail_reasons.append(f"chest_rot={chest_rot_err_deg:.1f}deg")
    if abs(chest_pitch_bias_deg) > 15.0:
        fail_reasons.append(f"pitch_bias={chest_pitch_bias_deg:+.1f}deg")
    if chest_yaw_rms_deg > 18.0:
        fail_reasons.append(f"yaw_rms={chest_yaw_rms_deg:.1f}deg")
    if knee_flex_mae_deg > 22.0:
        fail_reasons.append(f"knee_mae={knee_flex_mae_deg:.1f}deg")
    if h_knee_range_max >= 20.0 and knee_corr < 0.70:
        fail_reasons.append(f"knee_corr={knee_corr:.2f}")
    if has_arms and upper_arm_err_deg > 28.0:
        fail_reasons.append(f"arm_err={upper_arm_err_deg:.1f}deg")
    if has_arms and elbow_flex_mae_deg > 30.0:
        fail_reasons.append(f"elbow_mae={elbow_flex_mae_deg:.1f}deg")
    if max_qd > 25.0:
        fail_reasons.append(f"max_qd={max_qd:.1f}")
    if min_sole_z_cm < -0.8:
        fail_reasons.append(f"sole_pen={min_sole_z_cm:.2f}cm")
    if float_p50_cm > 4.5:
        fail_reasons.append(f"float={float_p50_cm:.1f}cm")
    if foot_skate_cm_s > 25.0:
        fail_reasons.append(f"skate={foot_skate_cm_s:.1f}cm/s")
    if self_coll_max_mm > 15.0 and self_coll_frac > 0.10:
        fail_reasons.append(f"self_coll={self_coll_max_mm:.0f}mm({self_coll_frac * 100:.0f}%)")

    return {
        "landmarks_used": common,
        "landmark_err_cm": round(landmark_err_cm, 2),
        "clip_frac": round(clip_frac, 4),
        "foot_skate_cm_s": round(foot_skate_cm_s, 2),
        "min_sole_z_cm": round(min_sole_z_cm, 2),
        "float_p50_cm": round(float_p50_cm, 2),
        "max_qd": round(max_qd, 2),
        "chest_rot_err_deg": round(chest_rot_err_deg, 2),
        "chest_rot_p95_deg": round(chest_rot_p95_deg, 2),
        "chest_pitch_bias_deg": round(chest_pitch_bias_deg, 2),
        "chest_yaw_rms_deg": round(chest_yaw_rms_deg, 2),
        "knee_flex_mae_deg": round(knee_flex_mae_deg, 2),
        "knee_corr": round(knee_corr, 3),
        "upper_arm_err_deg": round(upper_arm_err_deg, 2),
        "elbow_flex_mae_deg": round(elbow_flex_mae_deg, 2),
        "self_coll_max_mm": round(self_coll_max_mm, 1),
        "self_coll_frac": round(self_coll_frac, 3),
        "quality_pass": len(fail_reasons) == 0,
        "fail_reasons": fail_reasons,
    }


# ---------------------------------------------------------------------------
# Main public entry point
# ---------------------------------------------------------------------------

def retarget_clip(
    human_spec: KinTreeSpec,
    robot_spec: KinTreeSpec,
    human_qpos: np.ndarray,
    iters: int = 100,
    lr: float = 0.08,
    device: str = "cpu",
    robot_model: mj.MjModel | None = None,
    robot_landmarks: dict[str, str] | None = None,
    fixed_joints: dict[int, float] | None = None,
    ground_init: bool = True,
) -> dict:
    """Retarget a human reference clip [T_h, 59] onto ``robot_spec`` in Froude time.

    When ``robot_model`` is provided (default for all production baking/building), runs the fast
    two-stage sequential MuJoCo analytic-Jacobian LM solver (GMR orientation + bone-length scaling +
    OmniRetarget floor/anti-skate/self-collision constraints). Falls back to upgraded PyTorch IK when
    ``robot_model`` is None (for lightweight spec-only unit tests).
    """
    del ground_init  # Always starts grounded using exact pelvis height above soles
    hs = human_spec.to(torch.device("cpu"))
    rs = robot_spec.to(torch.device("cpu"))
    # Auto-detect equality-locked joints (e.g. unitree_g1_nowaist, unitree_g1_nowrist) if caller didn't pass fixed_joints
    if fixed_joints is None and robot_model is not None and int(robot_model.neq) > 0:
        from kinpi.kintree_variants import detect_locked_state
        active_m, q_lock_m = detect_locked_state(robot_model, rs)
        if not bool(active_m.all()):
            fixed_joints = {int(i): float(q_lock_m[i]) for i in np.flatnonzero(~active_m)}
    hc = detect_chains(hs)
    rc = detect_chains(rs, model=robot_model, landmarks=robot_landmarks, fixed_joints=fixed_joints)
    sole_pts = _foot_sole_support_np(rs, robot_model)
    targets = _extract_human_targets(hs, rs, hc, rc, human_qpos)
    T = targets["T"]

    if robot_model is not None:
        q_traj = _solve_lm_mujoco(rs, rc, targets, robot_model, sole_pts, fixed_joints, iters=iters)
    else:
        q_traj = _solve_torch_fallback(
            rs, rc, targets, sole_pts, fixed_joints, iters=iters, lr=lr, device=torch.device(device)
        )

    # Constant per-clip vertical placement so 5th-percentile stance sole kisses z = 0
    # and no frame penetrates deeper than 5 mm (preserves exact vertical CoM accelerations!)
    with torch.no_grad():
        r_xp_t, r_xm_t, _, _ = kintree_fk(rs, torch.tensor(q_traj, dtype=torch.float32))
    r_p = r_xp_t.numpy().astype(np.float64)
    r_R = r_xm_t.numpy().astype(np.float64)
    (pl, rl), (pr, rr) = sole_pts
    zl = (r_p[:, rs.foot_l, 2:3] + np.einsum("tk,mk->tm", r_R[:, rs.foot_l, 2, :], pl) - rl[None]).min(axis=1)
    zr = (r_p[:, rs.foot_r, 2:3] + np.einsum("tk,mk->tm", r_R[:, rs.foot_r, 2, :], pr) - rr[None]).min(axis=1)
    sole_min = np.minimum(zl, zr)
    z_p05 = float(np.quantile(sole_min, 0.05))
    z_abs_min = float(sole_min.min())
    dz_ground = max(-z_p05, -z_abs_min - 0.005)
    q_traj[:, 2] += dz_ground

    # Exact 30 Hz finite-difference qvel [T, nv]
    q_np = q_traj.astype(np.float32)
    v_np = np.zeros((T, rs.nv), dtype=np.float32)
    if T > 1:
        v_np[:-1, :3] = (q_np[1:, :3] - q_np[:-1, :3]) / DT
        q_t = torch.tensor(q_np, dtype=torch.float32)
        R0 = quat_to_mat(q_t[:-1, 3:7])
        R1 = quat_to_mat(q_t[1:, 3:7])
        v_np[:-1, 3:6] = (so3_log(R0.transpose(-1, -2) @ R1) / DT).numpy()
        v_np[:-1, 6:] = (q_np[1:, 7:] - q_np[:-1, 7:]) / DT
        v_np[-1] = v_np[-2]

    metrics = audit_retarget_quality(
        hs, rs, hc, rc, targets, q_traj, v_np, sole_pts, model=robot_model, fixed_joints=fixed_joints
    )
    return {
        "qpos": q_np,
        "qvel": v_np,
        **metrics,
    }
