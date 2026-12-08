"""Morphology variant bank for KinTree-Pi: multi-body pooling, variable-DoF physical locking +
token masking + kinematic-tree contraction, and continuous Buckingham-Pi augmentation.

Unifies two capabilities in one GPU-gatherable bank per topology:
  1. Multi-body pooling (e.g., all 40 training humans in ONE batched MJWarp simulation pool and
     replay buffer -> mixed bodies in every WM & imagination batch, zero oscillation).
  2. Variable-DoF cross-embodiment augmentation:
       - Discrete physical locking + ``joint_mask`` token dropping + exact kinematic-tree contraction
         (recomputed ``tree_dist``, ``tree_rel``, and contracted ``off_parent`` on surviving joints),
         spanning ~12 to 52 active tokens on humans so ``KinTreePolicy`` natively generalizes across
         diverse humanoid DoF counts (Berkeley 12, H1 19, OP3 20, T1/N1 23, H1-2/R1 26-29, G1 29,
         Apollo/Talos 32, humans 52).
       - Continuous dimensionless Buckingham-Pi jitter (segment mass shares with fixed total mass,
         CoM offset / L, kp0 / MgL, tau_max / MgL, armature / ML^2, foot box extents / L) with exact
         recomputed joint-space inertia M_jj so every physical token stays truthful.
       - Nominal anchor fraction (default 25%) protecting in-distribution tracking accuracy.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import re

import mujoco as mj
import numpy as np
import torch

from kinpi.kintree import BODY_COND_COLS, BODY_COND_PER_ACT, G, MAX_TREE_DIST, PHYS_DIM, KinTreeSpec


def detect_locked_state(m: mj.MjModel, spec: KinTreeSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(active_mask [n_act] bool, q_lock [n_act] float32)`` for any MJCF.

    Marks an actuator inactive (``False``) when either:
      1. Its joint is locked by an active single-joint ``mjEQ_JOINT`` equality (e.g.,
         ``unitree_g1_nowaist``, ``unitree_g1_nowrist``), with ``q_lock = eq_data[e, 0]``.
      2. Its body is not a descendant of ``spec.root_body`` (e.g., ``unitree_r1``'s 5 dummy
         world-attached actuators hovering at ``pos="0 0 20"``), with ``q_lock = qpos0``.
    """
    locked_target: dict[int, float] = {}
    for e in range(m.neq):
        if int(m.eq_type[e]) == int(mj.mjtEq.mjEQ_JOINT) and int(m.eq_active0[e]) != 0:
            j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
            if j2 < 0:
                locked_target[j1] = float(m.eq_data[e, 0])

    below_root = spec.fk_below_root.detach().cpu().numpy()
    act_body = spec.act_body.detach().cpu().numpy()
    act_qpos = spec.act_qpos_idx.detach().cpu().numpy()
    active = np.ones(spec.n_act, dtype=bool)
    q_lock = m.qpos0[act_qpos].astype(np.float32).copy()
    for i, j in enumerate(spec.act_jnt):
        ji = int(j)
        if ji in locked_target:
            active[i] = False
            q_lock[i] = float(locked_target[ji])
        elif below_root[int(act_body[i])] < 0.5:
            active[i] = False
            q_lock[i] = float(m.qpos0[int(act_qpos[i])])
    return active, q_lock


def detect_locked_actuators(m: mj.MjModel, spec: KinTreeSpec) -> np.ndarray:
    """Return boolean ``active_mask [n_act]`` (False for equality-locked or non-root-descendant actuators)."""
    return detect_locked_state(m, spec)[0]


def contract_tree_for_mask(
    m: mj.MjModel,
    d: mj.MjData,
    spec: KinTreeSpec,
    active_mask: np.ndarray,
    sub_mass: np.ndarray,
    sub_com: np.ndarray,
    kp0: np.ndarray,
    tau_max: np.ndarray,
    armature: np.ndarray,
    eff_I: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recompute contracted ``(tree_dist, tree_rel, phys_tokens)`` on the surviving active joints.

    Locked joints (``active_mask == False``) are removed from the graph so every active child connects
    directly to its nearest surviving active ancestor (or root). A 52-DoF human with 23 joints locked
    therefore presents the exact shortest-path distances, topological relations, and ``off_parent``
    vectors of a native 29-DoF robot, with zero dead holes.
    """
    if spec.pelvis_body != spec.root_body:
        raise NotImplementedError(
            f"contract_tree_for_mask({spec.name}): locked-joint tree contraction is not supported on "
            f"inverted-root rigs where pelvis_body ({spec.pelvis_body}) != root_body ({spec.root_body})."
        )
    n_act = spec.n_act
    n_tok = 1 + n_act
    act_jnt = spec.act_jnt
    act_body = spec.act_body.cpu().numpy()
    root_body = spec.root_body
    root_R = d.xmat[root_body].reshape(3, 3)
    root_p = d.xpos[root_body]
    mass = float(m.body_mass[1:].sum())
    L = spec.leg_length
    mgl = mass * G * L
    ml2 = mass * L * L

    # Build contracted actuator parent pointer over active joints only
    body_to_active: dict[int, list[int]] = {}
    for idx in range(n_act):
        if active_mask[idx]:
            body_to_active.setdefault(int(act_body[idx]), []).append(idx)

    act_parent = np.full(n_act, -1, dtype=np.int64)
    for idx in range(n_act):
        if not active_mask[idx]:
            continue
        b = int(act_body[idx])
        same = body_to_active[b]
        pos_in_b = same.index(idx)
        if pos_in_b > 0:
            act_parent[idx] = same[pos_in_b - 1]
        else:
            p = int(m.body_parentid[b])
            while p > root_body and p not in body_to_active:
                p = int(m.body_parentid[p])
            act_parent[idx] = body_to_active[p][-1] if p in body_to_active else -1

    # Shortest-path distance & topological relation over {0 (root)} U {active tokens}
    adj: list[list[int]] = [[] for _ in range(n_tok)]
    anc_sets: list[set[int]] = [set() for _ in range(n_tok)]
    branch_id = np.full(n_tok, -1, dtype=np.int64)
    for idx in range(n_act):
        if not active_mask[idx]:
            continue
        t_i = idx + 1
        t_p = 0 if act_parent[idx] < 0 else int(act_parent[idx]) + 1
        adj[t_i].append(t_p)
        adj[t_p].append(t_i)

    for idx in range(n_act):
        if not active_mask[idx]:
            continue
        t_i = idx + 1
        cur = t_i
        while cur > 0:
            p = 0 if act_parent[cur - 1] < 0 else int(act_parent[cur - 1]) + 1
            anc_sets[t_i].add(p)
            if p == 0:
                branch_id[t_i] = cur
            cur = p

    dist = np.full((n_tok, n_tok), MAX_TREE_DIST, dtype=np.int64)
    active_toks = [0] + [idx + 1 for idx in range(n_act) if active_mask[idx]]
    for s in active_toks:
        dist[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[s, v] > dist[s, u] + 1:
                    dist[s, v] = dist[s, u] + 1
                    q.append(v)
    dist = np.minimum(dist, MAX_TREE_DIST)

    rel = np.full((n_tok, n_tok), 5, dtype=np.int64)
    for i in active_toks:
        for j in active_toks:
            if i == j:
                rel[i, j] = 0
            elif i == 0 or j == 0:
                rel[i, j] = 1
            elif j in anc_sets[i]:
                rel[i, j] = 2
            elif i in anc_sets[j]:
                rel[i, j] = 3
            elif branch_id[i] == branch_id[j]:
                rel[i, j] = 4
            else:
                rel[i, j] = 5

    # Recompute phys_tokens using contracted parent anchor and exact variant physics
    anchor_w = np.stack([d.xanchor[j] for j in act_jnt], 0)
    axis_w = np.stack([d.xaxis[j] for j in act_jnt], 0)
    is_foot = spec.is_foot_chain.cpu().numpy()
    q_lo = spec.q_lo.cpu().numpy()
    q_hi = spec.q_hi.cpu().numpy()
    phys = np.zeros((n_act, PHYS_DIM), dtype=np.float32)
    for idx, j in enumerate(act_jnt):
        b = int(act_body[idx])
        p_idx = int(act_parent[idx]) if active_mask[idx] else -1
        p_anchor = root_p if p_idx < 0 else anchor_w[p_idx]
        phys[idx, 0:3] = root_R.T @ axis_w[idx]
        phys[idx, 3:6] = (root_R.T @ (anchor_w[idx] - root_p)) / L
        phys[idx, 6:9] = (root_R.T @ (anchor_w[idx] - p_anchor)) / L
        phys[idx, 9] = np.log(max(sub_mass[b] / mass, 1e-4))
        phys[idx, 10:13] = (root_R.T @ (sub_com[b] - anchor_w[idx])) / L
        phys[idx, 13] = np.log(max(eff_I[idx] / ml2, 1e-6))
        phys[idx, 14] = np.log1p(max(armature[idx] / ml2, 0.0) * 1e3)
        phys[idx, 15] = np.log(max(kp0[idx] / mgl, 1e-4))
        phys[idx, 16] = is_foot[idx]
        phys[idx, 17] = np.log(max(tau_max[idx] / mgl, 1e-4))
        phys[idx, 18] = q_lo[idx]
        phys[idx, 19] = q_hi[idx]

    return dist, rel, phys


def _subtree_mass_com(m: mj.MjModel, d: mj.MjData) -> tuple[np.ndarray, np.ndarray]:
    sub_mass = m.body_mass.astype(np.float64).copy()
    sub_mpos = (m.body_mass[:, None] * d.xipos).astype(np.float64)
    for b in range(m.nbody - 1, 0, -1):
        p = int(m.body_parentid[b])
        if p > 0:
            sub_mass[p] += sub_mass[b]
            sub_mpos[p] += sub_mpos[b]
    sub_com = sub_mpos / np.maximum(sub_mass[:, None], 1e-8)
    return sub_mass, sub_com


def _human_lock_groups(act_names: list[str]) -> dict[str, list[int]]:
    """Named anatomical lock groups on anatomic_soma (52 DoF) covering 12..52 active token subsets."""
    patterns = {
        "toes": r"(Left|Right)ToeBase_",
        "neck_head": r"(Neck1|Neck2|Head)_",
        "upper_spine": r"(Spine2|Chest)_",
        "clavicles": r"(Left|Right)Shoulder_",
        "ankle_yaw": r"(Left|Right)Foot_z$",
        "ankle_roll": r"(Left|Right)Foot_y$",
        "wrists": r"(Left|Right)Hand_",
        "waist_rp": r"Spine1_[xy]$",      # leaves yaw -> 1-DoF waist (H1, H1-2, T1, N1)
        "waist_all": r"Spine1_[xyz]$",    # rigid torso (OP3, Berkeley, G1-nowaist)
        "arms_all": r"(Left|Right)(Shoulder|Arm|ForeArm|Hand)_",
    }
    groups: dict[str, list[int]] = {}
    for gname, pat in patterns.items():
        rx = re.compile(pat)
        idxs = [i for i, nm in enumerate(act_names) if rx.search(nm)]
        if idxs:
            groups[gname] = idxs
    return groups


def _robot_lock_groups(act_names: list[str]) -> dict[str, list[int]]:
    """Generic anatomical lock groups for humanoid robots (wrists, waist, neck/head, ankle_roll, arms -> 10..32 DoF)."""
    patterns = {
        "neck_head": r"(neck|head)",
        "wrists": r"(wrist|hand|gripper|forearm)",
        "waist_rp": r"(waist|torso)_(roll|pitch)",
        "waist_all": r"(waist|torso)",
        "arms_all": r"(shoulder|elbow|wrist|arm|hand|gripper)",
        "ankle_roll": r"(ankle|foot)_(roll|ie)|leg_(left|right)_6_joint",
    }
    groups: dict[str, list[int]] = {}
    for gname, pat in patterns.items():
        rx = re.compile(pat, re.IGNORECASE)
        idxs = [i for i, nm in enumerate(act_names) if rx.search(nm)]
        if idxs:
            groups[gname] = idxs
    return groups


def make_froude_scaled_models(
    model_xml: str | Path,
    scales: list[float] | tuple[float, ...],
    name: str = "robot",
) -> tuple[list[mj.MjModel], list[KinTreeSpec], list[float]]:
    """Create physically exact uniformly Froude-scaled ``MjModel`` + ``KinTreeSpec`` copies.

    Scaling all lengths by ``s`` at constant density and gravity scales:
      - ``pos, size, rbound, aabb, qpos0[:3]`` by ``s``
      - ``body_mass`` by ``s^3``
      - ``body_inertia, dof_armature`` by ``s^5``
      - ``actuator_forcerange, kp`` by ``s^4`` (proportional to ``M g L``)
      - ``kd`` by ``s^4.5`` (preserves damping ratio ``zeta`` and Froude natural frequency ``omega * sqrt(L/g)``)

    Refuses to scale models with collidable ``mjGEOM_MESH`` geoms (since ``GpuRigSim`` batches primitive
    ``geom_size`` per world, not ``mesh_vert``). Always orders scale ``1.0`` first so ``spec0`` is nominal.
    """
    from pathlib import Path as _Path

    ordered = [float(s) for s in scales]
    if not ordered:
        ordered = [1.0]
    # Place 1.0 (or closest to 1.0) at index 0 so nominal unscaled robot is always spec0 / body 0
    idx0 = min(range(len(ordered)), key=lambda i: abs(ordered[i] - 1.0))
    if idx0 != 0:
        ordered = [ordered[idx0]] + ordered[:idx0] + ordered[idx0 + 1:]

    models: list[mj.MjModel] = []
    specs: list[KinTreeSpec] = []
    p = str(_Path(model_xml).expanduser())
    for s in ordered:
        m = mj.MjModel.from_xml_path(p)
        if abs(s - 1.0) > 1e-6:
            coll_mesh = [
                g for g in range(m.ngeom)
                if m.geom_bodyid[g] > 0
                and m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH
                and (m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0)
            ]
            if coll_mesh:
                raise ValueError(
                    f"make_froude_scaled_models({name}): refuses to scale {len(coll_mesh)} collidable mesh geoms; "
                    "bake primitive foot/body collision proxies in physics-v4 first."
                )
            m.body_pos[1:] *= s
            m.body_ipos[1:] *= s
            m.jnt_pos[:] *= s
            m.qpos0[:3] *= s
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == 0:
                    continue
                m.geom_pos[g] *= s
                gt = int(m.geom_type[g])
                if gt == int(mj.mjtGeom.mjGEOM_SPHERE):
                    m.geom_size[g, 0] *= s
                elif gt in (int(mj.mjtGeom.mjGEOM_CAPSULE), int(mj.mjtGeom.mjGEOM_CYLINDER)):
                    m.geom_size[g, :2] *= s
                elif gt in (int(mj.mjtGeom.mjGEOM_BOX), int(mj.mjtGeom.mjGEOM_ELLIPSOID)):
                    m.geom_size[g, :3] *= s
                m.geom_rbound[g] *= s
                m.geom_aabb[g] *= s
            for si in range(m.nsite):
                if m.site_bodyid[si] > 0:
                    m.site_pos[si] *= s
                    m.site_size[si] *= s
            m.body_mass[1:] *= (s ** 3)
            m.body_inertia[1:] *= (s ** 5)
            # Scale hinge armatures by s^5 (free-joint 6 DoFs have 0 armature)
            for j in range(m.njnt):
                if m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE:
                    m.dof_armature[int(m.jnt_dofadr[j])] *= (s ** 5)
            m.actuator_forcerange[:] *= (s ** 4)
            for a in range(m.nu):
                if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT:
                    m.actuator_gainprm[a, 0] *= (s ** 4)
                    m.actuator_biasprm[a, 1] *= (s ** 4)
                    m.actuator_biasprm[a, 2] *= (s ** 4.5)
            d = mj.MjData(m)
            mj.mj_setConst(m, d)
        models.append(m)
        specs.append(KinTreeSpec.from_model(m, name=f"{name}_s{s:.2f}", device="cpu"))
    return models, specs, ordered


def _sample_active_mask(spec: KinTreeSpec, groups: dict[str, list[int]], rng: np.random.Generator) -> np.ndarray:
    """Sample a physically meaningful variable-DoF active joint mask spanning ~12..52 active tokens."""
    mask = np.ones(spec.n_act, dtype=bool)
    if not groups:
        return mask

    core_keys = [k for k in ("toes", "neck_head", "upper_spine", "clavicles", "ankle_yaw", "ankle_roll") if k in groups]
    is_human = ("toes" in groups) or ("clavicles" in groups)
    mode = float(rng.random())
    if is_human:
        # Mixture of cross-embodiment morphology regimes on 52-DoF humans:
        #   - 35% core humanoid subset (27..50 DoF)
        #   - 45% mid-DoF humanoid subset (19..32 DoF: + wrists, 1-DoF waist_rp or rigid waist_all)
        #   - 20% legs-only / minimal upper body (12..18 DoF)
        if mode < 0.35:
            chosen = [k for k in core_keys if rng.random() < 0.5]
            if not chosen and core_keys:
                chosen = [core_keys[int(rng.integers(len(core_keys)))]]
        elif mode < 0.80:
            chosen = [k for k in core_keys if rng.random() < 0.65]
            if "wrists" in groups and rng.random() < 0.75:
                chosen.append("wrists")
            w_draw = float(rng.random())
            if w_draw < 0.40 and "waist_rp" in groups:
                chosen.append("waist_rp")
            elif w_draw < 0.65 and "waist_all" in groups:
                chosen.append("waist_all")
        else:
            chosen = [k for k in ("toes", "neck_head", "upper_spine", "arms_all") if k in groups]
            if "waist_all" in groups and rng.random() < 0.80:
                chosen.append("waist_all")
            if "ankle_yaw" in groups and rng.random() < 0.85:
                chosen.append("ankle_yaw")
            if "ankle_roll" in groups and rng.random() < 0.35:
                chosen.append("ankle_roll")
    else:
        # Robot topology locking (wrists / neck / waist / ankle_roll / legs-only -> 10..32 active DoF)
        chosen = []
        if mode < 0.45:
            if "wrists" in groups:
                chosen.append("wrists")
            if "neck_head" in groups and rng.random() < 0.65:
                chosen.append("neck_head")
            if "ankle_roll" in groups and rng.random() < 0.25:
                chosen.append("ankle_roll")
        elif mode < 0.80:
            if "wrists" in groups and rng.random() < 0.85:
                chosen.append("wrists")
            if "neck_head" in groups and rng.random() < 0.75:
                chosen.append("neck_head")
            if "waist_rp" in groups and rng.random() < 0.55:
                chosen.append("waist_rp")
            elif "waist_all" in groups:
                chosen.append("waist_all")
            if "ankle_roll" in groups and rng.random() < 0.30:
                chosen.append("ankle_roll")
        else:
            for k in ("arms_all", "waist_all", "neck_head"):
                if k in groups:
                    chosen.append(k)
            if "ankle_roll" in groups and rng.random() < 0.35:
                chosen.append("ankle_roll")
        if not chosen:
            chosen = [list(groups.keys())[int(rng.integers(len(groups)))]]

    for k in chosen:
        for j in groups[k]:
            mask[j] = False
    # Never lock everything (at least 10 leg DoFs stay active)
    if int(mask.sum()) < 10:
        mask[:] = True
    return mask


@dataclass
class PiAugConfig:
    """Configuration for variable-DoF token masking, physical locking, and continuous Buckingham-Pi jitter."""
    enabled: bool = False
    n_variants: int = 512
    anchor_frac: float = 0.25          # exact share of total variants that are nominal all-active unjittered anchors
    lock_frac: float = 0.50            # exact share of total variants with physical lock + token mask + tree contraction
    allow_locks: bool = True           # False on G1 -> keeps G1-nowaist / G1-nowrist / R1 clean zero-shot!
    mass_share_log: float = 0.25       # per-body log-uniform mass share jitter (total mass M preserved)
    com_L: float = 0.025               # CoM offset per axis in leg-length units L
    kp_log: float = 0.45               # log-uniform kp0 / MgL jitter
    tau_log: float = 0.45              # log-uniform tau_max / MgL jitter
    armature_log: float = 0.60         # log-uniform armature jitter
    foot_box_scale: float = 0.0        # must stay 0.0 unless simulated foot contact geoms are jittered to match!
    lock_kp_mult: float = 10.0         # stiff critically-damped servo lock on locked joints (zero extra constraints)
    lock_kp_mgl: float = 4.0           # minimum lock stiffness in MgL/rad (~2500 Nm/rad on 70 kg adult -> <0.01 rad sag)
    lock_zeta: float = 1.2
    lock_tau_mult: float = 4.0


class KinTreeVariantBank:
    """Precomputed bank of ``V`` physical + variable-DoF variants over ``K`` base models of one topology."""

    def __init__(
        self,
        models: list[mj.MjModel],
        specs: list[KinTreeSpec],
        aug: PiAugConfig,
        device: torch.device,
        seed: int = 0,
        q_lock_default: np.ndarray | None = None,
    ):
        assert len(models) == len(specs) >= 1
        if aug.enabled and aug.foot_box_scale > 0.0:
            raise ValueError(
                f"foot_box_scale={aug.foot_box_scale} would jitter foot_boxes tokens without changing simulated "
                "foot geoms (teaches the policy to ignore foot size); set foot_box_scale: 0.0"
            )
        self.K = len(models)
        self.spec0 = specs[0].to(device)
        self.aug = aug
        self.dev = device
        self.models = models
        self.specs = specs

        nbody, n_act = self.spec0.nbody, self.spec0.n_act
        rng = np.random.default_rng(seed)
        q_lock_ref = None if q_lock_default is None else np.asarray(q_lock_default, dtype=np.float32).reshape(n_act)

        # Base per-body kinematic & geometric arrays [K, ...] (segment lengths never jittered -> refs stay exact!)
        self.body_pos_k = torch.stack([s.body_pos for s in specs], 0).to(device)        # [K, nb, 3]
        self.body_rot_k = torch.stack([s.body_rot for s in specs], 0).to(device)        # [K, nb, 3, 3]
        self.fk_b_jpos_k = torch.stack([s.fk_b_jpos for s in specs], 0).to(device)      # [K, nb, 3]
        self.act_jnt_pos_k = torch.stack([s.act_jnt_pos for s in specs], 0).to(device)  # [K, na, 3]

        if aug.enabled and aug.allow_locks:
            groups = _human_lock_groups(self.spec0.act_names) or _robot_lock_groups(self.spec0.act_names)
        else:
            groups = {}

        # Decide exact deterministic variant counts: [0..n_anchors-1] nominal anchors,
        # [n_anchors..n_anchors+n_locked-1] locked + Pi-jitter, [n_anchors+n_locked..V-1] Pi-jitter only.
        if not aug.enabled:
            V = self.K
            n_anchors = self.K
            n_locked = 0
        else:
            V = max(int(aug.n_variants), self.K)
            n_anchors = min(V, max(self.K, int(round(V * aug.anchor_frac))))
            n_locked = min(V - n_anchors, int(round(V * aug.lock_frac))) if groups else 0
        self.V = V
        self.n_anchors = n_anchors

        # Precompute nominal per-body MjData & subtree stats once
        base_d = []
        base_sub = []
        for m in models:
            d = mj.MjData(m)
            mj.mj_resetData(m, d)
            mj.mj_forward(m, d)
            base_d.append(d)
            base_sub.append(_subtree_mass_com(m, d))

        base_body_arr = np.zeros(V, dtype=np.int64)
        mass_arr = np.zeros(V, dtype=np.float32)
        leg_len_arr = np.zeros(V, dtype=np.float32)
        foot_boxes_arr = np.zeros((V, 10), dtype=np.float32)
        body_mass_arr = np.zeros((V, nbody), dtype=np.float32)
        body_inertia_arr = np.zeros((V, nbody, 3), dtype=np.float32)
        body_ipos_arr = np.zeros((V, nbody, 3), dtype=np.float32)
        kp0_arr = np.zeros((V, n_act), dtype=np.float32)
        tau_max_arr = np.zeros((V, n_act), dtype=np.float32)
        sim_tau_max_arr = np.zeros((V, n_act), dtype=np.float32)
        armature_arr = np.zeros((V, n_act), dtype=np.float32)
        eff_I_arr = np.zeros((V, n_act), dtype=np.float32)
        alpha_arr = np.zeros((V, n_act), dtype=np.float32)
        joint_mask_arr = np.ones((V, n_act), dtype=bool)
        q_lock_arr = np.zeros((V, n_act), dtype=np.float32)
        phys_tok_arr = np.zeros((V, n_act, PHYS_DIM), dtype=np.float32)
        tree_dist_arr = np.zeros((V, 1 + n_act, 1 + n_act), dtype=np.int64)
        tree_rel_arr = np.zeros((V, 1 + n_act, 1 + n_act), dtype=np.int64)
        body_cond_arr = np.zeros((V, 1 + BODY_COND_PER_ACT * n_act), dtype=np.float32)

        alpha_cap_np = self.spec0.alpha_cap.cpu().numpy()
        act_dof_np = self.spec0.act_dof_idx.cpu().numpy()
        act_qpos_np = self.spec0.act_qpos_idx.cpu().numpy()

        # Working copy of each base model only when jittering (avoid mutating caller's models!)
        for v in range(V):
            bi = v % self.K if v < n_anchors else int(rng.integers(self.K))
            base_body_arr[v] = bi
            m = models[bi]
            sp = specs[bi]
            L = sp.leg_length
            M = sp.mass
            mass_arr[v] = M
            leg_len_arr[v] = L
            q_lo_np = sp.q_lo.cpu().numpy()
            q_hi_np = sp.q_hi.cpu().numpy()
            ql_v = (np.clip(q_lock_ref, q_lo_np, q_hi_np) if q_lock_ref is not None
                    else m.qpos0[act_qpos_np].astype(np.float32))
            q_lock_arr[v] = ql_v

            if v < n_anchors:
                # Exact nominal anchor (all joints active, zero jitter)
                body_mass_arr[v] = m.body_mass.astype(np.float32)
                body_inertia_arr[v] = m.body_inertia.astype(np.float32)
                body_ipos_arr[v] = m.body_ipos.astype(np.float32)
                kp0_arr[v] = sp.kp0.cpu().numpy()
                tau_max_arr[v] = sp.tau_max.cpu().numpy()
                sim_tau_max_arr[v] = tau_max_arr[v]
                armature_arr[v] = sp.armature.cpu().numpy()
                eff_I_arr[v] = sp.eff_inertia.cpu().numpy()
                foot_boxes_arr[v] = sp.foot_boxes.cpu().numpy()
                alpha_arr[v] = np.minimum(tau_max_arr[v] / np.maximum(kp0_arr[v], 1e-3), alpha_cap_np)
                joint_mask_arr[v] = True
                phys_tok_arr[v] = sp.phys_tokens.cpu().numpy()
                tree_dist_arr[v] = sp.tree_dist.cpu().numpy()
                tree_rel_arr[v] = sp.tree_rel.cpu().numpy()
            else:
                # Continuous Buckingham-Pi jitter (preserving total mass M & segment lengths!)
                bm = m.body_mass.astype(np.float64).copy()
                bi_in = m.body_inertia.astype(np.float64).copy()
                bip = m.body_ipos.astype(np.float64).copy()
                phys_b = bm >= 0.01
                phys_b[0] = False
                if aug.mass_share_log > 0 and phys_b.any():
                    ms = np.ones(nbody, dtype=np.float64)
                    ms[phys_b] = np.exp(rng.uniform(-aug.mass_share_log, aug.mass_share_log, int(phys_b.sum())))
                    # Renormalize physical bodies so total mass M is strictly preserved
                    old_sum = bm[phys_b].sum()
                    new_sum = (bm[phys_b] * ms[phys_b]).sum()
                    ms[phys_b] *= old_sum / max(new_sum, 1e-8)
                    bm *= ms
                    bi_in *= ms[:, None]
                if aug.com_L > 0 and phys_b.any():
                    bip[phys_b] += rng.uniform(-aug.com_L * L, aug.com_L * L, (int(phys_b.sum()), 3))

                kp_v = sp.kp0.cpu().numpy() * np.exp(rng.uniform(-aug.kp_log, aug.kp_log, n_act)).astype(np.float32)
                tau_v = sp.tau_max.cpu().numpy() * np.exp(rng.uniform(-aug.tau_log, aug.tau_log, n_act)).astype(np.float32)
                arm_base = sp.armature.cpu().numpy()
                arm_floor = 1e-4 * M * L * L
                arm_v = (np.maximum(arm_base, arm_floor) * np.exp(rng.uniform(-aug.armature_log, aug.armature_log, n_act))).astype(np.float32)
                # Keep foot_boxes truthful to the simulated foot geometry
                fb_v = sp.foot_boxes.cpu().numpy().copy()

                # Discrete variable-DoF lock + token mask + exact tree contraction
                do_lock = v < (n_anchors + n_locked)
                active = _sample_active_mask(sp, groups, rng) if do_lock else np.ones(n_act, dtype=bool)

                # Exact M_jj and subtree CoM under jittered mass/inertia/armature AT the locked posture
                # (so arms locked down at +-79 deg give the true arms-down CoM & yaw inertia, not T-pose!).
                orig_bm, orig_bi, orig_bip, orig_arm = (
                    m.body_mass.copy(), m.body_inertia.copy(), m.body_ipos.copy(), m.dof_armature.copy()
                )
                orig_gain = m.actuator_gainprm.copy()
                orig_fr = m.actuator_forcerange.copy()
                try:
                    m.body_mass[:] = bm
                    m.body_inertia[:] = bi_in
                    m.body_ipos[:] = bip
                    m.dof_armature[act_dof_np] = arm_v
                    d_v = mj.MjData(m)
                    mj.mj_resetData(m, d_v)
                    if not active.all():
                        d_v.qpos[act_qpos_np] = np.where(active, m.qpos0[act_qpos_np], ql_v)
                    mj.mj_forward(m, d_v)
                    M_full = np.zeros((m.nv, m.nv), dtype=np.float64)
                    mj.mj_fullM(m, d_v, M_full)
                    M_diag = np.maximum(np.diag(M_full), 1e-6)
                    eff_v = M_diag[act_dof_np].astype(np.float32)
                    if sp.pelvis_body != sp.root_body and active.all():
                        act_ids = [
                            a for a in range(m.nu)
                            if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT
                            and m.jnt_type[m.actuator_trnid[a, 0]] == mj.mjtJoint.mjJNT_HINGE
                        ]
                        for idx, a in enumerate(act_ids):
                            m.actuator_gainprm[a, 0] = float(kp_v[idx])
                            m.actuator_forcerange[a, 0] = -float(tau_v[idx])
                            m.actuator_forcerange[a, 1] = float(tau_v[idx])
                        sp_v = KinTreeSpec.from_model(m, name=sp.name, device="cpu")
                        dist_v = sp_v.pol_tree_dist.cpu().numpy()
                        rel_v = sp_v.pol_tree_rel.cpu().numpy()
                        phys_v = sp_v.pol_phys_tokens.cpu().numpy()
                    else:
                        sub_m, sub_c = _subtree_mass_com(m, d_v)
                        dist_v, rel_v, phys_v = contract_tree_for_mask(
                            m, d_v, sp, active, sub_m, sub_c, kp_v, tau_v, arm_v, eff_v
                        )
                finally:
                    m.body_mass[:] = orig_bm
                    m.body_inertia[:] = orig_bi
                    m.body_ipos[:] = orig_bip
                    m.dof_armature[:] = orig_arm
                    m.actuator_gainprm[:] = orig_gain
                    m.actuator_forcerange[:] = orig_fr

                body_mass_arr[v] = bm.astype(np.float32)
                body_inertia_arr[v] = bi_in.astype(np.float32)
                body_ipos_arr[v] = bip.astype(np.float32)
                kp0_arr[v] = kp_v
                tau_max_arr[v] = tau_v
                # Boost torque limit only on locked joints so stiff servo lock holds cleanly under load
                mgl = M * G * L
                sim_tau_max_arr[v] = np.where(active, tau_v, np.maximum(aug.lock_tau_mult * tau_v, 0.6 * mgl))
                armature_arr[v] = arm_v
                eff_I_arr[v] = eff_v
                foot_boxes_arr[v] = fb_v
                alpha_arr[v] = np.minimum(tau_v / np.maximum(kp_v, 1e-3), alpha_cap_np)
                joint_mask_arr[v] = active
                phys_tok_arr[v] = phys_v
                tree_dist_arr[v] = dist_v
                tree_rel_arr[v] = rel_v

            # Complete dimensionless conditioning vector for per-topology RigMlpWorldModel / RigMlpCritic:
            # log(M/70) + per-joint sub_mass, sub_com(3), eff_I, armature, kp0, tau_max (ALL jittered params!)
            body_cond_arr[v, 0] = np.log(max(M / 70.0, 1e-3))
            body_cond_arr[v, 1:] = phys_tok_arr[v][:, list(BODY_COND_COLS)].reshape(-1)

        t_f = lambda x: torch.tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        t_l = lambda x: torch.tensor(x, dtype=torch.long, device=device)     # noqa: E731
        self.base_body = t_l(base_body_arr)
        self.mass = t_f(mass_arr)
        self.leg_length = t_f(leg_len_arr)
        self.foot_boxes = t_f(foot_boxes_arr)
        self.body_mass = t_f(body_mass_arr)
        self.body_inertia = t_f(body_inertia_arr)
        self.body_ipos = t_f(body_ipos_arr)
        self.kp0 = t_f(kp0_arr)
        self.tau_max = t_f(tau_max_arr)
        self.sim_tau_max = t_f(sim_tau_max_arr)
        self.armature = t_f(armature_arr)
        self.eff_inertia = t_f(eff_I_arr)
        self.alpha = t_f(alpha_arr)
        self.joint_mask = torch.tensor(joint_mask_arr, dtype=torch.bool, device=device)
        self.has_locks = bool((~joint_mask_arr).any())
        self.q_lock = t_f(q_lock_arr)
        self.phys_tokens = t_f(phys_tok_arr)
        self.tree_dist = t_l(tree_dist_arr)
        self.tree_rel = t_l(tree_rel_arr)
        self.body_cond = t_f(body_cond_arr)

        # Precompute stiff lock gains [V, n_act] for locked joints (scaled to at least lock_kp_mgl * M*g*L
        # so light joints like clavicles & ankles hold < 0.01 rad under full limb/body load!)
        mgl_v = (self.mass * G * self.leg_length)[:, None]
        self.lock_kp = torch.maximum(self.kp0 * float(aug.lock_kp_mult), mgl_v * float(aug.lock_kp_mgl))
        self.lock_kd = 2.0 * float(aug.lock_zeta) * torch.sqrt(self.lock_kp * self.eff_inertia)

        # Summary stats for logging (exact bank composition)
        active_counts = joint_mask_arr.sum(axis=1)
        locked_mask_v = active_counts < n_act
        jitter_only_v = (np.arange(V) >= n_anchors) & (~locked_mask_v)
        self.stats = {
            "K_bodies": self.K,
            "V_variants": self.V,
            "n_anchors": self.n_anchors,
            "anchor_frac": round(float(n_anchors / max(V, 1)), 3),
            "locked_variant_frac": round(float(locked_mask_v.mean()), 3),
            "jitter_only_frac": round(float(jitter_only_v.mean()), 3),
            "active_dof_min": int(active_counts.min()),
            "active_dof_mean": round(float(active_counts.mean()), 1),
            "active_dof_max": int(active_counts.max()),
        }

    def sample_variant_ids(self, n: int, gen: torch.Generator | None = None,
                           anchors_only: bool = False) -> torch.Tensor:
        """Draw ``n`` variant IDs (uniform over nominal anchors when ``anchors_only=True``, else full bank)."""
        hi = self.n_anchors if anchors_only else self.V
        kw = {"generator": gen} if gen is not None else {}
        return torch.randint(0, hi, (n,), device=self.dev, **kw)
