"""Prepare any floating-base humanoid MJCF (or MuJoCo-loadable URDF) for 960 Hz Kin-Pi control.

Given a raw robot model, ``prepare_robot`` produces a simulation-ready ``body_mjw.xml`` with:
  - 960 Hz ``implicitfast`` integration and >= 20 solver iterations;
  - a floor plane (if absent) and optional contact ``<pair>`` rules imported from an upstream scene XML;
  - calibrated critically-damped affine position servos (``kp``, ``kd``) preserving vendor torque caps;
  - zeroed passive joint stiffness/damping and dimensionless fallback armatures where missing;
  - grounded neutral standing height so the lowest sole geom touches ``z = 0``;
  - automatic preflight verification (self-collision check, floor friction, 0.5 s stand test, and
    Kin-Pi kinematic-tree inspection including LCA pelvis re-rooting and foot detection).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from kinpi.kintree import KinTreeSpec, floor_collidable_geoms

SIM_FPS = 960
DEFAULT_OMEGA_HZ = 10.0
DEFAULT_ZETA = 1.0
DEFAULT_ARMATURE_RATIO = 5e-4
MIN_SOLVER_ITERS = 20
MIN_SOLREF_TIMECONST = 0.02


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _axis_angle_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    h = 0.5 * angle
    return np.array([math.cos(h), *(math.sin(h) * ax)], dtype=np.float64)


def _geom_bottom_z(m: mj.MjModel, d: mj.MjData, g: int) -> float:
    gt = int(m.geom_type[g])
    sz = m.geom_size[g]
    R = d.geom_xmat[g].reshape(3, 3)
    if gt == int(mj.mjtGeom.mjGEOM_SPHERE):
        return float(d.geom_xpos[g, 2] - sz[0])
    if gt == int(mj.mjtGeom.mjGEOM_CAPSULE):
        return float(d.geom_xpos[g, 2] - (abs(R[2, 2]) * sz[1] + sz[0]))
    if gt == int(mj.mjtGeom.mjGEOM_CYLINDER):
        sin_t = math.sqrt(max(0.0, 1.0 - float(R[2, 2]) ** 2))
        return float(d.geom_xpos[g, 2] - (abs(R[2, 2]) * sz[1] + sin_t * sz[0]))
    if gt == int(mj.mjtGeom.mjGEOM_BOX):
        return float(d.geom_xpos[g, 2] - float(np.abs(R[2, :]) @ sz))
    if gt == int(mj.mjtGeom.mjGEOM_MESH):
        mid = int(m.geom_dataid[g])
        if mid >= 0:
            v0, nv = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            verts = m.mesh_vert[v0:v0 + nv]
            return float((d.geom_xpos[g, 2] + verts @ R[2, :]).min())
    return float(d.geom_xpos[g, 2] - m.geom_rbound[g])


def _stand_height_offset(m: mj.MjModel) -> float:
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    active = floor_collidable_geoms(m)
    z_min = float("inf")
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0:
            continue
        if active and g not in active:
            continue
        if not active and m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        z_min = min(z_min, _geom_bottom_z(m, d, g))
    return 0.0 if not math.isfinite(z_min) else -z_min


def _body_tree_dist(m: mj.MjModel, b1: int, b2: int) -> int:
    anc1: dict[int, int] = {}
    cur, d = int(b1), 0
    while cur >= 0:
        anc1[cur] = d
        if cur == 0:
            break
        cur = int(m.body_parentid[cur])
        d += 1
    cur, d = int(b2), 0
    while cur >= 0:
        if cur in anc1:
            return d + anc1[cur]
        if cur == 0:
            break
        cur = int(m.body_parentid[cur])
        d += 1
    return 999


def _self_contact_audit(m: mj.MjModel, neutral_tol_m: float = 0.003, sweep_tol_m: float = 0.005) -> tuple[float, float]:
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    if m.njnt > 0 and m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE:
        d.qpos[2] += 2.0
    mj.mj_forward(m, d)

    neutral_min = 0.0
    bad_neutral = []
    for ci in range(d.ncon):
        c = d.contact[ci]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 == 0 or b2 == 0:
            continue
        neutral_min = min(neutral_min, float(c.dist))
        if c.dist < -neutral_tol_m:
            n1 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b1)
            n2 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b2)
            bad_neutral.append(f"{n1}<->{n2} ({c.dist * 1000:.1f} mm)")
    if bad_neutral:
        raise ValueError(f"Neutral self-collision > {neutral_tol_m * 1000:.1f} mm: {bad_neutral[:6]}")

    sweep_min = 0.0
    bad_sweep = []
    for j in range(m.njnt):
        if m.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE:
            continue
        jn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) or "").lower()
        if not any(k in jn for k in ("wrist", "ankle", "hip")):
            continue
        qadr = int(m.jnt_qposadr[j])
        lo = float(m.jnt_range[j, 0]) if m.jnt_limited[j] else -1.5
        hi = float(m.jnt_range[j, 1]) if m.jnt_limited[j] else 1.5
        q_lo, q_hi = max(lo, -0.4), min(hi, 0.4)
        if q_hi <= q_lo:
            continue
        for ang in np.linspace(q_lo, q_hi, 5):
            mj.mj_resetData(m, d)
            if m.njnt > 0 and m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE:
                d.qpos[2] += 2.0
            d.qpos[qadr] = float(ang)
            mj.mj_forward(m, d)
            for ci in range(d.ncon):
                c = d.contact[ci]
                b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                if b1 == 0 or b2 == 0:
                    continue
                if _body_tree_dist(m, b1, b2) <= 2:
                    sweep_min = min(sweep_min, float(c.dist))
                    if c.dist < -sweep_tol_m:
                        n1 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b1)
                        n2 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b2)
                        bad_sweep.append(f"{jn}@{math.degrees(ang):+.0f}deg: {n1}<->{n2} ({c.dist * 1000:.1f} mm)")
    if bad_sweep:
        raise ValueError(f"Nearby self-collision during sweep > {sweep_tol_m * 1000:.1f} mm: {bad_sweep[:6]}")
    return round(neutral_min * 1000.0, 2), round(sweep_min * 1000.0, 2)


def _find_scene_xml(raw_xml: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit.resolve() if explicit.exists() else None
    cands = ["scene_mjx.xml", "scene.xml"] if "mjx" in raw_xml.name else ["scene.xml", "scene_mjx.xml"]
    for cname in cands:
        p = raw_xml.parent / cname
        if p.exists():
            return p
    return None


def prepare_robot(
    xml_path: Path,
    out_dir: Path,
    *,
    name: str | None = None,
    scene_xml: Path | None = None,
    omega_hz: float = DEFAULT_OMEGA_HZ,
    zeta: float = DEFAULT_ZETA,
    override_armature: bool = False,
    armature_ratio: float = DEFAULT_ARMATURE_RATIO,
    mesh_floor_only: bool = False,
    primitive_foot_box: bool = False,
    lock_substrings: tuple[str, ...] = (),
    neutral_joint_offsets: tuple[tuple[str, float], ...] = (),
    fps: int = SIM_FPS,
    verify_stand: bool = True,
) -> dict:
    """Standardize any floating-base humanoid MJCF/URDF into ``out_dir/body_mjw.xml`` + ``rig_meta.json``."""
    raw_xml = Path(xml_path).expanduser().resolve()
    if not raw_xml.exists():
        raise FileNotFoundError(raw_xml)
    rig_name = name or raw_xml.parent.name

    spec = mj.MjSpec.from_file(str(raw_xml))
    mesh_base = raw_xml.parent / (spec.meshdir or "")
    spec.meshdir = str(mesh_base.resolve())
    if spec.texturedir:
        spec.texturedir = str((raw_xml.parent / spec.texturedir).resolve())

    spec.option.timestep = 1.0 / fps
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = max(int(spec.option.iterations), MIN_SOLVER_ITERS)
    spec.option.ls_iterations = max(int(spec.option.ls_iterations), MIN_SOLVER_ITERS)
    spec.option.disableflags &= ~int(mj.mjtDisableBit.mjDSBL_EULERDAMP)

    if neutral_joint_offsets:
        offset_map = dict(neutral_joint_offsets)
        for b in spec.bodies:
            for j in b.joints:
                if j.name in offset_map:
                    ang = float(offset_map[j.name])
                    dq = _axis_angle_quat(np.asarray(j.axis, dtype=np.float64), ang)
                    b.quat = _quat_mul(np.asarray(b.quat, dtype=np.float64), dq)
                    if j.limited:
                        j.range = [float(j.range[0]) - ang, float(j.range[1]) - ang]

    # Ensure a floating base exists on the first top-level body (helpful for raw URDF imports)
    has_free = any(j.type == mj.mjtJoint.mjJNT_FREE for j in spec.joints)
    if not has_free and len(spec.worldbody.bodies) > 0:
        spec.worldbody.bodies[0].add_freejoint(name="floating_base")

    # Ensure floor plane exists with compatible contact bitmasks
    has_floor = False
    for g in spec.worldbody.geoms:
        if g.type == mj.mjtGeom.mjGEOM_PLANE:
            has_floor = True
            g.contype = int(g.contype) | 9
            g.conaffinity = int(g.conaffinity) | 1
    if not has_floor:
        fl = spec.worldbody.add_geom(
            name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.55, 0.57, 0.6, 1.0]
        )
        fl.contype = 9
        fl.conaffinity = 1

    # Port curated <contact><pair> rules if the robot XML disables default contacts (e.g. Unitree G1, Apollo)
    m_chk = spec.compile()
    any_body_coll = any(
        m_chk.geom_bodyid[g] > 0 and (m_chk.geom_contype[g] != 0 or m_chk.geom_conaffinity[g] != 0)
        for g in range(m_chk.ngeom)
    )
    ported_pairs = 0
    if not any_body_coll and m_chk.npair == 0:
        sc_path = _find_scene_xml(raw_xml, scene_xml)
        if sc_path is not None:
            sc_spec = mj.MjSpec.from_file(str(sc_path))
            for pr in sc_spec.pairs:
                pnew = spec.add_pair()
                if pr.name:
                    pnew.name = pr.name
                pnew.geomname1 = pr.geomname1
                pnew.geomname2 = pr.geomname2
                pnew.condim = pr.condim
                pnew.solref = pr.solref
                pnew.solimp = pr.solimp
                pnew.friction = pr.friction
                pnew.margin = pr.margin
                pnew.gap = pr.gap
                ported_pairs += 1
        if ported_pairs == 0:
            for b in spec.bodies:
                for g in b.geoms:
                    gn = (g.name or "").lower()
                    if (
                        "collision" in gn or "sole" in gn
                        or g.type in (mj.mjtGeom.mjGEOM_SPHERE, mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_BOX)
                    ):
                        g.contype = 1
                        g.conaffinity = 1

    # Soften overly stiff upstream contact springs (< 20 ms)
    def _fix_solref(sr) -> None:
        if sr is not None and len(sr) >= 2 and 0.0 < float(sr[0]) < MIN_SOLREF_TIMECONST:
            sr[0] = MIN_SOLREF_TIMECONST
            if float(sr[1]) <= 0.0:
                sr[1] = 1.0

    def _walk_default(df) -> None:
        if df is None:
            return
        _fix_solref(df.geom.solref)
        _fix_solref(df.pair.solref)
        for ch in getattr(df, "defaults", ()):
            _walk_default(ch)

    _walk_default(spec.default)
    for b in spec.bodies:
        for g in b.geoms:
            _fix_solref(g.solref)
    for g in spec.worldbody.geoms:
        _fix_solref(g.solref)
    for pr in spec.pairs:
        _fix_solref(pr.solref)

    # Optional mesh-collision cleanup for noisy STL hulls
    if primitive_foot_box or mesh_floor_only:
        m_geo = spec.compile()
        d_geo = mj.MjData(m_geo)
        mj.mj_resetData(m_geo, d_geo)
        mj.mj_forward(m_geo, d_geo)
        bname_to_id = {mj.mj_id2name(m_geo, mj.mjtObj.mjOBJ_BODY, bi): bi for bi in range(1, m_geo.nbody)}
        foot_bnames: set[str] = set()
        if primitive_foot_box:
            mcands = []
            for bi in range(2, m_geo.nbody):
                gs = [
                    gi for gi in range(m_geo.ngeom)
                    if m_geo.geom_bodyid[gi] == bi
                    and m_geo.geom_type[gi] == mj.mjtGeom.mjGEOM_MESH
                    and (m_geo.geom_contype[gi] != 0 or m_geo.geom_conaffinity[gi] != 0)
                ]
                if gs:
                    mz = min(_geom_bottom_z(m_geo, d_geo, gi) for gi in gs)
                    mcands.append((mz, float(d_geo.xpos[bi, 1]), mj.mj_id2name(m_geo, mj.mjtObj.mjOBJ_BODY, bi)))
            mcands.sort(key=lambda x: x[0])
            if mcands:
                z0_f = mcands[0][0]
                near_f = [c for c in mcands if c[0] <= z0_f + 0.08]
                lf = [c for c in near_f if c[1] > 0.005]
                rf = [c for c in near_f if c[1] < -0.005]
                if lf:
                    foot_bnames.add(lf[0][2])
                if rf:
                    foot_bnames.add(rf[0][2])

        for b in spec.bodies:
            if not b.name or b.name not in bname_to_id:
                continue
            bi = bname_to_id[b.name]
            R_b, p_b = d_geo.xmat[bi].reshape(3, 3), d_geo.xpos[bi]
            c_gs = [gi for gi in range(m_geo.ngeom) if m_geo.geom_bodyid[gi] == bi]
            mesh_pairs = [
                (gi, g) for gi, g in zip(c_gs, list(b.geoms))
                if m_geo.geom_type[gi] == mj.mjtGeom.mjGEOM_MESH
                and (m_geo.geom_contype[gi] != 0 or m_geo.geom_conaffinity[gi] != 0)
            ]
            if not mesh_pairs:
                continue
            is_foot = b.name in foot_bnames
            if is_foot and primitive_foot_box:
                verts_all = []
                for gi, _ in mesh_pairs:
                    mid = int(m_geo.geom_dataid[gi])
                    if mid < 0:
                        continue
                    v0, nv = int(m_geo.mesh_vertadr[mid]), int(m_geo.mesh_vertnum[mid])
                    vw = d_geo.geom_xpos[gi][None] + m_geo.mesh_vert[v0:v0 + nv] @ d_geo.geom_xmat[gi].reshape(3, 3).T
                    verts_all.append((vw - p_b[None]) @ R_b)
                if verts_all:
                    vb = np.concatenate(verts_all, 0)
                    z_lo = float(vb[:, 2].min())
                    sole = vb[vb[:, 2] <= z_lo + 0.015]
                    if len(sole) < 4:
                        sole = vb
                    xmin, xmax = float(sole[:, 0].min()), float(sole[:, 0].max())
                    ymin, ymax = float(sole[:, 1].min()), float(sole[:, 1].max())
                    half_z = 0.008
                    gbox = b.add_geom(
                        name=f"{b.name}_sole_box",
                        type=mj.mjtGeom.mjGEOM_BOX,
                        pos=[0.5 * (xmin + xmax), 0.5 * (ymin + ymax), z_lo + half_z],
                        size=[max(0.5 * (xmax - xmin), 0.02), max(0.5 * (ymax - ymin), 0.015), half_z],
                        group=3,
                        rgba=[0.2, 0.8, 0.2, 0.0],
                    )
                    gbox.contype = 16
                    gbox.conaffinity = 8
                    gbox.solref = [MIN_SOLREF_TIMECONST, 1.0]
                    for _, g in mesh_pairs:
                        g.contype = 0
                        g.conaffinity = 0
            elif (not is_foot) and mesh_floor_only:
                for _, g in mesh_pairs:
                    g.contype = 16
                    g.conaffinity = 8

    # If a raw URDF has zero actuators, attach one affine servo per hinge joint automatically
    m_pre = spec.compile()
    if m_pre.nu == 0:
        for j in spec.joints:
            if j.type == mj.mjtJoint.mjJNT_HINGE and j.name:
                act = spec.add_actuator(name=f"{j.name}_act", target=j.name)
                act.trntype = mj.mjtTrn.mjTRN_JOINT
        m_pre = spec.compile()

    d_pre = mj.MjData(m_pre)
    mj.mj_resetData(m_pre, d_pre)
    mj.mj_forward(m_pre, d_pre)
    mass = float(m_pre.body_mass[1:].sum())
    root_z_pre = max(float(d_pre.xpos[int(m_pre.jnt_bodyid[0]), 2]) + _stand_height_offset(m_pre), 0.25)
    fallback_arm = armature_ratio * mass * root_z_pre * root_z_pre

    jnt_tmax: dict[str, float] = {}
    act_jnames: set[str] = set()
    for a_idx in range(m_pre.nu):
        if m_pre.actuator_trntype[a_idx] != mj.mjtTrn.mjTRN_JOINT:
            continue
        j_id = int(m_pre.actuator_trnid[a_idx, 0])
        if m_pre.jnt_type[j_id] != mj.mjtJoint.mjJNT_HINGE:
            continue
        jn = mj.mj_id2name(m_pre, mj.mjtObj.mjOBJ_JOINT, j_id)
        if not jn:
            continue
        act_jnames.add(jn)
        if m_pre.actuator_forcelimited[a_idx]:
            tl = max(abs(float(m_pre.actuator_forcerange[a_idx, 0])), abs(float(m_pre.actuator_forcerange[a_idx, 1])))
        elif m_pre.actuator_ctrllimited[a_idx] and int(m_pre.actuator_biastype[a_idx]) != int(mj.mjtBias.mjBIAS_AFFINE):
            tl = (
                max(abs(float(m_pre.actuator_ctrlrange[a_idx, 0])), abs(float(m_pre.actuator_ctrlrange[a_idx, 1])))
                * max(abs(float(m_pre.actuator_gear[a_idx, 0])), 1.0)
            )
        else:
            tl = max(2.0 * mass, 10.0)
        jnt_tmax[jn] = tl
    tmax_ref = float(np.median(list(jnt_tmax.values()))) if jnt_tmax else max(2.0 * mass, 10.0)

    # Zero passive stiffness/damping and fill missing rotor armatures
    joints_by_name = {j.name: j for j in spec.joints if j.name}
    for j in spec.joints:
        if j.type != mj.mjtJoint.mjJNT_HINGE:
            continue
        if len(j.stiffness):
            j.stiffness[:] = 0.0
        if len(j.damping):
            j.damping[:] = 0.0
        if override_armature or j.armature <= 1e-6:
            scale_t = float(np.clip(jnt_tmax.get(j.name, tmax_ref) / max(tmax_ref, 1.0), 0.05, 1.5))
            j.armature = max(fallback_arm * scale_t, 5e-5)

    # Lock passive unactuated hinges (e.g. unactuated fingers) + optional requested locked joints
    eq_jnts = {e.name1 for e in spec.equalities if e.name1} | {e.name2 for e in spec.equalities if e.name2}
    for jn, j in joints_by_name.items():
        if j.type == mj.mjtJoint.mjJNT_HINGE and jn not in act_jnames and jn not in eq_jnts:
            eq = spec.add_equality()
            eq.type = mj.mjtEq.mjEQ_JOINT
            eq.name1 = jn
            eq.data[:5] = [0.0, 0.0, 0.0, 0.0, 0.0]
    if lock_substrings:
        for jn, j in joints_by_name.items():
            if j.type == mj.mjtJoint.mjJNT_HINGE and any(s in jn for s in lock_substrings):
                eq = spec.add_equality()
                eq.type = mj.mjtEq.mjEQ_JOINT
                eq.name1 = jn
                eq.data[:5] = [0.0, 0.0, 0.0, 0.0, 0.0]

    # Measure effective diagonal inertia M_jj and standardize all joint actuators to affine PD servos
    m0 = spec.compile()
    d0 = mj.MjData(m0)
    mj.mj_resetData(m0, d0)
    mj.mj_forward(m0, d0)
    M = np.zeros((m0.nv, m0.nv), dtype=np.float64)
    mj.mj_fullM(m0, d0, M)
    M_diag = np.maximum(np.diag(M), 1e-5)
    mass = float(m0.body_mass[1:].sum())

    omega = 2.0 * math.pi * omega_hz
    act_rows = []
    for a_idx, act in enumerate(spec.actuators):
        if m0.actuator_trntype[a_idx] != mj.mjtTrn.mjTRN_JOINT:
            continue
        j_id = int(m0.actuator_trnid[a_idx, 0])
        if m0.jnt_type[j_id] != mj.mjtJoint.mjJNT_HINGE:
            continue
        dof = int(m0.jnt_dofadr[j_id])
        jn = mj.mj_id2name(m0, mj.mjtObj.mjOBJ_JOINT, j_id)
        I_eff = float(M_diag[dof])
        arm = float(m0.dof_armature[dof])
        if m0.actuator_forcelimited[a_idx]:
            tmax = max(abs(float(m0.actuator_forcerange[a_idx, 0])), abs(float(m0.actuator_forcerange[a_idx, 1])))
        elif m0.actuator_ctrllimited[a_idx] and int(m0.actuator_biastype[a_idx]) != int(mj.mjtBias.mjBIAS_AFFINE):
            tmax = (
                max(abs(float(m0.actuator_ctrlrange[a_idx, 0])), abs(float(m0.actuator_ctrlrange[a_idx, 1])))
                * max(abs(float(m0.actuator_gear[a_idx, 0])), 1.0)
            )
        else:
            tmax = max(2.0 * mass, 10.0)
        is_vendor_pos = (
            int(m0.actuator_biastype[a_idx]) == int(mj.mjtBias.mjBIAS_AFFINE)
            and float(m0.actuator_gainprm[a_idx, 0]) > 1.0
        )
        if override_armature or not is_vendor_pos:
            kp = min(max(arm * omega * omega, 0.5), max(2.5 * tmax, 0.5))
            kd = 2.0 * zeta * math.sqrt(kp * I_eff)
        else:
            kp = float(m0.actuator_gainprm[a_idx, 0])
            kd = float(-m0.actuator_biasprm[a_idx, 2])
            if kd < 0.2 * 2.0 * math.sqrt(kp * I_eff):
                kd = 2.0 * zeta * math.sqrt(kp * I_eff)
        act.gear[0] = 1.0
        act.gaintype = mj.mjtGain.mjGAIN_FIXED
        act.biastype = mj.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = kp
        act.biasprm[:3] = [0.0, -kp, -kd]
        act.ctrllimited = mj.mjtLimited.mjLIMITED_FALSE
        act.forcelimited = mj.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-tmax, tmax]
        act_rows.append({
            "joint": jn, "kp": round(kp, 3), "kd": round(kd, 4),
            "armature": round(arm, 6), "I_eff": round(I_eff, 5),
            "tau_max": round(tmax, 2),
        })

    # Ground root height so lowest floor-collidable foot geom kisses z = 0
    dz = _stand_height_offset(m0)
    root_name = mj.mj_id2name(m0, mj.mjtObj.mjOBJ_BODY, int(m0.jnt_bodyid[0]))
    root_b = next(b for b in spec.bodies if b.name == root_name)
    root_b.pos[2] = float(root_b.pos[2]) + dz

    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_xml = out_dir / "body_mjw.xml"
    out_xml.write_text(spec.to_xml())
    m = mj.MjModel.from_xml_path(str(out_xml))

    # Verify KinTreeSpec construction (auto LCA pelvis re-rooting + foot detection + Buckingham-Pi)
    kt = KinTreeSpec.from_model(m, name=rig_name, device="cpu")
    unbounded = [
        mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, int(kt.act_jnt[i]))
        for i in range(kt.n_act)
        if not bool(m.jnt_limited[int(kt.act_jnt[i])])
    ]

    neutral_min_mm, sweep_min_mm = _self_contact_audit(m)
    stand_ok, z_drop, stand_peak_bw = True, 0.0, 0.0
    if verify_stand:
        d = mj.MjData(m)
        mj.mj_resetData(m, d)
        mj.mj_forward(m, d)
        z0 = float(d.xpos[int(m.jnt_bodyid[0]), 2])
        for a in range(m.nu):
            if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT:
                d.ctrl[a] = m.qpos0[int(m.jnt_qposadr[int(m.actuator_trnid[a, 0])])]
        stand_steps = max(1, fps // 2)
        settle_steps = max(1, fps // 20)
        bw = max(mass * 9.81, 1e-3)
        f6 = np.zeros(6, dtype=np.float64)
        worst_self_m = 0.0
        for st in range(stand_steps):
            mj.mj_step(m, d)
            if st >= settle_steps:
                fz_tot = 0.0
                for ci in range(d.ncon):
                    c = d.contact[ci]
                    b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                    if b1 == 0 or b2 == 0:
                        mj.mj_contactForce(m, d, ci, f6)
                        fz_tot += abs(float(f6[0]))
                    else:
                        worst_self_m = min(worst_self_m, float(c.dist))
                stand_peak_bw = max(stand_peak_bw, fz_tot / bw)
        z1 = float(d.xpos[int(m.jnt_bodyid[0]), 2])
        r22 = float(d.xmat[int(m.jnt_bodyid[0]), 8])
        z_drop = z0 - z1
        stand_ok = bool(
            math.isfinite(z1)
            and abs(z_drop) < 0.05 * max(z0, 0.3)
            and r22 > 0.95
            and stand_peak_bw < 2.5
            and worst_self_m >= -0.005
        )
        if not stand_ok:
            raise ValueError(
                f"0.5 s stand preflight failed for {rig_name} "
                f"(dz={z_drop * 100:+.2f}cm, R22={r22:.3f}, peak_F={stand_peak_bw:.2f}BW, self={worst_self_m * 1000:.1f}mm)"
            )

    meta = {
        "name": rig_name,
        "xml": str(out_xml),
        "mass_kg": round(mass, 2),
        "pelvis_height_m": round(float(kt.pol_leg_length), 3),
        "n_act": int(kt.n_act),
        "root_body": kt.body_names[kt.root_body],
        "pelvis_body": kt.body_names[kt.pelvis_body],
        "rerooted": bool(kt.pelvis_body != kt.root_body),
        "foot_l": kt.body_names[kt.foot_l],
        "foot_r": kt.body_names[kt.foot_r],
        "unbounded_hinges": unbounded,
        "ported_pairs": ported_pairs,
        "neutral_self_min_mm": neutral_min_mm,
        "sweep_self_min_mm": sweep_min_mm,
        "stand_ok": stand_ok,
        "stand_peak_bw": round(stand_peak_bw, 2),
        "actuators": act_rows,
    }
    (out_dir / "rig_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
