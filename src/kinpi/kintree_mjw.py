"""CUDA-graphed MuJoCo Warp simulator pool for ANY floating-base humanoid rig in KinTree-Pi.

Wraps one ``mjw.Model`` + ``mjw.Data`` per topology family (e.g., 40 anatomic_soma humans in ONE
batched pool, or Unitree G1), supporting:
  - Per-world multi-body geometry, mass, inertia, CoM, armature, and torque limits (matching BodyPool)
  - 32-substep PD target ramping + universal absolute-zeta gain ramping (including stiff servo locks)
  - Exact L/R foot ground-force accumulation using ``spec.foot_l`` and ``spec.foot_r``.

IMPORTANT: Warp / mujoco_warp are imported lazily inside ``GpuRigSim.__init__`` so pure-CPU tests
and scripts can import this module without touching CUDA or Warp kernel caches.
"""

from __future__ import annotations

from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from kinpi.feet import FORCE_SIZE, outputs as foot_outputs
from kinpi.kintree import G, KinTreeSpec, floor_collidable_geoms, kintree_fk
from kinpi.kintree_eval import SUBSTEPS
from kinpi.kintree_variants import KinTreeVariantBank

PRIMARY_FIELDS = (
    "body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "body_inertia", "jnt_pos",
    "geom_size", "geom_pos", "geom_quat", "dof_armature", "actuator_gainprm", "actuator_biasprm",
    "actuator_forcerange",
)
DERIVED_FIELDS = (
    "body_subtreemass", "body_invweight0", "dof_invweight0", "geom_aabb", "geom_rbound", "actuator_acc0",
)


def universal_foot_dims(m: mj.MjModel, spec: KinTreeSpec) -> np.ndarray:
    """[2, 4] (cx, cy, length, width) of each foot's floor-contact sole in the foot body frame at neutral pose."""
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    floor_geoms = floor_collidable_geoms(m)
    out = np.zeros((2, 4), dtype=np.float32)
    for s, fb in enumerate((spec.foot_l, spec.foot_r)):
        R_f = d.xmat[fb].reshape(3, 3)
        p_f = d.xpos[fb]
        foot_bodies = []
        for b in range(1, m.nbody):
            cur = b
            while cur > 0:
                if cur == fb:
                    foot_bodies.append(b)
                    break
                cur = int(m.body_parentid[cur])
        foot_bset = set(foot_bodies)
        gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in foot_bset and g in floor_geoms]
        if not gs:
            gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in foot_bset
                  and (m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0)]
        chunks = []
        for g in gs:
            gt = int(m.geom_type[g])
            Rg = d.geom_xmat[g].reshape(3, 3)
            pg = d.geom_xpos[g]
            sz = m.geom_size[g]
            if gt == int(mj.mjtGeom.mjGEOM_MESH) and int(m.geom_dataid[g]) >= 0:
                mid = int(m.geom_dataid[g])
                v0, nv = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                verts_w = pg[None, :] + m.mesh_vert[v0:v0 + nv].astype(np.float64) @ Rg.T
                chunks.append((verts_w - p_f[None, :]) @ R_f)
                continue
            if gt == int(mj.mjtGeom.mjGEOM_SPHERE):
                ext = np.array([sz[0], sz[0], sz[0]])
            elif gt == int(mj.mjtGeom.mjGEOM_CAPSULE):
                ext = np.array([sz[0], sz[0], sz[1] + sz[0]])
            elif gt == int(mj.mjtGeom.mjGEOM_CYLINDER):
                ext = np.array([sz[0], sz[0], sz[1]])
            elif gt == int(mj.mjtGeom.mjGEOM_BOX):
                ext = sz[:3]
            else:
                r = float(m.geom_rbound[g]) if m.geom_rbound[g] > 0 else 0.05
                ext = np.array([r, r, r])
            corners = [
                R_f.T @ (pg + Rg @ (np.array([sx, sy, sz_s]) * ext) - p_f)
                for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz_s in (-1.0, 1.0)
            ]
            chunks.append(np.asarray(corners))
        if chunks:
            P = np.concatenate(chunks, 0)
            lo, hi = P[:, :2].min(0), P[:, :2].max(0)
            out[s] = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]),
                      max(float(hi[0] - lo[0]), 0.04), max(float(hi[1] - lo[1]), 0.03)]
        else:
            L = spec.leg_length
            out[s] = [0.0, 0.0, max(0.20 * L, 0.04), max(0.08 * L, 0.03)]
    return out


_WARP_MOD = None


def _load_warp():
    """Lazily import warp/mujoco_warp and define module-level kernels (so annotations resolve cleanly)."""
    global _WARP_MOD, wp, _mjw_types
    if _WARP_MOD is not None:
        return _WARP_MOD
    import warp as _wp

    _wp.config.quiet = True
    import mujoco_warp as _mjw
    from mujoco_warp._src import types as _types
    from kinpi.pool import _accumulate_kernel, _crash_kernel, _foot_force_kernel

    wp = _wp
    _mjw_types = _types

    @_wp.kernel
    def _kt_ctrl_kernel(
        prev: wp.array2d(dtype=float), new: wp.array2d(dtype=float), frac: float,
        act_idx: wp.array(dtype=int), ctrl: wp.array2d(dtype=float),
    ):
        w, j = wp.tid()
        ctrl[w, act_idx[j]] = prev[w, j] + (new[w, j] - prev[w, j]) * frac

    @_wp.kernel
    def _kt_gain_kernel(
        kp0: wp.array2d(dtype=float), kd0: wp.array2d(dtype=float),
        kp1: wp.array2d(dtype=float), kd1: wp.array2d(dtype=float),
        frac: float, act_idx: wp.array(dtype=int),
        gainprm: wp.array2d(dtype=_mjw_types.vec10f), biasprm: wp.array2d(dtype=_mjw_types.vec10f),
    ):
        w, j = wp.tid()
        kp = kp0[w, j] + (kp1[w, j] - kp0[w, j]) * frac
        kd = kd0[w, j] + (kd1[w, j] - kd0[w, j]) * frac
        a = act_idx[j]
        g = gainprm[w, a]
        g[0] = kp
        gainprm[w, a] = g
        b = biasprm[w, a]
        b[1] = -kp
        b[2] = -kd
        biasprm[w, a] = b

    _WARP_MOD = (_wp, _mjw, _foot_force_kernel, _accumulate_kernel, _crash_kernel, _kt_ctrl_kernel, _kt_gain_kernel)
    return _WARP_MOD


class GpuRigSim:
    """``nworld`` parallel MJWarp worlds for one humanoid topology (supports K base bodies + V Pi-variants)."""

    def __init__(
        self,
        model_xml: Path | mj.MjModel | list[Path | mj.MjModel],
        nworld: int,
        spec: KinTreeSpec,
        device: str = "cuda:0",
        nconmax: int = 96,
        njmax: int = 640,
        variants: KinTreeVariantBank | None = None,
    ):
        (self._wp, self._mjw, self._foot_force_kernel, self._accumulate_kernel, self._crash_kernel,
         self._kt_ctrl_kernel, self._kt_gain_kernel) = _load_warp()
        wp, mjw = self._wp, self._mjw

        items = [model_xml] if isinstance(model_xml, (str, Path, mj.MjModel)) else list(model_xml)
        self.base_models = [x if isinstance(x, mj.MjModel) else mj.MjModel.from_xml_path(str(x)) for x in items]
        for x, m in zip(items, self.base_models):
            if int(m.opt.iterations) < 20 or int(m.opt.ls_iterations) < 20:
                raise ValueError(
                    f"{x}: baked XML solver budget too low for GPU/CPU parity "
                    f"(iterations={m.opt.iterations}, ls_iterations={m.opt.ls_iterations}; need >= 20). "
                    f"Re-bake the rig with scripts/prepare_robot.py()."
                )
        self.m = self.base_models[0]
        self.W = nworld
        self.spec = spec
        self.dev = torch.device(device)
        self.variants = variants
        self.act_indices = [
            a for a in range(self.m.nu)
            if self.m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT
            and self.m.jnt_type[int(self.m.actuator_trnid[a, 0])] == mj.mjtJoint.mjJNT_HINGE
        ]
        assert len(self.act_indices) == spec.n_act
        self._act_idx_t = torch.tensor(self.act_indices, dtype=torch.long, device=self.dev)

        wp.init()
        self.stream = torch.cuda.Stream(device=self.dev)
        self.wstream = wp.stream_from_torch(self.stream)
        with wp.ScopedStream(self.wstream), torch.cuda.stream(self.stream):
            self.wm = mjw.put_model(self.m)
            if hasattr(self.wm.opt, "warn_overflow"):
                self.wm.opt.warn_overflow = 0
            # Batch PRIMARY + DERIVED fields per world (exact BodyPool pattern) so multi-body pools
            # AND continuous Buckingham-Pi jitter / locked-joint torque caps run in ONE MJWarp model!
            self.base: dict[str, torch.Tensor] = {}
            self.field: dict[str, torch.Tensor] = {}
            for f in PRIMARY_FIELDS + DERIVED_FIELDS:
                if not hasattr(self.wm, f) or not hasattr(self.m, f):
                    continue
                arr = getattr(self.wm, f)
                vals = np.stack([np.asarray(getattr(m, f), dtype=np.float32) for m in self.base_models], 0)
                full = np.ascontiguousarray(np.broadcast_to(vals[:1], (nworld, *vals.shape[1:])))
                setattr(self.wm, f, wp.array(full, dtype=arr.dtype, device=str(self.dev)))
                self.base[f] = torch.tensor(vals, device=self.dev)
                self.field[f] = wp.to_torch(getattr(self.wm, f)).view(nworld, *vals.shape[1:])

            self.wd = mjw.put_data(self.m, mj.MjData(self.m), nworld=nworld, nconmax=nconmax, njmax=njmax)
            v = wp.to_torch
            self.qpos, self.qvel, self.ctrl = v(self.wd.qpos), v(self.wd.qvel), v(self.wd.ctrl)
            self.qacc_warmstart = v(self.wd.qacc_warmstart)

            side = np.full(self.m.nbody, -1, dtype=np.int32)
            for b in range(1, self.m.nbody):
                cur = b
                while cur > 0:
                    if cur == spec.foot_l:
                        side[b] = 0
                        break
                    if cur == spec.foot_r:
                        side[b] = 1
                        break
                    cur = int(self.m.body_parentid[cur])
            self._body_side = wp.array(side, dtype=int, device=str(self.dev))
            nonfoot = (side < 0).astype(np.int32)
            nonfoot[0] = 0
            self._body_crash = wp.array(nonfoot, dtype=int, device=str(self.dev))
            self._geom_bodyid = wp.array(self.m.geom_bodyid.astype(np.int32), dtype=int, device=str(self.dev))
            self._act_idx = wp.array(np.array(self.act_indices, dtype=np.int32), dtype=int, device=str(self.dev))
            self._sub = wp.zeros((nworld, 2, 7), dtype=float, device=str(self.dev))
            self._mean = wp.zeros((nworld, 2, 7), dtype=float, device=str(self.dev))
            self._peak = wp.zeros((nworld, 2), dtype=float, device=str(self.dev))
            self._peak_h = wp.zeros((nworld, 2), dtype=float, device=str(self.dev))
            self._crash = wp.zeros(nworld, dtype=int, device=str(self.dev))
            self.foot_mean_t, self.foot_peak_t, self.foot_peakh_t = v(self._mean), v(self._peak), v(self._peak_h)
            self.crash_t = v(self._crash)
            self.last_crash = torch.zeros(nworld, dtype=torch.bool, device=self.dev)

            na = spec.n_act
            self._cp = wp.zeros((nworld, na), dtype=float, device=str(self.dev))
            self._cn = wp.zeros((nworld, na), dtype=float, device=str(self.dev))
            self._kp0 = wp.zeros((nworld, na), dtype=float, device=str(self.dev))
            self._kd0 = wp.zeros((nworld, na), dtype=float, device=str(self.dev))
            self._kp1 = wp.zeros((nworld, na), dtype=float, device=str(self.dev))
            self._kd1 = wp.zeros((nworld, na), dtype=float, device=str(self.dev))
            self.cp_t, self.cn_t = v(self._cp), v(self._cn)
            self.kp0_t, self.kd0_t = v(self._kp0), v(self._kd0)
            self.kp1_t, self.kd1_t = v(self._kp1), v(self._kd1)
            self._adh = wp.zeros(self.wd.naconmax, dtype=float, device=str(self.dev))
            self._foot_dims_k = torch.tensor(
                np.stack([universal_foot_dims(m, spec) for m in self.base_models], 0),
                dtype=torch.float32, device=self.dev,
            )  # [K, 2, 4]
            self._foot_dims = self._foot_dims_k[:1].expand(nworld, -1, -1).clone()
            self._bw = torch.full((nworld,), spec.mass * G, dtype=torch.float32, device=self.dev)
            self._bpos = spec.body_pos[None].expand(nworld, -1, -1).clone()
            self._brot = spec.body_rot[None].expand(nworld, -1, -1, -1).clone()
            self._bjpos = spec.fk_b_jpos[None].expand(nworld, -1, -1).clone()
            self._foot_ids = [spec.foot_l, spec.foot_r]
        self._graph = None
        self.stream.synchronize()

    def _follow(self):
        self.stream.wait_stream(torch.cuda.current_stream(self.dev))

    def set_world_variants(self, world_idx: torch.Tensor, variant_ids: torch.Tensor):
        """Apply base-body geometry + per-variant mass/inertia/CoM/armature/torque caps and run mjw.set_const."""
        if self.variants is None or len(world_idx) == 0:
            return
        vb = self.variants
        idx = world_idx.to(self.dev)
        vid = variant_ids.to(self.dev)
        bi = vb.base_body[vid]
        self._follow()
        with torch.cuda.stream(self.stream):
            for f in self.field:
                self.field[f][idx] = self.base[f][bi]
            self.field["body_mass"][idx] = vb.body_mass[vid]
            self.field["body_inertia"][idx] = vb.body_inertia[vid]
            self.field["body_ipos"][idx] = vb.body_ipos[vid]
            self.field["dof_armature"][idx.unsqueeze(1), self.spec.act_dof_idx.unsqueeze(0)] = vb.armature[vid]
            if "actuator_forcerange" in self.field:
                tau = vb.sim_tau_max[vid]
                fr = self.field["actuator_forcerange"][idx]
                fr[:, self._act_idx_t, 0] = -tau
                fr[:, self._act_idx_t, 1] = tau
                self.field["actuator_forcerange"][idx] = fr
            self._bw[idx] = vb.mass[vid] * G
            self._foot_dims[idx] = self._foot_dims_k[bi]
            self._bpos[idx] = vb.body_pos_k[bi]
            self._brot[idx] = vb.body_rot_k[bi]
            self._bjpos[idx] = vb.fk_b_jpos_k[bi]
            with self._wp.ScopedStream(self.wstream):
                self._mjw.set_const(self.wm, self.wd)
        self.stream.synchronize()

    def reset_worlds(self, idx: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor):
        self._follow()
        with torch.cuda.stream(self.stream):
            self.qpos[idx] = qpos.float()
            self.qvel[idx] = qvel.float()
            self.qacc_warmstart[idx] = 0.0
        self.stream.synchronize()

    def _launch_force(self):
        wp = self._wp
        c = self.wd.contact
        adh = c.adhesion if hasattr(c, "adhesion") else self._adh
        wp.launch(
            self._foot_force_kernel, dim=self.wd.naconmax,
            inputs=[self.wm.opt.cone, c.frame, c.friction, c.dim, c.efc_address, c.worldid, adh,
                    c.geom, self.wd.efc.force, self.wd.njmax, self.wd.nacon, self._geom_bodyid,
                    self._body_side, c.pos, self._sub],
            stream=self.wstream,
        )
        wp.launch(
            self._crash_kernel, dim=self.wd.naconmax,
            inputs=[c.geom, c.worldid, self.wd.nacon, self._geom_bodyid, self._body_crash, self._crash],
            stream=self.wstream,
        )

    def _capture(self):
        wp, mjw = self._wp, self._mjw
        with wp.ScopedStream(self.wstream), torch.cuda.stream(self.stream):
            mjw.step(self.wm, self.wd)
            self._launch_force()
            self._sub.zero_()
            self._crash.zero_()
            with wp.ScopedCapture(stream=self.wstream) as cap:
                self._mean.zero_()
                self._peak.zero_()
                self._peak_h.zero_()
                self._crash.zero_()
                inv = 1.0 / SUBSTEPS
                for s in range(SUBSTEPS):
                    frac = (s + 1) / SUBSTEPS
                    wp.launch(self._kt_ctrl_kernel, dim=(self.W, self.spec.n_act),
                              inputs=[self._cp, self._cn, frac, self._act_idx, self.wd.ctrl], stream=self.wstream)
                    wp.launch(self._kt_gain_kernel, dim=(self.W, self.spec.n_act),
                              inputs=[self._kp0, self._kd0, self._kp1, self._kd1, frac, self._act_idx,
                                      self.wm.actuator_gainprm, self.wm.actuator_biasprm], stream=self.wstream)
                    mjw.step(self.wm, self.wd)
                    self._launch_force()
                    wp.launch(self._accumulate_kernel, dim=(self.W, 2),
                              inputs=[self._sub, inv, self._mean, self._peak, self._peak_h], stream=self.wstream)
        self._graph = cap.graph

    def step(self, ctrl_prev: torch.Tensor, ctrl_new: torch.Tensor,
             kp0: torch.Tensor, kd0: torch.Tensor, kp1: torch.Tensor, kd1: torch.Tensor):
        """Run one 30 Hz control step (32 substeps) -> (qpos1, qvel1, forces [W, 14] in BW, heading+CoP)."""
        self._follow()
        with torch.cuda.stream(self.stream):
            self.cp_t.copy_(ctrl_prev)
            self.cn_t.copy_(ctrl_new)
            self.kp0_t.copy_(kp0)
            self.kd0_t.copy_(kd0)
            self.kp1_t.copy_(kp1)
            self.kd1_t.copy_(kd1)
            if self._graph is None:
                self._capture()
            self._wp.capture_launch(self._graph, stream=self.wstream)
        self.stream.synchronize()

        q1 = self.qpos.clone()
        v1 = self.qvel.clone()
        self.last_crash = (self.crash_t > 0).clone()
        xpos, xmat, _, _ = kintree_fk(self.spec, q1, body_pos=self._bpos, body_rot=self._brot, fk_b_jpos=self._bjpos)
        fpos = xpos[:, self._foot_ids]
        frot = xmat[:, self._foot_ids]
        forces = foot_outputs(self.foot_mean_t, self.foot_peak_t, self.foot_peakh_t,
                              self._bw, q1[:, 3:7], fpos, frot, self._foot_dims)
        return q1, v1, forces
