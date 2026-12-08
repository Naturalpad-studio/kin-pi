"""Many bodies in one MuJoCo Warp model: the training pool simulator and collector step.

Every Anny body shares anatomic_soma's topology (bodies, hinges, actuators, geoms), so one ``mjw.Model``
holds the whole pool: the fields that differ between bodies (segment offsets, masses, inertias, CoMs, foot
geoms, PD gains, strength limits, armature) are batched per world, and ``mjw.set_const`` recomputes the
derived constants (subtree mass, invweight0, geom bounds) per world. World w simulates body ``assign[w]``.

One control step = ``substeps`` physics steps (30 Hz policy on 960 Hz physics, as the frozen adapter and
physics check), captured once as a CUDA graph. During the step each foot's ground force
(Foot + ToeBase, robot-vs-world contacts, the same definition as MuJoCo contact) is accumulated per
substep: the mean 3D force over the step, its peak vertical and peak horizontal magnitude, and the centre-of-pressure
sums.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import warp as wp

wp.config.quiet = True  # before mujoco_warp initialises warp
import mujoco_warp as mjw  # noqa: E402
from mujoco_warp._src import support as _mjw_support  # noqa: E402
from mujoco_warp._src import types as _mjw_types  # noqa: E402

SUBSTEPS = 32  # 960 Hz physics / 30 Hz control
NCONMAX, NJMAX = 96, 640  # per world: a body down on the floor touches with most of its 40 capsules (4 pyramid rows each) + 52 limits

# Fields set per world from each body's own compiled model ...
PRIMARY = ("body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "body_inertia", "jnt_pos",
           "geom_size", "geom_pos", "geom_quat", "dof_armature", "actuator_gainprm", "actuator_biasprm",
           "actuator_forcerange")
# ... and derived from them by mjw.set_const (also per world).
DERIVED = ("body_subtreemass", "body_invweight0", "dof_invweight0", "geom_aabb", "geom_rbound", "actuator_acc0")
# Differ between bodies but are not used by our simulation (sleeping is off).
IGNORED = ("dof_length",)
FOOT_SIDES = {"LeftFoot": 0, "LeftToeBase": 0, "RightFoot": 1, "RightToeBase": 1}
# internal follow-up: bodies whose floor contact is a crash (the flip grace window ends at once): pelvis, trunk, neck, head,
# thighs, shins (a knee down). Arms and hands are not: flips and handsprings may put them down.
CRASH_BODIES = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "LeftLeg", "RightLeg", "LeftShin", "RightShin")


def _np_field(m: mj.MjModel, name: str) -> np.ndarray:
    return np.asarray(getattr(m, name))


def check_topology(models: list[mj.MjModel], names: list[str]) -> None:
    """All bodies must be the same articulated tree (same names, sizes and types)."""
    ref = models[0]
    for m, n in zip(models[1:], names[1:]):
        for size in ("nq", "nv", "nu", "nbody", "njnt", "ngeom"):
            if getattr(m, size) != getattr(ref, size):
                raise ValueError(f"{n}: {size} {getattr(m, size)} != {getattr(ref, size)} ({names[0]})")
        for obj, count in ((mj.mjtObj.mjOBJ_BODY, ref.nbody), (mj.mjtObj.mjOBJ_JOINT, ref.njnt), (mj.mjtObj.mjOBJ_ACTUATOR, ref.nu)):
            for i in range(count):
                if mj.mj_id2name(m, obj, i) != mj.mj_id2name(ref, obj, i):
                    raise ValueError(f"{n}: {obj.name} {i} is {mj.mj_id2name(m, obj, i)!r}, not {mj.mj_id2name(ref, obj, i)!r}")
        for f in ("body_parentid", "jnt_type", "jnt_bodyid", "geom_type", "geom_bodyid", "actuator_trnid", "geom_contype", "geom_conaffinity"):
            if not np.array_equal(_np_field(m, f), _np_field(ref, f)):
                raise ValueError(f"{n}: {f} differs from {names[0]}")


@wp.kernel
def _foot_force_kernel(
    opt_cone: int,
    contact_frame: wp.array(dtype=wp.mat33),
    contact_friction: wp.array(dtype=_mjw_types.vec5),
    contact_dim: wp.array(dtype=int),
    contact_efc_address: wp.array2d(dtype=int),
    contact_worldid: wp.array(dtype=int),
    contact_adhesion: wp.array(dtype=float),
    contact_geom: wp.array(dtype=wp.vec2i),
    efc_force: wp.array2d(dtype=float),
    njmax: int,
    nacon: wp.array(dtype=int),
    geom_bodyid: wp.array(dtype=int),
    body_side: wp.array(dtype=int),
    contact_pos: wp.array(dtype=wp.vec3),
    out: wp.array3d(dtype=float),  # [nworld, 2, 7] per foot this substep: force xyz (N), sum p max(fz, 0), sum max(fz, 0)
):
    cid = wp.tid()
    if cid >= nacon[0]:
        return
    g = contact_geom[cid]
    b1 = geom_bodyid[g[0]]
    b2 = geom_bodyid[g[1]]
    if (b1 == 0) == (b2 == 0):  # robot-vs-world contacts only
        return
    body = b1
    sign = -1.0  # force on geom1 is minus the force geom1 exerts on geom2
    if b1 == 0:
        body = b2
        sign = 1.0
    side = body_side[body]
    if side < 0:
        return
    w = contact_worldid[cid]
    f = _mjw_support.contact_force_fn(opt_cone, contact_frame, contact_friction, contact_dim, contact_efc_address,
                                      contact_adhesion, efc_force, njmax, nacon, w, cid, True)
    fw = sign * wp.spatial_top(f)
    wp.atomic_add(out, w, side, 0, fw[0])
    wp.atomic_add(out, w, side, 1, fw[1])
    wp.atomic_add(out, w, side, 2, fw[2])
    fz = wp.max(fw[2], 0.0)
    p = contact_pos[cid]
    wp.atomic_add(out, w, side, 3, p[0] * fz)
    wp.atomic_add(out, w, side, 4, p[1] * fz)
    wp.atomic_add(out, w, side, 5, p[2] * fz)
    wp.atomic_add(out, w, side, 6, fz)


@wp.kernel
def _crash_kernel(contact_geom: wp.array(dtype=wp.vec2i), contact_worldid: wp.array(dtype=int), nacon: wp.array(dtype=int),
                  geom_bodyid: wp.array(dtype=int), body_crash: wp.array(dtype=int), out: wp.array(dtype=int)):
    """Per world: count of robot-vs-floor contacts of CRASH_BODIES this substep (added up over the control step)."""
    cid = wp.tid()
    if cid >= nacon[0]:
        return
    g = contact_geom[cid]
    b1 = geom_bodyid[g[0]]
    b2 = geom_bodyid[g[1]]
    if (b1 == 0) == (b2 == 0):
        return
    body = b1
    if b1 == 0:
        body = b2
    if body_crash[body] == 1:
        wp.atomic_add(out, contact_worldid[cid], 1)


@wp.kernel
def _accumulate_kernel(sub: wp.array3d(dtype=float), inv_steps: float, mean: wp.array3d(dtype=float), peak: wp.array2d(dtype=float),
                       peak_h: wp.array2d(dtype=float)):
    w, s = wp.tid()
    for i in range(7):
        mean[w, s, i] = mean[w, s, i] + sub[w, s, i] * inv_steps
    peak[w, s] = wp.max(peak[w, s], sub[w, s, 2])
    peak_h[w, s] = wp.max(peak_h[w, s], wp.sqrt(sub[w, s, 0] * sub[w, s, 0] + sub[w, s, 1] * sub[w, s, 1]))
    for i in range(7):
        sub[w, s, i] = 0.0


@wp.kernel
def _ramp_ctrl_kernel(prev: wp.array2d(dtype=float), new: wp.array2d(dtype=float), frac: float, ctrl: wp.array2d(dtype=float)):
    w, j = wp.tid()
    ctrl[w, j] = prev[w, j] + (new[w, j] - prev[w, j]) * frac


@wp.kernel
def _gain_kernel(lp: wp.array2d(dtype=float), ln: wp.array2d(dtype=float), frac: float, idx: wp.array(dtype=int),
                 kp0: wp.array2d(dtype=float), kd0: wp.array2d(dtype=float), n: int,
                 gainprm: wp.array2d(dtype=_mjw_types.vec10f), biasprm: wp.array2d(dtype=_mjw_types.vec10f)):
    """internal: servo gains of the impedance joints at one substep, log multipliers ramping from lp to ln."""
    w, j = wp.tid()
    lk = lp[w, j] + (ln[w, j] - lp[w, j]) * frac
    lz = lp[w, j + n] + (ln[w, j + n] - lp[w, j + n]) * frac
    kp = kp0[w, j] * wp.exp(lk)
    kd = kd0[w, j] * wp.exp(lz + 0.5 * lk)
    a = idx[j]
    g = gainprm[w, a]
    g[0] = kp
    gainprm[w, a] = g
    b = biasprm[w, a]
    b[1] = -kp
    b[2] = -kd
    biasprm[w, a] = b


@dataclass
class Jitter:
    """Per-world physical jitter of the assigned body: segment mass (and inertia, the same factor) and CoM."""
    mass_frac: float = 0.10  # segment mass and inertia x U[1 - f, 1 + f]
    com_m: float = 0.01  # CoM offset U[-c, c] per axis, x H / 1.75 m


class BodyPool:
    """``nworld`` MJWarp worlds, world w simulating body ``assign[w]`` of ``model_xmls``."""

    def __init__(self, model_xmls: list[Path], heights_m: list[float], nworld: int, substeps: int = SUBSTEPS,
                 nconmax: int = NCONMAX, njmax: int = NJMAX, device: str = "cuda:0", seed: int = 0, impedance: bool = False,
                 imp_zeta: bool = True, imp_abs_zeta: bool = False):
        self.names = [Path(x).parent.name for x in model_xmls]
        self.models = [mj.MjModel.from_xml_path(str(x)) for x in model_xmls]
        check_topology(self.models, self.names)
        self.K, self.nworld, self.substeps = len(self.models), nworld, substeps
        self.device = torch.device(device)
        self.heights = torch.tensor(heights_m, dtype=torch.float32, device=self.device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        m0 = self.mjm = self.models[0]
        self._check_varying_fields()

        wp.config.quiet = True
        wp.init()
        self.stream = torch.cuda.Stream(device=self.device)
        self.wstream = wp.stream_from_torch(self.stream)
        with wp.ScopedStream(self.wstream), torch.cuda.stream(self.stream):
            self.wm = mjw.put_model(m0)
            # base values per body [K, ...] and per-world views [nworld, ...] of every varying field
            self.base, self.field = {}, {}
            for f in PRIMARY + DERIVED:
                arr = getattr(self.wm, f)
                vals = np.stack([_np_field(m, f) for m in self.models]).astype(np.float32)
                full = np.ascontiguousarray(np.broadcast_to(vals[:1], (nworld, *vals.shape[1:])))
                setattr(self.wm, f, wp.array(full, dtype=arr.dtype, device=str(self.device)))
                self.base[f] = torch.tensor(vals, device=self.device)
                self.field[f] = wp.to_torch(getattr(self.wm, f)).view(nworld, *vals.shape[1:])
            self.wd = mjw.put_data(m0, mj.MjData(m0), nworld=nworld, nconmax=nconmax, njmax=njmax)
            v = wp.to_torch
            self.qpos, self.qvel, self.ctrl = v(self.wd.qpos), v(self.wd.qvel), v(self.wd.ctrl)
            self.qacc_warmstart, self.actuator_force = v(self.wd.qacc_warmstart), v(self.wd.actuator_force)
            self.time = v(self.wd.time)
            side = np.full(m0.nbody, -1, dtype=np.int32)
            for b in range(m0.nbody):
                side[b] = FOOT_SIDES.get(mj.mj_id2name(m0, mj.mjtObj.mjOBJ_BODY, b) or "", -1)
            self._body_side = wp.array(side, dtype=int, device=str(self.device))
            crash = np.array([int((mj.mj_id2name(m0, mj.mjtObj.mjOBJ_BODY, b) or "") in CRASH_BODIES) for b in range(m0.nbody)], dtype=np.int32)
            self._body_crash = wp.array(crash, dtype=int, device=str(self.device))
            self._crash = wp.zeros(nworld, dtype=int, device=str(self.device))
            self.crash = v(self._crash)  # [nworld] crash contacts summed over the substeps of the last step
            self._geom_bodyid = wp.array(m0.geom_bodyid.astype(np.int32), dtype=int, device=str(self.device))
            self._sub = wp.zeros((nworld, 2, 7), dtype=float, device=str(self.device))
            self._mean = wp.zeros((nworld, 2, 7), dtype=float, device=str(self.device))
            self._peak = wp.zeros((nworld, 2), dtype=float, device=str(self.device))
            self._peak_h = wp.zeros((nworld, 2), dtype=float, device=str(self.device))
            self.foot_acc_mean, self.foot_force_peak, self.foot_peak_h = v(self._mean), v(self._peak), v(self._peak_h)  # N
            self.foot_force_mean = self.foot_acc_mean[..., 2]  # vertical (view); see foot_forces_bw
            self.foot_ids = [m0.body(f).id for f in ("LeftFoot", "RightFoot")]
            # PD targets ramp linearly from the previous control step's target to the new one over the substeps
            nu = m0.nu
            self._ctrl_prev = wp.zeros((nworld, nu), dtype=float, device=str(self.device))
            self._ctrl_new = wp.zeros((nworld, nu), dtype=float, device=str(self.device))
            self.ctrl_prev, self.ctrl_new = v(self._ctrl_prev), v(self._ctrl_new)
            # impedance action: log gain multipliers at the step's start and end, baked gains per world
            self.imp = None
            if impedance:
                from kinpi.impedance import SIZE, ImpedanceMap

                self.imp = ImpedanceMap(self.models, device=str(self.device), zeta=imp_zeta, abs_zeta=imp_abs_zeta)
                nj = len(self.imp.idx)
                self._imp_lp = wp.zeros((nworld, SIZE), dtype=float, device=str(self.device))
                self._imp_ln = wp.zeros((nworld, SIZE), dtype=float, device=str(self.device))
                self._imp_kp0 = wp.zeros((nworld, nj), dtype=float, device=str(self.device))
                self._imp_kd0 = wp.zeros((nworld, nj), dtype=float, device=str(self.device))
                self._imp_idx = wp.array(np.array(self.imp.idx, dtype=np.int32), dtype=int, device=str(self.device))
                self.imp_lp, self.imp_ln = v(self._imp_lp), v(self._imp_ln)
                self.imp_kp0, self.imp_kd0 = v(self._imp_kp0), v(self._imp_kd0)
        from kinpi.feet import foot_dims

        self.foot_dims = torch.tensor(np.stack([foot_dims(m) for m in self.models]), dtype=torch.float32, device=self.device)  # [K, 2, 4]
        self.assign = torch.zeros(nworld, dtype=torch.long, device=self.device)
        self.mass_scale = torch.ones(nworld, m0.nbody, device=self.device)
        self.com_offset = torch.zeros(nworld, m0.nbody, 3, device=self.device)
        self.set_bodies(torch.arange(nworld, device=self.device) % self.K)
        self._graph = None

    def _check_varying_fields(self) -> None:
        """Every batched field that differs between bodies must be handled (PRIMARY/DERIVED) or harmless."""
        import dataclasses

        handled = set(PRIMARY + DERIVED + IGNORED)
        for f in (x.name for x in dataclasses.fields(mjw.Model)):  # only what the GPU model holds
            if f in handled or not hasattr(self.mjm, f):
                continue
            try:
                vals = [_np_field(m, f) for m in self.models]
            except Exception:
                continue
            if not isinstance(vals[0], np.ndarray) or vals[0].dtype.kind not in "fiu" or vals[0].size == 0:
                continue
            if any(v.shape != vals[0].shape or not np.allclose(v, vals[0], rtol=0, atol=1e-9) for v in vals[1:]):
                raise ValueError(f"model field {f!r} differs between bodies and is not batched by BodyPool")

    # bodies ---------------------------------------------------------------------------------
    def set_bodies(self, assign: torch.Tensor, jitter: Jitter | None = None, worlds: torch.Tensor | None = None) -> None:
        """Assign bodies to worlds (all worlds, or ``worlds``) and redraw their jitter; recompute constants.

        Positions of the worlds are kept; call ``reset`` to place them. Derived constants are recomputed
        for all worlds by ``mjw.set_const``, which restores each world's state afterwards."""
        idx = torch.arange(self.nworld, device=self.device) if worlds is None else worlds
        self.assign[idx] = assign.to(self.device)
        n, nb = len(idx), self.mjm.nbody
        if jitter is None:
            ms = torch.ones(n, nb, device=self.device)
            dc = torch.zeros(n, nb, 3, device=self.device)
        else:
            u = torch.rand(n, nb, generator=self.gen, device=self.device)
            ms = 1.0 + jitter.mass_frac * (2 * u - 1)
            h = self.heights[self.assign[idx]][:, None, None]
            dc = jitter.com_m * (h / 1.75) * (2 * torch.rand(n, nb, 3, generator=self.gen, device=self.device) - 1)
            massless = self.base["body_mass"][self.assign[idx]] <= 0
            ms[massless], dc[massless] = 1.0, 0.0
            ms[:, 0], dc[:, 0] = 1.0, 0.0  # world body
        self.mass_scale[idx], self.com_offset[idx] = ms, dc
        b = self.assign[idx]
        self._follow_caller()
        with torch.cuda.stream(self.stream):
            for f in PRIMARY + DERIVED:
                self.field[f][idx] = self.base[f][b]
            if self.imp is not None:  # baked gains of the impedance joints (the neutral action), per world
                self.imp_kp0[idx] = self.imp.kp0[b]
                self.imp_kd0[idx] = self.imp.kd0[b]
            self.field["body_mass"][idx] *= ms
            self.field["body_inertia"][idx] *= ms[..., None]
            # CoM offset expressed in the body frame (inertial frame offset = body-frame offset)
            self.field["body_ipos"][idx] += dc
            with wp.ScopedStream(self.wstream):
                mjw.set_const(self.wm, self.wd)
        self.stream.synchronize()

    def body_mass(self) -> torch.Tensor:
        """[nworld] total mass of each world's (jittered) body."""
        return self.field["body_mass"][:, 1:].sum(1)

    # state ----------------------------------------------------------------------------------
    def _follow_caller(self) -> None:
        """The pool works on its own stream (Warp's stream is the same CUDA stream, ``wp.stream_from_torch``). Caller ->
        pool: wait for the caller's queued work (e.g. the policy pass that computes the targets) before reading its
        tensors, or the simulator executes whatever the buffers held before. Pool -> caller: every public call ends
        with a host-side ``synchronize`` of the pool stream, so states, forces and ``ctrl_prev`` are final on return."""
        self.stream.wait_stream(torch.cuda.current_stream(self.device))

    def reset(self, worlds: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor) -> None:
        self._follow_caller()
        with torch.cuda.stream(self.stream):
            self.qpos[worlds] = qpos.float()
            self.qvel[worlds] = qvel.float()
            self.qacc_warmstart[worlds] = 0.0
            self.ctrl_prev[worlds] = qpos[:, 7:].float()  # a fresh episode holds its starting pose
        self.stream.synchronize()

    def _capture(self) -> None:
        with wp.ScopedStream(self.wstream), torch.cuda.stream(self.stream):
            mjw.step(self.wm, self.wd)  # compile kernels outside the capture
            self._launch_force()
            self._sub.zero_()
            with wp.ScopedCapture(stream=self.wstream) as cap:
                self._mean.zero_()
                self._peak.zero_()
                self._peak_h.zero_()
                self._crash.zero_()
                for s in range(self.substeps):
                    wp.launch(_ramp_ctrl_kernel, dim=(self.nworld, self.mjm.nu),
                              inputs=[self._ctrl_prev, self._ctrl_new, float(s + 1) / self.substeps, self.wd.ctrl])
                    if self.imp is not None:
                        nj = len(self.imp.idx)
                        wp.launch(_gain_kernel, dim=(self.nworld, nj),
                                  inputs=[self._imp_lp, self._imp_ln, float(s + 1) / self.substeps, self._imp_idx, self._imp_kp0,
                                          self._imp_kd0, nj, self.wm.actuator_gainprm, self.wm.actuator_biasprm])
                    mjw.step(self.wm, self.wd)
                    self._launch_force()
                    wp.launch(_accumulate_kernel, dim=(self.nworld, 2), inputs=[self._sub, 1.0 / self.substeps, self._mean, self._peak, self._peak_h])
            self._graph = cap.graph

    def _launch_force(self) -> None:
        d, c = self.wd, self.wd.contact
        wp.launch(_foot_force_kernel, dim=d.naconmax,
                  inputs=[self.wm.opt.cone, c.frame, c.friction, c.dim, c.efc_address, c.worldid, c.adhesion if hasattr(c, "adhesion") else self._zeros_adhesion(),
                          c.geom, d.efc.force, d.njmax, d.nacon, self._geom_bodyid, self._body_side, c.pos, self._sub])
        wp.launch(_crash_kernel, dim=d.naconmax, inputs=[c.geom, c.worldid, d.nacon, self._geom_bodyid, self._body_crash, self._crash])

    def _zeros_adhesion(self):
        if not hasattr(self, "_adh"):
            self._adh = wp.zeros(self.wd.naconmax, dtype=float, device=str(self.device))
        return self._adh

    def step(self, ctrl: torch.Tensor, imp: tuple[torch.Tensor, torch.Tensor] | None = None) -> None:
        """One control step towards PD targets ``ctrl`` [nworld, nu]: the targets ramp linearly from the previous step's
        (``ctrl_prev``) over the substeps, so a new target never arrives as a step (light joints have ~100 rad/s PD
        dynamics: a target step makes them ring faster than a 30 Hz world model can follow)."""
        if self._graph is None:
            self._capture()
        self._follow_caller()
        with torch.cuda.stream(self.stream):
            self.ctrl_new.copy_(ctrl)
            if self.imp is not None:  # log gain multipliers at the step's start and end (None: the baked servo)
                if imp is None:
                    self.imp_lp.zero_()
                    self.imp_ln.zero_()
                else:
                    self.imp_lp.copy_(imp[0])
                    self.imp_ln.copy_(imp[1])
        wp.capture_launch(self._graph, stream=self.wstream)
        with torch.cuda.stream(self.stream):
            self.ctrl_prev.copy_(self.ctrl_new)
        self.stream.synchronize()

    def foot_forces_bw(self) -> tuple[torch.Tensor, torch.Tensor]:
        """([nworld, 2] mean, [nworld, 2] peak) vertical force per foot (left, right) over the last step, in BW."""
        bw = (self.body_mass() * 9.81)[:, None]
        return self.foot_force_mean / bw, self.foot_force_peak / bw

    def foot_outputs(self, foot_pos: torch.Tensor, foot_rot: torch.Tensor) -> torch.Tensor:
        """[nworld, kinpi.feet.FORCE_SIZE] force vector of the last step (kinpi.feet), given the Foot bodies' poses at the
        end of the step ([nworld, 2, 3], [nworld, 2, 3, 3], from forward kinematics of ``qpos``)."""
        from kinpi.feet import outputs

        return outputs(self.foot_acc_mean, self.foot_force_peak, self.foot_peak_h, self.body_mass() * 9.81, self.qpos[:, 3:7],
                       foot_pos, foot_rot, self.foot_dims[self.assign])
