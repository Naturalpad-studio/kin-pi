"""Impedance action on the legs and lumbar spine.

On 17 servos (both legs without toes: hip 3, knee 1, ankle 3 per side, and Spine1 3), the policy sets a stiffness
multiplier m_kp and a damping-ratio multiplier m_zeta = zeta / zeta0:

    kp = kp0 m_kp,   m_kp in [0.4, 2.5]
    zeta = zeta0 m_zeta in [zeta_min, zeta_max],  zeta_min = min(0.30, zeta0),  zeta_max = max(1.8 zeta0, 0.8)
    kd = kd0 (zeta / zeta0) sqrt(kp / kp0) = kd0 m_zeta sqrt(m_kp)

zeta0 = kd0 / (2 sqrt(kp0 (M_jj + armature))) with M the joint-space inertia at the neutral pose (armature excluded),
the metric of neck damping floor, so a multiplier means the same thing on every body.

State: the lagged log multipliers l = (log m_kp [17], log m_zeta [17]) of each world. Per control step the policy's 34
extra outputs a in [-1, 1] give a target, piecewise-linear in log space (0 -> x1, the baked servo exactly; -1 -> the
lower bound; +1 -> the upper bound), the lag moves l towards it with a first-order T_act = 50 ms, and the gains ramp
linearly in log space from the step's start value to its end value over the substeps, like the PD targets.
"""

from __future__ import annotations

import math
import re

import mujoco as mj
import numpy as np
import torch

JOINTS = re.compile(r"((Left|Right)(Leg_[xyz]|Shin_x|Foot_[xyz])|Spine1_[xyz])$")
N_JOINTS = 17
SIZE = 2 * N_JOINTS  # log m_kp (17), then log m_zeta (17)
KP_RANGE = (0.4, 2.5)
ZETA_FLOOR, ZETA_CEIL_FACTOR, ZETA_CEIL_MIN = 0.30, 1.8, 0.8
ABS_ZETA_RANGE = (0.30, 1.80)  # universal dimensionless damping ratio bounds (neutral action 0 -> ABS_ZETA_NEUTRAL)
ABS_ZETA_NEUTRAL = 1.0
T_ACT = 0.05  # s
CONTROL_DT = 1.0 / 30
BETA = 1.0 - math.exp(-CONTROL_DT / T_ACT)  # share of the gap to the target closed per control step


def actuator_indices(m: mj.MjModel) -> list[int]:
    names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, m.actuator_trnid[i, 0]) for i in range(m.nu)]
    idx = [i for i, n in enumerate(names) if JOINTS.match(n)]
    if len(idx) != N_JOINTS:
        raise ValueError(f"expected {N_JOINTS} impedance joints, found {len(idx)}")
    return idx


def neutral_zeta(m: mj.MjModel, idx: list[int]) -> np.ndarray:
    """[17] damping ratio of the baked servos at the neutral pose (neck-floor metric)."""
    arm = m.dof_armature.copy()
    m.dof_armature[:] = 0.0
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    m.dof_armature[:] = arm
    full = np.zeros((m.nv, m.nv))
    mj.mj_fullM(m, d, full)
    out = []
    for a in idx:
        dof = m.jnt_dofadr[m.actuator_trnid[a, 0]]
        kp, kd = m.actuator_gainprm[a, 0], -m.actuator_biasprm[a, 2]
        out.append(kd / (2 * math.sqrt(kp * (full[dof, dof] + arm[dof]))))
    return np.array(out)


class ImpedanceMap:
    """Gain map of K bodies of one topology: bounds per body in log space, target mapping, lag, gains."""

    def __init__(self, models: list[mj.MjModel], device="cpu", zeta: bool = True, abs_zeta: bool = False):
        """``zeta`` False: kp-only, the damping-ratio multipliers pinned at 1 (their log range is [0, 0], so the policy's
        ζ actions, exploration offsets on them included, have no effect anywhere).
        ``abs_zeta`` True: universal dimensionless damping ratio ζ in ABS_ZETA_RANGE centered at ABS_ZETA_NEUTRAL = 1.0
        for every joint and body (rather than multipliers relative to arbitrary baked ζ0)."""
        self.zeta = zeta
        self.abs_zeta = abs_zeta and zeta
        self.idx = actuator_indices(models[0])
        for m in models[1:]:
            if actuator_indices(m) != self.idx:
                raise ValueError("impedance joints differ between bodies")
        zeta0 = np.stack([neutral_zeta(m, self.idx) for m in models])  # [K, 17]
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        K = len(models)
        self.zeta0 = t(zeta0)
        if self.abs_zeta:
            zmin = np.full_like(zeta0, ABS_ZETA_RANGE[0])
            zmid = np.full_like(zeta0, ABS_ZETA_NEUTRAL)
            zmax = np.full_like(zeta0, ABS_ZETA_RANGE[1])
            self.mid = t(np.concatenate([np.zeros((K, N_JOINTS)), np.log(zmid / zeta0)], 1))
        else:
            zmin = np.minimum(ZETA_FLOOR, zeta0)
            zmax = np.maximum(ZETA_CEIL_FACTOR * zeta0, ZETA_CEIL_MIN)
            self.mid = t(np.zeros((K, SIZE)))
        self.lo = t(np.concatenate([np.full((K, N_JOINTS), math.log(KP_RANGE[0])), np.log(zmin / zeta0)], 1))  # [K, 34]
        self.hi = t(np.concatenate([np.full((K, N_JOINTS), math.log(KP_RANGE[1])), np.log(zmax / zeta0)], 1))  # [K, 34]
        if not zeta:
            self.lo[:, N_JOINTS:] = 0.0
            self.mid[:, N_JOINTS:] = 0.0
            self.hi[:, N_JOINTS:] = 0.0
        self.kp0 = t(np.stack([m.actuator_gainprm[self.idx, 0] for m in models]))  # [K, 17]
        self.kd0 = t(np.stack([-m.actuator_biasprm[self.idx, 2] for m in models]))
        self.names = [mj.mj_id2name(models[0], mj.mjtObj.mjOBJ_JOINT, models[0].actuator_trnid[i, 0]) for i in self.idx]
        self.tau0 = t(np.stack([m.actuator_forcerange[self.idx, 1] for m in models]))  # [K, 17] torque limits

    def neutral(self, body: torch.Tensor) -> torch.Tensor:
        """[n, 34] neutral log multipliers (relative to baked servos) at action 0: zeros for multiplier mode,
        [0, log(1.0 / zeta0)] for abs_zeta mode (critically damped on every joint and body)."""
        return self.mid[body]

    def policy_state(self, imp_state: torch.Tensor, body: torch.Tensor) -> torch.Tensor:
        """[n, 34] universal policy-facing impedance state (centered at 0 at the neutral action):
        [log(kp / kp0), log(zeta / zeta_neutral)]."""
        return imp_state - self.mid[body]

    def wm_input(self, prev: torch.Tensor, new: torch.Tensor, body: torch.Tensor, pd: bool = False) -> torch.Tensor:
        """The world model's impedance input: the log multipliers at the step's start and end [n, 68]; with ``pd``
        (``pd_features``) also the bodies' baked gains per unit torque limit, kp0 / tau_max and kd0 / tau_max [n, 34]."""
        if not pd:
            return torch.cat([prev, new], -1)
        return torch.cat([prev, new, self.kp0[body] / self.tau0[body], self.kd0[body] / self.tau0[body]], -1)

    def target(self, a: torch.Tensor, body: torch.Tensor) -> torch.Tensor:
        """[n, 34] target log multipliers of actions a [n, 34] (clamped to [-1, 1]) on bodies [n]."""
        a = a.clamp(-1.0, 1.0)
        m = self.mid[body]
        return m + torch.where(a >= 0, a * (self.hi[body] - m), -a * (self.lo[body] - m))

    @staticmethod
    def lag(prev: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """The lagged log multipliers at the end of a control step."""
        return prev + BETA * (target - prev)

    @staticmethod
    def gains(l: torch.Tensor, kp0: torch.Tensor, kd0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(kp, kd) [n, 17] of log multipliers l [n, 34]: kp = kp0 m_kp, kd = kd0 m_zeta sqrt(m_kp)."""
        lk, lz = l[:, :N_JOINTS], l[:, N_JOINTS:]
        return kp0 * torch.exp(lk), kd0 * torch.exp(lz + 0.5 * lk)

    @staticmethod
    def rules() -> dict:
        """The gain-map rules a checkpoint must have been trained with (checked when it is loaded)."""
        return {"kp_range": list(KP_RANGE), "zeta_floor": ZETA_FLOOR, "zeta_ceil": [ZETA_CEIL_FACTOR, ZETA_CEIL_MIN], "t_act_s": T_ACT}

    def to_dict(self) -> dict:
        """What a checkpoint records (harness recomputes zeta0 on each body from these rules)."""
        return {"joints": self.names, **self.rules(), "zeta": self.zeta, "abs_zeta": self.abs_zeta,
                **({"abs_zeta_range": list(ABS_ZETA_RANGE), "abs_zeta_neutral": ABS_ZETA_NEUTRAL} if self.abs_zeta else {}),
                "layout": "log m_kp [17], log m_zeta [17]; actions in [-1, 1], piecewise-linear in log space; lag and ramp in log space"}


def set_cpu_gains(m: mj.MjModel, idx: list[int], kp: np.ndarray, kd: np.ndarray) -> None:
    """Write servo gains on a CPU MuJoCo model (position actuators: gain kp, bias -kp q - kd qdot)."""
    m.actuator_gainprm[idx, 0] = kp
    m.actuator_biasprm[idx, 1] = -kp
    m.actuator_biasprm[idx, 2] = -kd


PD_SIZE = 4 * N_JOINTS  # pd_features: spring and damper torques at the step's start and end gains
PD_SIZE_CLIP = 6 * N_JOINTS  # with clip=True: spring, damper, and clipped net torque at start and end gains


def pd_features(imp: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor, ctrl: torch.Tensor, ctrl_prev: torch.Tensor,
                idx: torch.Tensor, clip: bool = False) -> torch.Tensor:
    """[n, 68] (or [n, 102] with ``clip=True``) the servo torques of the impedance joints per unit torque limit, at the
    state the step starts from (actuator i drives joint i, as kinpi.world_model.pd_error): the spring kp (q_sp - q) / tau_max
    and the damper -kd qdot / tau_max (plus clipped net torque clamp(s + d, -1, 1) when ``clip=True``) at the step's
    start gains (towards ``ctrl_prev``) and its end gains (towards ``ctrl``), with kp = kp0 m_kp and kd = kd0 m_zeta sqrt(m_kp)
    as the simulator applies them. ``imp`` [n, 102]: ``wm_input`` with pd."""
    n, S = N_JOINTS, SIZE
    ckp, ckd = imp[:, 2 * S:2 * S + n], imp[:, 2 * S + n:2 * S + 2 * n]
    q, qd = qpos[:, 7:][:, idx], qvel[:, 6:][:, idx]
    out = []
    for l, tgt in ((imp[:, :S], ctrl_prev), (imp[:, S:2 * S], ctrl)):
        lk, lz = l[:, :n], l[:, n:]
        sp = ckp * torch.exp(lk) * (tgt[:, idx] - q)
        dm = -ckd * torch.exp(lz + 0.5 * lk) * qd
        if clip:
            out += [sp, dm, (sp + dm).clamp(-1.0, 1.0)]
        else:
            out += [sp, dm]
    return torch.cat(out, 1)


def held_offsets(off: torch.Tensor, left: torch.Tensor, amp: float, hold: tuple[int, int], gen: torch.Generator):
    """Gain excitation (piecewise constant): each entry of the impedance-action offsets ``off`` [W, 34] keeps its value
    for ``left`` more control steps; an expired one is redrawn U[-amp, amp] and held U{hold[0] .. hold[1]} steps, each
    joint and gain independently (stiffness and damping decorrelated). Returns the offsets of this step and the
    steps left after it."""
    new = left <= 0
    u = torch.rand(off.shape, device=off.device, generator=gen)
    off = torch.where(new, amp * (2 * u - 1), off)
    h = torch.randint(hold[0], hold[1] + 1, left.shape, device=left.device, generator=gen)
    return off, torch.where(new, h, left) - 1
