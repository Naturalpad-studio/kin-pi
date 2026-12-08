"""State, goal and action representations shared by the world model, policy, critic and inference.

The simulator state of a world is MuJoCo's (qpos [59], qvel [58]). Networks never see it raw:

* ``features``: proprioceptive features, physically normalised (lengths / H, velocities / sqrt(gH),
  angular rates * sqrt(H/g)), expressed in the root's heading (yaw-only) frame so they do not depend on
  where the body stands or which way it faces; segment positions and velocities come from FK on the
  world's own body.
* ``delta`` / ``integrate``: the world model predicts the normalised change of (qpos, qvel) over one
  control step and ``integrate`` applies it, so the root's world position and yaw are integrated at every
  imagined step (the anchor-relative goal stays exact over the horizon).
* ``goal``: the next K reference frames relative to the body's own root (anchor mode).
* ``ActionMap``: the action scale of the PD targets (action base + alpha * action, built by kinpi.command),
  alpha_j = min(tau_max_j / kp_j, cap_j) (2 rad on load-bearing
  joints, 1.2 rad arms and wrists, 1 rad hip rotation, 0.5 rad neck and head: ``ALPHA_CAPS``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from kinpi.kinematics import BodyParams, Tree, forward_kinematics, mat_to_quat, mm3, mv3, quat_to_mat

G = 9.81
NQ, NV, NH = 59, 58, 52
ALPHA_CAP = 2.0  # rad
# Per-group caps (rad). Load-bearing joints keep 2 rad (heavy squats need the strength); light, non-load-bearing joints
# get less: with 2 rad an arm target throws the arm at ~33 rad/s into self-contacts, faster than the world model can
# follow, and the first milestone runs showed the policy exploiting exactly that (arms, wrists, hip rotation at
# 55-72 rad/s). BeyondMimic scales every joint by 0.25 tau_max / kp.
# Arms were capped at 0.5 rad while a CUDA stream race fed the simulator garbage targets; strikes need more, and the limb
# gravity feedforward (kinpi.gravity) now holds the arm's weight, so the whole range is for motion. The neck and head
# need little: the feedforward holds the head and the baked neck servo is damped (kinpi.prepare). Giving them
# (and hip rotation) 1.5 rad made the milestone worse (12/17 tracked against 15-16/17): range the policy exploits.
ALPHA_CAPS = ((r"(Left|Right)Leg_z", 1.0), (r"(Left|Right)(Shoulder|Arm|ForeArm|Hand)_", 1.2), (r"(Neck1|Neck2|Head)_", 0.5))


def alpha_caps(joint_names, rules=ALPHA_CAPS) -> torch.Tensor:
    """[nu] cap on alpha per actuated joint: the first (regex, cap) rule matching the joint name, else ALPHA_CAP."""
    import re

    caps = []
    for j in joint_names:
        caps.append(next((c for pat, c in rules if re.match(pat, j)), ALPHA_CAP))
    return torch.tensor(caps)
ACTION_CLIP = 1.5
DELTA_SIZE = 3 + 3 + 3 + 3 + NH + NH  # root dpos, drot, dvel, dangvel, dq, dqd


def heading_rot(R: torch.Tensor) -> torch.Tensor:
    """Yaw-only rotation [..., 3, 3] of root orientations R (singularity-free Frobenius SO(2)_z twist)."""
    c_raw = R[..., 0, 0] + R[..., 1, 1]
    s_raw = R[..., 1, 0] - R[..., 0, 1]
    n2 = c_raw * c_raw + s_raw * s_raw
    # Only near exact 180-deg inversion (n2 <= 1e-4) fall back to horizontal x-axis projection (which has norm 1 there).
    use_main = n2 > 1e-4
    c_sel = torch.where(use_main, c_raw, R[..., 0, 0])
    s_sel = torch.where(use_main, s_raw, R[..., 1, 0])
    n = torch.sqrt((c_sel * c_sel + s_sel * s_sel).clamp_min(1e-12))
    c, s = c_sel / n, s_sel / n
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([c, -s, z, s, c, z, z, z, o], -1).reshape(*c.shape, 3, 3)


def rot6(R: torch.Tensor) -> torch.Tensor:
    return R[..., :, :2].reshape(*R.shape[:-2], 6)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    q = mat_to_quat(R)
    s = q[..., 1:].norm(dim=-1, keepdim=True)
    ang = 2 * torch.atan2(s, q[..., :1])
    return q[..., 1:] * torch.where(s > 1e-7, ang / s.clamp_min(1e-12), torch.full_like(s, 2.0))


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    th = w.norm(dim=-1, keepdim=True)
    small = th < 1e-6
    axis = torch.where(small, torch.tensor([1.0, 0.0, 0.0], device=w.device, dtype=w.dtype).expand_as(w), w / th.clamp_min(1e-12))
    R = _rodrigues(axis, th[..., 0])
    # first order for tiny angles: I + [w]x
    K = torch.zeros(*w.shape[:-1], 3, 3, device=w.device, dtype=w.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    K = K - K.transpose(-1, -2)
    I = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)  # noqa: E741
    return torch.where(small[..., None], I + K, R)


def _rodrigues(axis, angle):
    from kinpi.kinematics import axis_angle_to_mat

    return axis_angle_to_mat(axis, angle)


@dataclass
class Scales:
    """Per-world physical scales: H (m), sqrt(gH) (m/s), sqrt(H/g) (s), M g (N)."""
    H: torch.Tensor  # [W, 1]
    V: torch.Tensor  # [W, 1]
    T: torch.Tensor  # [W, 1]

    @staticmethod
    def from_height(height: torch.Tensor) -> "Scales":
        H = height.reshape(-1, 1)
        return Scales(H, torch.sqrt(G * H), torch.sqrt(H / G))


def features(tree: Tree, body: BodyParams, sc: Scales, qpos: torch.Tensor, qvel: torch.Tensor, kin=None) -> torch.Tensor:
    """[W, F] normalised proprioceptive features (see module docstring). ``kin``: FK of (qpos, qvel) if
    already computed (with velocities)."""
    k = kin if kin is not None else forward_kinematics(tree, body, qpos, qvel)
    R = k.xmat[:, 1]
    Rh = heading_rot(R)
    RhT = Rh.transpose(-1, -2)
    segs = torch.as_tensor(tree.segments, device=qpos.device)
    root = qpos[:, None, :3]
    rel = mv3(RhT[:, None], k.xpos[:, segs] - root) / sc.H[..., None]
    height = k.xpos[:, segs, 2] / sc.H
    v = mv3(RhT[:, None], k.vel[:, segs]) / sc.V[..., None]
    return torch.cat([
        qpos[:, 2:3] / sc.H, rot6(mm3(RhT, R)), mv3(RhT, qvel[:, :3]) / sc.V, qvel[:, 3:6] * sc.T,
        qpos[:, 7:], qvel[:, 6:] * sc.T, rel.flatten(1), height, v.flatten(1)], 1)


FEATURE_SIZE = 1 + 6 + 3 + 3 + NH + NH + 23 * 3 + 23 + 23 * 3


def delta(sc: Scales, qpos: torch.Tensor, qvel: torch.Tensor, qpos1: torch.Tensor, qvel1: torch.Tensor,
          semi_implicit: bool = False) -> torch.Tensor:
    """[W, DELTA_SIZE] normalised change from (qpos, qvel) to (qpos1, qvel1); inverse of ``integrate``.
    With ``semi_implicit``, positions are residuals on top of one semi-implicit step DT * qvel1."""
    R, R1 = quat_to_mat(qpos[:, 3:7]), quat_to_mat(qpos1[:, 3:7])
    RhT = heading_rot(R).transpose(-1, -2)
    dvel = mv3(RhT, qvel1[:, :3] - qvel[:, :3]) / sc.V
    dang = (qvel1[:, 3:6] - qvel[:, 3:6]) * sc.T
    dqd = (qvel1[:, 6:] - qvel[:, 6:]) * sc.T
    if not semi_implicit:
        dpos = mv3(RhT, qpos1[:, :3] - qpos[:, :3]) / sc.H
        drot = so3_log(mm3(R.transpose(-1, -2), R1))
        dq = qpos1[:, 7:] - qpos[:, 7:]
    else:
        # Exact 32-substep semi-implicit Euler composition under constant acceleration:
        # dx = dt * (v0 + ((S + 1) / (2 * S)) * (v1 - v0)), S = 32 -> c = 33 / 64 = 0.515625
        dt, c = 1.0 / 30.0, 33.0 / 64.0
        v_eff = qvel[:, :3] + c * (qvel1[:, :3] - qvel[:, :3])
        w_eff = qvel[:, 3:6] + c * (qvel1[:, 3:6] - qvel[:, 3:6])
        qd_eff = qvel[:, 6:] + c * (qvel1[:, 6:] - qvel[:, 6:])
        dpos = mv3(RhT, qpos1[:, :3] - qpos[:, :3] - dt * v_eff) / sc.H
        R_kin = mm3(R, so3_exp(dt * w_eff))
        drot = so3_log(mm3(R_kin.transpose(-1, -2), R1))
        dq = qpos1[:, 7:] - qpos[:, 7:] - dt * qd_eff
    return torch.cat([dpos, drot, dvel, dang, dq, dqd], 1)


def integrate(sc: Scales, qpos: torch.Tensor, qvel: torch.Tensor, d: torch.Tensor,
              semi_implicit: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a normalised change ``d`` [W, DELTA_SIZE] to (qpos, qvel)."""
    R = quat_to_mat(qpos[:, 3:7])
    Rh = heading_rot(R)
    vel = qvel[:, :3] + mv3(Rh, d[:, 6:9] * sc.V)
    ang = qvel[:, 3:6] + d[:, 9:12] / sc.T
    qd = qvel[:, 6:] + d[:, 12 + NH:] / sc.T
    if not semi_implicit:
        pos = qpos[:, :3] + mv3(Rh, d[:, 0:3] * sc.H)
        R1 = mm3(R, so3_exp(d[:, 3:6]))
        q = qpos[:, 7:] + d[:, 12:12 + NH]
    else:
        dt, c = 1.0 / 30.0, 33.0 / 64.0
        v_eff = qvel[:, :3] + c * (vel - qvel[:, :3])
        w_eff = qvel[:, 3:6] + c * (ang - qvel[:, 3:6])
        qd_eff = qvel[:, 6:] + c * (qd - qvel[:, 6:])
        pos = qpos[:, :3] + dt * v_eff + mv3(Rh, d[:, 0:3] * sc.H)
        R1 = mm3(mm3(R, so3_exp(dt * w_eff)), so3_exp(d[:, 3:6]))
        q = qpos[:, 7:] + dt * qd_eff + d[:, 12:12 + NH]
    return torch.cat([pos, mat_to_quat(R1), q], 1), torch.cat([vel, ang, qd], 1)


GOAL_FRAME_SIZE = 3 + 6 + 3 + NH + NH


def goal(sc: Scales, qpos: torch.Tensor, ref_qpos: torch.Tensor, ref_qvel: torch.Tensor) -> torch.Tensor:
    """[W, K * GOAL_FRAME_SIZE] future reference frames ref_* [W, K, ...] relative to the body's own root."""
    R = quat_to_mat(qpos[:, 3:7])
    RhT = heading_rot(R).transpose(-1, -2)[:, None]
    Rr = quat_to_mat(ref_qpos[..., 3:7])
    pos = mv3(RhT, ref_qpos[..., :3] - qpos[:, None, :3]) / sc.H[..., None]
    rot = rot6(mm3(RhT, Rr))
    vel = mv3(RhT, ref_qvel[..., :3]) / sc.V[..., None]
    return torch.cat([pos, rot, vel, ref_qpos[..., 7:], ref_qvel[..., 6:] * sc.T[..., None]], -1).flatten(1)


class ActionMap:
    """Action scale of the PD targets q_sp = base + alpha * clip(a, +-1.5), alpha = min(tau_max / kp, cap); the targets
    themselves are built by kinpi.command."""

    def __init__(self, kp: torch.Tensor, tau_max: torch.Tensor, cap=ALPHA_CAP, clip: float = ACTION_CLIP):
        """cap: scalar or [nu] per-joint caps (``alpha_caps``)."""
        cap = torch.as_tensor(cap, dtype=kp.dtype, device=kp.device)
        self.alpha = torch.minimum(tau_max / kp, cap)  # [W, nu]
        self.clip = clip

    def saturation(self, a: torch.Tensor) -> torch.Tensor:
        """[W, nu] True where the action is clipped."""
        return a.abs() >= self.clip
