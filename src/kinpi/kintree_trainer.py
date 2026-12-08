"""KinTree-Pi multi-embodiment differentiable world-model trainer.

Trains ONE shared variable-DoF KinTreePolicy simultaneously across any number of humanoid rig
families (e.g., 40 training humans in one batched pool + Unitree G1), with:
  - Per-topology fast RigMlpWorldModel / RigMlpCritic (discarded at deployment) or optional
    KinTreeWorldModel / KinTreeCritic, torch.compile'd per step for GPU-bound throughput.
  - Multi-body + variable-DoF KinTreeVariantBank: physical locking + joint_mask token dropping +
    contracted kinematic trees + continuous Buckingham-Pi jitter, mixed inside every batch.
  - Training hygiene: aligned imagination start frames, clip-end termination masking
    (B2), unnormalized impedance ramp (B3/B4) with held exploration offsets, 25% noise-free worlds,
    grad norm 1.0 + elementwise +-0.1 policy clamp, 20 critic minibatch steps/iter (B5), unified
    0.28 L + 0.80 tilt termination (B6), rig-neutral action caps + limb gravity feedforward (B7),
    and physical-body reward + summed regularizers + head orientation (B8).
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as grad_ckpt

from kinpi import grf as grf_mod
from kinpi.feet import FORCE_SIZE
from kinpi.impedance import held_offsets
from kinpi.kinematics import mm3, quat_to_mat
from kinpi.kintree import (
    DT,
    G,
    KinTreeSpec,
    _scales_for,
    kintree_fk,
    kt_com_velocity,
    kt_delta,
    kt_goal_tokens,
    kt_joint_features,
    kt_limb_gravity_offset,
    kt_pd_features,
    kt_root_features,
)
from kinpi.kintree_eval import ACTION_CLIP, IMP_TAU, SUBSTEPS, universal_imp_gains, universal_imp_target
from kinpi.kintree_models import (
    JOINT_PROPRIO_DIM,
    POLICY_VERSION,
    KinTreeCritic,
    KinTreePolicy,
    KinTreeWorldModel,
    RigMlpCritic,
    RigMlpWorldModel,
    _policy_invariant_features,
)
from kinpi.kintree_variants import KinTreeVariantBank, PiAugConfig
from kinpi.optim import MuonAdam, split_muon_params
from kinpi.state import so3_log


@dataclass
class KinTreeRewardConfig:
    """Froude-dimensionless tracking + regularization + impact reward (normalized by leg length L)."""
    sigma_pos_L: float = 0.30          # in units of leg length L (~0.30 m at L = 1.0 m)
    sigma_rot: float = 0.40
    sigma_vel_V: float = 0.32          # in units of sqrt(g L) (~1.0 m/s at L = 1.0 m)
    sigma_angvel_invT: float = 1.0     # in units of sqrt(g / L) (~3.14 rad/s at L = 1.0 m)
    sigma_head_rot: float = 0.30       # rad
    sigma_dof_pos: float = 0.35        # radians (optional auxiliary joint-angle term; 0 weight by default for parity)
    sigma_dof_vel_invT: float = 1.5
    w_body_pos: float = 1.0
    w_body_rot: float = 1.0
    w_body_vel: float = 1.0
    w_body_angvel: float = 1.0
    w_root_pos: float = 0.5
    w_root_rot: float = 0.5
    w_head_rot: float = 0.5
    w_dof_pos: float = 0.0
    w_dof_vel: float = 0.0
    w_smooth: float = 0.3
    w_limit: float = 2.0
    qd_max_invT: float = 3.8           # ~12 rad/s at L = 1.0 m
    w_qd: float = 1.0
    w_imp_kp: float = 0.15
    w_imp_zeta: float = 0.04
    w_imp_raw: float = 0.03
    peak_bw: float = 1.2
    w_peak: float = 1.0
    rate_bw_s: float = 15.0
    w_rate: float = 0.5
    w_touchdown: float = 1.0


def kt_max_step_reward(cfg: KinTreeRewardConfig) -> float:
    return DT * (
        cfg.w_body_pos + cfg.w_body_rot + cfg.w_body_vel + cfg.w_body_angvel
        + cfg.w_root_pos + cfg.w_root_rot + cfg.w_head_rot + cfg.w_dof_pos + cfg.w_dof_vel
    )


def _pin_locked_ref(
    spec: KinTreeSpec,
    rq: torch.Tensor,
    rv: torch.Tensor,
    jm: torch.Tensor,
    ql: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pin locked joints in reference windows ``[B, K, nq/nv]`` to ``(q_lock, 0)`` so locked worlds
    are guided and scored against physically achievable kinematics (zero irreducible pose error)."""
    rq = rq.clone()
    rv = rv.clone()
    jm_k = jm[:, None, :]
    ql_k = ql[:, None, :].expand(-1, rq.shape[1], -1)
    rq[..., spec.act_qpos_idx] = torch.where(jm_k, rq[..., spec.act_qpos_idx], ql_k)
    rv[..., spec.act_dof_idx] = torch.where(jm_k, rv[..., spec.act_dof_idx], torch.zeros_like(ql_k))
    return rq, rv


def kt_reward(
    cfg: KinTreeRewardConfig,
    spec: KinTreeSpec,
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    ref_qpos: torch.Tensor,
    ref_qvel: torch.Tensor,
    a_pos: torch.Tensor,
    a_pos_prev: torch.Tensor,
    force: torch.Tensor,
    force_prev: torch.Tensor,
    impact_ramp: float = 0.0,
    log_mkp: torch.Tensor | None = None,
    log_z: torch.Tensor | None = None,
    raw_imp: torch.Tensor | None = None,
    cur_fk: tuple | None = None,
    ref_fk: tuple | None = None,
    leg_length: torch.Tensor | None = None,
    joint_mask: torch.Tensor | None = None,
    foot_vz: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Dimensionless per-step reward [B] over PHYSICAL bodies (mass >= 0.01 kg) and active joints."""
    L, V, T = _scales_for(spec, leg_length)
    L3 = L[..., None] if isinstance(L, torch.Tensor) else L
    V3 = V[..., None] if isinstance(V, torch.Tensor) else V
    T3 = T[..., None] if isinstance(T, torch.Tensor) else T
    xpos, xmat, vel, ang = kintree_fk(spec, qpos, qvel) if cur_fk is None else cur_fk
    if ref_fk is None:
        with torch.no_grad():
            rxp, rxm, rvel, rang = kintree_fk(spec, ref_qpos, ref_qvel)
    else:
        rxp, rxm, rvel, rang = ref_fk

    pidx = spec.phys_body_idx
    e_pos = ((xpos[:, pidx] - rxp[:, pidx]) / L3).pow(2).sum(-1).mean(1)
    e_rot_all = so3_log(mm3(rxm[:, pidx], xmat[:, pidx].transpose(-1, -2))).pow(2).sum(-1)
    e_rot = e_rot_all.mean(1)
    e_vel = ((vel[:, pidx] - rvel[:, pidx]) / V3).pow(2).sum(-1).mean(1)
    e_ang = ((ang[:, pidx] - rang[:, pidx]) * T3).pow(2).sum(-1).mean(1)
    e_rpos = ((qpos[:, :3] - ref_qpos[:, :3]) / L).pow(2).sum(-1)
    R, Rr = quat_to_mat(qpos[:, 3:7]), quat_to_mat(ref_qpos[:, 3:7])
    e_rrot = so3_log(mm3(Rr, R.transpose(-1, -2))).pow(2).sum(-1)

    r_track = (
        cfg.w_body_pos * torch.exp(-e_pos / (cfg.sigma_pos_L ** 2))
        + cfg.w_body_rot * torch.exp(-e_rot / (cfg.sigma_rot ** 2))
        + cfg.w_body_vel * torch.exp(-e_vel / (cfg.sigma_vel_V ** 2))
        + cfg.w_body_angvel * torch.exp(-e_ang / (cfg.sigma_angvel_invT ** 2))
        + cfg.w_root_pos * torch.exp(-e_rpos / (cfg.sigma_pos_L ** 2))
        + cfg.w_root_rot * torch.exp(-e_rrot / (cfg.sigma_rot ** 2))
    )
    if spec.head_body >= 0 and cfg.w_head_rot > 0:
        e_head = so3_log(mm3(rxm[:, spec.head_body], xmat[:, spec.head_body].transpose(-1, -2))).pow(2).sum(-1)
        r_track = r_track + cfg.w_head_rot * torch.exp(-e_head / (cfg.sigma_head_rot ** 2))
    elif cfg.w_head_rot > 0:
        # Headless robots (e.g. Unitree G1): renormalize tracking sum to keep identical max step reward
        base_w = cfg.w_body_pos + cfg.w_body_rot + cfg.w_body_vel + cfg.w_body_angvel + cfg.w_root_pos + cfg.w_root_rot
        r_track = r_track * ((base_w + cfg.w_head_rot) / max(base_w, 1e-6))

    q = qpos[:, spec.act_qpos_idx]
    q_ref = ref_qpos[:, spec.act_qpos_idx]
    qd = qvel[:, spec.act_dof_idx] * T
    qd_ref = ref_qvel[:, spec.act_dof_idx] * T
    m = torch.ones_like(q) if joint_mask is None else joint_mask.to(q.dtype)
    m_den = m.sum(1).clamp_min(1.0)

    if cfg.w_dof_pos > 0:
        e_dof_pos = ((q - q_ref).pow(2) * m).sum(1) / m_den
        r_track = r_track + cfg.w_dof_pos * torch.exp(-e_dof_pos / (cfg.sigma_dof_pos ** 2))
    if cfg.w_dof_vel > 0:
        e_dof_vel = ((qd - qd_ref).pow(2) * m).sum(1) / m_den
        r_track = r_track + cfg.w_dof_vel * torch.exp(-e_dof_vel / (cfg.sigma_dof_vel_invT ** 2))

    # Sum regularizers over active joints (never penalize locked joints)
    fast = ((torch.relu(qd.abs() - cfg.qd_max_invT) / cfg.qd_max_invT).pow(2) * m).sum(1)
    da = ((a_pos - a_pos_prev).pow(2) * m).sum(1)
    lim = ((torch.relu(q - spec.q_hi[None]) + torch.relu(spec.q_lo[None] - q)) * m).sum(1)
    r_reg = -cfg.w_smooth * da - cfg.w_limit * lim - cfg.w_qd * fast
    if log_mkp is not None and cfg.w_imp_kp > 0:
        r_reg = r_reg - cfg.w_imp_kp * (log_mkp.pow(2) * m).sum(1) / m_den
    if log_z is not None and cfg.w_imp_zeta > 0:
        r_reg = r_reg - cfg.w_imp_zeta * (log_z.pow(2) * m).sum(1) / m_den
    if raw_imp is not None and cfg.w_imp_raw > 0:
        r_reg = r_reg - cfg.w_imp_raw * (raw_imp.pow(2).mean(-1) * m).sum(1) / m_den

    # Impact penalty (uses start-of-step pre-impact foot_vz when provided)
    if foot_vz is None:
        foot_vz = torch.stack([vel[:, spec.foot_l, 2], vel[:, spec.foot_r, 2]], 1)
    peak = torch.relu(force[:, 2:4] - cfg.peak_bw).pow(2).sum(1)
    rise = (force[:, :2] - force_prev[:, :2]) / DT
    rate = (torch.relu(rise - cfg.rate_bw_s) / cfg.rate_bw_s).pow(2).sum(1)
    V2 = V if isinstance(V, torch.Tensor) else foot_vz.new_tensor(V)
    td = (torch.relu(-foot_vz / V2) * torch.relu(force[:, :2] - force_prev[:, :2])).sum(1)
    r_imp = -impact_ramp * (cfg.w_peak * peak + cfg.w_rate * rate + cfg.w_touchdown * td)
    return DT * (r_track + r_reg + r_imp), {"track": r_track, "reg": r_reg, "impact": r_imp}


def kt_soft_termination(
    spec: KinTreeSpec,
    qpos: torch.Tensor,
    ref_qpos: torch.Tensor,
    z_frac: float = 0.28,
    tilt: float = 0.80,
    leg_length: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable fall probability [B] in dimensionless leg-length units (unified with collector)."""
    L = spec.leg_length if leg_length is None else leg_length
    dz = (qpos[:, 2] - ref_qpos[:, 2]).abs() / L
    tz = quat_to_mat(qpos[:, 3:7])[:, 2, 2]
    tz_ref = quat_to_mat(ref_qpos[:, 3:7])[:, 2, 2]
    p_z = torch.sigmoid((dz - z_frac) / 0.025)
    p_t = torch.sigmoid(((tz - tz_ref).abs() - tilt) / 0.05)
    return 1.0 - (1.0 - p_z) * (1.0 - p_t)


def kt_hard_fell(
    spec: KinTreeSpec,
    qpos: torch.Tensor,
    ref_qpos: torch.Tensor,
    z_frac: float = 0.28,
    tilt: float = 0.80,
    leg_length: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hard fall rule matching ``kt_soft_termination`` (height + tilt, unified across collection & imagination)."""
    L = spec.leg_length if leg_length is None else leg_length
    dz = (qpos[:, 2] - ref_qpos[:, 2]).abs() / L
    tz = quat_to_mat(qpos[:, 3:7])[:, 2, 2]
    tz_ref = quat_to_mat(ref_qpos[:, 3:7])[:, 2, 2]
    return (dz > z_frac) | ((tz - tz_ref).abs() > tilt)


class RigReplay:
    """Ring-buffer replay for one topology (fixed nq, nv, n_act), storing start+end impedance ramp & variant IDs."""

    def __init__(self, nworld: int, steps: int, spec: KinTreeSpec, device: torch.device):
        self.W, self.L, self.dev = nworld, steps, device
        self.spec = spec
        self.qpos0 = torch.zeros(steps, nworld, spec.nq, device=device)
        self.qvel0 = torch.zeros(steps, nworld, spec.nv, device=device)
        self.qpos1 = torch.zeros(steps, nworld, spec.nq, device=device)
        self.qvel1 = torch.zeros(steps, nworld, spec.nv, device=device)
        self.ctrl = torch.zeros(steps, nworld, spec.n_act, device=device)
        self.ctrl_prev = torch.zeros(steps, nworld, spec.n_act, device=device)
        self.a_pos = torch.zeros(steps, nworld, spec.n_act, device=device)
        self.imp_mkp0 = torch.zeros(steps, nworld, spec.n_act, device=device)
        self.imp_z0 = torch.zeros(steps, nworld, spec.n_act, device=device)
        self.imp_mkp1 = torch.zeros(steps, nworld, spec.n_act, device=device)
        self.imp_z1 = torch.zeros(steps, nworld, spec.n_act, device=device)
        self.force = torch.zeros(steps, nworld, FORCE_SIZE, device=device)
        self.done = torch.zeros(steps, nworld, dtype=torch.bool, device=device)
        self.bad = torch.zeros(steps, nworld, dtype=torch.bool, device=device)
        self.crash = torch.zeros(steps, nworld, dtype=torch.bool, device=device)
        self.frame = torch.zeros(steps, nworld, dtype=torch.long, device=device)
        self.variant = torch.zeros(steps, nworld, dtype=torch.long, device=device)
        self.ptr, self.count = 0, 0

    def push(self, q0, v0, q1, v1, ctrl, ctrl_prev, a_pos,
             imp_mkp0, imp_z0, imp_mkp1, imp_z1, force, done, bad, frame, variant, crash=None):
        i = self.ptr
        self.qpos0[i].copy_(q0)
        self.qvel0[i].copy_(v0)
        self.qpos1[i].copy_(q1)
        self.qvel1[i].copy_(v1)
        self.ctrl[i].copy_(ctrl)
        self.ctrl_prev[i].copy_(ctrl_prev)
        self.a_pos[i].copy_(a_pos)
        self.imp_mkp0[i].copy_(imp_mkp0)
        self.imp_z0[i].copy_(imp_z0)
        self.imp_mkp1[i].copy_(imp_mkp1)
        self.imp_z1[i].copy_(imp_z1)
        self.force[i].copy_(force)
        self.done[i].copy_(done)
        self.bad[i].copy_(bad)
        if crash is None:
            self.crash[i].zero_()
        else:
            self.crash[i].copy_(crash)
        self.frame[i].copy_(frame)
        self.variant[i].copy_(variant)
        self.ptr = (i + 1) % self.L
        self.count = min(self.count + 1, self.L)

    def sample_windows(self, batch: int, k: int, gen: torch.Generator):
        """Sample valid k-step contiguous windows (no mid-window reset, no simulator blow-up, same variant)."""
        avail = self.count - k
        assert avail > 0, f"replay too short ({self.count} <= {k})"
        oldest = (self.ptr - self.count) % self.L
        ks = torch.arange(k, device=self.dev)[None]
        cand = batch * 4
        off = torch.randint(0, avail, (cand,), device=self.dev, generator=gen)
        w = torch.randint(0, self.W, (cand,), device=self.dev, generator=gen)
        t_idx = (oldest + off[:, None] + ks) % self.L
        w_idx = w[:, None].expand(-1, k)
        valid = ~self.bad[t_idx, w_idx].any(1)
        if k > 1:
            valid = valid & (~self.done[t_idx[:, :-1], w_idx[:, :-1]].any(1))
            same_v = (self.variant[t_idx, w_idx] == self.variant[t_idx[:, :1], w_idx[:, :1]]).all(1)
            valid = valid & same_v
        vi = torch.nonzero(valid, as_tuple=False)[:, 0]
        if len(vi) >= batch:
            sel = vi[:batch]
        elif len(vi) > 0:
            sel = vi[torch.randint(0, len(vi), (batch,), device=self.dev, generator=gen)]
        else:
            sel = torch.arange(batch, device=self.dev)
        t_idx, w_idx, w = t_idx[sel], w_idx[sel], w[sel]
        return {
            "qpos0": self.qpos0[t_idx[:, 0], w],
            "qvel0": self.qvel0[t_idx[:, 0], w],
            "qpos1": self.qpos1[t_idx, w_idx],
            "qvel1": self.qvel1[t_idx, w_idx],
            "ctrl": self.ctrl[t_idx, w_idx],
            "ctrl_prev0": self.ctrl_prev[t_idx[:, 0], w],
            "imp_mkp0": self.imp_mkp0[t_idx, w_idx],
            "imp_z0": self.imp_z0[t_idx, w_idx],
            "imp_mkp1": self.imp_mkp1[t_idx, w_idx],
            "imp_z1": self.imp_z1[t_idx, w_idx],
            "force": self.force[t_idx, w_idx],
            "crash": self.crash[t_idx, w_idx],
            "frame0": self.frame[t_idx[:, 0], w],
            "variant": self.variant[t_idx[:, 0], w],
        }

    def sample_starts(self, batch: int, gen: torch.Generator):
        """Sample valid aligned imagination start states (qpos0[t] at frame[t] with
        previous step's ctrl/a_pos/force from t-1, filtering out resets and bad states -> fixes B1!)."""
        avail = self.count - 2
        assert avail > 0, f"replay too short ({self.count} <= 2)"
        oldest = (self.ptr - self.count) % self.L
        cand = batch * 4
        off = torch.randint(0, avail, (cand,), device=self.dev, generator=gen)
        w = torch.randint(0, self.W, (cand,), device=self.dev, generator=gen)
        t0 = (oldest + off) % self.L
        t1 = (t0 + 1) % self.L
        valid = (~self.done[t0, w]) & (~self.bad[t0, w]) & (~self.bad[t1, w]) & (self.variant[t0, w] == self.variant[t1, w])
        vi = torch.nonzero(valid, as_tuple=False)[:, 0]
        if len(vi) >= batch:
            sel = vi[:batch]
        elif len(vi) > 0:
            sel = vi[torch.randint(0, len(vi), (batch,), device=self.dev, generator=gen)]
        else:
            sel = torch.arange(batch, device=self.dev)
        t0, t1, w = t0[sel], t1[sel], w[sel]
        return {
            "qpos": self.qpos0[t1, w],
            "qvel": self.qvel0[t1, w],
            "ctrl_prev": self.ctrl[t0, w],
            "a_pos_prev": self.a_pos[t0, w],
            "imp_mkp": self.imp_mkp0[t1, w],
            "imp_z": self.imp_z0[t1, w],
            "force_prev": self.force[t0, w],
            "frame": self.frame[t1, w],
            "variant": self.variant[t1, w],
        }


def load_exclude_set(exclude_files: str | list[str] | None) -> set[str]:
    """Load union of excluded clip IDs from one or more JSON {clip_id: reason} files."""
    if not exclude_files:
        return set()
    files = [exclude_files] if isinstance(exclude_files, str) else list(exclude_files)
    drop: set[str] = set()
    repo_root = Path(__file__).resolve().parents[2]
    for name in files:
        p = Path(name).expanduser()
        if not p.is_absolute() and not p.exists():
            p = repo_root / p
        if p.exists():
            drop.update(json.loads(p.read_text()).keys())
    return drop


def select_diverse_clips(ds, max_clips: int = 240, core_only: bool = False,
                         exclude: set[str] | None = None) -> list[str]:
    """Deterministic stratified clip selector across motion categories, honoring audited exclusion lists."""
    drop = exclude or set()
    info = ds.clip_info
    avail_clips = [c for c in ds.clips if c not in drop]
    by_grp: dict[str, list[str]] = {}
    for c in avail_clips:
        src = info[c].get("source", "")
        cat = info[c].get("category", "")
        key = f"{src}:{cat}"
        by_grp.setdefault(key, []).append(c)

    def _evenly(items: list[str], k: int) -> list[str]:
        if k <= 0 or not items:
            return []
        if len(items) <= k:
            return list(items)
        idx = np.linspace(0, len(items) - 1, k, dtype=int)
        return [items[i] for i in idx]

    if core_only:
        quotas = [
            ("real09:benchmark", 1.00),
            ("cmu:locomotion", 0.48),
            ("cmu:everyday", 0.20),
            ("addbiomechanics:Hammer2013", 0.06),
            ("addbiomechanics:Han2023", 0.06),
            ("addbiomechanics:Moore2015", 0.06),
            ("addbiomechanics:vanderZee2022", 0.06),
            ("addbiomechanics:Fregly2012", 0.04),
            ("addbiomechanics:Tiziana2019", 0.02),
            ("addbiomechanics:Falisse2017", 0.02),
        ]
    else:
        quotas = [
            ("real09:benchmark", 1.00),
            ("cmu:locomotion", 0.30),
            ("cmu:everyday", 0.12),
            ("cmu:jump", 0.10),
            ("cmu:sports", 0.08),
            ("cmu:dance", 0.07),
            ("cmu:martial", 0.07),
            ("harmony4d:kick_karate", 0.04),
            ("harmony4d:kick_mma", 0.02),
            ("addbiomechanics:Hammer2013", 0.04),
            ("addbiomechanics:Han2023", 0.04),
            ("addbiomechanics:Moore2015", 0.04),
            ("addbiomechanics:vanderZee2022", 0.04),
            ("addbiomechanics:Fregly2012", 0.03),
            ("addbiomechanics:Tiziana2019", 0.02),
            ("addbiomechanics:Falisse2017", 0.03),
        ]
    chosen: list[str] = []
    seen: set[str] = set()
    for c in by_grp.get("real09:benchmark", []):
        if c not in seen:
            chosen.append(c)
            seen.add(c)

    rem_budget = max(0, max_clips - len(chosen))
    non_bench = [(k, q) for k, q in quotas if k != "real09:benchmark" and k in by_grp]
    tot_q = sum(q for _, q in non_bench) or 1.0
    for key, q in non_bench:
        pool = by_grp[key]
        if key == "addbiomechanics:Falisse2017":
            gait = [c for c in pool if "_STS_" not in c]
            sts = [c for c in pool if "_STS_" in c]
            k_tot = max(1, int(round(rem_budget * q / tot_q)))
            k_sts = min(4, max(1, k_tot // 3), len(sts))
            picks = _evenly(gait, k_tot - k_sts) + _evenly(sts, k_sts)
        else:
            k_tot = max(1, int(round(rem_budget * q / tot_q)))
            picks = _evenly(pool, k_tot)
        for c in picks:
            if c not in seen:
                chosen.append(c)
                seen.add(c)

    if len(chosen) < max_clips:
        fallback = [c for c in avail_clips if c not in seen and "_STS_" not in c and not c.startswith("bones_seed__")]
        chosen.extend(_evenly(fallback, max_clips - len(chosen)))
    return chosen[:max_clips]


class SimpleRigBank:
    """Flat concatenated reference clip bank for a single body (K=1) with clip-uniform sampling."""

    def __init__(self, clips_q: list[np.ndarray], clips_v: list[np.ndarray], device: torch.device,
                 clip_names: list[str] | None = None):
        starts, lengths = [], []
        off = 0
        for q in clips_q:
            starts.append(off)
            lengths.append(len(q))
            off += len(q)
        self.clip_names = list(clip_names) if clip_names is not None else [f"clip_{i}" for i in range(len(clips_q))]
        self.qpos = torch.tensor(np.concatenate(clips_q, 0), dtype=torch.float32, device=device)
        self.qvel = torch.tensor(np.concatenate(clips_v, 0), dtype=torch.float32, device=device)
        self.F = off
        self.C = len(clips_q)
        self.K = 1
        self.dev = device
        self.clip_start = torch.tensor(starts, dtype=torch.long, device=device)
        self.clip_span = torch.tensor([max(1, ln - 4) for ln in lengths], dtype=torch.long, device=device)
        self.clip_end = torch.zeros(self.F, dtype=torch.long, device=device)
        self.frame_clip = torch.zeros(self.F, dtype=torch.long, device=device)
        for ci, (s, ln) in enumerate(zip(starts, lengths)):
            self.clip_end[s:s + ln] = s + ln - 1
            self.frame_clip[s:s + ln] = ci

    def sample_starts(self, n: int, gen: torch.Generator | None = None) -> torch.Tensor:
        kw = {"generator": gen} if gen is not None else {}
        ci = torch.randint(0, self.C, (n,), device=self.dev, **kw)
        u = torch.rand(n, device=self.dev, **kw)
        off = (u * self.clip_span[ci].float()).long().clamp_min(0)
        off = torch.minimum(off, self.clip_span[ci] - 1)
        return self.clip_start[ci] + off

    def state_at(self, body_idx: torch.Tensor, frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.qpos[frame], self.qvel[frame]

    def window(self, frame: torch.Tensor, k: int, body_idx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, k, nq/nv] future frames frame+1..frame+k clamped at clip end."""
        end = self.clip_end[frame][:, None]
        idx = torch.minimum(frame[:, None] + torch.arange(1, k + 1, device=frame.device)[None], end)
        return self.qpos[idx], self.qvel[idx]


class MultiScaleRobotBank(SimpleRigBank):
    """Uniformly scaled robot clip bank (K scales sharing one base trajectory; exact floor contact at z=0)."""

    def __init__(self, clips_q: list[np.ndarray], clips_v: list[np.ndarray], scales: list[float] | tuple[float, ...],
                 device: torch.device, clip_names: list[str] | None = None):
        super().__init__(clips_q, clips_v, device, clip_names=clip_names)
        self.scales = torch.tensor([float(s) for s in scales], dtype=torch.float32, device=device)
        self.K = len(scales)

    def state_at(self, body_idx: torch.Tensor, frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        qp = self.qpos[frame].clone()
        qv = self.qvel[frame].clone()
        sc = self.scales[body_idx][:, None]
        qp[:, :3] = qp[:, :3] * sc
        qv[:, :3] = qv[:, :3] * sc
        return qp, qv

    def window(self, frame: torch.Tensor, k: int, body_idx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        qp, qv = super().window(frame, k, body_idx=None)
        if body_idx is None:
            return qp, qv
        qp = qp.clone()
        qv = qv.clone()
        sc = self.scales[body_idx][:, None, None]
        qp[..., :3] = qp[..., :3] * sc
        qv[..., :3] = qv[..., :3] * sc
        return qp, qv


class MultiBodyHumanBank:
    """Memory-efficient GPU clip bank serving K human bodies from ONE shared canonical motion table.

    Stores dof_pos, dof_vel, root_wxyz, root_angvel, and unscaled root_pos/vel ONCE (~25 MB for
    60k frames), applying each body's exact ``root_scale`` and per-clip ``floor_dz`` on the fly!
    """

    def __init__(self, ds, body_names: list[str], clip_names: list[str], device: torch.device):
        from kinpi.data import FPS, root_velocities

        self.body_names = list(body_names)
        self.clip_names = list(clip_names)
        self.K = len(body_names)
        self.C = len(clip_names)
        self.dev = device

        lib = ds.library
        clip_to_idx = {str(c): i for i, c in enumerate(lib["clip_names"])}
        starts, lengths = [], []
        rpos_list, rvel_list, rwxyz_list, rang_list, dpos_list, dvel_list = [], [], [], [], [], []
        off = 0
        for cn in clip_names:
            ci = clip_to_idx[cn]
            s, ln = int(lib["starts"][ci]), int(lib["lengths"][ci])
            rp = lib["root_pos"][s:s + ln].astype(np.float64)
            rw = lib["root_wxyz"][s:s + ln].astype(np.float64)
            rw = rw / np.linalg.norm(rw, axis=1, keepdims=True)
            rv, rang = root_velocities(rp, rw, FPS)
            rpos_list.append(rp.astype(np.float32))
            rvel_list.append(rv.astype(np.float32))
            rwxyz_list.append(rw.astype(np.float32))
            rang_list.append(rang.astype(np.float32))
            dpos_list.append(lib["dof_pos"][s:s + ln].astype(np.float32))
            dvel_list.append(lib["dof_vel"][s:s + ln].astype(np.float32))
            starts.append(off)
            lengths.append(ln)
            off += ln

        self.F = off
        t_f = lambda x: torch.tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        self._rpos = t_f(np.concatenate(rpos_list, 0))    # [F, 3]
        self._rvel = t_f(np.concatenate(rvel_list, 0))    # [F, 3]
        self._rwxyz = t_f(np.concatenate(rwxyz_list, 0))  # [F, 4]
        self._rang = t_f(np.concatenate(rang_list, 0))    # [F, 3]
        self._dpos = t_f(np.concatenate(dpos_list, 0))    # [F, n_act]
        self._dvel = t_f(np.concatenate(dvel_list, 0))    # [F, n_act]

        rscale = np.array([float(ds.placement[b]["root_scale"]) for b in body_names], dtype=np.float32)
        dz = np.zeros((self.K, self.C), dtype=np.float32)
        for bi, b in enumerate(body_names):
            fdz = ds.placement[b]["floor_dz"]
            for ci, cn in enumerate(clip_names):
                dz[bi, ci] = float(fdz[cn])
        self._root_scale = t_f(rscale)  # [K]
        self._floor_dz = t_f(dz)        # [K, C]

        self.clip_start = torch.tensor(starts, dtype=torch.long, device=device)
        self.clip_span = torch.tensor([max(1, ln - 4) for ln in lengths], dtype=torch.long, device=device)
        self.clip_end = torch.zeros(self.F, dtype=torch.long, device=device)
        self.frame_clip = torch.zeros(self.F, dtype=torch.long, device=device)
        for ci, (s, ln) in enumerate(zip(starts, lengths)):
            self.clip_end[s:s + ln] = s + ln - 1
            self.frame_clip[s:s + ln] = ci

    def sample_starts(self, n: int, gen: torch.Generator | None = None) -> torch.Tensor:
        kw = {"generator": gen} if gen is not None else {}
        ci = torch.randint(0, self.C, (n,), device=self.dev, **kw)
        u = torch.rand(n, device=self.dev, **kw)
        off = (u * self.clip_span[ci].float()).long().clamp_min(0)
        off = torch.minimum(off, self.clip_span[ci] - 1)
        return self.clip_start[ci] + off

    def state_at(self, body_idx: torch.Tensor, frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct exact (qpos [B, nq], qvel [B, nv]) for each (body_idx[i], frame[i])."""
        sc = self._root_scale[body_idx][:, None]
        cid = self.frame_clip[frame]
        dz = self._floor_dz[body_idx, cid]
        rp = self._rpos[frame] * sc
        rp = torch.stack([rp[:, 0], rp[:, 1], rp[:, 2] - dz], -1)
        rv = self._rvel[frame] * sc
        qpos = torch.cat([rp, self._rwxyz[frame], self._dpos[frame]], -1)
        qvel = torch.cat([rv, self._rang[frame], self._dvel[frame]], -1)
        return qpos, qvel

    def window(self, frame: torch.Tensor, k: int, body_idx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, k, nq/nv] future frames frame+1..frame+k clamped at clip end for per-sample ``body_idx [B]``."""
        if body_idx is None:
            body_idx = torch.zeros_like(frame)
        end = self.clip_end[frame][:, None]
        idx = torch.minimum(frame[:, None] + torch.arange(1, k + 1, device=frame.device)[None], end)  # [B, k]
        sc = self._root_scale[body_idx][:, None, None]
        cid = self.frame_clip[frame]
        dz = self._floor_dz[body_idx, cid][:, None]
        rp = self._rpos[idx] * sc
        rp = torch.stack([rp[..., 0], rp[..., 1], rp[..., 2] - dz], -1)
        rv = self._rvel[idx] * sc
        qpos = torch.cat([rp, self._rwxyz[idx], self._dpos[idx]], -1)
        qvel = torch.cat([rv, self._rang[idx], self._dvel[idx]], -1)
        return qpos, qvel


def _interp_frames(arr: np.ndarray, t_new: int) -> np.ndarray:
    """Linearly resample a clip array ``[T_old, ...]`` onto ``t_new`` frames on [0, 1]."""
    t_old = len(arr)
    if t_old == t_new:
        return arr.astype(np.float32, copy=True)
    if t_old <= 1:
        return np.repeat(arr[:1].astype(np.float32), t_new, axis=0)
    t = np.linspace(0.0, t_old - 1.0, t_new, dtype=np.float64)
    lo = np.floor(t).astype(np.int64)
    hi = np.minimum(lo + 1, t_old - 1)
    w = (t - lo).reshape((t_new,) + (1,) * (arr.ndim - 1))
    return ((1.0 - w) * arr[lo] + w * arr[hi]).astype(np.float32)


class RigForceTargets:
    """Estimated 3D foot GRF + CoP targets (kinpi.grf / internal) aligned to any KinTree rig clip bank.

    Supports both:
      - ``from_human_bank``: exact library frames with per-body root-scale acceleration scaling
        ``k * F - (k - 1) * share * e_z`` and canonical Newton 2nd-law residual gating.
      - ``from_resampled_bank``: Froude-time-resampled targets from the Newton-gated canonical human
        library onto robot retargets (e.g., Unitree G1), where Froude scaling ``x' = k x, t' = sqrt(k) t``
        leaves dimensionless acceleration ``a' / g = a / g`` invariant (``k_eff = 1.0``).
    """

    def __init__(self, force: torch.Tensor, cop: torch.Tensor, conf: torch.Tensor,
                 k_scale: torch.Tensor, stats: dict | None = None):
        self.force = force  # [F, 2, 3]
        self.cop = cop      # [F, 2, 2]
        self.conf = conf    # [F, 2]
        self.k = k_scale    # [K]
        self.stats = stats or {}

    def at(self, body: torch.Tensor, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (force [B, 2, 3], cop [B, 2, 2], conf [B, 2]) for base-body indices ``body`` at frames ``f``."""
        F = self.force[f]
        k = self.k[body][:, None]  # [B, 1]
        fz = F[..., 2].clamp(min=0.0)
        share = fz / fz.sum(1, keepdim=True).clamp(min=1e-3)
        out = k[..., None] * F
        out = torch.cat([out[..., :2], out[..., 2:] - ((k - 1.0) * share)[..., None]], -1)
        return out, self.cop[f], self.conf[f]

    @torch.no_grad()
    def apply_newton_gate(
        self,
        bank: MultiBodyHumanBank,
        spec: KinTreeSpec,
        body_idx: int,
        sigma_bw: float,
        body_pos: torch.Tensor | None = None,
        body_rot: torch.Tensor | None = None,
        fk_b_jpos: torch.Tensor | None = None,
        body_mass: torch.Tensor | None = None,
        body_ipos: torch.Tensor | None = None,
    ) -> dict:
        """Downweight out-of-distribution estimated GRF frames by their Newton 2nd-law residual against the
        canonical reference's CoM acceleration: ``w_phys = exp(-0.5 * (||F_est_tot - F_kin|| / sigma_bw)^2)``."""
        if sigma_bw <= 0:
            return {}
        dev, F = bank.dev, bank.F
        w_all = torch.ones(F, dtype=torch.float32, device=dev)
        res_sum, n_valid = 0.0, 0
        chunk = 32768
        for s in range(0, F, chunk):
            e = min(F, s + chunk)
            n = e - s
            idx = torch.arange(s, e, device=dev)
            nxt = torch.minimum(idx + 1, bank.clip_end[idx])
            k_body = torch.full((n,), body_idx, dtype=torch.long, device=dev)
            qp0, qv0 = bank.state_at(k_body, idx)
            qp1, qv1 = bank.state_at(k_body, nxt)
            bp = None if body_pos is None else body_pos[None].expand(n, -1, -1)
            br = None if body_rot is None else body_rot[None].expand(n, -1, -1, -1)
            jp = None if fk_b_jpos is None else fk_b_jpos[None].expand(n, -1, -1)
            bm = None if body_mass is None else body_mass[None].expand(n, -1)
            bi = None if body_ipos is None else body_ipos[None].expand(n, -1, -1)
            _, xm0, vl0, an0 = kintree_fk(spec, qp0, qv0, body_pos=bp, body_rot=br, fk_b_jpos=jp)
            _, xm1, vl1, an1 = kintree_fk(spec, qp1, qv1, body_pos=bp, body_rot=br, fk_b_jpos=jp)
            v0 = kt_com_velocity(spec, xm0, vl0, an0, bm, bi)
            v1 = kt_com_velocity(spec, xm1, vl1, an1, bm, bi)
            ftot_kin = grf_mod.to_heading(grf_mod.analytic_total(v0, v1), qp1[:, 3:7])
            ftot_est = self.at(k_body, idx)[0].sum(1)
            res = (ftot_est - ftot_kin).norm(dim=1)
            valid = idx < bank.clip_end[idx]
            w = torch.where(valid, torch.exp(-0.5 * (res / sigma_bw).pow(2)), torch.ones_like(res))
            w_all[s:e] = w
            res_sum += float(res[valid].sum())
            n_valid += int(valid.sum())
        self.conf.mul_(w_all[:, None])
        self.stats = {
            "mean_phys_weight": round(float(w_all.mean()), 4),
            "mean_newton_res_bw": round(res_sum / max(n_valid, 1), 4),
        }
        return self.stats

    @classmethod
    def from_human_bank(
        cls,
        ds,
        bank: MultiBodyHumanBank,
        spec: KinTreeSpec,
        variants: KinTreeVariantBank,
        device: torch.device,
        grf_path: Path | None = None,
        sigma_bw: float = 0.20,
    ) -> "RigForceTargets":
        """Load ``grf_est.npz`` for the clips in ``bank`` and apply canonical Newton 2nd-law gating."""
        if ds.lib_manifest is None:
            raise ValueError("force_supervision needs a clip library with grf_est.npz")
        path = Path(grf_path).expanduser() if grf_path else (ds.lib_dir / "grf_est.npz")
        z = np.load(path)
        expected_sha = ds.lib_manifest["sha256"]["clips.npz"]
        if str(z["clips_sha256"]) != expected_sha:
            raise ValueError(f"{path} was labelled on another clips.npz ({str(z['clips_sha256'])[:12]})")
        lib = ds.library
        clip_to_idx = {str(c): i for i, c in enumerate(lib["clip_names"])}
        rows = np.concatenate([
            np.arange(int(lib["starts"][clip_to_idx[cn]]),
                      int(lib["starts"][clip_to_idx[cn]]) + int(lib["lengths"][clip_to_idx[cn]]))
            for cn in bank.clip_names
        ])
        ft = cls(
            torch.tensor(np.asarray(z["force"])[rows], dtype=torch.float32, device=device),
            torch.tensor(np.asarray(z["cop"])[rows], dtype=torch.float32, device=device),
            torch.tensor(np.asarray(z["conf"])[rows], dtype=torch.float32, device=device),
            bank._root_scale.to(device),
        )
        if sigma_bw > 0:
            ref_idx = int(torch.argmin((bank._root_scale - 1.0).abs()))
            ft.apply_newton_gate(
                bank, spec, ref_idx, sigma_bw,
                body_pos=variants.body_pos_k[ref_idx],
                body_rot=variants.body_rot_k[ref_idx],
                fk_b_jpos=variants.fk_b_jpos_k[ref_idx],
                body_mass=variants.body_mass[ref_idx],
                body_ipos=variants.body_ipos[ref_idx],
            )
        return ft

    @classmethod
    def from_resampled_bank(
        cls,
        ds,
        bank: SimpleRigBank,
        device: torch.device,
        grf_path: Path | None = None,
        sigma_bw: float = 0.20,
        robot_spec: KinTreeSpec | None = None,
        k_scales: list[float] | tuple[float, ...] | None = None,
    ) -> "RigForceTargets":
        """Build Froude-time-resampled GRF targets for a robot ``SimpleRigBank`` from a human clip library.

        Computes the Newton 2nd-law gate on the canonical-scale human body and linearly resamples
        ``(force, cop, raw_conf, w_human)`` onto each robot clip's Froude-scaled frame count with
        ``k_eff = 1.0``. When ``robot_spec`` is provided, also evaluates the robot's actual kinematic
        Newton residual against the resampled targets, logs ``robot_newton_res_*``, and applies
        ``min(w_human, w_robot)`` so high-confidence robot GRF targets are dynamically consistent on
        BOTH the human source and the robot trajectory without double-penalizing baseline error.
        """
        if ds.lib_manifest is None:
            raise ValueError("force_supervision on a robot rig needs a human grf_library with grf_est.npz")
        path = Path(grf_path).expanduser() if grf_path else (ds.lib_dir / "grf_est.npz")
        z = np.load(path)
        expected_sha = ds.lib_manifest["sha256"]["clips.npz"]
        if str(z["clips_sha256"]) != expected_sha:
            raise ValueError(f"{path} was labelled on another clips.npz ({str(z['clips_sha256'])[:12]})")
        lib = ds.library
        clip_to_idx = {str(c): i for i, c in enumerate(lib["clip_names"])}
        matched = [cn for cn in bank.clip_names if cn in clip_to_idx]

        gated_by_clip: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        stats: dict = {"matched_clips": len(matched), "total_clips": len(bank.clip_names)}
        if matched:
            train_bodies = ds.split("train") or list(ds.bodies.keys())
            ref_body = min(train_bodies, key=lambda b: abs(float(ds.placement[b]["root_scale"]) - 1.0))
            tmp_bank = MultiBodyHumanBank(ds, [ref_body], matched, device)
            ref_m = mj.MjModel.from_xml_path(str(ds.bodies[ref_body].model_xml))
            ref_spec = KinTreeSpec.from_model(ref_m, name=ref_body, device=device)
            rows = np.concatenate([
                np.arange(int(lib["starts"][clip_to_idx[cn]]),
                          int(lib["starts"][clip_to_idx[cn]]) + int(lib["lengths"][clip_to_idx[cn]]))
                for cn in matched
            ])
            raw_conf_h = np.asarray(z["conf"])[rows].astype(np.float32)
            tmp_ft = cls(
                torch.tensor(np.asarray(z["force"])[rows], dtype=torch.float32, device=device),
                torch.tensor(np.asarray(z["cop"])[rows], dtype=torch.float32, device=device),
                torch.ones_like(torch.tensor(raw_conf_h, dtype=torch.float32, device=device)),
                tmp_bank._root_scale.to(device),
            )
            if sigma_bw > 0:
                h_st = tmp_ft.apply_newton_gate(tmp_bank, ref_spec, 0, sigma_bw)
                stats["human_phys_weight"] = h_st.get("mean_phys_weight", 1.0)
                stats["human_newton_res_bw"] = h_st.get("mean_newton_res_bw", 0.0)
            f_np = tmp_ft.force.cpu().numpy()
            c_np = tmp_ft.cop.cpu().numpy()
            wh_np = tmp_ft.conf[:, 0].cpu().numpy()  # scalar per-frame human Newton weight
            starts_h = tmp_bank.clip_start.cpu().numpy()
            ends_h = tmp_bank.clip_end[tmp_bank.clip_start].cpu().numpy()
            for ci, cn in enumerate(matched):
                s0, e0 = int(starts_h[ci]), int(ends_h[ci]) + 1
                gated_by_clip[cn] = (f_np[s0:e0], c_np[s0:e0], raw_conf_h[s0:e0], wh_np[s0:e0])

        f_out, cop_out, raw_conf_out, wh_out = [], [], [], []
        starts_r = bank.clip_start.cpu().numpy()
        ends_r = bank.clip_end[bank.clip_start].cpu().numpy()
        for ci, cn in enumerate(bank.clip_names):
            t_r = int(ends_r[ci] - starts_r[ci] + 1)
            if cn in gated_by_clip:
                fh, ch, cfh, wh = gated_by_clip[cn]
                f_out.append(_interp_frames(fh, t_r))
                cop_out.append(_interp_frames(ch, t_r))
                raw_conf_out.append(_interp_frames(cfh, t_r))
                wh_out.append(_interp_frames(wh, t_r))
            else:
                f_out.append(np.zeros((t_r, 2, 3), dtype=np.float32))
                cop_out.append(np.zeros((t_r, 2, 2), dtype=np.float32))
                raw_conf_out.append(np.zeros((t_r, 2), dtype=np.float32))
                wh_out.append(np.zeros((t_r,), dtype=np.float32))

        k_t = (
            torch.tensor([float(s) for s in k_scales], dtype=torch.float32, device=device)
            if k_scales is not None
            else torch.ones(1, dtype=torch.float32, device=device)
        )
        ft = cls(
            torch.tensor(np.concatenate(f_out, 0), dtype=torch.float32, device=device),
            torch.tensor(np.concatenate(cop_out, 0), dtype=torch.float32, device=device),
            torch.tensor(np.concatenate(raw_conf_out, 0), dtype=torch.float32, device=device),
            k_t,
            stats=stats,
        )
        w_phys = torch.tensor(np.concatenate(wh_out, 0), dtype=torch.float32, device=device)

        if robot_spec is not None and bank.F > 1:
            with torch.no_grad():
                rsp = robot_spec.to(device)
                F = bank.F
                res_all = torch.zeros(F, dtype=torch.float32, device=device)
                valid_all = torch.zeros(F, dtype=torch.bool, device=device)
                chunk = 32768
                for s in range(0, F, chunk):
                    e = min(F, s + chunk)
                    n = e - s
                    idx = torch.arange(s, e, device=device)
                    nxt = torch.minimum(idx + 1, bank.clip_end[idx])
                    k0 = torch.zeros(n, dtype=torch.long, device=device)
                    qp0, qv0 = bank.state_at(k0, idx)
                    qp1, qv1 = bank.state_at(k0, nxt)
                    _, xm0, vl0, an0 = kintree_fk(rsp, qp0, qv0)
                    _, xm1, vl1, an1 = kintree_fk(rsp, qp1, qv1)
                    v0 = kt_com_velocity(rsp, xm0, vl0, an0)
                    v1 = kt_com_velocity(rsp, xm1, vl1, an1)
                    ftot_kin = grf_mod.to_heading(grf_mod.analytic_total(v0, v1), qp1[:, 3:7])
                    ftot_est = ft.at(k0, idx)[0].sum(1)
                    res_all[s:e] = (ftot_est - ftot_kin).norm(dim=1)
                    valid_all[s:e] = idx < bank.clip_end[idx]
                if valid_all.any():
                    rv = res_all[valid_all]
                    stats["robot_newton_res_bw"] = round(float(rv.mean()), 4)
                    stats["robot_newton_res_med_bw"] = round(float(rv.median()), 4)
                    stats["robot_newton_res_p90_bw"] = round(float(rv.quantile(0.90)), 4)
                if sigma_bw > 0:
                    w_robot = torch.where(valid_all, torch.exp(-0.5 * (res_all / sigma_bw).pow(2)), torch.ones_like(res_all))
                    w_phys = torch.minimum(w_phys, w_robot)

        if sigma_bw > 0:
            ft.conf.mul_(w_phys[:, None])
            stats["mean_phys_weight"] = round(float(w_phys.mean()), 4)
        ft.stats = stats
        return ft


class CpuRigSim:
    """Pure-CPU MuJoCo multi-world stepper supporting multi-body variants & locked-joint torque caps."""

    def __init__(self, model_xml: Path | mj.MjModel | list[Path | mj.MjModel], nworld: int, spec: KinTreeSpec,
                 device: torch.device, variants: KinTreeVariantBank | None = None):
        items = [model_xml] if isinstance(model_xml, (str, Path, mj.MjModel)) else list(model_xml)
        self.base_models = [x if isinstance(x, mj.MjModel) else mj.MjModel.from_xml_path(str(x)) for x in items]
        self.m = self.base_models[0]
        self.W = nworld
        self.spec = spec
        self.dev = device
        self.variants = variants
        self.act_indices = [
            a for a in range(self.m.nu)
            if self.m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT
            and self.m.jnt_type[int(self.m.actuator_trnid[a, 0])] == mj.mjtJoint.mjJNT_HINGE
        ]
        # Per-world MjModel copies so variant masses/inertias/armatures/forceranges are exact on CPU
        self.models = [copy.deepcopy(self.base_models[0]) for _ in range(nworld)]
        self.datas = [mj.MjData(self.models[w]) for w in range(nworld)]
        self.world_mass = np.full(nworld, spec.mass, dtype=np.float64)
        # Foot side per body including descendants (Foot + ToeBase, matching GpuRigSim & kinpi.feet!)
        self._foot_side = np.full(self.m.nbody, -1, dtype=np.int32)
        for b in range(1, self.m.nbody):
            cur = b
            while cur > 0:
                if cur == spec.foot_l:
                    self._foot_side[b] = 0
                    break
                if cur == spec.foot_r:
                    self._foot_side[b] = 1
                    break
                cur = int(self.m.body_parentid[cur])
        self.last_crash = torch.zeros(nworld, dtype=torch.bool, device=device)

    def set_world_variants(self, world_idx: torch.Tensor, variant_ids: torch.Tensor):
        if self.variants is None:
            return
        vb = self.variants
        wlist = world_idx.cpu().tolist()
        vlist = variant_ids.cpu().tolist()
        act_dof = self.spec.act_dof_idx.cpu().numpy()
        bm_all = vb.body_mass.cpu().numpy()
        bi_all = vb.body_inertia.cpu().numpy()
        bip_all = vb.body_ipos.cpu().numpy()
        arm_all = vb.armature.cpu().numpy()
        tau_all = vb.sim_tau_max.cpu().numpy()
        bb_all = vb.base_body.cpu().numpy()
        mass_all = vb.mass.cpu().numpy()
        for w, v in zip(wlist, vlist):
            bi = int(bb_all[v])
            m = copy.deepcopy(self.base_models[bi])
            m.body_mass[:] = bm_all[v]
            m.body_inertia[:] = bi_all[v]
            m.body_ipos[:] = bip_all[v]
            m.dof_armature[act_dof] = arm_all[v]
            for i, a_id in enumerate(self.act_indices):
                m.actuator_forcerange[a_id, 0] = -tau_all[v, i]
                m.actuator_forcerange[a_id, 1] = tau_all[v, i]
            mj.mj_setConst(m, mj.MjData(m))
            self.models[w] = m
            self.datas[w] = mj.MjData(m)
            self.world_mass[w] = float(mass_all[v])

    def reset_worlds(self, idx: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor):
        q_np, v_np = qpos.cpu().numpy(), qvel.cpu().numpy()
        for k, w in enumerate(idx.cpu().tolist()):
            self.datas[w].qpos[:] = q_np[k]
            self.datas[w].qvel[:] = v_np[k]
            mj.mj_forward(self.models[w], self.datas[w])

    def step(self, ctrl_prev: torch.Tensor, ctrl_new: torch.Tensor,
             kp0: torch.Tensor, kd0: torch.Tensor, kp1: torch.Tensor, kd1: torch.Tensor):
        """Run SUBSTEPS=32 physics substeps per world -> (qpos1, qvel1, forces [W, 14])."""
        cp, cn = ctrl_prev.cpu().numpy(), ctrl_new.cpu().numpy()
        k0, d0, k1, d1 = kp0.cpu().numpy(), kd0.cpu().numpy(), kp1.cpu().numpy(), kd1.cpu().numpy()
        q1 = np.zeros((self.W, self.spec.nq), dtype=np.float32)
        v1 = np.zeros((self.W, self.spec.nv), dtype=np.float32)
        forces = np.zeros((self.W, FORCE_SIZE), dtype=np.float32)
        crash = np.zeros(self.W, dtype=bool)
        buf = np.zeros(6, dtype=np.float64)
        for w in range(self.W):
            m = self.models[w]
            d = self.datas[w]
            bw = self.world_mass[w] * G
            fl_list, fr_list = [], []
            for s in range(SUBSTEPS):
                frac = (s + 1) / SUBSTEPS
                c = cp[w] + frac * (cn[w] - cp[w])
                kp_s = k0[w] + frac * (k1[w] - k0[w])
                kd_s = d0[w] + frac * (d1[w] - d0[w])
                for i, a_id in enumerate(self.act_indices):
                    d.ctrl[a_id] = c[i]
                    m.actuator_gainprm[a_id, 0] = kp_s[i]
                    m.actuator_biasprm[a_id, 1] = -kp_s[i]
                    m.actuator_biasprm[a_id, 2] = -kd_s[i]
                mj.mj_step(m, d)
                fl, fr = 0.0, 0.0
                for ci in range(d.ncon):
                    con = d.contact[ci]
                    b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
                    if (b1 == 0) == (b2 == 0):
                        continue
                    body = b2 if b1 == 0 else b1
                    sign = 1.0 if b1 == 0 else -1.0
                    side = int(self._foot_side[body])
                    if side < 0:
                        crash[w] = True
                        continue
                    mj.mj_contactForce(m, d, ci, buf)
                    fw = con.frame.reshape(3, 3).T @ (sign * buf[:3])
                    if side == 0:
                        fl += max(float(fw[2]), 0.0)
                    else:
                        fr += max(float(fw[2]), 0.0)
                fl_list.append(fl / bw)
                fr_list.append(fr / bw)
            q1[w] = d.qpos
            v1[w] = d.qvel
            forces[w, 0], forces[w, 1] = np.mean(fl_list), np.mean(fr_list)
            forces[w, 2], forces[w, 3] = np.max(fl_list), np.max(fr_list)
        self.last_crash = torch.tensor(crash, dtype=torch.bool, device=self.dev)
        return (torch.tensor(q1, device=self.dev), torch.tensor(v1, device=self.dev),
                torch.tensor(forces, device=self.dev))


@dataclass
class RigEntry:
    name: str
    model_xml: Path
    spec: KinTreeSpec
    bank: object  # SimpleRigBank or MultiBodyHumanBank
    sim: object   # CpuRigSim or GpuRigSim
    replay: RigReplay
    alpha: torch.Tensor  # [n_act] fallback if variants is None
    weight: float = 1.0
    group: str = ""
    variants: KinTreeVariantBank | None = None
    ftargets: RigForceTargets | None = None
    live_rec: object | None = None
    live_n: int = 0
    wm_hidden: tuple[int, ...] | None = None
    # Live collector state
    qpos: torch.Tensor = field(init=False)
    qvel: torch.Tensor = field(init=False)
    ctrl_prev: torch.Tensor = field(init=False)
    a_pos_prev: torch.Tensor = field(init=False)
    imp_mkp: torch.Tensor = field(init=False)
    imp_z: torch.Tensor = field(init=False)
    frame: torch.Tensor = field(init=False)
    variant_id: torch.Tensor = field(init=False)
    imp_off: torch.Tensor = field(init=False)
    imp_left: torch.Tensor = field(init=False)
    noise_free: torch.Tensor = field(init=False)
    ep_steps: torch.Tensor = field(init=False)
    sign_flip: torch.Tensor = field(init=False)

    def __post_init__(self):
        W, dev = self.replay.W, self.replay.dev
        if self.variants is None:
            m = mj.MjModel.from_xml_path(str(self.model_xml))
            self.variants = KinTreeVariantBank([m], [self.spec.to("cpu")], PiAugConfig(enabled=False), device=dev)
        self.noise_free = torch.zeros(W, dtype=torch.bool, device=dev)
        self.ep_steps = torch.zeros(W, dtype=torch.long, device=dev)
        self.sign_flip = torch.ones(W, self.spec.n_act, device=dev)
        self.variant_id = torch.arange(W, device=dev) % self.variants.V
        if hasattr(self.sim, "set_world_variants"):
            self.sim.set_world_variants(torch.arange(W, device=dev), self.variant_id)
        self.frame = self.bank.sample_starts(W)
        b_idx = self.variants.base_body[self.variant_id]
        q0, v0 = self.bank.state_at(b_idx, self.frame)
        self.qpos, self.qvel = q0.clone(), v0.clone()
        self._apply_lock_init(torch.arange(W, device=dev))
        self.ctrl_prev = self.qpos[:, self.spec.act_qpos_idx].clone()
        self.a_pos_prev = torch.zeros(W, self.spec.n_act, device=dev)
        self.imp_mkp = torch.zeros(W, self.spec.n_act, device=dev)
        self.imp_z = torch.zeros(W, self.spec.n_act, device=dev)
        self.imp_off = torch.zeros(W, 2 * self.spec.n_act, device=dev)
        self.imp_left = torch.zeros(W, 2 * self.spec.n_act, dtype=torch.long, device=dev)
        self.sim.reset_worlds(torch.arange(W, device=dev), self.qpos, self.qvel)

    def _apply_lock_init(self, idx: torch.Tensor) -> None:
        """Pin locked joints to their locked angle and zero velocity at episode start."""
        if not self.variants.has_locks:
            return
        vid = self.variant_id[idx]
        jm = self.variants.joint_mask[vid]
        q_act = self.qpos[idx][:, self.spec.act_qpos_idx]
        v_act = self.qvel[idx][:, self.spec.act_dof_idx]
        ql = self.variants.q_lock[vid]
        self.qpos[idx.unsqueeze(1), self.spec.act_qpos_idx.unsqueeze(0)] = torch.where(jm, q_act, ql)
        self.qvel[idx.unsqueeze(1), self.spec.act_dof_idx.unsqueeze(0)] = torch.where(jm, v_act, torch.zeros_like(v_act))


@dataclass
class KinTreeTrainConfig:
    k_goal: int = 10
    d_pi: int = 192
    heads_pi: int = 4
    ffn_pi: int = 512
    layers_pi: int = 4
    policy_version: int = POLICY_VERSION
    wm_type: str = "mlp"                 # "mlp" (fast per-topology dense MLP) or "transformer"
    wm_hidden: tuple[int, ...] = (2048, 2048, 2048)
    v_hidden: tuple[int, ...] = (512, 512, 256)
    d_wm: int = 256
    heads_wm: int = 4
    ffn_wm: int = 768
    layers_wm: int = 4
    d_v: int = 192
    heads_v: int = 4
    ffn_v: int = 512
    layers_v: int = 2
    impedance: bool = True
    bf16: bool = True
    compile: bool = True                 # torch.compile WM step + imagined step
    collect_steps: int = 2               # simulator steps per iteration
    max_ep_steps: int = 300              # 10.0 s episode truncation
    redraw_every: int = 50               # iterations between staggered noisy-world variant redraws
    redraw_slices: int = 3               # rotating 1/3 slice -> each noisy world keeps its variant 10.0 s (300 steps)
    wm_k: int = 8
    wm_batch: int = 1024
    wm_updates: int = 8
    wm_updates_policy: int = 6
    wm_input_noise: float = 0.02         # Gaussian noise on standardized WM state inputs
    wm_only_iters: int = 600
    horizon: int = 32
    horizon_ramp_iters: int = 320
    imag_batch: int = 2048
    imag_checkpoint: bool = True
    critic_epochs: int = 5               # 5 x 4 = 20 critic minibatch updates per iter
    critic_minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 2e-4
    lr_pi: float = 3e-4
    pi_warmup_iters: int = 0             # optional linear policy LR warmup (0.05 -> 1.0) after wm_only_iters (for --init-from)
    policy_weight_decay: float = 0.1
    policy_ema: float = 0.992
    hinge_sign_aug: bool = False         # random +-1 hinge-sign reparameterization strictly at KinTreePolicy boundary
    action_noise: float = 0.1
    noise_free_frac: float = 0.25        # 25% noise-free worlds (including live_view worlds!)
    imp_explore_warmup: float = 1.0      # held impedance excitation during warmup (fixes B3!)
    imp_explore_policy: float = 0.3      # held impedance excitation during policy training
    imp_explore_hold_s: tuple[float, float] = (0.3, 0.5)
    gravity_feedforward: bool = True     # universal non-load-bearing limb gravity feedforward (fixes B7)
    term_z_frac: float = 0.28            # unified fall height threshold (in L) for collection & imagination (fixes B6)
    term_tilt: float = 0.80              # unified fall tilt threshold for collection & imagination (fixes B6)
    grad_clip_wm: float = 1.0
    grad_clip_pi: float = 1.0
    grad_clamp_pi: float = 0.1           # per-element policy grad clamp +-0.1
    grad_spike_skip: float = 0.0         # skip Muon/policy step if pre-clip grad norm exceeds this (0 = off; 500 recommended)
    grad_spike_rollback: int = 5         # restore policy <- policy_ema & reset opt_pi after N consecutive skips (0 = off)
    rollback_warmup_iters: int = 20      # linear policy LR re-warmup (0.1 -> 1.0) after a spike rollback
    grad_clip_v: float = 1.0
    impact_start: int = 1200
    impact_ramp_iters: int = 1200
    # 3D estimated-GRF supervision (kinpi.grf / internal): off by default for backwards compatibility
    force_supervision: bool = False
    wm_consistency: float = 0.0          # weight on WM left+right force vs analytic CoM Newton total
    force_start: int = 1500
    force_ramp_iters: int = 1000
    grf: dict = field(default_factory=dict)
    grf_phys_sigma: float = 0.20
    grf_load_weighted_horiz: bool = True
    max_iters: int = 20000
    max_minutes: float = 240.0
    lr_schedule_by: str = "auto"         # "iters" (exact iteration-driven WSD) or "auto" (max(frac_t, frac_i))
    log_every: int = 25
    ckpt_every: int = 500
    seed: int = 0
    reward: dict = field(default_factory=dict)


class KinTreeTrainer:
    """Multi-rig differentiable world-model trainer sharing ONE variable-DoF KinTreePolicy."""

    def __init__(self, cfg: KinTreeTrainConfig, rigs: list[RigEntry], out: Path, device: str = "cpu"):
        self.cfg = cfg
        self.rigs = rigs
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.dev = torch.device(device)
        torch.manual_seed(cfg.seed)
        self.gen = torch.Generator(device=self.dev).manual_seed(cfg.seed + 1)

        self.rcfg = KinTreeRewardConfig(**cfg.reward)
        self.fcfg = grf_mod.ForceConfig(**cfg.grf)
        self._use_wm_cons = bool(cfg.wm_consistency > 0.0)
        self._normalizers_fitted = False
        self._policy_normalizers_fitted = False
        self._init_loaded = False
        self._pi_skipped = 0
        self._consec_pi_skips = 0
        self._pi_rollbacks = 0
        self._last_rollback_it = -1000
        self._rollback_warmup_left = 0
        self._safe_policy_sd: dict | None = None
        self._pi_skip_hist: deque[int] = deque(maxlen=100)
        self._last_skip_warn_it = -1000
        self.r_max = kt_max_step_reward(self.rcfg) / (1.0 - cfg.gamma)
        self.imp_alpha = 1.0 - math.exp(-DT / IMP_TAU)
        self.imp_hold = tuple(max(1, round(x / DT)) for x in cfg.imp_explore_hold_s)

        # Configure noise-free worlds (indices 0..n_nf-1 -> includes live_view worlds!) and anchor assignment
        for r in rigs:
            W = r.replay.W
            n_nf = round(cfg.noise_free_frac * W)
            r.noise_free = torch.arange(W, device=self.dev) < n_nf
            # Ensure noise-free worlds run nominal anchors (unmasked, unjittered) while noisy worlds span full bank
            self._assign_rig_variants(r, reset_all=True)

        self.policy = KinTreePolicy(
            k_goal=cfg.k_goal, d=cfg.d_pi, heads=cfg.heads_pi, ffn=cfg.ffn_pi,
            n_layers=cfg.layers_pi, impedance=cfg.impedance, bf16=cfg.bf16,
            policy_version=int(cfg.policy_version),
        ).to(self.dev)
        self.policy_ema = copy.deepcopy(self.policy).requires_grad_(False)

        self.wm_type = str(cfg.wm_type)
        if self.wm_type == "mlp":
            self.wms = torch.nn.ModuleDict()
            self.critics = torch.nn.ModuleDict()
            wm_h = tuple(int(x) for x in cfg.wm_hidden)
            v_h = tuple(int(x) for x in cfg.v_hidden)
            tk_acts: dict[str, tuple[str, ...]] = {}
            for r in rigs:
                tk = self._topo_key(r.spec)
                if tk in tk_acts and tk_acts[tk] != tuple(r.spec.act_names):
                    raise ValueError(
                        f"Topology key collision {tk} between distinct rigs (expected distinct nq/nv/na per MLP WM)"
                    )
                tk_acts[tk] = tuple(r.spec.act_names)
                if tk not in self.wms:
                    r_wm_h = tuple(int(x) for x in r.wm_hidden) if r.wm_hidden is not None else wm_h
                    self.wms[tk] = RigMlpWorldModel(
                        r.spec.n_act, hidden=r_wm_h, bf16=cfg.bf16, cop_tanh=True, semi_implicit=True
                    ).to(self.dev)
                    self.critics[tk] = RigMlpCritic(
                        r.spec.n_act, k_goal=cfg.k_goal, hidden=v_h, bf16=cfg.bf16
                    ).to(self.dev)
            self.wm = self.wms
            self.critic = self.critics
        else:
            self.wm = KinTreeWorldModel(
                d=cfg.d_wm, heads=cfg.heads_wm, ffn=cfg.ffn_wm, n_layers=cfg.layers_wm,
                bf16=cfg.bf16, cop_tanh=True, semi_implicit=True,
            ).to(self.dev)
            self.critic = KinTreeCritic(
                k_goal=cfg.k_goal, d=cfg.d_v, heads=cfg.heads_v, ffn=cfg.ffn_v,
                n_layers=cfg.layers_v, bf16=cfg.bf16,
            ).to(self.dev)

        use_fused = self.dev.type == "cuda"
        fk = {"fused": True} if use_fused else {}
        mp, ad, an = split_muon_params(self.policy, self.policy.hidden_linears())
        self.opt_pi = MuonAdam(mp, ad, an, lr=cfg.lr_pi, weight_decay=cfg.policy_weight_decay,
                               adam_betas=(0.9, 0.95), fused=use_fused)
        self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=cfg.lr, **fk)
        self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr, **fk)

        self.it = 0
        self.t0 = None
        tot_w = sum(r.weight for r in rigs)
        self._rig_weights = [r.weight / max(tot_w, 1e-9) for r in rigs]

        # Build per-rig compiled step closures (plain tensors only -> zero Dynamo graph breaks!)
        self._wm_step_fns = {}
        self._imag_step_fns = {}
        do_compile = bool(cfg.compile and self.dev.type == "cuda" and self.wm_type == "mlp")
        if do_compile:
            # 5+ multi-robot topologies easily exceed PyTorch's default cache_size_limit=8
            torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
            if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
                torch._dynamo.config.accumulated_cache_size_limit = max(
                    256, int(torch._dynamo.config.accumulated_cache_size_limit)
                )
        for r in rigs:
            wm_fn = self._make_wm_step_fn(r)
            im_fn = self._make_imag_step_fn(r)
            if do_compile:
                self._wm_step_fns[r.name] = torch.compile(wm_fn, dynamic=False)
                self._imag_step_fns[r.name] = torch.compile(im_fn, dynamic=False)
            else:
                self._wm_step_fns[r.name] = wm_fn
                self._imag_step_fns[r.name] = im_fn

    @staticmethod
    def _topo_key(spec: KinTreeSpec) -> str:
        return f"nq{spec.nq}_nv{spec.nv}_na{spec.n_act}"

    def _wm_for(self, spec: KinTreeSpec):
        return self.wms[self._topo_key(spec)] if self.wm_type == "mlp" else self.wm

    def _critic_for(self, spec: KinTreeSpec):
        return self.critics[self._topo_key(spec)] if self.wm_type == "mlp" else self.critic

    def _sample_sign_flip(self, batch: int, n_act: int) -> torch.Tensor:
        """Sample random per-joint +-1 hinge sign flips [batch, n_act] for policy-boundary equivariance."""
        return torch.where(
            torch.rand((batch, n_act), device=self.dev, generator=self.gen) < 0.5,
            1.0,
            -1.0,
        )

    def _assign_rig_variants(self, rig: RigEntry, reset_all: bool = False, slice_idx: int | None = None) -> None:
        """Assign variant IDs across worlds without capping episodes at 3.3 s.

        - Noise-free worlds stay permanently on deterministic balanced nominal anchors (covering all K bodies
          for clean ``err_nf_cm`` / ``fall_nf`` metrics and stable ``--live 40`` rendering, never interrupted mid-clip).
        - When ``pi_aug`` is disabled and ``W >= K``, noisy worlds also stay deterministically balanced across all K
          bodies (episodes run naturally up to fall / clip end / ``max_ep_steps = 300`` = 10.0 s).
        - When ``pi_aug`` is enabled, periodic redraws rotate a staggered ``1 / redraw_slices`` slice of noisy
          worlds every ``redraw_every`` iters so every world gets a full 10.0 s (300-step) variant window.
        """
        vb = rig.variants
        W = rig.replay.W
        nf = rig.noise_free
        new_v = rig.variant_id.clone()

        if reset_all:
            if nf.any():
                n_nf = int(nf.sum())
                if n_nf >= vb.K:
                    new_v[nf] = torch.arange(n_nf, device=self.dev) % vb.K
                else:
                    new_v[nf] = vb.sample_variant_ids(n_nf, self.gen, anchors_only=True)
            if (~nf).any():
                n_noisy = int((~nf).sum())
                if (not vb.aug.enabled) and n_noisy >= vb.K:
                    new_v[~nf] = torch.arange(n_noisy, device=self.dev) % vb.K
                else:
                    new_v[~nf] = vb.sample_variant_ids(n_noisy, self.gen, anchors_only=False)
            changed = torch.ones(W, dtype=torch.bool, device=self.dev)
        else:
            if not vb.aug.enabled and W >= vb.K:
                return
            elig = ~nf
            if slice_idx is not None and self.cfg.redraw_slices > 1:
                elig = elig & ((torch.arange(W, device=self.dev) % int(self.cfg.redraw_slices)) == int(slice_idx))
            if not elig.any():
                return
            n_elig = int(elig.sum())
            new_v[elig] = vb.sample_variant_ids(n_elig, self.gen, anchors_only=False)
            changed = elig & (new_v != rig.variant_id)
            if not changed.any():
                return

        rig.variant_id = new_v
        ci = torch.nonzero(changed, as_tuple=False)[:, 0]
        if hasattr(rig.sim, "set_world_variants"):
            rig.sim.set_world_variants(ci, rig.variant_id[ci])
        nf_frames = rig.bank.sample_starts(len(ci), self.gen)
        rig.frame[ci] = nf_frames
        rig.ep_steps[ci] = 0
        b_idx = vb.base_body[rig.variant_id[ci]]
        q0, v0 = rig.bank.state_at(b_idx, nf_frames)
        rig.qpos[ci] = q0
        rig.qvel[ci] = v0
        rig._apply_lock_init(ci)
        rig.ctrl_prev[ci] = rig.qpos[ci][:, rig.spec.act_qpos_idx]
        rig.a_pos_prev[ci] = 0.0
        rig.imp_mkp[ci] = 0.0
        rig.imp_z[ci] = 0.0
        if self.cfg.hinge_sign_aug:
            sf_ci = self._sample_sign_flip(len(ci), rig.spec.n_act)
            nf_ci = rig.noise_free[ci][:, None]
            rig.sign_flip[ci] = torch.where(nf_ci, torch.ones_like(sf_ci), sf_ci)
        rig.sim.reset_worlds(ci, rig.qpos[ci], rig.qvel[ci])

    @staticmethod
    def _variant_gains(vb: KinTreeVariantBank, vid: torch.Tensor,
                       log_mkp: torch.Tensor, log_z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute physical (kp, kd) for active joints and stiff critically-damped lock gains for locked joints."""
        kp0 = vb.kp0[vid]
        eff_I = vb.eff_inertia[vid]
        jm = vb.joint_mask[vid]
        kp = kp0 * torch.exp(log_mkp)
        zeta = torch.exp(log_z)
        kd = 2.0 * zeta * torch.sqrt(kp * eff_I)
        kp = torch.where(jm, kp, vb.lock_kp[vid])
        kd = torch.where(jm, kd, vb.lock_kd[vid])
        return kp, kd

    @torch.no_grad()
    def _update_ema(self):
        d = self.cfg.policy_ema
        if d <= 0:
            self.policy_ema.load_state_dict(self.policy.state_dict())
            return
        for pe, p in zip(self.policy_ema.parameters(), self.policy.parameters()):
            pe.lerp_(p, 1.0 - d)
        for be, b in zip(self.policy_ema.buffers(), self.policy.buffers()):
            be.copy_(b)

    @torch.no_grad()
    def collect_rig(self, rig: RigEntry, use_policy: bool) -> dict:
        sp = rig.spec
        vb = rig.variants
        W = rig.replay.W
        imp_exp = self.cfg.imp_explore_policy if use_policy else self.cfg.imp_explore_warmup
        falls_tot, nf_falls, nf_steps, err_acc, err_nf_acc = 0, 0, 0, 0.0, 0.0
        n_steps = max(1, int(self.cfg.collect_steps))
        noisy = (~rig.noise_free).float()

        for _ in range(n_steps):
            vid = rig.variant_id
            bi = vb.base_body[vid]
            L = vb.leg_length[vid]
            fb = vb.foot_boxes[vid]
            jm = vb.joint_mask[vid]
            ql = vb.q_lock[vid]
            bpos, brot, bjpos = vb.body_pos_k[bi], vb.body_rot_k[bi], vb.fk_b_jpos_k[bi]

            q0, v0 = rig.qpos.clone(), rig.qvel.clone()
            mkp0, z0 = rig.imp_mkp.clone(), rig.imp_z.clone()
            rq, rv = rig.bank.window(rig.frame, self.cfg.k_goal, body_idx=bi)
            if vb.has_locks:
                rq, rv = _pin_locked_ref(sp, rq, rv, jm, ql)
            xpos0, xmat0, vel0, _ = kintree_fk(sp, q0, v0, body_pos=bpos, body_rot=brot, fk_b_jpos=bjpos)

            if use_policy:
                imp_st = torch.stack([mkp0, z0], -1)
                a_pos, a_imp, _ = self.policy.act_for_spec(
                    sp, q0, v0, rq, rv, imp_state=imp_st, xpos=xpos0, vel=vel0,
                    leg_length=L, foot_boxes=fb, joint_phys=vb.phys_tokens[vid],
                    tree_dist=vb.tree_dist[vid], tree_rel=vb.tree_rel[vid], joint_mask=jm,
                    sign_flip=(rig.sign_flip if self.cfg.hinge_sign_aug else None),
                )
                if self.cfg.action_noise > 0:
                    eps = self.cfg.action_noise * torch.randn(a_pos.shape, device=self.dev, generator=self.gen)
                    a_pos = a_pos + eps * noisy[:, None]
                a_pos = a_pos.clamp(-ACTION_CLIP, ACTION_CLIP).masked_fill(~jm, 0.0)
            else:
                eps = self.cfg.action_noise * torch.randn(W, sp.n_act, device=self.dev, generator=self.gen)
                a_pos = (eps * noisy[:, None]).clamp(-ACTION_CLIP, ACTION_CLIP).masked_fill(~jm, 0.0)
                a_imp = torch.zeros(W, sp.n_act, 2, device=self.dev) if self.cfg.impedance else None

            # Held impedance exploration offsets on noisy worlds (fixes B3 warmup normalizer blowup!)
            if self.cfg.impedance:
                if a_imp is None:
                    a_imp = torch.zeros(W, sp.n_act, 2, device=self.dev)
                if imp_exp > 0.0:
                    rig.imp_off, rig.imp_left = held_offsets(rig.imp_off, rig.imp_left, imp_exp, self.imp_hold, self.gen)
                    off_imp = rig.imp_off.reshape(W, sp.n_act, 2) * noisy[:, None, None]
                    a_imp = (a_imp + off_imp).clamp(-1.0, 1.0)
                t_mkp, t_z = universal_imp_target(a_imp, sp)
                mkp1 = torch.where(jm, mkp0 + self.imp_alpha * (t_mkp - mkp0), torch.zeros_like(mkp0))
                z1 = torch.where(jm, z0 + self.imp_alpha * (t_z - z0), torch.zeros_like(z0))
            else:
                mkp1, z1 = mkp0, z0

            kp0, kd0 = self._variant_gains(vb, vid, mkp0, z0)
            kp1, kd1 = self._variant_gains(vb, vid, mkp1, z1)

            q_base = rq[:, 0, sp.act_qpos_idx]
            ctrl = q_base + vb.alpha[vid] * a_pos
            if self.cfg.gravity_feedforward:
                # Divide by active stiffness kp1 = kp0 * exp(log_mkp) so impedance modulation keeps exact gravity balance
                ctrl = ctrl + kt_limb_gravity_offset(
                    sp, xpos0, xmat0, kp=kp1,
                    body_mass=vb.body_mass[vid], body_ipos=vb.body_ipos[vid],
                    act_jnt_pos=vb.act_jnt_pos_k[bi], joint_mask=jm,
                )
            ctrl = torch.where(jm, ctrl, ql)

            q1, v1, force = rig.sim.step(rig.ctrl_prev, ctrl, kp0, kd0, kp1, kd1)

            # Unified fall rule (0.28 L + 0.80 tilt) + simulator blow-up guard (fixes B6)
            ref1 = rq[:, 0]
            bad = (
                (~torch.isfinite(q1).all(1))
                | (~torch.isfinite(v1).all(1))
                | (torch.nan_to_num(v1, nan=1e9).abs().amax(1) > 200.0)
                | (~torch.isfinite(force).all(1))
                | (torch.nan_to_num(force[:, 2:4], nan=1e9).amax(1) > 50.0)
            )
            q1_clean = torch.nan_to_num(q1)
            v1_clean = torch.nan_to_num(v1)
            force_clean = torch.nan_to_num(force).clamp(-50.0, 50.0)
            fell = kt_hard_fell(sp, q1_clean, ref1, z_frac=self.cfg.term_z_frac, tilt=self.cfg.term_tilt, leg_length=L) | bad
            next_frame = rig.frame + 1
            ep_steps = rig.ep_steps + 1
            done = fell | (next_frame >= rig.bank.clip_end[rig.frame]) | (ep_steps >= self.cfg.max_ep_steps)

            rig.replay.push(
                q0, v0, q1_clean, v1_clean, ctrl, rig.ctrl_prev, a_pos,
                mkp0, z0, mkp1, z1, force_clean, done, bad, rig.frame, vid,
                crash=getattr(rig.sim, "last_crash", None),
            )
            if rig.live_rec is not None and rig.live_n > 0:
                n = min(rig.live_n, W)
                cids = rig.bank.frame_clip[rig.frame[:n]]
                rig.live_rec.record(q1_clean[:n], ref1[:n], fell[:n], bi[:n], cids, self.it)

            rig.qpos, rig.qvel, rig.ctrl_prev, rig.a_pos_prev = q1_clean, v1_clean, ctrl, a_pos
            rig.imp_mkp, rig.imp_z, rig.frame, rig.ep_steps = mkp1, z1, next_frame, ep_steps

            if done.any():
                di = torch.nonzero(done, as_tuple=False)[:, 0]
                nf = rig.bank.sample_starts(len(di), self.gen)
                rig.frame[di] = nf
                rig.ep_steps[di] = 0
                b_di = vb.base_body[rig.variant_id[di]]
                qr, vr = rig.bank.state_at(b_di, nf)
                rig.qpos[di] = qr
                rig.qvel[di] = vr
                rig._apply_lock_init(di)
                rig.ctrl_prev[di] = rig.qpos[di][:, sp.act_qpos_idx]
                rig.a_pos_prev[di] = 0.0
                rig.imp_mkp[di] = 0.0
                rig.imp_z[di] = 0.0
                if self.cfg.hinge_sign_aug:
                    sf_di = self._sample_sign_flip(len(di), sp.n_act)
                    rig.sign_flip[di] = torch.where(rig.noise_free[di][:, None], torch.ones_like(sf_di), sf_di)
                rig.sim.reset_worlds(di, rig.qpos[di], rig.qvel[di])

            xpos1, _, _, _ = kintree_fk(sp, q1_clean, body_pos=bpos, body_rot=brot, fk_b_jpos=bjpos)
            xpos_r, _, _, _ = kintree_fk(sp, ref1, body_pos=bpos, body_rot=brot, fk_b_jpos=bjpos)
            pidx = sp.phys_body_idx
            per_w_err = (xpos1[:, pidx] - xpos_r[:, pidx]).norm(dim=-1).mean(1) * 100.0
            err_acc += float(per_w_err.mean())
            falls_tot += int(fell.sum())
            if rig.noise_free.any():
                err_nf_acc += float(per_w_err[rig.noise_free].mean())
                nf_falls += int(fell[rig.noise_free].sum())
                nf_steps += int(rig.noise_free.sum())

        qd = rig.qvel[:, sp.act_dof_idx].abs().flatten()
        qd_p99 = float(torch.quantile(qd[:200_000], 0.99)) if qd.numel() > 0 else 0.0
        out = {
            "fall_rate": round(falls_tot / max(W * n_steps, 1), 4),
            "err_cm": round(err_acc / n_steps, 2),
            "qd_p99": round(qd_p99, 2),
        }
        if nf_steps > 0:
            out["fall_nf"] = round(nf_falls / nf_steps, 4)
            out["err_nf_cm"] = round(err_nf_acc / n_steps, 2)
        return out

    @torch.no_grad()
    def fit_normalizers(self):
        """Fit shared policy normalizers + per-topology WM/Critic normalizers on up to 20k samples per rig."""
        rfs, rgs, jps, jfs, jgs, pds = [], [], [], [], [], []
        rds, jds, rds_raw, jds_raw = [], [], [], []
        by_tk: dict[str, dict[str, list[torch.Tensor]]] = {}

        for rig in self.rigs:
            sp = rig.spec
            vb = rig.variants
            tk = self._topo_key(sp)
            avail_samples = max(16, (rig.replay.count - 1) * rig.replay.W // 2)
            n = min(20000, avail_samples)
            w = rig.replay.sample_windows(n, 1, self.gen)
            vid = w["variant"]
            bi = vb.base_body[vid]
            L, fb, jm = vb.leg_length[vid], vb.foot_boxes[vid], vb.joint_mask[vid]
            bpos, brot, bjpos = vb.body_pos_k[bi], vb.body_rot_k[bi], vb.fk_b_jpos_k[bi]

            q0, v0 = w["qpos0"], w["qvel0"]
            q1, v1 = w["qpos1"][:, 0], w["qvel1"][:, 0]
            ctrl, cp = w["ctrl"][:, 0], w["ctrl_prev0"]
            rq, rv = rig.bank.window(w["frame0"], self.cfg.k_goal, body_idx=bi)
            if vb.has_locks:
                rq, rv = _pin_locked_ref(sp, rq, rv, jm, vb.q_lock[vid])
            xpos0, _, vel0, _ = kintree_fk(sp, q0, v0, body_pos=bpos, body_rot=brot, fk_b_jpos=bjpos)
            rf = kt_root_features(sp, q0, v0, leg_length=L, foot_boxes=fb)
            imp0 = torch.stack([w["imp_mkp0"][:, 0], w["imp_z0"][:, 0]], -1)
            imp1 = torch.stack([w["imp_mkp1"][:, 0], w["imp_z1"][:, 0]], -1)
            jf = kt_joint_features(sp, q0, v0, xpos=xpos0, vel=vel0, imp_state=imp0, leg_length=L)
            rg, jg = kt_goal_tokens(sp, q0, rq, rv, leg_length=L)
            kp0, kd0 = self._variant_gains(vb, vid, w["imp_mkp0"][:, 0], w["imp_z0"][:, 0])
            kp1, kd1 = self._variant_gains(vb, vid, w["imp_mkp1"][:, 0], w["imp_z1"][:, 0])
            jp = vb.phys_tokens[vid]
            rd, jd = kt_delta(sp, q0, v0, q1, v1, semi_implicit=True, leg_length=L)
            rd0, jd0 = kt_delta(sp, q0, v0, q1, v1, semi_implicit=False, leg_length=L)

            rfs.append(rf)
            rgs.append(rg.reshape(len(q0), -1))
            jps.append(jp[jm])
            jfs.append(jf[..., :JOINT_PROPRIO_DIM][jm])
            jgs.append(jg[jm].reshape(-1, self.cfg.k_goal * 2))
            rds.append(rd)
            jds.append(jd[jm])
            rds_raw.append(rd0)
            jds_raw.append(jd0[jm])

            if self.wm_type == "mlp":
                wm_m = self._wm_for(sp)
                cr_m = self._critic_for(sp)
                bkt = by_tk.setdefault(tk, {"wm_in": [], "d": [], "d0": [], "v_in": []})
                x_std, _ = wm_m.pack_inputs(
                    sp, q0, v0, ctrl, cp, kp0, kd0, kp1, kd1, imp0, imp1,
                    xpos=xpos0, vel=vel0, leg_length=L, foot_boxes=fb,
                    tau_max=vb.sim_tau_max[vid], body_cond=vb.body_cond[vid], joint_mask=jm,
                )
                v_std, _ = cr_m.pack_split(sp, rf, rg, jf, jg, body_cond=vb.body_cond[vid], joint_mask=jm)
                bkt["wm_in"].append(x_std)
                bkt["d"].append(torch.cat([rd, jd.reshape(len(q0), -1)], -1))
                bkt["d0"].append(torch.cat([rd0, jd0.reshape(len(q0), -1)], -1))
                bkt["v_in"].append(v_std)
            else:
                pd = kt_pd_features(sp, q0, v0, ctrl, cp, kp=kp1, kd=kd1, kp0_ref=vb.kp0[vid], tau_max=vb.tau_max[vid])
                pds.append(pd[jm])

        RF, RG = torch.cat(rfs, 0), torch.cat(rgs, 0)
        JP, JF, JG = torch.cat(jps, 0), torch.cat(jfs, 0), torch.cat(jgs, 0)
        RD, JD = torch.cat(rds, 0), torch.cat(jds, 0)
        RD0, JD0 = torch.cat(rds_raw, 0), torch.cat(jds_raw, 0)

        if self.policy.policy_version >= 3:
            _, JP_pol, JF_pol, JG_pol = _policy_invariant_features(JP, JF, JG)
        elif self.cfg.hinge_sign_aug:
            # Exact sign-symmetrized policy normalizer stats (policy ONLY; MLP WM/Critic stay untouched!).
            JP_flip = torch.cat([-JP[:, 0:3], JP[:, 3:18], -JP[:, 19:20], -JP[:, 18:19]], dim=-1)
            JF_flip = torch.cat([-JF[:, 0:2], JF[:, 2:]], dim=-1)
            JP_pol = torch.cat([JP, JP_flip], dim=0)
            JF_pol = torch.cat([JF, JF_flip], dim=0)
            JG_pol = torch.cat([JG, -JG], dim=0)
        else:
            JP_pol, JF_pol, JG_pol = JP, JF, JG

        if not self._policy_normalizers_fitted:
            for net in (self.policy, self.policy_ema):
                net.root_norm.fit(RF, floor=1e-2)
                # Foot boxes (dims 13:23) stay in L units: use 0.05 floor so unseen robot feet never blow up
                net.root_norm.sd[13:].clamp_min_(0.05)
                net.root_goal_norm.fit(RG, floor=1e-2)
                net.phys_norm.fit(JP_pol, floor=5e-2)
                if net.policy_version >= 3:
                    # Floor a⊗a (0:6) at 0.35 and q_span/q_mid*a (21:25) at 0.10 so unseen oblique axes
                    # (e.g. Berkeley 45-deg hips, OpenSim subtalar) never amplify off-diagonal axis products.
                    net.phys_norm.sd[:6].clamp_min_(0.35)
                    net.phys_norm.sd[21:].clamp_min_(0.10)
                net.joint_norm.fit(JF_pol, floor=1e-2)
                if net.policy_version >= 3:
                    net.joint_norm.sd[:6].clamp_min_(0.05)
                net.joint_goal_norm.fit(JG_pol, floor=1e-2)
                if net.policy_version >= 3:
                    net.joint_goal_norm.sd.clamp_min_(0.05)
            self._policy_normalizers_fitted = True

        if self.wm_type == "mlp":
            for tk, bkt in by_tk.items():
                wm_m = self.wms[tk]
                cr_m = self.critics[tk]
                wm_m.in_norm.fit(torch.cat(bkt["wm_in"], 0), floor=1e-2)
                wm_m.delta_norm.fit(torch.cat(bkt["d"], 0), floor=1e-4)
                wm_m.err_sd.copy_(torch.cat(bkt["d0"], 0).std(0).clamp_min(1e-4))
                cr_m.in_norm.fit(torch.cat(bkt["v_in"], 0), floor=1e-2)
        else:
            PD = torch.cat(pds, 0)
            self.critic.root_norm.fit(RF, floor=1e-2)
            self.critic.root_norm.sd[13:].clamp_min_(0.05)
            self.critic.root_goal_norm.fit(RG, floor=1e-2)
            self.critic.phys_norm.fit(JP, floor=5e-2)
            self.critic.joint_norm.fit(JF, floor=1e-2)
            self.critic.joint_goal_norm.fit(JG, floor=1e-2)
            self.wm.root_norm.fit(RF, floor=1e-2)
            self.wm.phys_norm.fit(JP, floor=5e-2)
            self.wm.joint_norm.fit(JF, floor=1e-2)
            self.wm.pd_norm.fit(PD, floor=1e-2)
            self.wm.root_delta_norm.fit(RD, floor=1e-4)
            self.wm.joint_delta_norm.fit(JD, floor=1e-4)
            self.wm.root_err_sd.copy_(RD0.std(0).clamp_min(1e-4))
            self.wm.joint_err_sd.copy_(JD0.std(0).clamp_min(1e-4))
        self._normalizers_fitted = True

    def _make_wm_step_fn(self, rig: RigEntry):
        sp = rig.spec
        wm_m = self._wm_for(sp)
        noise = float(self.cfg.wm_input_noise)

        if self._use_wm_cons:
            def _wm_step_cons(q, v, xp, xm, vl, an, seg_t, ctrl, cp, qt, vt, ft,
                              kp0, kd0, kp1, kd1, imp0, imp1,
                              bpos, brot, bjpos, bmass, bipos, L, fb, tmax, bc, jm, crash):
                q1, v1, xp1, xm1, vl1, an1, force, s_l, sg_l, fv_l, fh_l, fc_l = wm_m.step_loss(
                    sp, q, v, ctrl, cp, qt, vt, ft, kp0, kd0, kp1, kd1, imp0, imp1,
                    xpos0=xp, vel0=vl, seg_true=seg_t,
                    body_pos=bpos, body_rot=brot, fk_b_jpos=bjpos,
                    leg_length=L, foot_boxes=fb, tau_max=tmax, body_cond=bc, joint_mask=jm,
                    input_noise=noise, return_extra=True,
                )
                with torch.no_grad():
                    v_com0 = kt_com_velocity(sp, xm.detach(), vl.detach(), an.detach(), bmass, bipos)
                    v_com1 = kt_com_velocity(sp, xm1.detach(), vl1.detach(), an1.detach(), bmass, bipos)
                    total_h = grf_mod.to_heading(grf_mod.analytic_total(v_com0, v_com1), q1[:, 3:7])
                l_cons = grf_mod.consistency_loss(force, total_h, ~crash)
                return q1, v1, xp1, xm1, vl1, an1, s_l, sg_l, fv_l, fh_l, fc_l, l_cons

            return _wm_step_cons

        def _wm_step(q, v, xp, vl, seg_t, ctrl, cp, qt, vt, ft,
                     kp0, kd0, kp1, kd1, imp0, imp1,
                     bpos, brot, bjpos, L, fb, tmax, bc, jm):
            return wm_m.step_loss(
                sp, q, v, ctrl, cp, qt, vt, ft, kp0, kd0, kp1, kd1, imp0, imp1,
                xpos0=xp, vel0=vl, seg_true=seg_t,
                body_pos=bpos, body_rot=brot, fk_b_jpos=bjpos,
                leg_length=L, foot_boxes=fb, tau_max=tmax, body_cond=bc, joint_mask=jm,
                input_noise=noise,
            )

        return _wm_step

    def _make_imag_step_fn(self, rig: RigEntry):
        sp = rig.spec
        wm_m = self._wm_for(sp)
        rcfg = self.rcfg
        fcfg = self.fcfg
        imp_alpha = self.imp_alpha
        use_grav = bool(self.cfg.gravity_feedforward)
        use_grf = bool(self.cfg.force_supervision and rig.ftargets is not None)
        use_sign = bool(self.cfg.hinge_sign_aug)
        load_w_h = bool(self.cfg.grf_load_weighted_horiz)
        z_frac = float(self.cfg.term_z_frac)
        tilt = float(self.cfg.term_tilt)
        use_ckpt = bool(self.cfg.imag_checkpoint)

        def _core(
            q_in, v_in, cp_in, ap_in, mkp_in, z_in, fp_in,
            rq_in, rv_in, rxp_i, rxm_i, rvel_i, rang_i,
            bpos, brot, bjpos, ajpos, bmass, bipos,
            L, fb, jp, td, tr, jm, ql, alpha, kp0_v, eff_I, tmax, bc, lkp, lkd,
            impact_ramp_t, sign_flip_t=None, force_ramp_t=None, tgt_f=None, tgt_cop=None, tgt_conf=None,
        ):
            xpos_in, xmat_in, vel_in, ang_in = kintree_fk(sp, q_in, v_in, body_pos=bpos, body_rot=brot, fk_b_jpos=bjpos)
            imp0 = torch.stack([mkp_in, z_in], -1)
            a_pos, a_imp, raw_imp = self.policy.act_for_spec(
                sp, q_in, v_in, rq_in, rv_in, imp_state=imp0, xpos=xpos_in, vel=vel_in,
                leg_length=L, foot_boxes=fb, joint_phys=jp, tree_dist=td, tree_rel=tr, joint_mask=jm,
                sign_flip=sign_flip_t,
            )
            # Smooth tanh-bounded actions inside KinTreePolicy -> NO hard clamp killing gradients in imagination!
            if a_imp is not None:
                tm, tz = universal_imp_target(a_imp, sp)
                mkp_n = torch.where(jm, mkp_in + imp_alpha * (tm - mkp_in), torch.zeros_like(mkp_in))
                z_n = torch.where(jm, z_in + imp_alpha * (tz - z_in), torch.zeros_like(z_in))
            else:
                mkp_n, z_n = mkp_in, z_in
            kp_0 = torch.where(jm, kp0_v * torch.exp(mkp_in), lkp)
            kd_0 = torch.where(jm, 2.0 * torch.exp(z_in) * torch.sqrt(kp_0 * eff_I), lkd)
            kp_1 = torch.where(jm, kp0_v * torch.exp(mkp_n), lkp)
            kd_1 = torch.where(jm, 2.0 * torch.exp(z_n) * torch.sqrt(kp_1 * eff_I), lkd)
            imp1 = torch.stack([mkp_n, z_n], -1)

            ctrl_n = rq_in[:, 0, sp.act_qpos_idx] + alpha * a_pos
            if use_grav:
                # Active stiffness kp_1 keeps gravity compensation exact under impedance modulation
                ctrl_n = ctrl_n + kt_limb_gravity_offset(
                    sp, xpos_in, xmat_in, kp=kp_1, body_mass=bmass, body_ipos=bipos,
                    act_jnt_pos=ajpos, joint_mask=jm,
                )
            ctrl_n = torch.where(jm, ctrl_n, ql)

            q_n, v_n, f_n = wm_m.predict(
                sp, q_in, v_in, ctrl_n, cp_in, kp_0, kd_0, kp_1, kd_1, imp0, imp1,
                xpos=xpos_in, vel=vel_in, leg_length=L, foot_boxes=fb,
                tau_max=tmax, body_cond=bc, joint_mask=jm, input_noise=0.0,
            )
            cur_fk = kintree_fk(sp, q_n, v_n, body_pos=bpos, body_rot=brot, fk_b_jpos=bjpos)
            foot_vz_in = torch.stack([vel_in[:, sp.foot_l, 2], vel_in[:, sp.foot_r, 2]], 1)
            r_t, parts = kt_reward(
                rcfg, sp, q_n, v_n, rq_in[:, 0], rv_in[:, 0], a_pos, ap_in, f_n, fp_in,
                impact_ramp=impact_ramp_t, log_mkp=mkp_n, log_z=z_n, raw_imp=raw_imp,
                cur_fk=cur_fk, ref_fk=(rxp_i, rxm_i, rvel_i, rang_i),
                leg_length=L, joint_mask=jm, foot_vz=foot_vz_in,
            )
            if use_grf:
                _, xm_n, vl_n, an_n = cur_fk
                v_com0 = kt_com_velocity(sp, xmat_in, vel_in, ang_in, bmass, bipos)
                v_com1 = kt_com_velocity(sp, xm_n, vl_n, an_n, bmass, bipos)
                total_h = grf_mod.to_heading(grf_mod.analytic_total(v_com0, v_com1), q_n[:, 3:7])
                split = grf_mod.split_total(f_n, total_h, load_weighted_horiz=load_w_h)
                terms = grf_mod.force_terms(fcfg, split, grf_mod.head_cop(f_n), tgt_f, tgt_cop, tgt_conf)
                w_v, w_h, w_c = grf_mod.weighted(fcfg, terms)
                r_grf = -force_ramp_t * (w_v + w_h + w_c)
                r_t = r_t + DT * r_grf
            else:
                r_grf = torch.zeros_like(r_t)
            d_t = kt_soft_termination(sp, q_n, rq_in[:, 0], z_frac=z_frac, tilt=tilt, leg_length=L)
            parts_t = torch.stack([parts["track"], parts["reg"], parts["impact"], r_grf])
            return q_n, v_n, ctrl_n, a_pos, mkp_n, z_n, f_n, r_t, d_t, parts_t

        if use_grf and use_sign:
            def _inner(
                q_in, v_in, cp_in, ap_in, mkp_in, z_in, fp_in,
                rq_in, rv_in, rxp_i, rxm_i, rvel_i, rang_i,
                bpos, brot, bjpos, ajpos, bmass, bipos,
                L, fb, jp, td, tr, jm, ql, alpha, kp0_v, eff_I, tmax, bc, lkp, lkd,
                impact_ramp_t, sign_flip_t, force_ramp_t, tgt_f, tgt_cop, tgt_conf,
            ):
                return _core(
                    q_in, v_in, cp_in, ap_in, mkp_in, z_in, fp_in,
                    rq_in, rv_in, rxp_i, rxm_i, rvel_i, rang_i,
                    bpos, brot, bjpos, ajpos, bmass, bipos,
                    L, fb, jp, td, tr, jm, ql, alpha, kp0_v, eff_I, tmax, bc, lkp, lkd,
                    impact_ramp_t, sign_flip_t, force_ramp_t, tgt_f, tgt_cop, tgt_conf,
                )
        elif use_grf:
            def _inner(
                q_in, v_in, cp_in, ap_in, mkp_in, z_in, fp_in,
                rq_in, rv_in, rxp_i, rxm_i, rvel_i, rang_i,
                bpos, brot, bjpos, ajpos, bmass, bipos,
                L, fb, jp, td, tr, jm, ql, alpha, kp0_v, eff_I, tmax, bc, lkp, lkd,
                impact_ramp_t, force_ramp_t, tgt_f, tgt_cop, tgt_conf,
            ):
                return _core(
                    q_in, v_in, cp_in, ap_in, mkp_in, z_in, fp_in,
                    rq_in, rv_in, rxp_i, rxm_i, rvel_i, rang_i,
                    bpos, brot, bjpos, ajpos, bmass, bipos,
                    L, fb, jp, td, tr, jm, ql, alpha, kp0_v, eff_I, tmax, bc, lkp, lkd,
                    impact_ramp_t, None, force_ramp_t, tgt_f, tgt_cop, tgt_conf,
                )
        elif use_sign:
            def _inner(
                q_in, v_in, cp_in, ap_in, mkp_in, z_in, fp_in,
                rq_in, rv_in, rxp_i, rxm_i, rvel_i, rang_i,
                bpos, brot, bjpos, ajpos, bmass, bipos,
                L, fb, jp, td, tr, jm, ql, alpha, kp0_v, eff_I, tmax, bc, lkp, lkd,
                impact_ramp_t, sign_flip_t,
            ):
                return _core(
                    q_in, v_in, cp_in, ap_in, mkp_in, z_in, fp_in,
                    rq_in, rv_in, rxp_i, rxm_i, rvel_i, rang_i,
                    bpos, brot, bjpos, ajpos, bmass, bipos,
                    L, fb, jp, td, tr, jm, ql, alpha, kp0_v, eff_I, tmax, bc, lkp, lkd,
                    impact_ramp_t, sign_flip_t,
                )
        else:
            def _inner(
                q_in, v_in, cp_in, ap_in, mkp_in, z_in, fp_in,
                rq_in, rv_in, rxp_i, rxm_i, rvel_i, rang_i,
                bpos, brot, bjpos, ajpos, bmass, bipos,
                L, fb, jp, td, tr, jm, ql, alpha, kp0_v, eff_I, tmax, bc, lkp, lkd,
                impact_ramp_t,
            ):
                return _core(
                    q_in, v_in, cp_in, ap_in, mkp_in, z_in, fp_in,
                    rq_in, rv_in, rxp_i, rxm_i, rvel_i, rang_i,
                    bpos, brot, bjpos, ajpos, bmass, bipos,
                    L, fb, jp, td, tr, jm, ql, alpha, kp0_v, eff_I, tmax, bc, lkp, lkd,
                    impact_ramp_t,
                )

        if not use_ckpt:
            return _inner

        def _ckpt_step(*args):
            return grad_ckpt(_inner, *args, use_reentrant=False)

        return _ckpt_step

    def wm_update(self) -> dict:
        """One gradient step of the world model(s) across ALL rigs simultaneously (no oscillating bodies)."""
        self.opt_wm.zero_grad(set_to_none=True)
        total_loss = 0.0
        st_acc, seg_acc, f_acc, cons_acc = 0.0, 0.0, 0.0, 0.0
        K = self.cfg.wm_k

        for rig, rw in zip(self.rigs, self._rig_weights):
            sp = rig.spec
            vb = rig.variants
            b = max(4, int(round(self.cfg.wm_batch * rw)))
            w = rig.replay.sample_windows(b, K, self.gen)
            vid = w["variant"]
            bi = vb.base_body[vid]
            bpos, brot, bjpos = vb.body_pos_k[bi], vb.body_rot_k[bi], vb.fk_b_jpos_k[bi]
            bmass, bipos = vb.body_mass[vid], vb.body_ipos[vid]
            L, fb, tmax, bc, jm = vb.leg_length[vid], vb.foot_boxes[vid], vb.sim_tau_max[vid], vb.body_cond[vid], vb.joint_mask[vid]
            q, v = w["qpos0"], w["qvel0"]
            l_st = l_seg = l_v = l_h = l_c = l_cons = torch.zeros((), device=self.dev)

            if self.wm_type == "mlp":
                with torch.no_grad():
                    xp, xm, vl, an = kintree_fk(sp, q, v, body_pos=bpos, body_rot=brot, fk_b_jpos=bjpos)
                    bp_e = bpos[:, None].expand(b, K, -1, -1).reshape(b * K, *bpos.shape[1:])
                    br_e = brot[:, None].expand(b, K, -1, -1, -1).reshape(b * K, *brot.shape[1:])
                    jp_e = bjpos[:, None].expand(b, K, -1, -1).reshape(b * K, *bjpos.shape[1:])
                    seg_t_all = kintree_fk(
                        sp, w["qpos1"].reshape(b * K, sp.nq), body_pos=bp_e, body_rot=br_e, fk_b_jpos=jp_e
                    )[0][:, sp.phys_body_idx].reshape(b, K, -1, 3)
                step_fn = self._wm_step_fns[rig.name]
                # Match step-0 leaf requires_grad with steps 1..K-1 so Dynamo compiles 1 graph per rig (not 2)
                if self.cfg.compile and self.dev.type == "cuda":
                    q = q.detach().requires_grad_(True)
                    v = v.detach().requires_grad_(True)
                    xp = xp.detach().requires_grad_(True)
                    xm = xm.detach().requires_grad_(True)
                    vl = vl.detach().requires_grad_(True)
                    an = an.detach().requires_grad_(True)
                for j in range(K):
                    cp = w["ctrl_prev0"] if j == 0 else w["ctrl"][:, j - 1]
                    kp0, kd0 = self._variant_gains(vb, vid, w["imp_mkp0"][:, j], w["imp_z0"][:, j])
                    kp1, kd1 = self._variant_gains(vb, vid, w["imp_mkp1"][:, j], w["imp_z1"][:, j])
                    imp0 = torch.stack([w["imp_mkp0"][:, j], w["imp_z0"][:, j]], -1)
                    imp1 = torch.stack([w["imp_mkp1"][:, j], w["imp_z1"][:, j]], -1)
                    if self._use_wm_cons:
                        q, v, xp, xm, vl, an, s_l, sg_l, fv_l, fh_l, fc_l, cs_l = step_fn(
                            q, v, xp, xm, vl, an, seg_t_all[:, j], w["ctrl"][:, j], cp,
                            w["qpos1"][:, j], w["qvel1"][:, j], w["force"][:, j],
                            kp0, kd0, kp1, kd1, imp0, imp1,
                            bpos, brot, bjpos, bmass, bipos, L, fb, tmax, bc, jm, w["crash"][:, j],
                        )
                        l_cons = l_cons + cs_l
                    else:
                        q, v, xp, vl, s_l, sg_l, fv_l, fh_l, fc_l = step_fn(
                            q, v, xp, vl, seg_t_all[:, j], w["ctrl"][:, j], cp,
                            w["qpos1"][:, j], w["qvel1"][:, j], w["force"][:, j],
                            kp0, kd0, kp1, kd1, imp0, imp1,
                            bpos, brot, bjpos, L, fb, tmax, bc, jm,
                        )
                    l_st, l_seg, l_v, l_h, l_c = l_st + s_l, l_seg + sg_l, l_v + fv_l, l_h + fh_l, l_c + fc_l
            else:
                wm_m = self._wm_for(sp)
                for j in range(K):
                    cp = w["ctrl_prev0"] if j == 0 else w["ctrl"][:, j - 1]
                    kp1, kd1 = self._variant_gains(vb, vid, w["imp_mkp1"][:, j], w["imp_z1"][:, j])
                    imp1 = torch.stack([w["imp_mkp1"][:, j], w["imp_z1"][:, j]], -1)
                    q, v, s_l, sg_l, fv_l, fh_l, fc_l = wm_m.step_loss(
                        sp, q, v, w["ctrl"][:, j], cp, w["qpos1"][:, j], w["qvel1"][:, j], w["force"][:, j],
                        kp=kp1, kd=kd1, imp_state=imp1,
                    )
                    l_st, l_seg, l_v, l_h, l_c = l_st + s_l, l_seg + sg_l, l_v + fv_l, l_h + fh_l, l_c + fc_l

            step_loss_raw = (l_st + 100.0 * l_seg + 10.0 * l_v + 10.0 * l_h + 2.0 * l_c) / K
            if self._use_wm_cons:
                step_loss_raw = step_loss_raw + self.cfg.wm_consistency * l_cons / K
            # Independent per-topology MLP WMs get unscaled loss & separate grad clipping so a transient
            # spike on one rig never attenuates the other rig's WM update.
            loss_bwd = step_loss_raw if (self.wm_type == "mlp" and len(self.wms) == len(self.rigs)) else (rw * step_loss_raw)
            loss_bwd.backward()
            total_loss += float(step_loss_raw.detach()) * rw
            st_acc += float((l_st / K).detach()) * rw
            seg_acc += float((l_seg / K).detach()) * rw
            f_acc += float(((l_v + l_h + 0.2 * l_c) / K).detach()) * rw
            if self._use_wm_cons:
                cons_acc += float((l_cons / K).detach()) * rw

        if self.wm_type == "mlp":
            for wm_m in self.wms.values():
                torch.nn.utils.clip_grad_norm_(wm_m.parameters(), self.cfg.grad_clip_wm)
        else:
            torch.nn.utils.clip_grad_norm_(self.wm.parameters(), self.cfg.grad_clip_wm)
        self.opt_wm.step()
        out = {
            "wm_loss": round(total_loss, 4),
            "wm_state": round(st_acc, 4),
            "wm_seg": round(seg_acc, 6),
            "wm_force": round(f_acc, 5),
        }
        if self._use_wm_cons:
            out["wm_consistency"] = round(cons_acc, 5)
        return out

    def imagine_update(self, horizon: int, impact_ramp: float, force_ramp: float = 0.0) -> dict:
        """H-step differentiable imagination -> MuonAdam policy step + 20-step minibatch Critic TD(lambda)."""
        self.opt_pi.zero_grad(set_to_none=True)
        for p in self.wm.parameters():
            p.requires_grad_(False)
        for p in self.critic.parameters():
            p.requires_grad_(False)

        J_tot = 0.0
        parts_tot = np.zeros(4, dtype=np.float64)
        v_batches = []
        rig_grads: dict[str, float] = {}
        pi_params = [p for p in self.policy.parameters() if p.requires_grad]
        multi_rig = len(self.rigs) > 1
        grad_acc: list[torch.Tensor | None] | None = None
        imp_ramp_t = torch.tensor(float(impact_ramp), device=self.dev, dtype=torch.float32)
        force_ramp_t = torch.tensor(float(force_ramp), device=self.dev, dtype=torch.float32)

        try:
            for r_i, (rig, rw) in enumerate(zip(self.rigs, self._rig_weights)):
                sp = rig.spec
                vb = rig.variants
                use_grf = bool(self.cfg.force_supervision and rig.ftargets is not None)
                b = max(4, int(round(self.cfg.imag_batch * rw)))
                st = rig.replay.sample_starts(b, self.gen)
                q, v = st["qpos"], st["qvel"]
                cp, ap_prev = st["ctrl_prev"], st["a_pos_prev"]
                mkp, z = st["imp_mkp"], st["imp_z"]
                f_prev = st["force_prev"]
                f0 = st["frame"]
                vid = st["variant"]
                bi = vb.base_body[vid]
                end = rig.bank.clip_end[f0]

                bpos, brot, bjpos = vb.body_pos_k[bi], vb.body_rot_k[bi], vb.fk_b_jpos_k[bi]
                ajpos = vb.act_jnt_pos_k[bi]
                bmass, bipos = vb.body_mass[vid], vb.body_ipos[vid]
                L, fb = vb.leg_length[vid], vb.foot_boxes[vid]
                jp, td, tr = vb.phys_tokens[vid], vb.tree_dist[vid], vb.tree_rel[vid]
                jm, ql, alpha = vb.joint_mask[vid], vb.q_lock[vid], vb.alpha[vid]
                kp0_v, eff_I, tmax, bc = vb.kp0[vid], vb.eff_inertia[vid], vb.sim_tau_max[vid], vb.body_cond[vid]
                lkp, lkd = vb.lock_kp[vid], vb.lock_kd[vid]

                # Precompute all H+1 future reference windows, ref FK, and optional GRF targets once
                with torch.no_grad():
                    frames_h = [torch.minimum(f0 + k, end) for k in range(horizon + 1)]
                    rqs, rvs = [], []
                    for fh in frames_h:
                        rq_i, rv_i = rig.bank.window(fh, self.cfg.k_goal, body_idx=bi)
                        if vb.has_locks:
                            rq_i, rv_i = _pin_locked_ref(sp, rq_i, rv_i, jm, ql)
                        rqs.append(rq_i)
                        rvs.append(rv_i)
                    rq0_all = torch.stack([x[:, 0] for x in rqs[:horizon]], 0).reshape(horizon * b, sp.nq)
                    rv0_all = torch.stack([x[:, 0] for x in rvs[:horizon]], 0).reshape(horizon * b, sp.nv)
                    bp_h = bpos[None].expand(horizon, b, -1, -1).reshape(horizon * b, *bpos.shape[1:])
                    br_h = brot[None].expand(horizon, b, -1, -1, -1).reshape(horizon * b, *brot.shape[1:])
                    jp_h = bjpos[None].expand(horizon, b, -1, -1).reshape(horizon * b, *bjpos.shape[1:])
                    rxp_a, rxm_a, rvel_a, rang_a = kintree_fk(sp, rq0_all, rv0_all, body_pos=bp_h, body_rot=br_h, fk_b_jpos=jp_h)
                    rxp_h = rxp_a.reshape(horizon, b, sp.nbody, 3)
                    rxm_h = rxm_a.reshape(horizon, b, sp.nbody, 3, 3)
                    rvel_h = rvel_a.reshape(horizon, b, sp.nbody, 3)
                    rang_h = rang_a.reshape(horizon, b, sp.nbody, 3)
                    if use_grf:
                        ft_h = [rig.ftargets.at(bi, frames_h[k]) for k in range(horizon)]

                surv = torch.ones(b, device=self.dev)
                J = torch.zeros(b, device=self.dev)
                parts_acc = torch.zeros(4, device=self.dev)
                mask_acc = torch.zeros((), device=self.dev)
                rews_det, ds_det, saved_v = [], [], []
                step_fn = self._imag_step_fns[rig.name]
                # Match step-0 leaf requires_grad with steps 1..H-1 so Dynamo compiles 1 graph per rig (not 2)
                if self.cfg.compile and self.dev.type == "cuda" and self.wm_type == "mlp":
                    q = q.detach().requires_grad_(True)
                    v = v.detach().requires_grad_(True)
                    cp = cp.detach().requires_grad_(True)
                    ap_prev = ap_prev.detach().requires_grad_(True)
                    mkp = mkp.detach().requires_grad_(True)
                    z = z.detach().requires_grad_(True)
                    f_prev = f_prev.detach().requires_grad_(True)
                # Sample one constant +-1 hinge sign flip per imagined rollout (policy boundary ONLY!)
                sf_roll = self._sample_sign_flip(b, sp.n_act) if self.cfg.hinge_sign_aug else None

                for k in range(horizon):
                    rq, rv = rqs[k], rvs[k]
                    saved_v.append((q.detach(), v.detach(), rq, rv, mkp.detach(), z.detach()))
                    if self.wm_type == "mlp":
                        extra_sign = (sf_roll,) if sf_roll is not None else ()
                        extra_grf = (force_ramp_t, *ft_h[k]) if use_grf else ()
                        q, v, cp, ap_prev, mkp, z, f_prev, r_t, d_t, parts_t = step_fn(
                            q, v, cp, ap_prev, mkp, z, f_prev,
                            rq, rv, rxp_h[k], rxm_h[k], rvel_h[k], rang_h[k],
                            bpos, brot, bjpos, ajpos, bmass, bipos,
                            L, fb, jp, td, tr, jm, ql, alpha, kp0_v, eff_I, tmax, bc, lkp, lkd,
                            imp_ramp_t, *extra_sign, *extra_grf,
                        )
                    else:
                        # Transformer WM fallback
                        xpos_in, xmat_in, vel_in, ang_in = kintree_fk(sp, q, v, body_pos=bpos, body_rot=brot, fk_b_jpos=bjpos)
                        imp0 = torch.stack([mkp, z], -1)
                        a_pos, a_imp, raw_imp = self.policy.act_for_spec(
                            sp, q, v, rq, rv, imp_state=imp0, xpos=xpos_in, vel=vel_in,
                            leg_length=L, foot_boxes=fb, joint_phys=jp, tree_dist=td, tree_rel=tr, joint_mask=jm,
                            sign_flip=sf_roll,
                        )
                        if a_imp is not None:
                            tm, tz = universal_imp_target(a_imp, sp)
                            mkp = torch.where(jm, mkp + self.imp_alpha * (tm - mkp), torch.zeros_like(mkp))
                            z = torch.where(jm, z + self.imp_alpha * (tz - z), torch.zeros_like(z))
                        kp1, kd1 = self._variant_gains(vb, vid, mkp, z)
                        ctrl_n = rq[:, 0, sp.act_qpos_idx] + alpha * a_pos
                        if self.cfg.gravity_feedforward:
                            ctrl_n = ctrl_n + kt_limb_gravity_offset(
                                sp, xpos_in, xmat_in, kp=kp1, body_mass=bmass, body_ipos=bipos,
                                act_jnt_pos=ajpos, joint_mask=jm,
                            )
                        ctrl_n = torch.where(jm, ctrl_n, ql)
                        ap_old, f_old = ap_prev, f_prev
                        q, v, f_prev = self._wm_for(sp).predict(
                            sp, q, v, ctrl_n, cp, kp=kp1, kd=kd1, imp_state=torch.stack([mkp, z], -1),
                            xpos=xpos_in, vel=vel_in,
                        )
                        cp, ap_prev = ctrl_n, a_pos
                        cur_fk = kintree_fk(sp, q, v, body_pos=bpos, body_rot=brot, fk_b_jpos=bjpos)
                        foot_vz_in = torch.stack([vel_in[:, sp.foot_l, 2], vel_in[:, sp.foot_r, 2]], 1)
                        r_t, parts = kt_reward(
                            self.rcfg, sp, q, v, rq[:, 0], rv[:, 0], a_pos, ap_old, f_prev, f_old,
                            impact_ramp=impact_ramp, log_mkp=mkp, log_z=z, raw_imp=raw_imp,
                            cur_fk=cur_fk, ref_fk=(rxp_h[k], rxm_h[k], rvel_h[k], rang_h[k]),
                            leg_length=L, joint_mask=jm, foot_vz=foot_vz_in,
                        )
                        if use_grf:
                            _, xm_n, vl_n, an_n = cur_fk
                            v_com0 = kt_com_velocity(sp, xmat_in, vel_in, ang_in, bmass, bipos)
                            v_com1 = kt_com_velocity(sp, xm_n, vl_n, an_n, bmass, bipos)
                            total_h = grf_mod.to_heading(grf_mod.analytic_total(v_com0, v_com1), q[:, 3:7])
                            split = grf_mod.split_total(f_prev, total_h, load_weighted_horiz=bool(self.cfg.grf_load_weighted_horiz))
                            tgt_f, tgt_cop, tgt_conf = ft_h[k]
                            terms = grf_mod.force_terms(self.fcfg, split, grf_mod.head_cop(f_prev), tgt_f, tgt_cop, tgt_conf)
                            w_v, w_h, w_c = grf_mod.weighted(self.fcfg, terms)
                            r_grf = -force_ramp_t * (w_v + w_h + w_c)
                            r_t = r_t + DT * r_grf
                        else:
                            r_grf = torch.zeros_like(r_t)
                        parts_t = torch.stack([parts["track"], parts["reg"], parts["impact"], r_grf])
                        d_t = kt_soft_termination(sp, q, rq[:, 0], z_frac=self.cfg.term_z_frac, tilt=self.cfg.term_tilt, leg_length=L)

                    # Clip-end termination masking
                    mask = (f0 + k + 1 <= end).float()
                    J = J + (self.cfg.gamma ** k) * surv * r_t * mask
                    parts_acc = parts_acc + (parts_t.detach() * mask[None]).sum(1)
                    mask_acc = mask_acc + mask.sum()
                    rews_det.append((r_t * mask).detach())
                    ds_det.append(torch.maximum(d_t, 1.0 - mask).detach())
                    surv = surv * (1.0 - d_t) * mask

                # Terminal value bootstrap (clamped to [-r_max, r_max])
                rq_H, rv_H = rqs[horizon], rvs[horizon]
                saved_v.append((q.detach(), v.detach(), rq_H, rv_H, mkp.detach(), z.detach()))
                xp_H, _, vl_H, _ = kintree_fk(sp, q, v, body_pos=bpos, body_rot=brot, fk_b_jpos=bjpos)
                rf_H = kt_root_features(sp, q, v, leg_length=L, foot_boxes=fb)
                jf_H = kt_joint_features(sp, q, v, xpos=xp_H, vel=vl_H, imp_state=torch.stack([mkp, z], -1), leg_length=L)
                rg_H, jg_H = kt_goal_tokens(sp, q, rq_H, rv_H, leg_length=L)
                cr = self._critic_for(sp)
                if self.wm_type == "mlp":
                    v_H = cr(sp, rf_H, rg_H, jf_H, jg_H, body_cond=bc, joint_mask=jm).clamp(-self.r_max, self.r_max)
                else:
                    v_H = cr(rf_H, rg_H, jp, jf_H, jg_H, td, tr, joint_mask=jm).clamp(-self.r_max, self.r_max)

                J = J + (self.cfg.gamma ** horizon) * surv * v_H
                loss_pi = -rw * J.mean()
                if multi_rig:
                    self.opt_pi.zero_grad(set_to_none=True)
                loss_pi.backward()
                with torch.no_grad():
                    g_sq = sum(float(p.grad.detach().float().pow(2).sum()) for p in pi_params if p.grad is not None)
                    rg_val = math.sqrt(g_sq)
                    rig_grads[rig.name] = round(rg_val, 3) if math.isfinite(rg_val) else -1.0
                    if multi_rig:
                        if grad_acc is None:
                            grad_acc = [None if p.grad is None else p.grad.detach().clone() for p in pi_params]
                        else:
                            for idx_p, p in enumerate(pi_params):
                                if p.grad is not None:
                                    if grad_acc[idx_p] is None:
                                        grad_acc[idx_p] = p.grad.detach().clone()
                                    else:
                                        grad_acc[idx_p].add_(p.grad.detach())
                J_tot += float(J.detach().mean()) * rw
                parts_tot += (parts_acc / mask_acc.clamp_min(1.0)).cpu().numpy() * rw
                v_batches.append((rig, rw, vid, saved_v, rews_det, ds_det))
            if multi_rig and grad_acc is not None:
                for p, g in zip(pi_params, grad_acc):
                    p.grad = g
        finally:
            for p in self.wm.parameters():
                p.requires_grad_(True)
            for p in self.critic.parameters():
                p.requires_grad_(True)

        # Policy gradient hygiene + BPTT spike guard: Muon normalizes directions via Newton-Schulz,
        # so an extreme single-rollout BPTT spike (> grad_spike_skip) must be skipped rather than normalized.
        pi_grad = float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip_pi))
        skip_step = (not math.isfinite(pi_grad)) or (self.cfg.grad_spike_skip > 0 and pi_grad > self.cfg.grad_spike_skip)
        self._pi_skip_hist.append(1 if skip_step else 0)
        pi_skip_rate_100 = sum(self._pi_skip_hist) / max(len(self._pi_skip_hist), 1)
        if skip_step:
            self.opt_pi.zero_grad(set_to_none=True)
            self._pi_skipped += 1
            self._consec_pi_skips += 1
            if self.cfg.grad_spike_rollback > 0 and self._consec_pi_skips >= int(self.cfg.grad_spike_rollback):
                # Snap policy out of any BPTT cliff basin instead of freezing forever on repeated skips.
                use_safe = (self._safe_policy_sd is not None) and ((self.it - self._last_rollback_it) <= 50)
                if use_safe:
                    self.policy.load_state_dict(self._safe_policy_sd)
                    self.policy_ema.load_state_dict(self._safe_policy_sd)
                    src_name = "safe_snapshot"
                else:
                    self.policy.load_state_dict(self.policy_ema.state_dict())
                    src_name = "policy_ema"
                self.opt_pi.reset_state()
                self._consec_pi_skips = 0
                self._pi_rollbacks += 1
                self._last_rollback_it = self.it
                self._rollback_warmup_left = int(self.cfg.rollback_warmup_iters)
                print(
                    f"ROLLBACK it {self.it}: restored policy <- {src_name} and reset opt_pi momentum "
                    f"(rollback #{self._pi_rollbacks}, total skipped={self._pi_skipped}, g={pi_grad:.1f})",
                    flush=True,
                )
        else:
            self._consec_pi_skips = 0
            if self.cfg.grad_clamp_pi > 0:
                c_lim = float(self.cfg.grad_clamp_pi)
                for p in self.policy.parameters():
                    if p.grad is not None:
                        p.grad.clamp_(-c_lim, c_lim)
            self.opt_pi.step()
            self._update_ema()
            if self._rollback_warmup_left > 0:
                self._rollback_warmup_left -= 1
            if self.it > 0 and self.it % 50 == 0 and pi_skip_rate_100 == 0.0:
                self._safe_policy_sd = {k: v.detach().clone() for k, v in self.policy_ema.state_dict().items()}

        # Critic TD(lambda) update: 5 epochs x 4 minibatches = 20 steps/iter (fixes B5!)
        v_loss_tot = 0.0
        for rig, rw, vid, saved_v, rews, ds in v_batches:
            sp = rig.spec
            vb = rig.variants
            H = len(rews)
            b = rews[0].shape[0]
            bi = vb.base_body[vid]
            bpos, brot, bjpos = vb.body_pos_k[bi], vb.body_rot_k[bi], vb.fk_b_jpos_k[bi]
            L, fb, bc, jm = vb.leg_length[vid], vb.foot_boxes[vid], vb.body_cond[vid], vb.joint_mask[vid]
            cr = self._critic_for(sp)

            with torch.no_grad():
                q_all = torch.cat([s[0] for s in saved_v], 0)
                v_all = torch.cat([s[1] for s in saved_v], 0)
                rq_all = torch.cat([s[2] for s in saved_v], 0)
                rv_all = torch.cat([s[3] for s in saved_v], 0)
                imp_all = torch.cat([torch.stack([s[4], s[5]], -1) for s in saved_v], 0)
                rep = H + 1
                bp_a = bpos[None].expand(rep, b, -1, -1).reshape(rep * b, *bpos.shape[1:])
                br_a = brot[None].expand(rep, b, -1, -1, -1).reshape(rep * b, *brot.shape[1:])
                jp_a = bjpos[None].expand(rep, b, -1, -1).reshape(rep * b, *bjpos.shape[1:])
                L_a = L[None].expand(rep, b).reshape(rep * b)
                fb_a = fb[None].expand(rep, b, -1).reshape(rep * b, -1)
                bc_a = bc[None].expand(rep, b, -1).reshape(rep * b, -1)
                jm_a = jm[None].expand(rep, b, -1).reshape(rep * b, -1)
                xp_a, _, vl_a, _ = kintree_fk(sp, q_all, v_all, body_pos=bp_a, body_rot=br_a, fk_b_jpos=jp_a)
                rf_a = kt_root_features(sp, q_all, v_all, leg_length=L_a, foot_boxes=fb_a)
                jf_a = kt_joint_features(sp, q_all, v_all, xpos=xp_a, vel=vl_a, imp_state=imp_all, leg_length=L_a)
                rg_a, jg_a = kt_goal_tokens(sp, q_all, rq_all, rv_all, leg_length=L_a)

                if self.wm_type == "mlp":
                    x_std_all, x_raw_all = cr.pack_split(sp, rf_a, rg_a, jf_a, jg_a, body_cond=bc_a, joint_mask=jm_a)
                    V_all = cr.forward_packed(x_std_all, x_raw_all).reshape(H + 1, b)
                else:
                    jp_t = vb.phys_tokens[vid][None].expand(rep, b, -1, -1).reshape(rep * b, sp.n_act, -1)
                    td_t = vb.tree_dist[vid][None].expand(rep, b, -1, -1).reshape(rep * b, 1 + sp.n_act, 1 + sp.n_act)
                    tr_t = vb.tree_rel[vid][None].expand(rep, b, -1, -1).reshape(rep * b, 1 + sp.n_act, 1 + sp.n_act)
                    V_all = cr(rf_a, rg_a, jp_t, jf_a, jg_a, td_t, tr_t, joint_mask=jm_a).reshape(H + 1, b)

                ret = V_all[H].clamp(-self.r_max, self.r_max)
                targets = [None] * H
                for t in range(H - 1, -1, -1):
                    ret = rews[t] + self.cfg.gamma * (1.0 - ds[t]) * (
                        (1.0 - self.cfg.lam) * V_all[t + 1].clamp(-self.r_max, self.r_max) + self.cfg.lam * ret
                    )
                    targets[t] = ret
                Y = torch.stack(targets, 0).clamp(-self.r_max, self.r_max).flatten()

            N = H * b
            if self.wm_type == "mlp":
                X_std, X_raw = x_std_all[:N], x_raw_all[:N]
                lv_last = 0.0
                for _ in range(self.cfg.critic_epochs):
                    perm = torch.randperm(N, device=self.dev, generator=self.gen)
                    for mb in perm.chunk(self.cfg.critic_minibatches):
                        loss_v = (cr.forward_packed(X_std[mb], X_raw[mb]) - Y[mb]).pow(2).mean()
                        self.opt_v.zero_grad(set_to_none=True)
                        loss_v.backward()
                        torch.nn.utils.clip_grad_norm_(cr.parameters(), self.cfg.grad_clip_v)
                        self.opt_v.step()
                        lv_last = float(loss_v.detach())
                v_loss_tot += rw * lv_last
            else:
                self.opt_v.zero_grad(set_to_none=True)
                v_pred = cr(rf_a[:N], rg_a[:N], jp_t[:N], jf_a[:N], jg_a[:N], td_t[:N], tr_t[:N], joint_mask=jm_a[:N])
                loss_v = rw * (v_pred - Y).pow(2).mean()
                loss_v.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip_v)
                self.opt_v.step()
                v_loss_tot += float(loss_v.detach())

        out = {
            "J": round(J_tot, 4),
            "pi_grad": round(pi_grad, 3) if math.isfinite(pi_grad) else -1.0,
            "pi_grad_by_rig": rig_grads,
            "pi_skipped": int(self._pi_skipped),
            "pi_rollbacks": int(self._pi_rollbacks),
            "pi_skip_rate_100": round(pi_skip_rate_100, 4),
            "v_loss": round(v_loss_tot, 4),
            "imag_track": round(float(parts_tot[0]), 4),
            "imag_reg": round(float(parts_tot[1]), 4),
            "imag_impact": round(float(parts_tot[2]), 4),
            "imag_grf": round(float(parts_tot[3]), 4),
        }
        return out

    @torch.no_grad()
    def _policy_spectral(self) -> dict:
        sv = lambda w: float(torch.linalg.matrix_norm(w.float(), ord=2))  # noqa: E731
        max_lin = max(sv(m.weight) for m in self.policy_ema.hidden_linears())
        out = {"max_linear": round(max_lin, 3), "pos_head": round(sv(self.policy_ema.pos_head.weight), 3)}
        if self.policy_ema.imp_net is not None:
            out["imp_net"] = round(max(sv(m.weight) for m in self.policy_ema.imp_net if isinstance(m, torch.nn.Linear)), 3)
        return out

    def save(self, path: Path) -> None:
        torch.save({
            "version": 2,
            "iteration": self.it,
            "gravity_feedforward": bool(self.cfg.gravity_feedforward),
            "trained_rigs": [r.name for r in self.rigs],
            "kintree_arch": {
                "k_goal": self.cfg.k_goal, "d": self.cfg.d_pi, "heads": self.cfg.heads_pi,
                "ffn": self.cfg.ffn_pi, "n_layers": self.cfg.layers_pi, "impedance": self.cfg.impedance,
                "policy_version": int(self.policy.policy_version),
            },
            "policy": self.policy_ema.state_dict(),
            "wm": self.wm.state_dict(),
            "critic": self.critic.state_dict(),
        }, path)

    def init_from(self, ckpt_path: Path) -> None:
        """Initialize policy, EMA policy, world model, critic, and all normalizer buffers from a checkpoint.

        Starts fresh optimizers (caller uses ``wm_only_iters`` + ``pi_warmup_iters`` for clean fine-tuning)
        and marks normalizers as already fitted so ``train()`` never overwrites checkpoint normalizers.
        """
        ck = torch.load(Path(ckpt_path).expanduser(), map_location=self.dev, weights_only=False)
        arch = ck.get("kintree_arch") or {}
        want = {
            "k_goal": self.cfg.k_goal, "d": self.cfg.d_pi, "heads": self.cfg.heads_pi,
            "ffn": self.cfg.ffn_pi, "n_layers": self.cfg.layers_pi, "impedance": self.cfg.impedance,
            "policy_version": int(self.policy.policy_version),
        }
        mismatch = {k: (arch.get(k), v) for k, v in want.items() if arch.get(k) != v}
        if mismatch:
            raise ValueError(f"--init-from architecture mismatch: {mismatch}")
        self.policy.load_state_dict(ck["policy"])
        self.policy_ema.load_state_dict(ck["policy"])
        self._policy_normalizers_fitted = True
        self._init_loaded = True
        if "wm" in ck and "critic" in ck:
            try:
                self.wm.load_state_dict(ck["wm"])
                self.critic.load_state_dict(ck["critic"])
                self._normalizers_fitted = True
            except RuntimeError:
                print(
                    "[Kin-Pi] Loaded pretrained policy weights; world models & critics will fit freshly on the active rigs.",
                    flush=True,
                )
                self._normalizers_fitted = False
        else:
            print(
                "[Kin-Pi] Loaded policy-only checkpoint; world models & critics will fit freshly during warmup.",
                flush=True,
            )
            self._normalizers_fitted = False

    def _lr_scale(self) -> float:
        """Warmup-stable-decay (WSD) schedule: constant for 80% of budget, cosine down to 3% over final 20%.

        When ``cfg.lr_schedule_by == "iters"``, progress depends solely on ``self.it / max_iters`` so
        ablation arms with different step speeds follow identical LR schedules at every iteration.
        """
        c = self.cfg
        frac_i = self.it / max(c.max_iters, 1)
        if c.lr_schedule_by == "iters":
            p = min(1.0, frac_i)
        else:
            frac_t = (time.time() - self.t0) / max(c.max_minutes * 60.0, 1.0) if self.t0 is not None else 0.0
            p = min(1.0, max(frac_t, frac_i))
        if p <= 0.80:
            return 1.0
        u = (p - 0.80) / 0.20
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * u))

    def _pi_lr_scale(self) -> float:
        """Policy LR multiplier: WSD schedule * optional initial warmup * optional post-rollback warmup."""
        sc = self._lr_scale()
        w = int(self.cfg.pi_warmup_iters)
        if w > 0 and self.it >= self.cfg.wm_only_iters:
            step = self.it - self.cfg.wm_only_iters
            if step < w:
                sc *= (0.05 + 0.95 * (step / float(w)))
        rw = int(self.cfg.rollback_warmup_iters)
        if rw > 0 and self._rollback_warmup_left > 0:
            done = rw - self._rollback_warmup_left
            sc *= (0.10 + 0.90 * (done / float(rw)))
        return sc

    def _window_summary(self, recs: list[dict], window_iters: int = 1000) -> dict:
        """Average GPU metrics over logged records within the last ``window_iters`` iterations."""
        if not recs:
            return {}
        cutoff = max(0, self.it - window_iters)
        win = [r for r in recs if r.get("it", 0) >= cutoff]
        if not win:
            win = recs[-1:]
        out: dict = {"n_logs": len(win), "it_min": win[0]["it"], "it_max": win[-1]["it"]}
        for k in ("wm_loss", "wm_seg", "wm_consistency", "J", "pi_grad", "pi_skip_rate_100", "v_loss"):
            vals = [float(r[k]) for r in win if k in r and math.isfinite(float(r[k])) and float(r[k]) >= 0.0 or (k == "J" and k in r)]
            if k == "J":
                vals = [float(r[k]) for r in win if k in r]
            if vals:
                out[k] = round(float(np.mean(vals)), 5 if k in ("wm_seg", "wm_consistency", "pi_skip_rate_100") else 3)
        rigs_out: dict = {}
        for r in self.rigs:
            r_rows = [row[r.name] for row in win if r.name in row]
            if not r_rows:
                continue
            rs: dict = {}
            for rk in ("err_cm", "err_nf_cm", "fall_rate", "fall_nf", "qd_p99"):
                rv = [float(x[rk]) for x in r_rows if rk in x]
                if rv:
                    rs[rk] = round(float(np.mean(rv)), 3)
            g_rv = [float(row["pi_grad_by_rig"][r.name]) for row in win
                    if "pi_grad_by_rig" in row and r.name in row["pi_grad_by_rig"] and row["pi_grad_by_rig"][r.name] >= 0.0]
            if g_rv:
                rs["pi_grad"] = round(float(np.mean(g_rv)), 3)
            rigs_out[r.name] = rs
        out["rigs"] = rigs_out
        return out

    def train(self) -> dict:
        c = self.cfg
        self.t0 = time.time()
        seed_steps = max(2 * c.wm_k + 8, 24)
        for _ in range(seed_steps):
            for rig in self.rigs:
                self.collect_rig(rig, use_policy=self._init_loaded)
        if not self._normalizers_fitted:
            self.fit_normalizers()
        log_f = open(self.out / "train_log.jsonl", "a")
        last_rec = {}
        logged_recs: list[dict] = []
        saved_hours = set()
        try:
            while self.it < c.max_iters and (time.time() - self.t0) < c.max_minutes * 60.0:
                sc = self._lr_scale()
                sc_pi = self._pi_lr_scale()
                for opt, lr_now in ((self.opt_wm, c.lr * sc), (self.opt_v, c.lr * sc), (self.opt_pi, c.lr_pi * sc_pi)):
                    for g in opt.param_groups:
                        g["lr"] = lr_now
                rec = {"it": self.it, "wall_s": round(time.time() - self.t0, 2), "lr_scale": round(sc, 4)}
                if c.pi_warmup_iters > 0:
                    rec["pi_lr_scale"] = round(sc_pi, 4)
                use_pi = self.it >= c.wm_only_iters
                if self.it == c.wm_only_iters and c.wm_only_iters > 0 and self.dev.type == "cuda":
                    torch.cuda.empty_cache()
                for rig in self.rigs:
                    rec[rig.name] = self.collect_rig(rig, use_policy=(use_pi or self._init_loaded))
                n_wm = c.wm_updates if not use_pi else c.wm_updates_policy
                for _ in range(n_wm):
                    rec.update(self.wm_update())
                if use_pi:
                    if c.horizon_ramp_iters > 0:
                        frac = min(1.0, (self.it - c.wm_only_iters) / c.horizon_ramp_iters)
                        H = max(4, int(round(4 + frac * (c.horizon - 4))))
                    else:
                        H = c.horizon
                    imp_ramp = (0.0 if self.it < c.impact_start else
                                min(1.0, (self.it - c.impact_start) / max(c.impact_ramp_iters, 1)))
                    force_ramp = (0.0 if (not c.force_supervision or self.it < c.force_start) else
                                  min(1.0, (self.it - c.force_start) / max(c.force_ramp_iters, 1)))
                    rec["impact_ramp"] = round(imp_ramp, 4)
                    if c.force_supervision:
                        rec["force_ramp"] = round(force_ramp, 4)
                    rec.update(self.imagine_update(H, imp_ramp, force_ramp))
                    if (len(self._pi_skip_hist) >= 20
                            and rec.get("pi_skip_rate_100", 0.0) > 0.05
                            and (self.it - self._last_skip_warn_it) >= max(c.log_every, 25)):
                        self._last_skip_warn_it = self.it
                        g_rig_s = " ".join(f"{k}={v:.1f}" for k, v in rec.get("pi_grad_by_rig", {}).items())
                        print(
                            f"WARNING it {self.it}: high policy skip rate {100*rec['pi_skip_rate_100']:.1f}% "
                            f"over last {len(self._pi_skip_hist)} steps (total skipped={rec['pi_skipped']}, "
                            f"g={rec['pi_grad']:.1f} [{g_rig_s}])",
                            flush=True,
                        )
                if self.it > 0 and c.redraw_every > 0 and self.it % c.redraw_every == 0:
                    sl = ((self.it // c.redraw_every) - 1) % max(1, int(c.redraw_slices))
                    for rig in self.rigs:
                        if rig.variants.V > 1:
                            self._assign_rig_variants(rig, reset_all=False, slice_idx=sl)
                if self.it % c.log_every == 0:
                    if self.it % (c.log_every * 8) == 0:
                        rec["policy_spectral"] = self._policy_spectral()
                    if self.dev.type == "cuda":
                        rec["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(self.dev) / (1024 * 1024), 1)
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    logged_recs.append(rec)
                    rig_str = "  ".join(
                        f"{r.name}={rec[r.name]['err_cm']:.1f}"
                        + (f"/nf{rec[r.name]['err_nf_cm']:.1f}cm" if "err_nf_cm" in rec[r.name] else "cm")
                        + f"(f{rec[r.name]['fall_rate']:.3f}"
                        + (f"/nf{rec[r.name]['fall_nf']:.3f}" if "fall_nf" in rec[r.name] else "")
                        + f",qd{rec[r.name]['qd_p99']:.1f})"
                        for r in self.rigs
                    )
                    extra_s = ""
                    if self._use_wm_cons:
                        extra_s += f"  cons {rec.get('wm_consistency',0):.4f}"
                    if c.force_supervision:
                        extra_s += f"  grf {rec.get('imag_grf',0):.3f}"
                    if rec.get("pi_skipped", 0) > 0:
                        rb_s = f"/rb{rec['pi_rollbacks']}" if rec.get("pi_rollbacks", 0) > 0 else ""
                        extra_s += f"  skip {rec['pi_skipped']}({100*rec.get('pi_skip_rate_100',0):.0f}%{rb_s})"
                    g_by = rec.get("pi_grad_by_rig") or {}
                    g_str = (f"{rec.get('pi_grad',0):.2f}[" + ",".join(f"{v:.1f}" for v in g_by.values()) + "]"
                             if len(g_by) > 1 else f"{rec.get('pi_grad',0):.2f}")
                    print(f"it {self.it:5d}  t {rec['wall_s']/60:5.1f}m  wm {rec.get('wm_loss',0):.3f}  seg {rec.get('wm_seg',0):.5f}  "
                          f"J {rec.get('J',0):.2f}  g {g_str}  vL {rec.get('v_loss',0):.3f}{extra_s}  |  {rig_str}", flush=True)
                if self.it > 0 and self.it % c.ckpt_every == 0:
                    self.save(self.out / "latest.pt")
                    self.save(self.out / f"it{self.it}.pt")
                hr = int((time.time() - self.t0) // 3600)
                if hr >= 1 and hr not in saved_hours:
                    saved_hours.add(hr)
                    self.save(self.out / f"snap_{hr}h.pt")
                last_rec = rec
                self.it += 1
        finally:
            log_f.close()
        ck = self.out / "latest.pt"
        self.save(ck)
        peak_vram = round(torch.cuda.max_memory_allocated(self.dev) / (1024 * 1024), 1) if self.dev.type == "cuda" else 0.0
        return {
            "iterations": self.it, "wall_s": round(time.time() - self.t0, 2), "checkpoint": str(ck),
            "peak_vram_mb": peak_vram, "policy_spectral": self._policy_spectral(),
            "window_1k": self._window_summary(logged_recs, window_iters=1000),
            "last": last_rec,
        }
