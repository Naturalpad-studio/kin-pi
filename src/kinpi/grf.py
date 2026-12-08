"""3D force supervision: the world model's forces against the Stage-1 estimator's **estimated GRF**.

**Estimated GRF** (GLOSSARY: never ground truth, never force labels) is written per library frame by
``scripts/label_grf.py`` (a kinematics-to-GRF estimator on the canonical clip, shipped body) in the world model's own layout
(kinpi.feet): per foot the mean force over the step starting at that frame (vertical, and horizontal in the root's heading
frame, BW) and the centre of pressure in the Foot frame (foot length / width units), plus the ensemble's confidence.

**Analytic total GRF.** M dv_com / dt + M g over one step, from the CoM velocities of its start and end states (the
segment masses of the pool body): the total ground force the step's motion needs when only the feet touch the ground.
The world model's force head keeps only the left / right split and the centres of pressure (``split_total``); its own
total is tied to the analytic one while the world model is fitted (``consistency_loss``, non-crash steps only).

**Force terms** (``force_terms``, penalties >= 0 per step):
- vertical force of each foot against its target;
- horizontal force and centre of pressure of each foot, gated: only where both the target and the imagined vertical
  force exceed GATE_BW, both gates stop-gradient (no gradient leads the policy to unload a foot to leave the penalty);
- each foot weighted by the estimator's confidence (down where the ensemble disagrees).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco as mj
import numpy as np
import torch

from kinpi.feet import COP, heading_rot
from kinpi.kinematics import Kinematics, mv3

G = 9.81
DT = 1.0 / 30
GATE_BW = 0.1
CONF_SD_BW = 0.1  # confidence 1 / (1 + (sd / CONF_SD_BW)^2) of the ensemble's spread on a foot's vertical force


class CenterOfMass:
    """Whole-body centre-of-mass velocity of pool bodies (nominal segment masses)."""

    def __init__(self, models: list[mj.MjModel], device="cpu"):
        t = lambda x: torch.tensor(np.stack(x), dtype=torch.float32, device=device)  # noqa: E731
        self.mass = t([m.body_mass for m in models])  # [K, nbody]
        self.ipos = t([m.body_ipos for m in models])  # [K, nbody, 3]
        self.total = self.mass.sum(1)  # [K]

    def velocity(self, kin: Kinematics, body: torch.Tensor) -> torch.Tensor:
        """[n, 3] world velocity of the CoM: sum m (v + w x R c) / M."""
        m, c = self.mass[body], mv3(kin.xmat, self.ipos[body])
        v = kin.vel + torch.cross(kin.angvel, c, dim=-1)
        return (m[..., None] * v).sum(1) / self.total[body, None]


def analytic_total(v_com0: torch.Tensor, v_com1: torch.Tensor) -> torch.Tensor:
    """[n, 3] world total ground force (BW) a step from CoM velocity v_com0 to v_com1 needs: (dv / dt + g e_z) / g."""
    out = (v_com1 - v_com0) / (DT * G)
    return torch.cat([out[:, :2], out[:, 2:] + 1.0], 1)


def to_heading(total_world: torch.Tensor, root_wxyz: torch.Tensor) -> torch.Tensor:
    """World vector [n, 3] -> the root's heading frame (forward, left, up), as the world model's horizontal forces."""
    h = torch.einsum("nij,nj->ni", heading_rot(root_wxyz), total_world[:, :2])
    return torch.cat([h, total_world[:, 2:]], 1)


def head_feet(force: torch.Tensor) -> torch.Tensor:
    """[n, 2, 3] per foot (left, right) mean force (forward, left, up; heading frame, BW) from the kinpi.feet layout."""
    return torch.stack([torch.stack([force[:, 4], force[:, 5], force[:, 0]], 1),
                        torch.stack([force[:, 6], force[:, 7], force[:, 1]], 1)], 1)


def split_total(force: torch.Tensor, total_h: torch.Tensor, load_weighted_horiz: bool = False) -> torch.Tensor:
    """[n, 2, 3] per-foot forces whose sum is the analytic total ``total_h`` [n, 3] (heading frame, BW), split as the
    head splits its own: vertical in proportion to the head's vertical forces (equally when it predicts none),
    horizontal as the head's plus the difference to the total weighted by vertical load share ``s`` (when
    ``load_weighted_horiz`` is True, so single-leg stance sends 100 % of the horizontal residual to the stance foot)
    or equally (0.5 each, legacy)."""
    f = head_feet(force)
    fz = f[..., 2].clamp(min=0)
    s = torch.where(fz.sum(1, keepdim=True) > 1e-3, fz / fz.sum(1, keepdim=True).clamp(min=1e-3), torch.full_like(fz, 0.5))
    vert = s * total_h[:, None, 2]
    w = s[..., None] if load_weighted_horiz else 0.5
    horiz = f[..., :2] + w * (total_h[:, None, :2] - f[..., :2].sum(1, keepdim=True))
    return torch.cat([horiz, vert[..., None]], -1)


def consistency_loss(force: torch.Tensor, total_h: torch.Tensor, mask: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Huber (units of 0.1 BW) of the head's left + right mean force against the analytic total (heading frame), over
    ``mask`` (non-crash steps: only the feet touch the ground)."""
    e = (head_feet(force).sum(1) - total_h) * 10
    h = torch.nn.functional.smooth_l1_loss(e, torch.zeros_like(e), beta=beta, reduction="none").sum(1) * 2 * beta / 100
    m = mask.float()
    return (h * m).sum() / m.sum().clamp(min=1)


@dataclass
class ForceConfig:
    w_vertical: float = 1.0
    w_horizontal: float = 1.0
    w_cop: float = 0.5
    huber_bw: float = 0.1  # quadratic below this error (BW, or foot units for the CoP)
    gate_bw: float = GATE_BW


def _huber(e: torch.Tensor, beta: float) -> torch.Tensor:
    a = e.abs()
    return torch.where(a < beta, 0.5 * a * a / beta, a - 0.5 * beta)


def force_terms(cfg: ForceConfig, feet: torch.Tensor, cop: torch.Tensor, tgt: torch.Tensor, tgt_cop: torch.Tensor,
                conf: torch.Tensor) -> dict:
    """Penalties [n] >= 0. feet [n, 2, 3] imagined per-foot force (forward, left, up; BW), cop [n, 2, 2] imagined CoP
    (foot units), tgt / tgt_cop the estimated GRF in the same layout, conf [n, 2] its confidence."""
    with torch.no_grad():
        gate = ((tgt[..., 2] > cfg.gate_bw) & (feet[..., 2] > cfg.gate_bw)).float() * conf
    vertical = (conf * _huber(feet[..., 2] - tgt[..., 2], cfg.huber_bw)).sum(1)
    horizontal = (gate * _huber(feet[..., :2] - tgt[..., :2], cfg.huber_bw).sum(-1)).sum(1)
    cop_e = (gate * _huber(cop - tgt_cop, cfg.huber_bw).sum(-1)).sum(1)
    return {"grf_vertical": vertical, "grf_horizontal": horizontal, "grf_cop": cop_e}


def weighted(cfg: ForceConfig, terms: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The weighted vertical, horizontal and CoP penalties [n]."""
    return cfg.w_vertical * terms["grf_vertical"], cfg.w_horizontal * terms["grf_horizontal"], cfg.w_cop * terms["grf_cop"]


def penalty(cfg: ForceConfig, terms: dict) -> torch.Tensor:
    return sum(weighted(cfg, terms))


def head_cop(force: torch.Tensor) -> torch.Tensor:
    """[n, 2, 2] the world model's centres of pressure (foot frame, foot units)."""
    return force[:, COP].reshape(-1, 2, 2)


class ForceTargets:
    """Estimated GRF of every library frame (``grf_est.npz`` beside clips.npz), for the canonical (shipped) body, placed
    on pool bodies by their root scale k: a reference scaled by k moves with k times the accelerations, so each foot's
    force is k F - (k - 1) s e_z (s: its share of the body's weight at that frame); the CoP (foot units) is unchanged."""

    def __init__(self, path, clip_sha256: str, k: torch.Tensor, device, store: str = "gpu", rows=None):
        """rows: the library frame of each bank frame (a bank holding a subset of the clips), None: all, in order."""
        from kinpi.refs import host_resident

        z = np.load(path)
        if str(z["clips_sha256"]) != clip_sha256:
            raise ValueError(f"{path} was labelled on another clips.npz ({str(z['clips_sha256'])[:12]})")
        self.k, self._host = k, []

        def put(x):
            x = np.asarray(x)
            x = torch.tensor(x if rows is None else x[rows], dtype=torch.float32)
            if store == "pinned" and torch.device(device).type == "cuda":
                v, h = host_resident(x, torch.device(device))
                self._host.append(h)
                return v
            return x.to(device)

        self.force, self.cop, self.conf = put(z["force"]), put(z["cop"]), put(z["conf"])  # [F, 2, 3], [F, 2, 2], [F, 2]
        self.meta = str(z["meta"])

    @torch.no_grad()
    def apply_newton_gate(self, bank, com: CenterOfMass, body_idx: int, sigma_bw: float) -> dict:
        """Downweight out-of-distribution estimated GRF frames by their Newton 2nd-law residual against the canonical
        reference's CoM acceleration: w_phys = exp(-0.5 * (||F_est_tot - F_kin|| / sigma_bw)^2)."""
        from kinpi.kinematics import forward_kinematics

        if sigma_bw <= 0:
            return {}
        dev, F = bank.device, bank.F
        w_all = torch.ones(F, dtype=torch.float32, device=dev)
        res_sum, n_valid = 0.0, 0
        chunk = 65536
        for s in range(0, F, chunk):
            e = min(F, s + chunk)
            idx = torch.arange(s, e, device=dev)
            nxt = torch.minimum(idx + 1, bank.clip_end[idx] - 1)
            k_body = torch.full((e - s,), body_idx, dtype=torch.long, device=dev)
            kin_p = bank.kin.index(k_body)
            qp0, qv0 = bank._qpos(k_body, idx), bank._qvel(k_body, idx)
            qp1, qv1 = bank._qpos(k_body, nxt), bank._qvel(k_body, nxt)
            v0 = com.velocity(forward_kinematics(bank.tree, kin_p, qp0, qv0), k_body)
            v1 = com.velocity(forward_kinematics(bank.tree, kin_p, qp1, qv1), k_body)
            ftot_kin = to_heading(analytic_total(v0, v1), qp1[:, 3:7])
            # scale canonical target force to body_idx's root scale (exact when body_idx has k ~ 1)
            ftot_est = self.at(k_body, idx)[0].sum(1)
            res = (ftot_est - ftot_kin).norm(dim=1)
            valid = idx < bank.clip_end[idx] - 1
            w = torch.where(valid, torch.exp(-0.5 * (res / sigma_bw).pow(2)), torch.ones_like(res))
            w_all[s:e] = w
            res_sum += float(res[valid].sum())
            n_valid += int(valid.sum())
        if self._host:
            self._host[2].mul_(w_all.cpu()[:, None])
        else:
            self.conf.mul_(w_all[:, None])
        return {"mean_phys_weight": float(w_all.mean()), "mean_newton_res_bw": res_sum / max(n_valid, 1)}

    def at(self, body: torch.Tensor, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(force [n, 2, 3], cop [n, 2, 2], confidence [n, 2]) for pool bodies ``body`` at frames ``f``."""
        F, k = self.force[f], self.k[body][:, None]
        fz = F[..., 2].clamp(min=0)
        share = fz / fz.sum(1, keepdim=True).clamp(min=1e-3)
        out = k[..., None] * F
        out = torch.cat([out[..., :2], out[..., 2:] - ((k - 1) * share)[..., None]], -1)
        return out, self.cop[f], self.conf[f]
