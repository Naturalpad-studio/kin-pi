"""Bilateral 3D ground reaction force and centre of pressure per foot.

Per foot (Foot + ToeBase bodies, robot-vs-world contacts, MuJoCo contact's definition), over one control step:
- the mean 3D contact force, in the body's heading frame (x forward, y left, z up; the root's yaw at the end of the
  step), and the peak vertical and peak horizontal-magnitude force, all in body weights;
- the centre of pressure (contact points weighted by their normal-vertical force), in the Foot body's own frame at the
  end of the step, relative to the foot's centre and normalised by its length and width (about +-0.5 under the sole).

The CoP is only defined on a loaded foot (mean vertical force above ``COP_MIN_BW``); it is 0 elsewhere and every CoP
loss or metric is masked with ``cop_mask``.

Force vector layout, [n, FORCE_SIZE] (the first 4 are the vertical outputs the impact reward reads, unchanged):
    0-1  mean Fz (left, right)          2-3  peak Fz (left, right)
    4-5  mean Fx, Fy left (heading)     6-7  mean Fx, Fy right (heading)
    8-9  peak |F_horizontal| (left, right)
    10-11 CoP x, y left (foot frame)    12-13 CoP x, y right
"""

from __future__ import annotations

import mujoco as mj
import numpy as np
import torch

from kinpi.kinematics import quat_to_mat

FORCE_SIZE = 14
VERTICAL = slice(0, 4)
HORIZONTAL = slice(4, 10)
COP = slice(10, 14)
COP_MIN_BW = 0.1
ACC_SIZE = 7  # per substep and foot: world force xyz, sum of p * max(fz_i, 0) (3), sum of max(fz_i, 0)
FEET = ("LeftFoot", "RightFoot")
SIDE = {"LeftFoot": 0, "LeftToeBase": 0, "RightFoot": 1, "RightToeBase": 1}


def foot_dims(m: mj.MjModel) -> np.ndarray:
    """[2, 4] per foot (left, right): centre x, centre y, length, width of the contact capsules of Foot and ToeBase,
    in the Foot body's frame at the zero pose (the fitted foot)."""
    out = np.zeros((2, 4))
    for s, foot in enumerate(FEET):
        fb = m.body(foot).id
        toe = m.body(foot.replace("Foot", "ToeBase")).id
        pts = []
        for b, (p0, R0) in ((fb, (np.zeros(3), np.eye(3))), (toe, (m.body_pos[toe], _quat_mat(m.body_quat[toe])))):
            for g in range(m.ngeom):
                gt = int(m.geom_type[g])
                if m.geom_bodyid[g] != b or gt not in (int(mj.mjtGeom.mjGEOM_CAPSULE), int(mj.mjtGeom.mjGEOM_SPHERE)):
                    continue
                r, half = m.geom_size[g, 0], (m.geom_size[g, 1] if gt == int(mj.mjtGeom.mjGEOM_CAPSULE) else 0.0)
                ax = _quat_mat(m.geom_quat[g])[:, 2] * half
                for e in (m.geom_pos[g] + ax, m.geom_pos[g] - ax):
                    c = p0 + R0 @ e
                    pts += [c + [r, 0, 0], c - [r, 0, 0], c + [0, r, 0], c - [0, r, 0]]
        P = np.array(pts)
        lo, hi = P[:, :2].min(0), P[:, :2].max(0)
        out[s] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[0] - lo[0], hi[1] - lo[1]]
    return out


def _quat_mat(q) -> np.ndarray:
    R = np.zeros(9)
    mj.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def heading_rot(root_wxyz: torch.Tensor) -> torch.Tensor:
    """[n, 2, 2] world -> heading frame rotation of horizontal vectors (singularity-free Frobenius twist)."""
    from kinpi.state import heading_rot as _heading_rot_3d

    Rh = _heading_rot_3d(quat_to_mat(root_wxyz))
    return Rh[:, :2, :2].transpose(-1, -2)


def cop_mask(force: torch.Tensor) -> torch.Tensor:
    """[n, 4] bool, which CoP entries (x, y left, x, y right) are defined: the foot carries > COP_MIN_BW."""
    loaded = force[:, 0:2] > COP_MIN_BW
    return loaded.repeat_interleave(2, dim=1)


def outputs(mean: torch.Tensor, peak_z: torch.Tensor, peak_h: torch.Tensor, bw: torch.Tensor, root_wxyz: torch.Tensor,
            foot_pos: torch.Tensor, foot_rot: torch.Tensor, dims: torch.Tensor) -> torch.Tensor:
    """The [n, FORCE_SIZE] force vector from one step's accumulators.

    mean [n, 2, ACC_SIZE] per-substep accumulators averaged over the step (N, N m); peak_z / peak_h [n, 2] (N);
    bw [n] body weight (N); root_wxyz [n, 4] and foot_pos / foot_rot [n, 2, 3] / [n, 2, 3, 3] at the end of the step;
    dims [n, 2, 4] from ``foot_dims``."""
    b = bw[:, None]
    fz = mean[..., 2] / b
    Rh = heading_rot(root_wxyz)  # [n, 2, 2]
    fh = torch.einsum("nij,nsj->nsi", Rh, mean[..., :2]) / b[..., None]  # [n, 2, 2]
    den = mean[..., 6]
    loaded = fz > COP_MIN_BW
    cop_w = mean[..., 3:6] / torch.where(den > 1e-6, den, torch.ones_like(den))[..., None]
    local = torch.einsum("nsji,nsj->nsi", foot_rot, cop_w - foot_pos)[..., :2]  # R^T (p - x)
    cop = (local - dims[..., :2]) / dims[..., 2:]
    cop = torch.where(loaded[..., None], cop, torch.zeros_like(cop))
    return torch.cat([fz, peak_z / b, fh.reshape(-1, 4), peak_h / b, cop.reshape(-1, 4)], 1)


class CpuAccumulator:
    """The same per-step accumulators from CPU MuJoCo contacts (``mj_contactForce``), substep by substep."""

    def __init__(self, m: mj.MjModel):
        self.m = m
        self.side = np.full(m.nbody, -1)
        for name, s in SIDE.items():
            self.side[m.body(name).id] = s
        self.foot_ids = [m.body(f).id for f in FEET]
        self.dims = foot_dims(m)
        self.reset()

    def reset(self) -> None:
        self.sum = np.zeros((2, ACC_SIZE))
        self.peak_z = np.zeros(2)
        self.peak_h = np.zeros(2)
        self.n = 0

    def substep(self, d: mj.MjData) -> None:
        m, f6 = self.m, np.zeros(6)
        sub = np.zeros((2, ACC_SIZE))
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 == 0) == (b2 == 0):
                continue
            body = b2 if b1 == 0 else b1
            s = self.side[body]
            if s < 0:
                continue
            mj.mj_contactForce(m, d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]
            fw = fw if body == b2 else -fw
            w = max(fw[2], 0.0)
            sub[s, :3] += fw
            sub[s, 3:6] += c.pos * w
            sub[s, 6] += w
        self.sum += sub
        self.peak_z = np.maximum(self.peak_z, sub[:, 2])
        self.peak_h = np.maximum(self.peak_h, np.linalg.norm(sub[:, :2], axis=1))
        self.n += 1

    def outputs(self, d: mj.MjData, bw: float) -> np.ndarray:
        """[FORCE_SIZE] of the step just accumulated, with ``d`` at the end of the step; resets the accumulators."""
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)[None]  # noqa: E731
        out = outputs(t(self.sum / max(self.n, 1)), t(self.peak_z), t(self.peak_h), t(bw), t(d.qpos[3:7]),
                      t(d.xpos[self.foot_ids]), t(d.xmat[self.foot_ids].reshape(2, 3, 3)), t(self.dims))
        self.reset()
        return out[0].numpy()


def masked_huber(err: torch.Tensor, mask: torch.Tensor, beta: float) -> torch.Tensor:
    """Mean Huber penalty over the entries where ``mask`` is true (0 when none is): an unloaded foot's CoP never
    enters the loss, and a batch with every foot unloaded gives a finite 0."""
    e = torch.where(mask, err, torch.zeros_like(err))
    h = torch.nn.functional.smooth_l1_loss(e, torch.zeros_like(e), beta=beta, reduction="none") * 2 * beta
    return (h * mask).sum() / mask.sum().clamp(min=1)


def foot_summary(f: np.ndarray) -> dict:
    """Per-run summary of [T, FORCE_SIZE] force vectors: peak vertical and horizontal force (BW), mean horizontal force
    on loaded feet (BW), loaded share, and the loaded CoP's mean, spread and share outside the sole (foot units)."""
    if not len(f):
        return {}
    loaded = f[:, 0:2] > COP_MIN_BW
    fh = np.linalg.norm(f[:, 4:8].reshape(-1, 2, 2), axis=-1)
    cop = f[:, 10:14].reshape(-1, 2, 2)[loaded]
    return {"peak_fz_bw": float(f[:, 2:4].max()), "peak_fh_bw": float(f[:, 8:10].max()),
            "fh_loaded_mean_bw": float(fh[loaded].mean()) if loaded.any() else 0.0, "loaded_frac": float(loaded.mean()),
            "cop_x_mean": float(cop[:, 0].mean()) if len(cop) else 0.0, "cop_y_mean": float(cop[:, 1].mean()) if len(cop) else 0.0,
            "cop_x_std": float(cop[:, 0].std()) if len(cop) else 0.0,
            "cop_out_frac": float((np.abs(cop) > 0.5).any(-1).mean()) if len(cop) else 0.0}
