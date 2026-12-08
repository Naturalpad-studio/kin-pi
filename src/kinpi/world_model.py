"""The world model: a deterministic, differentiable stand-in for the simulator.

f(features(s), PD error q_sp - q, body descriptor) -> normalised change of (qpos, qvel) over one control step, integrated by
``kinpi.state.integrate`` (so the root's world pose is carried exactly), plus each foot's ground force over the step
(kinpi.feet layout, internal): vertical mean and peak in body weights (non-negative, peak >= mean), mean horizontal force
in the heading frame, peak horizontal magnitude, and the centre of pressure in the foot frame (its loss masked to loaded
feet). MLP with LayerNorm (MorphMimic).
Fit on k-step autoregressive replay windows from the logged state, rolled forward on the logged actions
(SuperMimic eq. 1, the analytic reward/termination heads have no loss). ``step_loss`` is the one per-step
objective, shared by the trainer (compiled) and offline validation (``window_loss``).

Inputs and outputs are standardised with fixed statistics computed once from the first data (never per body).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from kinpi.feet import COP, FORCE_SIZE, HORIZONTAL, VERTICAL, cop_mask, masked_huber
from kinpi.impedance import PD_SIZE, PD_SIZE_CLIP, pd_features
from kinpi.kinematics import BodyParams, Tree, forward_kinematics
from kinpi.state import DELTA_SIZE, FEATURE_SIZE, NH, Scales, delta, features, integrate


def mlp(n_in: int, hidden: tuple[int, ...], n_out: int, layer_norm: bool = True) -> nn.Sequential:
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h)] + ([nn.LayerNorm(h)] if layer_norm else []) + [nn.SiLU()]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class Standardizer(nn.Module):
    """Fixed input standardisation. Inputs are already physically normalised (O(1)), so the std floor is 0.01 and the
    result is clipped to +-10: a feature nearly constant in the fitting sample (one clip, one pose) would otherwise
    turn a small deviation into a x1000 input and saturate the networks (seen as bang-bang actions from an untrained
    policy in the first milestone runs)."""

    CLIP = 10.0

    def __init__(self, n: int):
        super().__init__()
        self.register_buffer("mu", torch.zeros(n))
        self.register_buffer("sd", torch.ones(n))

    @torch.no_grad()
    def fit(self, x: torch.Tensor, floor: float = 1e-2) -> None:
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(floor))

    def forward(self, x):
        return ((x - self.mu) / self.sd).clamp(-self.CLIP, self.CLIP)

    def inverse(self, z):
        return z * self.sd + self.mu


@dataclass
class Context:
    """What the world model needs to know about each sample's body."""
    tree: Tree
    kin: BodyParams  # [n] FK parameters
    sc: Scales  # [n] physical scales
    desc: torch.Tensor  # [n, D] body descriptor



def pd_error(qpos: torch.Tensor, ctrl: torch.Tensor, ctrl_prev: torch.Tensor) -> torch.Tensor:
    """[n, 104] the world model's action input: new and previous PD targets (the ramp's ends) minus the joint angles."""
    q = qpos[:, 7:]
    return torch.cat([ctrl - q, ctrl_prev - q], 1)


class WorldModel(nn.Module):
    def __init__(self, desc_size: int, hidden=(1024, 1024, 1024), bf16: bool = True, n_imp: int = 0, cop_tanh: bool = False,
                 pd_joints: list[int] | None = None, pd_clip: bool = False, semi_implicit: bool = False,
                 detach_aux: bool = True):
        """n_imp: impedance log multipliers, input at both ends of the step's ramp, unnormalised. cop_tanh: the 4 centre-of-pressure outputs bounded by tanh to +-1 foot length / width. pd_joints: the
        impedance actuators; given, the servo torques of those joints (kinpi.impedance.pd_features, standardised) are
        inputs of the trunk and of the auxiliary head, and ``imp`` is ``ImpedanceMap.wm_input(..., pd=True)``.
        pd_clip: also include clipped net servo torque clamp(s + d, -1, 1). semi_implicit: predict position residuals
        on top of DT * qvel1. detach_aux: detach trunk features into the horizontal-force / CoP head while fitting."""
        super().__init__()
        self.n_imp, self.cop_tanh = n_imp, cop_tanh
        self.pd = pd_joints is not None and n_imp > 0
        self.pd_clip = bool(pd_clip and self.pd)
        self.semi_implicit = bool(semi_implicit)
        self.detach_aux = bool(detach_aux)
        n_pd = (PD_SIZE_CLIP if self.pd_clip else PD_SIZE) if self.pd else 0
        if self.pd:
            self.register_buffer("pd_idx", torch.tensor(pd_joints, dtype=torch.long))
            self.pd_norm = Standardizer(n_pd)
        # trunk + state and vertical-force outputs: #32's world model exactly (the impact reward reads the vertical forces)
        self.net = mlp(FEATURE_SIZE + 2 * NH + 2 * n_imp + n_pd + desc_size, hidden, DELTA_SIZE + 4)
        # internal auxiliary head: horizontal force and CoP (10 outputs) from the trunk's last hidden layer.
        self.aux = mlp(hidden[-1] + n_pd, (512,), FORCE_SIZE - 4)  # + the servo torques, never detached (pd_joints)
        self.feat_norm, self.desc_norm = Standardizer(FEATURE_SIZE), Standardizer(desc_size)
        self.u_norm = Standardizer(2 * NH)  # PD errors of the new and the previous targets (the ramp's ends)
        self.delta_norm = Standardizer(DELTA_SIZE)
        self.register_buffer("err_sd", torch.ones(DELTA_SIZE), persistent=False)
        self.bf16 = bf16

    def forward(self, feat: torch.Tensor, pd_error: torch.Tensor, desc: torch.Tensor, imp: torch.Tensor | None = None,
                detach_aux: bool = False):
        """pd_error: [n, 104] new and previous PD targets minus the current joint angles (rad); imp [n, 2 n_imp]: the
        impedance log multipliers at the step's start and end, or None without impedance."""
        pdf = None
        if self.pd:  # imp: the log multipliers [n, 2 n_imp], then the servo torques [n, n_pd] (``predict``)
            imp, pdf = imp[:, :2 * self.n_imp], self.pd_norm(imp[:, 2 * self.n_imp:])
        parts = [self.feat_norm(feat), self.u_norm(pd_error)] + ([imp] if self.n_imp else []) + ([pdf] if self.pd else []) + [self.desc_norm(desc)]
        x = torch.cat(parts, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16 and x.is_cuda):
            h = self.net[:-1](x)
            y = self.net[-1](h)
            ha = h.detach() if (detach_aux and self.detach_aux) else h
            a = self.aux(torch.cat([ha, pdf.to(ha.dtype)], 1) if self.pd else ha)
        y = y.float()
        d = self.delta_norm.inverse(y[:, :DELTA_SIZE])
        f = torch.cat([y[:, DELTA_SIZE:], a.float()], 1)
        mean = nn.functional.softplus(f[:, 0:2])
        peak = mean + nn.functional.softplus(f[:, 2:4])
        peak_h = nn.functional.softplus(f[:, 8:10])
        cop = torch.tanh(f[:, 10:14]) if self.cop_tanh else f[:, 10:14]
        return d, torch.cat([mean, peak, f[:, 4:8], peak_h, cop], 1)

    def clip_grads(self, max_norm: float) -> None:
        """Clip the trunk and the auxiliary head separately: a shared norm would let the auxiliary losses
        shrink the trunk's update, so the trunk would no longer train exactly as #32's world model."""
        aux = {id(p) for p in self.aux.parameters()}
        torch.nn.utils.clip_grad_norm_([p for p in self.parameters() if id(p) not in aux], max_norm)
        torch.nn.utils.clip_grad_norm_(self.aux.parameters(), max_norm)

    def hidden_linears(self) -> list[nn.Linear]:
        """Hidden 2D linear layers of the trunk (for Muon): excludes input stem, output layer and aux head."""
        lins = [m for m in self.net.modules() if isinstance(m, nn.Linear)]
        return lins[1:-1]

    def predict(self, sc: Scales, feat, qpos, qvel, ctrl, ctrl_prev, desc, imp=None, detach_aux: bool = False):
        """One control step from features ``feat`` of (qpos, qvel), targets ramping from ``ctrl_prev`` to ``ctrl``
        [n, 52]: (qpos1, qvel1, forces [n, FORCE_SIZE], kinpi.feet layout). Tensors only (compiled by the trainer)."""
        if self.pd:
            imp = torch.cat([imp[:, :2 * self.n_imp], pd_features(imp, qpos, qvel, ctrl, ctrl_prev, self.pd_idx, clip=self.pd_clip)], 1)
        d, force = self(feat, pd_error(qpos, ctrl, ctrl_prev), desc, imp, detach_aux)
        qpos1, qvel1 = integrate(sc, qpos, qvel, d, semi_implicit=self.semi_implicit)
        return qpos1, qvel1, force

    def step(self, ctx: Context, qpos, qvel, ctrl, ctrl_prev, imp=None):
        """``predict`` for a Context: (qpos1, qvel1, forces [n, FORCE_SIZE])."""
        feat = features(ctx.tree, ctx.kin, ctx.sc, qpos, qvel)
        return self.predict(ctx.sc, feat, qpos, qvel, ctrl, ctrl_prev, ctx.desc, imp)

    @torch.no_grad()
    def fit_normalizers(self, ctx: Context, qpos, qvel, qpos1, qvel1, ctrl, ctrl_prev, imp=None) -> None:
        if self.pd:
            self.pd_norm.fit(pd_features(imp, qpos, qvel, ctrl, ctrl_prev, self.pd_idx, clip=self.pd_clip), floor=1e-3)
        self.feat_norm.fit(features(ctx.tree, ctx.kin, ctx.sc, qpos, qvel))
        self.u_norm.fit(pd_error(qpos, ctrl, ctrl_prev), floor=1e-2)
        self.desc_norm.fit(ctx.desc, floor=1e-4)
        self.delta_norm.fit(delta(ctx.sc, qpos, qvel, qpos1, qvel1, semi_implicit=self.semi_implicit), floor=1e-4)
        if self.semi_implicit:
            self.err_sd.copy_(delta(ctx.sc, qpos, qvel, qpos1, qvel1, semi_implicit=False).std(0).clamp_min(1e-4))
        else:
            self.err_sd.copy_(self.delta_norm.sd)


LOSS_WEIGHTS = {"state": 1.0, "seg": 100.0, "force": 10.0, "force3": 10.0, "cop": 2.0}


def huber(e: torch.Tensor, beta: float) -> torch.Tensor:
    """Mean Huber penalty, equal to the mean square for |e| << beta (so loss scales match the plain MSE)."""
    return 2 * beta * nn.functional.smooth_l1_loss(e, torch.zeros_like(e), beta=beta)


def force_losses(force: torch.Tensor, force_true: torch.Tensor, beta: float = 1.0):
    """(vertical, horizontal, CoP) losses of predicted against logged force vectors [n, FORCE_SIZE]: Huber in units of
    0.1 BW for the forces, of 0.1 foot length / width for the CoP, which only counts where the logged foot is loaded."""
    e = (force - force_true) * 10
    l_v = huber(e[:, VERTICAL], beta) / 100
    l_h = huber(e[:, HORIZONTAL], beta) / 100
    l_c = masked_huber(e[:, COP], cop_mask(force_true), beta) / 100
    return l_v, l_h, l_c


def step_loss(wm: WorldModel, tree: Tree, kin: BodyParams, sc: Scales, segs: torch.Tensor, desc, qpos, qvel, ctrl, ctrl_prev,
              qpos_true, qvel_true, force_true, input_noise: float = 0.0, beta: float = 1.0, imp=None, return_force: bool = False,
              kin0=None, seg_true=None, return_kin: bool = False):
    """One autoregressive step of the world-model objective: (qpos1, qvel1, state, segment, vertical force, horizontal
    force, CoP losses). ``kin0`` and ``seg_true`` avoid redundant FK calls across steps; ``return_kin`` computes FK of
    (qpos1, qvel1) with velocities and appends (kin0, kin1) so consistency_loss and the next autoregressive step reuse them."""
    k0 = kin0 if kin0 is not None else forward_kinematics(tree, kin, qpos, qvel)
    feat = features(tree, kin, sc, qpos, qvel, kin=k0)
    if input_noise > 0:
        feat = feat + input_noise * wm.feat_norm.sd * torch.randn_like(feat)
    qpos1, qvel1, force = wm.predict(sc, feat, qpos, qvel, ctrl, ctrl_prev, desc, imp, detach_aux=True)
    # Same-timestep state error (t+1 vs t+1): NEVER subtract dt*v here; normalize by 1-step displacement sd.
    sd = wm.err_sd if wm.semi_implicit else wm.delta_norm.sd
    e = delta(sc, qpos_true, qvel_true, qpos1, qvel1, semi_implicit=False) / sd
    if seg_true is None:
        with torch.no_grad():
            seg_true = forward_kinematics(tree, kin, qpos_true).xpos[:, segs]
    k1 = forward_kinematics(tree, kin, qpos1, qvel1 if return_kin else None)
    l_seg = ((k1.xpos[:, segs] - seg_true) / sc.H[..., None]).pow(2).sum(-1).mean()
    out = (qpos1, qvel1, huber(e, beta), l_seg, *force_losses(force, force_true, beta))
    if return_force:
        out = out + (force,)
    if return_kin:
        out = out + (k0, k1)
    return out


def combine_loss(l_state, l_seg, l_force, l_force3, l_cop, k: int, aux: bool = True) -> torch.Tensor:
    """Weighted window loss (pure tensor, no GPU->CPU sync)."""
    w = LOSS_WEIGHTS if aux else {**LOSS_WEIGHTS, "force3": 0.0, "cop": 0.0}
    return (w["state"] * l_state + w["seg"] * l_seg + w["force"] * l_force + w["force3"] * l_force3 + w["cop"] * l_cop) / k


def combine(l_state, l_seg, l_force, l_force3, l_cop, k: int, aux: bool = True):
    """Weighted window loss and its parts (per step). aux False: the horizontal-force / CoP head is not fitted."""
    loss = combine_loss(l_state, l_seg, l_force, l_force3, l_cop, k, aux=aux)
    return loss, {"state": float(l_state) / k, "seg": float(l_seg) / k, "force": float(l_force) / k,
                  "force3": float(l_force3) / k, "cop": float(l_cop) / k}


def window_loss(wm: WorldModel, ctx: Context, qpos0, qvel0, ctrl, ctrl_prev0, qpos_true, qvel_true, force_true,
                beta: float = 1.0, imp=None) -> tuple[torch.Tensor, dict]:
    """k-step autoregressive loss (the trainer's objective, without input noise). ctrl [n, k, nu] executed PD
    targets, *_true [n, k, ...] (states after each step)."""
    k = ctrl.shape[1]
    segs = torch.as_tensor(ctx.tree.segments, device=qpos0.device)
    qpos, qvel = qpos0, qvel0
    acc = [0.0] * 5
    for j in range(k):
        qpos, qvel, *parts = step_loss(wm, ctx.tree, ctx.kin, ctx.sc, segs, ctx.desc, qpos, qvel, ctrl[:, j],
                                       ctrl_prev0 if j == 0 else ctrl[:, j - 1], qpos_true[:, j], qvel_true[:, j], force_true[:, j], beta=beta,
                                       imp=None if imp is None else imp[:, j])
        acc = [x + y for x, y in zip(acc, parts)]
    return combine(*acc, k)


@torch.no_grad()
def open_loop_errors(wm: WorldModel, ctx: Context, qpos0, qvel0, ctrl, ctrl_prev0, qpos_true, force_true, imp=None) -> dict:
    """Errors of an open-loop imagined rollout against the logged one, per step: root position (m), joint
    angles RMS (rad), segment positions mean (m), foot force mean/peak absolute error (BW), horizontal mean force error
    (BW, mean of the 4 components), peak horizontal error (BW), and CoP error (foot units, NaN where the logged foot is
    unloaded: average with nanmean)."""
    k = ctrl.shape[1]
    segs = torch.as_tensor(ctx.tree.segments, device=qpos0.device)
    qpos, qvel = qpos0, qvel0
    out = {"root": [], "joint_rms": [], "seg": [], "force_mean": [], "force_peak": [], "force_h": [], "peak_h": [], "cop": [],
           "touchdown_peak": []}
    for j in range(k):
        qpos, qvel, force = wm.step(ctx, qpos, qvel, ctrl[:, j], ctrl_prev0 if j == 0 else ctrl[:, j - 1], None if imp is None else imp[:, j])
        out["root"].append((qpos[:, :3] - qpos_true[:, j, :3]).norm(dim=1))
        out["joint_rms"].append((qpos[:, 7:] - qpos_true[:, j, 7:]).pow(2).mean(1).sqrt())
        seg = forward_kinematics(ctx.tree, ctx.kin, qpos).xpos[:, segs]
        seg_true = forward_kinematics(ctx.tree, ctx.kin, qpos_true[:, j]).xpos[:, segs]
        out["seg"].append((seg - seg_true).norm(dim=-1).mean(1))
        out["force_mean"].append((force[:, :2] - force_true[:, j, :2]).abs().mean(1))
        out["force_peak"].append((force[:, 2:4] - force_true[:, j, 2:4]).abs().mean(1))
        out["force_h"].append((force[:, 4:8] - force_true[:, j, 4:8]).abs().mean(1))
        out["peak_h"].append((force[:, 8:10] - force_true[:, j, 8:10]).abs().mean(1))
        m = cop_mask(force_true[:, j])
        ce = (force[:, COP] - force_true[:, j, COP]).abs()
        out["cop"].append(torch.where(m, ce, torch.full_like(ce, float("nan"))).nanmean(1))
        # touchdown: a foot's logged peak rises above 0.5 BW from a mean below 0.1 BW one step earlier
        if j > 0:
            td = (force_true[:, j, 2:4] > 0.5) & (force_true[:, j - 1, :2] < 0.1)
            err = (force[:, 2:4] - force_true[:, j, 2:4]).abs()
            out["touchdown_peak"].append(err[td])
    res = {key: torch.stack(v, 1) for key, v in out.items() if key != "touchdown_peak"}
    res["touchdown_peak"] = torch.cat(out["touchdown_peak"]) if out["touchdown_peak"] else torch.zeros(0, device=qpos0.device)
    return res
