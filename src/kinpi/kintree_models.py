"""KinTree-Pi neural architectures: morphology-agnostic kinematic-tree Policy, WorldModel, and Critic.

All variable-DoF networks operate on sequences of (1 Root token + N_J actuated-hinge tokens)
with Graphormer-style kinematic-tree relative distance & topological relation attention biases and
boolean ``joint_mask`` for variable active-DoF subsets.

Key numerical invariants:
  - Impedance log-gain states (log m_kp, log abs_zeta) are ALREADY O(1) and centered at 0, so they
    are NEVER passed through a fitted Standardizer (eliminates the warmup std=0.001 blowup).
  - KinTreePolicy applies smooth ACTION_CLIP * tanh(raw / ACTION_CLIP) on position actions so
    imagination BPTT never hits a zero-gradient hard-clamp wall.
  - RigMlpWorldModel receives BOTH start and end of the 32-substep impedance/PD ramp (unnormalized
    imp_prev/imp_new + active joint_mask + start/end servo torques) and adds wm_input_noise to
    standardized state features during WM training.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from kinpi.feet import COP, FORCE_SIZE, HORIZONTAL, VERTICAL, cop_mask, masked_huber
from kinpi.kintree import (
    BODY_COND_COLS,
    BODY_COND_PER_ACT,
    MAX_TREE_DIST,
    NUM_TREE_RELS,
    PHYS_DIM,
    KinTreeSpec,
    kintree_fk,
    kt_delta,
    kt_goal_tokens,
    kt_integrate,
    kt_joint_features,
    kt_pd_features,
    kt_pd_ramp_features,
    kt_policy_tokens,
    kt_root_features,
)
from kinpi.state import ACTION_CLIP
from kinpi.world_model import Standardizer, huber


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, ffn: int):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * ffn, bias=False)
        self.w3 = nn.Linear(ffn, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


ROOT_FEAT_DIM = 23        # 13 proprio + 10 L/R foot box extents
JOINT_PROPRIO_DIM = 8     # q, qd*T, body_rel/L (3), body_vel/V (3)  [standardized]
JOINT_IMP_DIM = 2         # log_mkp, log_z                           [UNNORMALIZED]
JOINT_FEAT_DIM = JOINT_PROPRIO_DIM + JOINT_IMP_DIM  # 10 total
ROOT_GOAL_DIM = 12        # rel_pos/L (3), rot6 (6), rel_vel/V (3)
JOINT_GOAL_DIM = 2        # q_ref - q_cur, qd_ref * T
# v3 exact continuous Z2^N-equivariant policy dimensions (zero discontinuity on S^2)
PHYS_INV_DIM = 25         # a⊗a (6), unsigned phys 3:18 (15), q_span (1), q_mid*a (3)
JOINT_PROPRIO_INV_DIM = 12  # q*a (3), qd*T*a (3), body_rel/L (3), body_vel/V (3) [standardized]
JOINT_FEAT_INV_DIM = JOINT_PROPRIO_INV_DIM + JOINT_IMP_DIM  # 14 total
JOINT_GOAL_INV_DIM = 6    # (q_ref - q)*a (3), qd_ref*T*a (3) per future frame
JOINT_PD_DIM = 6          # legacy transformer WM PD features
JOINT_PD_RAMP_DIM = 8     # start & end PD ramp features: err0, err1, ts0, td0, tn0, ts1, td1, tn1
POLICY_VERSION = 3        # v3: exact continuous Z2^N hinge-sign equivariance + v2 unnorm imp & tanh pos_head


class TreeAttentionBlock(nn.Module):
    """Pre-RMSNorm multi-head self-attention with learned kinematic-tree distance + relation bias and SwiGLU FFN."""

    def __init__(self, d: int, heads: int, ffn: int):
        super().__init__()
        assert d % heads == 0
        self.heads = heads
        self.hd = d // heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, ffn)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d], attn_bias: [B or 1, heads, T, T] (float additive mask, -inf on masked keys)
        B, T, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, T, 3, self.heads, self.hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        x = x + self.ffn(self.norm2(x))
        return x

    def hidden_linears(self) -> list[nn.Linear]:
        return [self.qkv, self.proj, self.ffn.w12, self.ffn.w3]


class TreeBiasEncoder(nn.Module):
    """Maps kinematic-tree (distance, relation) matrices [..., T, T] to additive attention biases [B, H, T, T]."""

    def __init__(self, heads: int):
        super().__init__()
        self.heads = heads
        self.dist_emb = nn.Embedding(MAX_TREE_DIST + 1, heads)
        self.rel_emb = nn.Embedding(NUM_TREE_RELS, heads)
        nn.init.zeros_(self.dist_emb.weight)
        nn.init.zeros_(self.rel_emb.weight)

    def forward(self, tree_dist: torch.Tensor, tree_rel: torch.Tensor,
                joint_mask: torch.Tensor | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if tree_dist.ndim == 2:
            tree_dist = tree_dist[None]
            tree_rel = tree_rel[None]
        b = (self.dist_emb(tree_dist) + self.rel_emb(tree_rel)).permute(0, 3, 1, 2).to(dtype)  # [B or 1, H, T, T]
        if joint_mask is not None:
            B, _ = joint_mask.shape
            valid = torch.cat([torch.ones(B, 1, device=joint_mask.device, dtype=torch.bool), joint_mask], 1)  # [B, 1+N]
            if b.shape[0] == 1 and B > 1:
                b = b.expand(B, -1, -1, -1).clone()
            b = b.masked_fill(~valid[:, None, None, :], float("-inf"))
        return b


def _norm_joint_feat(joint_feat: torch.Tensor, norm: Standardizer, clamp: float | None = None) -> torch.Tensor:
    """Standardize proprioceptive dims (8 in v2, 12 in v3) and keep the 2 impedance log-gain dims UNNORMALIZED."""
    B, N, D = joint_feat.shape
    d_prop = D - JOINT_IMP_DIM
    if norm.mu.shape[0] == d_prop:
        prop = norm(joint_feat[..., :d_prop].reshape(-1, d_prop))
        if clamp is not None:
            prop = prop.clamp(-clamp, clamp)
        prop = prop.reshape(B, N, d_prop)
        imp = joint_feat[..., d_prop:]
        return torch.cat([prop, imp], -1)
    # Legacy v1 checkpoint fallback (10-dim Standardizer)
    jf = norm(joint_feat.reshape(-1, D))
    if clamp is not None:
        jf = jf.clamp(-clamp, clamp)
    return jf.reshape(B, N, D)


def _policy_invariant_features(
    joint_phys: torch.Tensor,
    joint_feat: torch.Tensor,
    joint_goal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Continuous Z2^N hinge-sign-invariant feature lift for KinTreePolicy v3 (smooth everywhere on S^2).

    Maps signed scalar hinge quantities onto 3D root-frame vectors via multiplication by the unit axis
    ``a = axis_root / ||axis_root||`` and represents the undirected axis line via ``a ⊗ a`` (6 unique
    entries). Flipping ``(a, q, qd, q_lo, q_hi) -> (-a, -q, -qd, -q_hi, -q_lo)`` leaves
    ``(jp_inv, jf_inv, jg_inv)`` strictly identical with zero information loss and zero discontinuities
    at oblique / 45-deg axes (Berkeley Humanoid, Apptronik Apollo, OpenSim SkeletonTorque).
    """
    a = F.normalize(joint_phys[..., 0:3], dim=-1, eps=1e-6)
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    aa = torch.stack([ax * ax, ay * ay, az * az, ax * ay, ax * az, ay * az], dim=-1)
    q_lo = joint_phys[..., 18:19]
    q_hi = joint_phys[..., 19:20]
    q_span = q_hi - q_lo
    q_mid_a = (0.5 * (q_lo + q_hi)) * a
    jp_inv = torch.cat([aa, joint_phys[..., 3:18], q_span, q_mid_a], dim=-1)

    jf_inv = torch.cat([
        joint_feat[..., 0:1] * a,
        joint_feat[..., 1:2] * a,
        joint_feat[..., 2:],
    ], dim=-1)

    lead = joint_phys.shape[:-1]
    jg_k2 = joint_goal.reshape(*lead, -1, 2)
    a_k = a.unsqueeze(-2)
    jg_inv = torch.cat([jg_k2[..., 0:1] * a_k, jg_k2[..., 1:2] * a_k], dim=-1).reshape(*lead, -1)
    return a, jp_inv, jf_inv, jg_inv


def _apply_policy_sign_flip(
    joint_phys: torch.Tensor,
    joint_feat: torch.Tensor,
    joint_goal: torch.Tensor,
    sign_flip: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact hinge-sign reparameterization at the KinTreePolicy boundary (s in {-1, +1}^[B, N]).

    Flips axis_root (0:3), swaps & negates (q_lo, q_hi) -> (-q_hi, -q_lo) (18:20), flips (q, qd*T)
    (joint_feat 0:2), and flips (q_ref - q, qd_ref*T) (all joint_goal channels). Leaves every
    unsigned physical / Cartesian feature and MLP WorldModel / Critic completely untouched.
    """
    s = sign_flip.to(dtype=joint_phys.dtype)
    s1 = s[..., None]
    pos = s > 0
    q_lo = joint_phys[..., 18]
    q_hi = joint_phys[..., 19]
    jp = torch.cat([
        joint_phys[..., 0:3] * s1,
        joint_phys[..., 3:18],
        torch.where(pos, q_lo, -q_hi)[..., None],
        torch.where(pos, q_hi, -q_lo)[..., None],
    ], dim=-1)
    jf = torch.cat([
        joint_feat[..., 0:2] * s1,
        joint_feat[..., 2:],
    ], dim=-1)
    s_g = s.reshape(*s.shape, *([1] * (joint_goal.ndim - s.ndim)))
    jg = joint_goal * s_g
    return jp, jf, jg


class KinTreePolicy(nn.Module):
    """Variable-DoF kinematic-tree policy with universal absolute-zeta decoupled impedance head.

    Produces smooth bounded per-joint position targets ``a_pos [B, N]`` in (-ACTION_CLIP, ACTION_CLIP)
    and (when ``impedance=True``) decoupled per-joint impedance outputs ``a_imp [B, N, 2]`` = tanh(``raw_imp``)
    for (m_kp, abs_zeta in [0.30, 1.80]).
    """

    def __init__(self, k_goal: int = 10, d: int = 192, heads: int = 4, ffn: int = 512, n_layers: int = 4,
                 impedance: bool = True, bf16: bool = True, policy_version: int = POLICY_VERSION):
        super().__init__()
        self.k_goal = k_goal
        self.d = d
        self.impedance = impedance
        self.bf16 = bf16
        self.policy_version = int(policy_version)
        self.root_norm = Standardizer(ROOT_FEAT_DIM)
        self.root_goal_norm = Standardizer(k_goal * ROOT_GOAL_DIM)
        if self.policy_version >= 3:
            self._phys_dim = PHYS_INV_DIM
            self._jfeat_dim = JOINT_FEAT_INV_DIM
            self._jgoal_dim = JOINT_GOAL_INV_DIM
            self.phys_norm = Standardizer(PHYS_INV_DIM)
            self.joint_norm = Standardizer(JOINT_PROPRIO_INV_DIM)
            self.joint_goal_norm = Standardizer(k_goal * JOINT_GOAL_INV_DIM)
            pos_out_dim = 3
        else:
            self._phys_dim = PHYS_DIM
            self._jfeat_dim = JOINT_FEAT_DIM
            self._jgoal_dim = JOINT_GOAL_DIM
            self.phys_norm = Standardizer(PHYS_DIM)
            self.joint_norm = Standardizer(JOINT_PROPRIO_DIM if self.policy_version >= 2 else JOINT_FEAT_DIM)
            self.joint_goal_norm = Standardizer(k_goal * JOINT_GOAL_DIM)
            pos_out_dim = 1

        self.root_stem = nn.Sequential(nn.Linear(ROOT_FEAT_DIM + k_goal * ROOT_GOAL_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.joint_stem = nn.Sequential(
            nn.Linear(self._phys_dim + self._jfeat_dim + k_goal * self._jgoal_dim, d), nn.SiLU(), nn.Linear(d, d)
        )
        self.tree_bias = TreeBiasEncoder(heads)
        self.blocks = nn.ModuleList([TreeAttentionBlock(d, heads, ffn) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d)
        self.pos_head = nn.Linear(d, pos_out_dim)
        self.imp_net = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 2)) if impedance else None
        nn.init.zeros_(self.pos_head.weight)
        nn.init.zeros_(self.pos_head.bias)
        if self.imp_net is not None:
            nn.init.zeros_(self.imp_net[-1].weight)
            nn.init.zeros_(self.imp_net[-1].bias)

    def hidden_linears(self) -> list[nn.Linear]:
        """2D attention & FFN weights for Muon; stems and output heads stay on AdamW."""
        out = []
        for blk in self.blocks:
            out.extend(blk.hidden_linears())
        return out

    def forward_tokens(self, root_feat: torch.Tensor, root_goal: torch.Tensor,
                       joint_phys: torch.Tensor, joint_feat: torch.Tensor, joint_goal: torch.Tensor,
                       tree_dist: torch.Tensor, tree_rel: torch.Tensor,
                       joint_mask: torch.Tensor | None = None,
                       sign_flip: torch.Tensor | None = None):
        """Return (a_pos [B, N], a_imp [B, N, 2] or None, raw_imp [B, N, 2] or None).

        In ``policy_version >= 3``, inputs are lifted into continuous Z2^N-invariant 3D root-frame
        representations and the 3D position head output is projected onto each joint's signed unit axis,
        giving exact hinge-sign equivariance by construction without data augmentation.
        """
        B, N = joint_feat.shape[:2]
        if sign_flip is not None:
            joint_phys, joint_feat, joint_goal = _apply_policy_sign_flip(joint_phys, joint_feat, joint_goal, sign_flip)
        if self.policy_version >= 3:
            a_unit, jp_raw, jf_raw, jg_raw = _policy_invariant_features(joint_phys, joint_feat, joint_goal)
        else:
            a_unit, jp_raw, jf_raw, jg_raw = None, joint_phys, joint_feat, joint_goal

        # Clamp standardized tokens to [-5, 5] so out-of-distribution unseen robot parameters can never
        # explode the first-layer activations during zero-shot transfer.
        rg = self.root_goal_norm(root_goal.reshape(B, -1)).clamp(-5.0, 5.0)
        rf = self.root_norm(root_feat).clamp(-5.0, 5.0)
        jg = self.joint_goal_norm(jg_raw.reshape(B * N, -1)).clamp(-5.0, 5.0).reshape(B, N, -1)
        jp = self.phys_norm(jp_raw.reshape(-1, self._phys_dim)).clamp(-5.0, 5.0).reshape(B, N, self._phys_dim)
        jf = _norm_joint_feat(jf_raw, self.joint_norm, clamp=5.0)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16 and root_feat.is_cuda):
            z_root = self.root_stem(torch.cat([rf, rg], -1))[:, None, :]  # [B, 1, d]
            z_jnt = self.joint_stem(torch.cat([jp, jf, jg], -1))  # [B, N, d]
            x = torch.cat([z_root, z_jnt], 1)  # [B, 1+N, d]
            bias = self.tree_bias(tree_dist, tree_rel, joint_mask=joint_mask, dtype=x.dtype)
            for blk in self.blocks:
                x = blk(x, bias)
            h_jnt = self.out_norm(x[:, 1:])  # [B, N, d]
            pos_out = self.pos_head(h_jnt)
            raw_imp = self.imp_net(h_jnt) if self.imp_net is not None else None
        if self.policy_version >= 3:
            raw_pos = (pos_out.float() * a_unit.float()).sum(dim=-1)
        else:
            raw_pos = pos_out.squeeze(-1).float()
        a_pos = ACTION_CLIP * torch.tanh(raw_pos / ACTION_CLIP) if self.policy_version >= 2 else raw_pos
        if sign_flip is not None:
            a_pos = a_pos * sign_flip.to(dtype=a_pos.dtype)
        if joint_mask is not None:
            a_pos = a_pos.masked_fill(~joint_mask, 0.0)
        if raw_imp is None:
            return a_pos, None, None
        raw_imp = raw_imp.float()
        a_imp = torch.tanh(raw_imp)
        if joint_mask is not None:
            raw_imp = raw_imp.masked_fill(~joint_mask[..., None], 0.0)
            a_imp = a_imp.masked_fill(~joint_mask[..., None], 0.0)
        return a_pos, a_imp, raw_imp

    def act_for_spec(self, spec: KinTreeSpec, qpos: torch.Tensor, qvel: torch.Tensor,
                     ref_qpos: torch.Tensor, ref_qvel: torch.Tensor,
                     imp_state: torch.Tensor | None = None,
                     xpos: torch.Tensor | None = None, vel: torch.Tensor | None = None,
                     xmat: torch.Tensor | None = None, angvel: torch.Tensor | None = None,
                     leg_length: torch.Tensor | None = None, foot_boxes: torch.Tensor | None = None,
                     joint_phys: torch.Tensor | None = None, tree_dist: torch.Tensor | None = None,
                     tree_rel: torch.Tensor | None = None, joint_mask: torch.Tensor | None = None,
                     sign_flip: torch.Tensor | None = None):
        """Convenience single-rig or batched-variant forward pass from raw states & K-frame references."""
        B = qpos.shape[0]
        rf, jf, rg, jg = kt_policy_tokens(
            spec, qpos, qvel, ref_qpos, ref_qvel,
            imp_state=imp_state, xpos=xpos, xmat=xmat, vel=vel, angvel=angvel,
            leg_length=leg_length, foot_boxes=foot_boxes,
        )
        jp = spec.pol_phys_tokens[None].expand(B, -1, -1) if joint_phys is None else joint_phys
        td = spec.pol_tree_dist if tree_dist is None else tree_dist
        tr = spec.pol_tree_rel if tree_rel is None else tree_rel
        return self.forward_tokens(rf, rg, jp, jf, jg, td, tr, joint_mask=joint_mask, sign_flip=sign_flip)


class KinTreeWorldModel(nn.Module):
    """Variable-DoF kinematic-tree differentiable world model with exact 33/64 semi-implicit integration
    and shared 14-dim ground-reaction-force / foot-CoP prediction."""

    def __init__(self, d: int = 256, heads: int = 4, ffn: int = 768, n_layers: int = 4,
                 bf16: bool = True, cop_tanh: bool = True, semi_implicit: bool = True):
        super().__init__()
        self.d = d
        self.bf16 = bf16
        self.cop_tanh = cop_tanh
        self.semi_implicit = semi_implicit

        self.root_norm = Standardizer(ROOT_FEAT_DIM)
        self.phys_norm = Standardizer(PHYS_DIM)
        self.joint_norm = Standardizer(JOINT_PROPRIO_DIM)
        self.pd_norm = Standardizer(JOINT_PD_DIM)
        self.root_delta_norm = Standardizer(12)
        self.joint_delta_norm = Standardizer(2)
        self.register_buffer("root_err_sd", torch.ones(12), persistent=False)
        self.register_buffer("joint_err_sd", torch.ones(2), persistent=False)

        self.root_stem = nn.Sequential(nn.Linear(ROOT_FEAT_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.joint_stem = nn.Sequential(nn.Linear(PHYS_DIM + JOINT_FEAT_DIM + JOINT_PD_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.tree_bias = TreeBiasEncoder(heads)
        self.blocks = nn.ModuleList([TreeAttentionBlock(d, heads, ffn) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d)
        self.root_head = nn.Linear(d, 12)
        self.joint_head = nn.Linear(d, 2)
        self.force_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, FORCE_SIZE))

    def hidden_linears(self) -> list[nn.Linear]:
        out = []
        for blk in self.blocks:
            out.extend(blk.hidden_linears())
        return out

    def forward(self, root_feat: torch.Tensor, joint_phys: torch.Tensor, joint_feat: torch.Tensor,
                joint_pd: torch.Tensor, tree_dist: torch.Tensor, tree_rel: torch.Tensor,
                joint_mask: torch.Tensor | None = None):
        """Return (root_d [B, 12], joint_d [B, N, 2], forces [B, 14])."""
        B, N = joint_feat.shape[:2]
        rf = self.root_norm(root_feat)
        jp = self.phys_norm(joint_phys.reshape(-1, PHYS_DIM)).reshape(B, N, PHYS_DIM)
        jf = _norm_joint_feat(joint_feat, self.joint_norm)
        pd = self.pd_norm(joint_pd.reshape(-1, JOINT_PD_DIM)).reshape(B, N, JOINT_PD_DIM)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16 and root_feat.is_cuda):
            z_root = self.root_stem(rf)[:, None, :]
            z_jnt = self.joint_stem(torch.cat([jp, jf, pd], -1))
            x = torch.cat([z_root, z_jnt], 1)
            bias = self.tree_bias(tree_dist, tree_rel, joint_mask=joint_mask, dtype=x.dtype)
            for blk in self.blocks:
                x = blk(x, bias)
            h = self.out_norm(x)
            h_root, h_jnt = h[:, 0], h[:, 1:]
            r_raw = self.root_head(h_root)
            j_raw = self.joint_head(h_jnt)
            if joint_mask is not None:
                m = joint_mask.to(h_jnt.dtype)[..., None]
                h_pool = (h_jnt * m).sum(1) / m.sum(1).clamp_min(1.0)
            else:
                h_pool = h_jnt.mean(1)
            f_raw = self.force_head(torch.cat([h_root, h_pool], -1))

        root_d = self.root_delta_norm.inverse(r_raw.float())
        joint_d = self.joint_delta_norm.inverse(j_raw.float())
        if joint_mask is not None:
            joint_d = joint_d.masked_fill(~joint_mask[..., None], 0.0)
        f = f_raw.float()
        mean = F.softplus(f[:, 0:2])
        peak = mean + F.softplus(f[:, 2:4])
        peak_h = F.softplus(f[:, 8:10])
        cop = torch.tanh(f[:, 10:14]) if self.cop_tanh else f[:, 10:14]
        forces = torch.cat([mean, peak, f[:, 4:8], peak_h, cop], 1)
        return root_d, joint_d, forces

    def predict(self, spec: KinTreeSpec, qpos: torch.Tensor, qvel: torch.Tensor,
                ctrl: torch.Tensor, ctrl_prev: torch.Tensor,
                kp: torch.Tensor | None = None, kd: torch.Tensor | None = None,
                imp_state: torch.Tensor | None = None,
                xpos: torch.Tensor | None = None, vel: torch.Tensor | None = None):
        """One differentiable control step on ``spec``: (qpos1, qvel1, forces)."""
        B = qpos.shape[0]
        rf = kt_root_features(spec, qpos, qvel)
        jf = kt_joint_features(spec, qpos, qvel, xpos=xpos, vel=vel, imp_state=imp_state)
        pd = kt_pd_features(spec, qpos, qvel, ctrl, ctrl_prev, kp=kp, kd=kd)
        jp = spec.phys_tokens[None].expand(B, -1, -1)
        root_d, joint_d, forces = self(rf, jp, jf, pd, spec.tree_dist, spec.tree_rel)
        qpos1, qvel1 = kt_integrate(spec, qpos, qvel, root_d, joint_d, semi_implicit=self.semi_implicit)
        return qpos1, qvel1, forces

    def step_loss(self, spec: KinTreeSpec, qpos: torch.Tensor, qvel: torch.Tensor,
                  ctrl: torch.Tensor, ctrl_prev: torch.Tensor,
                  qpos_true: torch.Tensor, qvel_true: torch.Tensor, force_true: torch.Tensor,
                  kp: torch.Tensor | None = None, kd: torch.Tensor | None = None,
                  imp_state: torch.Tensor | None = None, beta: float = 1.0):
        """One autoregressive WM loss step (exact same-timestep state error + FK body pos MSE + force losses)."""
        qpos1, qvel1, force = self.predict(spec, qpos, qvel, ctrl, ctrl_prev, kp=kp, kd=kd, imp_state=imp_state)
        r_err, j_err = kt_delta(spec, qpos_true, qvel_true, qpos1, qvel1, semi_implicit=False)
        r_sd = self.root_err_sd if self.semi_implicit else self.root_delta_norm.sd
        j_sd = self.joint_err_sd if self.semi_implicit else self.joint_delta_norm.sd
        l_state = 0.5 * (huber(r_err / r_sd, beta) + huber(j_err / j_sd, beta))
        with torch.no_grad():
            xpos_t, _, _, _ = kintree_fk(spec, qpos_true)
        xpos_p, _, _, _ = kintree_fk(spec, qpos1)
        pidx = spec.phys_body_idx
        l_seg = ((xpos_p[:, pidx] - xpos_t[:, pidx]) / spec.leg_length).pow(2).sum(-1).mean()
        e_f = (force - force_true) * 10.0
        l_v = huber(e_f[:, VERTICAL], beta) / 100.0
        l_h = huber(e_f[:, HORIZONTAL], beta) / 100.0
        l_c = masked_huber(e_f[:, COP], cop_mask(force_true), beta) / 100.0
        return qpos1, qvel1, l_state, l_seg, l_v, l_h, l_c


class KinTreeCritic(nn.Module):
    """Variable-DoF kinematic-tree value function V(s, goal) -> scalar per world."""

    def __init__(self, k_goal: int = 10, d: int = 192, heads: int = 4, ffn: int = 512, n_layers: int = 2,
                 bf16: bool = True):
        super().__init__()
        self.k_goal = k_goal
        self.bf16 = bf16
        self.root_norm = Standardizer(ROOT_FEAT_DIM)
        self.root_goal_norm = Standardizer(k_goal * ROOT_GOAL_DIM)
        self.phys_norm = Standardizer(PHYS_DIM)
        self.joint_norm = Standardizer(JOINT_PROPRIO_DIM)
        self.joint_goal_norm = Standardizer(k_goal * JOINT_GOAL_DIM)

        self.root_stem = nn.Sequential(nn.Linear(ROOT_FEAT_DIM + k_goal * ROOT_GOAL_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.joint_stem = nn.Sequential(
            nn.Linear(PHYS_DIM + JOINT_FEAT_DIM + k_goal * JOINT_GOAL_DIM, d), nn.SiLU(), nn.Linear(d, d)
        )
        self.tree_bias = TreeBiasEncoder(heads)
        self.blocks = nn.ModuleList([TreeAttentionBlock(d, heads, ffn) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d)
        self.val_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1))

    def forward(self, root_feat: torch.Tensor, root_goal: torch.Tensor,
                joint_phys: torch.Tensor, joint_feat: torch.Tensor, joint_goal: torch.Tensor,
                tree_dist: torch.Tensor, tree_rel: torch.Tensor,
                joint_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N = joint_feat.shape[:2]
        rf = self.root_norm(root_feat)
        rg = self.root_goal_norm(root_goal.reshape(B, -1))
        jp = self.phys_norm(joint_phys.reshape(-1, PHYS_DIM)).reshape(B, N, PHYS_DIM)
        jf = _norm_joint_feat(joint_feat, self.joint_norm)
        jg = self.joint_goal_norm(joint_goal.reshape(B * N, -1)).reshape(B, N, -1)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16 and root_feat.is_cuda):
            x = torch.cat([
                self.root_stem(torch.cat([rf, rg], -1))[:, None, :],
                self.joint_stem(torch.cat([jp, jf, jg], -1)),
            ], 1)
            bias = self.tree_bias(tree_dist, tree_rel, joint_mask=joint_mask, dtype=x.dtype)
            for blk in self.blocks:
                x = blk(x, bias)
            h = self.out_norm(x)
            h_root, h_jnt = h[:, 0], h[:, 1:]
            if joint_mask is not None:
                m = joint_mask.to(h_jnt.dtype)[..., None]
                h_pool = (h_jnt * m).sum(1) / m.sum(1).clamp_min(1.0)
            else:
                h_pool = h_jnt.mean(1)
            v = self.val_head(torch.cat([h_root, h_pool], -1)).squeeze(-1)
        return v.float()


def rig_body_cond(spec: KinTreeSpec, batch: int) -> torch.Tensor:
    """[B, 1 + 8*n_act] dimensionless body conditioning vector for per-topology MLP WM/Critic
    (log(M/70) + per-joint sub_mass, sub_com(3), eff_I, armature, kp0, tau_max)."""
    import math

    s = torch.tensor([math.log(max(spec.mass / 70.0, 1e-3))], device=spec.kp0.device, dtype=torch.float32)
    j = spec.phys_tokens[:, list(BODY_COND_COLS)].reshape(-1)
    return torch.cat([s, j], 0)[None].expand(batch, -1)


class _ResMlp(nn.Module):
    """Fast LayerNorm + SiLU residual MLP world-model backbone."""

    def __init__(self, d_in: int, hidden: tuple[int, ...], d_out: int):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(d_in, hidden[0]), nn.LayerNorm(hidden[0]), nn.SiLU())
        blocks = []
        for h0, h1 in zip(hidden, hidden[1:]):
            blocks.append(nn.Sequential(nn.Linear(h0, h1), nn.LayerNorm(h1), nn.SiLU()))
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(hidden[-1], d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            y = blk(h)
            h = h + y if y.shape == h.shape else y
        return self.head(h)


class RigMlpWorldModel(nn.Module):
    """Fast dense per-topology MLP differentiable world model (discarded at deployment!).

    Standardizes only continuous proprioceptive, PD-torque, and body-conditioning inputs; passes
    both ends of the 32-substep impedance ramp ``(imp_prev, imp_new)`` and binary ``joint_mask``
    UNNORMALIZED so warmup std=0 can never saturate channels. Supports optional ``input_noise`` on
    standardized state features for autoregressive H=32 stability.
    """

    def __init__(self, n_act: int, hidden: tuple[int, ...] = (2048, 2048, 2048),
                 bf16: bool = True, cop_tanh: bool = True, semi_implicit: bool = True):
        super().__init__()
        self.n_act = n_act
        self.bf16 = bf16
        self.cop_tanh = cop_tanh
        self.semi_implicit = semi_implicit
        self.d_state = ROOT_FEAT_DIM + n_act * JOINT_PROPRIO_DIM
        self.d_std = self.d_state + n_act * JOINT_PD_RAMP_DIM + (1 + BODY_COND_PER_ACT * n_act)
        self.d_raw = 5 * n_act  # imp_prev (2*n_act) + imp_new (2*n_act) + active joint_mask (n_act)
        self.d_in = self.d_std + self.d_raw
        self.d_delta = 12 + 2 * n_act
        self.in_norm = Standardizer(self.d_std)
        self.delta_norm = Standardizer(self.d_delta)
        self.register_buffer("err_sd", torch.ones(self.d_delta), persistent=False)
        self.net = _ResMlp(self.d_in, hidden, self.d_delta + FORCE_SIZE)

    def pack_inputs(
        self,
        spec: KinTreeSpec,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        ctrl: torch.Tensor,
        ctrl_prev: torch.Tensor,
        kp0: torch.Tensor,
        kd0: torch.Tensor,
        kp1: torch.Tensor,
        kd1: torch.Tensor,
        imp_prev: torch.Tensor,
        imp_new: torch.Tensor,
        xpos: torch.Tensor | None = None,
        vel: torch.Tensor | None = None,
        leg_length: torch.Tensor | None = None,
        foot_boxes: torch.Tensor | None = None,
        tau_max: torch.Tensor | None = None,
        body_cond: torch.Tensor | None = None,
        joint_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = qpos.shape[0]
        rf = kt_root_features(spec, qpos, qvel, leg_length=leg_length, foot_boxes=foot_boxes)
        jf = kt_joint_features(spec, qpos, qvel, xpos=xpos, vel=vel, leg_length=leg_length)[..., :JOINT_PROPRIO_DIM].reshape(B, -1)
        pd = kt_pd_ramp_features(spec, qpos, qvel, ctrl, ctrl_prev, kp0, kd0, kp1, kd1, tau_max=tau_max).reshape(B, -1)
        bc = rig_body_cond(spec, B) if body_cond is None else body_cond
        x_std = torch.cat([rf, jf, pd, bc], -1)
        jm = (torch.ones(B, self.n_act, device=qpos.device, dtype=qpos.dtype) if joint_mask is None
              else joint_mask.to(qpos.dtype))
        x_raw = torch.cat([imp_prev.reshape(B, -1), imp_new.reshape(B, -1), jm], -1)
        return x_std, x_raw

    def predict(
        self,
        spec: KinTreeSpec,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        ctrl: torch.Tensor,
        ctrl_prev: torch.Tensor,
        kp0: torch.Tensor,
        kd0: torch.Tensor,
        kp1: torch.Tensor,
        kd1: torch.Tensor,
        imp_prev: torch.Tensor,
        imp_new: torch.Tensor,
        xpos: torch.Tensor | None = None,
        vel: torch.Tensor | None = None,
        leg_length: torch.Tensor | None = None,
        foot_boxes: torch.Tensor | None = None,
        tau_max: torch.Tensor | None = None,
        body_cond: torch.Tensor | None = None,
        joint_mask: torch.Tensor | None = None,
        input_noise: float = 0.0,
    ):
        x_std, x_raw = self.pack_inputs(
            spec, qpos, qvel, ctrl, ctrl_prev, kp0, kd0, kp1, kd1, imp_prev, imp_new,
            xpos=xpos, vel=vel, leg_length=leg_length, foot_boxes=foot_boxes,
            tau_max=tau_max, body_cond=body_cond, joint_mask=joint_mask,
        )
        xn = self.in_norm(x_std)
        if input_noise > 0.0:
            noise = input_noise * torch.randn(xn.shape[0], self.d_state, device=xn.device, dtype=xn.dtype)
            xn = torch.cat([xn[:, :self.d_state] + noise, xn[:, self.d_state:]], -1)
        x = torch.cat([xn, x_raw], -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16 and x.is_cuda):
            out = self.net(x)
        out = out.float()
        d_raw, f = out[:, :self.d_delta], out[:, self.d_delta:]
        d_phys = self.delta_norm.inverse(d_raw)
        root_d = d_phys[:, :12]
        joint_d = d_phys[:, 12:].reshape(-1, self.n_act, 2)
        mean = F.softplus(f[:, 0:2])
        peak = mean + F.softplus(f[:, 2:4])
        peak_h = F.softplus(f[:, 8:10])
        cop = torch.tanh(f[:, 10:14]) if self.cop_tanh else f[:, 10:14]
        forces = torch.cat([mean, peak, f[:, 4:8], peak_h, cop], 1)
        qpos1, qvel1 = kt_integrate(spec, qpos, qvel, root_d, joint_d, semi_implicit=self.semi_implicit,
                                    leg_length=leg_length)
        return qpos1, qvel1, forces

    def step_loss(
        self,
        spec: KinTreeSpec,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        ctrl: torch.Tensor,
        ctrl_prev: torch.Tensor,
        qpos_true: torch.Tensor,
        qvel_true: torch.Tensor,
        force_true: torch.Tensor,
        kp0: torch.Tensor,
        kd0: torch.Tensor,
        kp1: torch.Tensor,
        kd1: torch.Tensor,
        imp_prev: torch.Tensor,
        imp_new: torch.Tensor,
        xpos0: torch.Tensor | None = None,
        vel0: torch.Tensor | None = None,
        seg_true: torch.Tensor | None = None,
        body_pos: torch.Tensor | None = None,
        body_rot: torch.Tensor | None = None,
        fk_b_jpos: torch.Tensor | None = None,
        leg_length: torch.Tensor | None = None,
        foot_boxes: torch.Tensor | None = None,
        tau_max: torch.Tensor | None = None,
        body_cond: torch.Tensor | None = None,
        joint_mask: torch.Tensor | None = None,
        input_noise: float = 0.0,
        beta: float = 1.0,
        return_extra: bool = False,
    ):
        if xpos0 is None or vel0 is None:
            xpos0, _, vel0, _ = kintree_fk(spec, qpos, qvel, body_pos=body_pos, body_rot=body_rot, fk_b_jpos=fk_b_jpos)
        qpos1, qvel1, force = self.predict(
            spec, qpos, qvel, ctrl, ctrl_prev, kp0, kd0, kp1, kd1, imp_prev, imp_new,
            xpos=xpos0, vel=vel0, leg_length=leg_length, foot_boxes=foot_boxes,
            tau_max=tau_max, body_cond=body_cond, joint_mask=joint_mask, input_noise=input_noise,
        )
        r_err, j_err = kt_delta(spec, qpos_true, qvel_true, qpos1, qvel1, semi_implicit=False, leg_length=leg_length)
        err = torch.cat([r_err, j_err.reshape(qpos.shape[0], -1)], -1)
        sd = self.err_sd if self.semi_implicit else self.delta_norm.sd
        l_state = huber(err / sd, beta)
        pidx = spec.phys_body_idx
        if seg_true is None:
            with torch.no_grad():
                xpos_t, _, _, _ = kintree_fk(spec, qpos_true, body_pos=body_pos, body_rot=body_rot, fk_b_jpos=fk_b_jpos)
                seg_true = xpos_t[:, pidx]
        xpos_p, xmat_p, vel_p, ang_p = kintree_fk(spec, qpos1, qvel1, body_pos=body_pos, body_rot=body_rot, fk_b_jpos=fk_b_jpos)
        L_scale = spec.leg_length if leg_length is None else leg_length.reshape(-1, 1, 1)
        l_seg = ((xpos_p[:, pidx] - seg_true) / L_scale).pow(2).sum(-1).mean()
        e_f = (force - force_true) * 10.0
        l_v = huber(e_f[:, VERTICAL], beta) / 100.0
        l_h = huber(e_f[:, HORIZONTAL], beta) / 100.0
        l_c = masked_huber(e_f[:, COP], cop_mask(force_true), beta) / 100.0
        if return_extra:
            return qpos1, qvel1, xpos_p, xmat_p, vel_p, ang_p, force, l_state, l_seg, l_v, l_h, l_c
        return qpos1, qvel1, xpos_p, vel_p, l_state, l_seg, l_v, l_h, l_c


class RigMlpCritic(nn.Module):
    """Fast dense per-topology MLP value function V(s, goal) (discarded at deployment!).

    Keeps impedance state & active joint_mask UNNORMALIZED and exposes ``forward_packed`` for fast
    multi-epoch minibatch TD(lambda) updates.
    """

    def __init__(self, n_act: int, k_goal: int = 10, hidden: tuple[int, ...] = (512, 512, 256), bf16: bool = True):
        super().__init__()
        self.n_act = n_act
        self.k_goal = k_goal
        self.bf16 = bf16
        self.d_std = (ROOT_FEAT_DIM + k_goal * ROOT_GOAL_DIM
                      + n_act * (JOINT_PROPRIO_DIM + k_goal * JOINT_GOAL_DIM) + (1 + BODY_COND_PER_ACT * n_act))
        self.d_raw = 3 * n_act  # imp_state (2*n_act) + joint_mask (n_act)
        self.d_in = self.d_std + self.d_raw
        self.in_norm = Standardizer(self.d_std)
        self.net = _ResMlp(self.d_in, hidden, 1)

    def pack_split(
        self,
        spec: KinTreeSpec,
        rf: torch.Tensor,
        rg: torch.Tensor,
        jf: torch.Tensor,
        jg: torch.Tensor,
        body_cond: torch.Tensor | None = None,
        joint_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = rf.shape[0]
        bc = rig_body_cond(spec, B) if body_cond is None else body_cond
        jf_prop = jf[..., :JOINT_PROPRIO_DIM].reshape(B, -1)
        jf_imp = jf[..., JOINT_PROPRIO_DIM:].reshape(B, -1)
        x_std = torch.cat([rf, rg.reshape(B, -1), jf_prop, jg.reshape(B, -1), bc], -1)
        jm = (torch.ones(B, self.n_act, device=rf.device, dtype=rf.dtype) if joint_mask is None
              else joint_mask.to(rf.dtype))
        x_raw = torch.cat([jf_imp, jm], -1)
        return x_std, x_raw

    def forward_packed(self, x_std: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.in_norm(x_std), x_raw], -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16 and x.is_cuda):
            v = self.net(x).squeeze(-1)
        return v.float()

    def forward(
        self,
        spec: KinTreeSpec,
        rf: torch.Tensor,
        rg: torch.Tensor,
        jf: torch.Tensor,
        jg: torch.Tensor,
        body_cond: torch.Tensor | None = None,
        joint_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_std, x_raw = self.pack_split(spec, rf, rg, jf, jg, body_cond=body_cond, joint_mask=joint_mask)
        return self.forward_packed(x_std, x_raw)


def pad_kintree_batch(items: list[dict]) -> dict:
    """Collate a list of single-rig dicts (with different N_J) into one padded heterogeneous batch with ``joint_mask``."""
    N_max = max(it["joint_phys"].shape[1] for it in items)
    dev = items[0]["joint_phys"].device
    out = {}
    for k in ("root_feat", "root_goal"):
        if k in items[0]:
            out[k] = torch.cat([it[k] for it in items], 0)
    B_tot = sum(it["joint_phys"].shape[0] for it in items)
    mask = torch.zeros(B_tot, N_max, device=dev, dtype=torch.bool)
    dist = torch.full((B_tot, 1 + N_max, 1 + N_max), MAX_TREE_DIST, device=dev, dtype=torch.long)
    rel = torch.full((B_tot, 1 + N_max, 1 + N_max), 5, device=dev, dtype=torch.long)

    def _pad_j(key):
        if key not in items[0]:
            return
        tail = items[0][key].shape[2:]
        buf = torch.zeros(B_tot, N_max, *tail, device=dev, dtype=items[0][key].dtype)
        row = 0
        for it in items:
            b, n = it[key].shape[:2]
            buf[row:row + b, :n] = it[key]
            row += b
        out[key] = buf

    for k in ("joint_phys", "joint_feat", "joint_goal", "joint_pd"):
        _pad_j(k)
    row = 0
    for it in items:
        b, n = it["joint_phys"].shape[:2]
        mask[row:row + b, :n] = True
        d_i = it["tree_dist"]
        r_i = it["tree_rel"]
        if d_i.ndim == 2:
            d_i = d_i[None].expand(b, -1, -1)
            r_i = r_i[None].expand(b, -1, -1)
        dist[row:row + b, :1 + n, :1 + n] = d_i
        rel[row:row + b, :1 + n, :1 + n] = r_i
        row += b
    out["joint_mask"] = mask
    out["tree_dist"] = dist
    out["tree_rel"] = rel
    return out
