"""Core verification tests for Kin-Pi physics normalizations, retargeting, and 960 Hz tracking."""

from __future__ import annotations

from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from kinpi.kintree import KinTreeSpec, kintree_fk
from kinpi.kintree_eval import KinTreeTracker
from kinpi.kintree_models import KinTreePolicy
from kinpi.kintree_variants import make_froude_scaled_models
from kinpi.retarget import retarget_clip

REPO = Path(__file__).resolve().parent.parent
SAMPLE_XML = REPO / "assets" / "sample_humanoid" / "body.xml"
SAMPLE_WALK = REPO / "assets" / "samples" / "walk.npz"


def test_z2_hinge_sign_equivariance():
    """Flipping arbitrary hinge axis signs sigma_i in {+1, -1} must produce exact 0.00 rad action discrepancy."""
    torch.manual_seed(0)
    m = mj.MjModel.from_xml_path(str(SAMPLE_XML))
    spec = KinTreeSpec.from_model(m, name="human", device="cpu")
    pol = KinTreePolicy(k_goal=10, d=64, heads=4, ffn=128, n_layers=2, impedance=True, bf16=False, policy_version=3).eval()

    z = np.load(SAMPLE_WALK)
    rq = torch.tensor(z["qpos"][:11], dtype=torch.float32)
    rv = torch.tensor(z["qvel"][:11], dtype=torch.float32)

    q_cur = rq[0:1].clone()
    v_cur = rv[0:1].clone()
    imp = torch.zeros(1, spec.n_act, 2)

    with torch.no_grad():
        a1, imp1, _ = pol.act_for_spec(spec, q_cur, v_cur, rq[1:11][None], rv[1:11][None], imp_state=imp)

    # Flip half of all actuated hinge axes in the MuJoCo model and negate corresponding angles/velocities/limits
    rng = np.random.default_rng(7)
    signs = rng.choice([-1.0, 1.0], size=spec.n_act).astype(np.float32)
    signs_t = torch.tensor(signs, dtype=torch.float32)

    m_flip = mj.MjModel.from_xml_path(str(SAMPLE_XML))
    act_jnt = np.asarray(spec.act_jnt)
    for i, jid in enumerate(act_jnt):
        if signs[i] < 0:
            m_flip.jnt_axis[jid] *= -1.0
            lo, hi = float(m_flip.jnt_range[jid, 0]), float(m_flip.jnt_range[jid, 1])
            m_flip.jnt_range[jid, 0], m_flip.jnt_range[jid, 1] = -hi, -lo
    spec_flip = KinTreeSpec.from_model(m_flip, name="human_flip", device="cpu")

    q_cur_f = q_cur.clone()
    v_cur_f = v_cur.clone()
    rq_f = rq[1:11].clone()
    rv_f = rv[1:11].clone()
    q_cur_f[:, spec.act_qpos_idx] *= signs_t
    v_cur_f[:, spec.act_dof_idx] *= signs_t
    rq_f[:, spec.act_qpos_idx] *= signs_t
    rv_f[:, spec.act_dof_idx] *= signs_t

    with torch.no_grad():
        a2, imp2, _ = pol.act_for_spec(spec_flip, q_cur_f, v_cur_f, rq_f[None], rv_f[None], imp_state=imp)

    # Equivariant position action: a2 * signs == a1; invariant impedance: imp2 == imp1
    pos_err = float((a2 * signs_t[None] - a1).abs().max())
    imp_err = float((imp2 - imp1).abs().max())
    assert pos_err < 1e-5, f"Z2^N equivariance violated: max pos err = {pos_err:.2e}"
    assert imp_err < 1e-5, f"Z2^N impedance invariance violated: max imp err = {imp_err:.2e}"


def test_buckingham_pi_froude_scale_invariance():
    """Froude-scaled physical copies (s=0.85, 1.0, 1.15) must yield identical dimensionless physical tokens."""
    models, specs, scales = make_froude_scaled_models(SAMPLE_XML, [0.85, 1.0, 1.15], name="human")
    assert len(models) == 3
    ref_tok = specs[0].pol_phys_tokens
    for sp, sc in zip(specs[1:], scales[1:]):
        diff = float((sp.pol_phys_tokens - ref_tok).abs().max())
        assert diff < 1e-3, f"Buckingham-Pi tokens drifted at scale {sc}: max diff = {diff:.4f}"


def test_kintree_fk_matches_mujoco():
    """Differentiable PyTorch kintree_fk must match MuJoCo mj_kinematics to < 1e-5 m."""
    m = mj.MjModel.from_xml_path(str(SAMPLE_XML))
    d = mj.MjData(m)
    spec = KinTreeSpec.from_model(m, name="human", device="cpu")
    z = np.load(SAMPLE_WALK)
    q = z["qpos"][10].astype(np.float32)
    d.qpos[:] = q
    mj.mj_kinematics(m, d)
    xpos, xmat, _, _ = kintree_fk(spec, torch.tensor(q[None]))
    pos_err = float(np.abs(xpos[0].numpy() - d.xpos).max())
    rot_err = float(np.abs(xmat[0].numpy().reshape(-1, 9) - d.xmat).max())
    assert pos_err < 1e-5, f"FK position mismatch: {pos_err}"
    assert rot_err < 1e-5, f"FK rotation mismatch: {rot_err}"


def test_retarget_and_zero_action_smoke():
    """Self-retarget + short 960 Hz rollout runs cleanly on CPU with finite outputs."""
    m = mj.MjModel.from_xml_path(str(SAMPLE_XML))
    spec = KinTreeSpec.from_model(m, name="human", device="cpu")
    z = np.load(SAMPLE_WALK)
    res_ret = retarget_clip(spec, spec, z["qpos"][:15], iters=20, robot_model=m)
    assert res_ret["qpos"].shape == (15, m.nq)
    assert np.isfinite(res_ret["qpos"]).all()

    tracker = KinTreeTracker(SAMPLE_XML, checkpoint=None, name="human", device="cpu")
    out = tracker.rollout(z["qpos"][:15], z["qvel"][:15], record_qpos=True)
    assert np.isfinite(out["err_cm"])
    assert out["sim_qpos"].shape[1] == m.nq


def test_lca_pelvis_rerooting():
    """Torso-rooted bipeds must automatically canonicalize policy topology onto the pelvis LCA."""
    xml = """
    <mujoco model="inverted_biped">
      <option timestep="0.0010416667"/>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 0.05"/>
        <body name="Trunk" pos="0 0 1.0">
          <freejoint/>
          <geom type="box" size="0.12 0.14 0.18" mass="12"/>
          <body name="Waist" pos="0 0 -0.22">
            <joint name="waist_yaw" type="hinge" axis="0 0 1" limited="true" range="-1 1"/>
            <geom type="box" size="0.10 0.12 0.06" mass="6"/>
            <body name="left_hip" pos="0 0.10 -0.06">
              <joint name="l_hip_pitch" type="hinge" axis="0 1 0" limited="true" range="-1.5 1.5"/>
              <geom type="capsule" fromto="0 0 0 0 0 -0.35" size="0.045" mass="4"/>
              <body name="left_foot_link" pos="0 0 -0.35">
                <joint name="l_ankle_pitch" type="hinge" axis="0 1 0" limited="true" range="-0.8 0.8"/>
                <geom type="box" pos="0.03 0 -0.02" size="0.09 0.04 0.02" mass="1"/>
              </body>
            </body>
            <body name="right_hip" pos="0 -0.10 -0.06">
              <joint name="r_hip_pitch" type="hinge" axis="0 1 0" limited="true" range="-1.5 1.5"/>
              <geom type="capsule" fromto="0 0 0 0 0 -0.35" size="0.045" mass="4"/>
              <body name="right_foot_link" pos="0 0 -0.35">
                <joint name="r_ankle_pitch" type="hinge" axis="0 1 0" limited="true" range="-0.8 0.8"/>
                <geom type="box" pos="0.03 0 -0.02" size="0.09 0.04 0.02" mass="1"/>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
      <actuator>
        <general name="waist_yaw" joint="waist_yaw" biastype="affine" gainprm="80 0 0" biasprm="0 -80 -8" forcerange="-40 40"/>
        <general name="l_hip_pitch" joint="l_hip_pitch" biastype="affine" gainprm="120 0 0" biasprm="0 -120 -12" forcerange="-80 80"/>
        <general name="l_ankle_pitch" joint="l_ankle_pitch" biastype="affine" gainprm="60 0 0" biasprm="0 -60 -6" forcerange="-40 40"/>
        <general name="r_hip_pitch" joint="r_hip_pitch" biastype="affine" gainprm="120 0 0" biasprm="0 -120 -12" forcerange="-80 80"/>
        <general name="r_ankle_pitch" joint="r_ankle_pitch" biastype="affine" gainprm="60 0 0" biasprm="0 -60 -6" forcerange="-40 40"/>
      </actuator>
    </mujoco>
    """
    m = mj.MjModel.from_xml_string(xml)
    spec = KinTreeSpec.from_model(m, name="inverted_biped", device="cpu")
    assert spec.body_names[spec.root_body] == "Trunk"
    assert spec.body_names[spec.pelvis_body] == "Waist"
    assert spec.pelvis_body != spec.root_body

    pol = KinTreePolicy(k_goal=10, d=64, heads=4, ffn=128, n_layers=2, impedance=True, bf16=False, policy_version=3).eval()
    q0 = torch.tensor(m.qpos0[None], dtype=torch.float32)
    v0 = torch.zeros(1, m.nv, dtype=torch.float32)
    with torch.no_grad():
        a, imp, _ = pol.act_for_spec(spec, q0, v0, q0[:, None].repeat(1, 10, 1), v0[:, None].repeat(1, 10, 1))
    assert a.shape == (1, spec.n_act) and torch.isfinite(a).all()
    assert imp is not None and torch.isfinite(imp).all()
