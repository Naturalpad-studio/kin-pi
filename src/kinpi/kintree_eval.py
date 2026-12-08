"""Universal zero-shot CPU MuJoCo evaluator for KinTree-Pi checkpoints across ANY humanoid robot.

Drives any floating-base MJCF (humans, Unitree G1/R1/H1/H1-2, Booster T1, Fourier N1, Apptronik Apollo,
PAL Talos, Robotis OP3, Berkeley Humanoid, SkeletonTorque, locked-joint variants) at 960 Hz with a
30 Hz KinTreePolicy, linear PD target ramping, and universal absolute-zeta impedance (50 ms lag).
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from kinpi.feet import FORCE_SIZE
from kinpi.impedance import ABS_ZETA_RANGE, KP_RANGE
from kinpi.kintree import DT, G, KinTreeSpec, kintree_fk, kt_limb_gravity_offset
from kinpi.kintree_models import KinTreePolicy
from kinpi.kintree_variants import _subtree_mass_com, contract_tree_for_mask, detect_locked_state

SUBSTEPS = 32  # 960 Hz / 30 Hz
IMP_TAU = 0.05  # 50 ms first-order impedance lag
ACTION_CLIP = 1.5
ALPHA_CAP = 2.0


def universal_imp_target(a_imp: torch.Tensor, spec: KinTreeSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Map policy impedance output ``a_imp [..., n_act, 2]`` in [-1, 1] to (log_m_kp, log_abs_zeta).

    ``a_imp = 0`` maps to m_kp = 1.0 and abs_zeta = 1.0 (critically damped) on EVERY hinge of EVERY robot!
    """
    lk_lo, lk_hi = math.log(KP_RANGE[0]), math.log(KP_RANGE[1])
    lz_lo, lz_hi = math.log(ABS_ZETA_RANGE[0]), math.log(ABS_ZETA_RANGE[1])
    ak, az = a_imp[..., 0].clamp(-1.0, 1.0), a_imp[..., 1].clamp(-1.0, 1.0)
    log_mkp = torch.where(ak >= 0, ak * lk_hi, -ak * lk_lo)
    log_z = torch.where(az >= 0, az * lz_hi, -az * lz_lo)  # log(abs_zeta), 0 == zeta=1.0
    return log_mkp, log_z


def universal_imp_gains(log_mkp: torch.Tensor, log_z: torch.Tensor, spec: KinTreeSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert (log_m_kp, log_abs_zeta) to physical servo gains (kp, kd) using exact effective inertia I_eff."""
    kp = spec.kp0 * torch.exp(log_mkp)
    zeta = torch.exp(log_z)
    kd = 2.0 * zeta * torch.sqrt(kp * spec.eff_inertia)
    return kp, kd


class KinTreeTracker:
    """CPU MuJoCo 960 Hz rollout driver for ANY KinTreePolicy checkpoint (or zero-action PD baseline) on ANY MJCF."""

    def __init__(self, model_xml: Path, checkpoint: Path | dict | None = None, name: str = "robot",
                 foot_bodies: tuple[str, str] | None = None, device: str = "cpu",
                 mask_locked: bool | None = None):
        self.dev = torch.device(device)
        self.m = mj.MjModel.from_xml_path(str(model_xml))
        self.spec = KinTreeSpec.from_model(self.m, name=name, foot_bodies=foot_bodies, device=self.dev)
        self.zero_action = checkpoint is None
        if not self.zero_action:
            ck = torch.load(checkpoint, map_location=self.dev, weights_only=False) if isinstance(checkpoint, (str, Path)) else checkpoint
            arch = ck["kintree_arch"]
            pver = int(arch.get("policy_version", 1))
            self.policy_version = pver
            self.gravity_feedforward = bool(ck.get("gravity_feedforward", pver >= 2))
            self.policy = KinTreePolicy(
                k_goal=arch["k_goal"], d=arch["d"], heads=arch["heads"], ffn=arch["ffn"],
                n_layers=arch["n_layers"], impedance=arch.get("impedance", True), bf16=False,
                policy_version=pver,
            ).to(self.dev).eval()
            self.policy.load_state_dict(ck["policy"])
            self.k_goal = arch["k_goal"]
        else:
            self.policy_version = 2
            self.gravity_feedforward = True
            self.policy = None
            self.k_goal = 10

        caps = self.spec.alpha_cap if self.policy_version >= 2 else torch.full_like(self.spec.kp0, ALPHA_CAP)
        self.alpha = torch.minimum(self.spec.tau_max / self.spec.kp0, caps)
        self.act_indices = [
            a for a in range(self.m.nu)
            if self.m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT
            and self.m.jnt_type[int(self.m.actuator_trnid[a, 0])] == mj.mjtJoint.mjJNT_HINGE
        ]
        self.imp_alpha = 1.0 - math.exp(-DT / IMP_TAU)

        # Auto-detect equality-locked joints (unitree_g1_nowaist / nowrist) AND world-detached dummy
        # actuators (unitree_r1's 5 z=20m phantom bodies) and contract their tokens cleanly for v2!
        do_mask = (self.policy_version >= 2) if mask_locked is None else bool(mask_locked)
        if do_mask:
            active_np, q_lock_np = detect_locked_state(self.m, self.spec)
        else:
            active_np = np.ones(self.spec.n_act, dtype=bool)
            q_lock_np = self.spec.qpos0[self.spec.act_qpos_idx].cpu().numpy().astype(np.float32)
        self.active_np = active_np
        self.q_lock_np = q_lock_np
        self.q_lock = torch.tensor(q_lock_np, dtype=torch.float32, device=self.dev)
        if not active_np.all():
            if self.spec.pelvis_body != self.spec.root_body:
                raise NotImplementedError(
                    f"KinTreeTracker({name}): equality-locked/detached actuators ({int((~active_np).sum())}/{self.spec.n_act}) "
                    f"combined with inverted floating-base root (root_body={self.spec.root_body} != pelvis_body={self.spec.pelvis_body}) "
                    "is not supported; contract_tree_for_mask requires pelvis_body == root_body."
                )
            d0 = mj.MjData(self.m)
            mj.mj_resetData(self.m, d0)
            act_q_idx = self.spec.act_qpos_idx.cpu().numpy()
            d0.qpos[act_q_idx] = np.where(active_np, d0.qpos[act_q_idx], q_lock_np)
            mj.mj_forward(self.m, d0)
            M_full = np.zeros((self.m.nv, self.m.nv), dtype=np.float64)
            mj.mj_fullM(self.m, d0, M_full)
            eff_I_np = np.maximum(np.diag(M_full), 1e-6)[self.spec.act_dof_idx.cpu().numpy()].astype(np.float32)
            sub_m, sub_c = _subtree_mass_com(self.m, d0)
            td, tr, pt = contract_tree_for_mask(
                self.m, d0, self.spec, active_np, sub_m, sub_c,
                self.spec.kp0.cpu().numpy(), self.spec.tau_max.cpu().numpy(),
                self.spec.armature.cpu().numpy(), eff_I_np,
            )
            self.joint_mask = torch.tensor(active_np, dtype=torch.bool, device=self.dev)[None]
            self.tree_dist = torch.tensor(td, dtype=torch.long, device=self.dev)
            self.tree_rel = torch.tensor(tr, dtype=torch.long, device=self.dev)
            self.phys_tokens = torch.tensor(pt, dtype=torch.float32, device=self.dev)[None]
            self.n_active = int(active_np.sum())
        else:
            self.joint_mask = None
            self.tree_dist = self.spec.pol_tree_dist
            self.tree_rel = self.spec.pol_tree_rel
            self.phys_tokens = self.spec.pol_phys_tokens[None]
            self.n_active = self.spec.n_act

        # Foot side per body INCLUDING descendants (Foot + ToeBase, matching GpuRigSim & kinpi.feet!)
        self._foot_side = np.full(self.m.nbody, -1, dtype=np.int32)
        for b in range(1, self.m.nbody):
            cur = b
            while cur > 0:
                if cur == self.spec.foot_l:
                    self._foot_side[b] = 0
                    break
                if cur == self.spec.foot_r:
                    self._foot_side[b] = 1
                    break
                cur = int(self.m.body_parentid[cur])

    def _foot_contact_fz_bw(self, d: mj.MjData) -> tuple[float, float]:
        """Instantaneous left/right vertical foot contact force in body weights (Foot + ToeBase descendants)."""
        fl, fr = 0.0, 0.0
        buf = np.zeros(6, dtype=np.float64)
        bw = self.spec.mass * G
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(self.m.geom_bodyid[c.geom1]), int(self.m.geom_bodyid[c.geom2])
            if (b1 == 0) == (b2 == 0):
                continue
            body = b2 if b1 == 0 else b1
            sign = 1.0 if b1 == 0 else -1.0
            side = int(self._foot_side[body])
            if side < 0:
                continue
            mj.mj_contactForce(self.m, d, i, buf)
            # Contact frame row 0 is normal; transform local force to world z
            F_w = c.frame.reshape(3, 3).T @ (sign * buf[:3])
            if side == 0:
                fl += max(float(F_w[2]), 0.0)
            else:
                fr += max(float(F_w[2]), 0.0)
        return fl / bw, fr / bw

    @torch.no_grad()
    def act(
        self,
        qp_t: torch.Tensor,
        qv_t: torch.Tensor,
        rq: torch.Tensor,
        rv: torch.Tensor,
        log_mkp: torch.Tensor,
        log_z: torch.Tensor,
        xpos: torch.Tensor | None = None,
        xmat: torch.Tensor | None = None,
        vel: torch.Tensor | None = None,
        angvel: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Shared single-step policy call (pelvis-canonical when pelvis_body != root_body)."""
        if self.zero_action:
            return torch.zeros(1, self.spec.n_act, device=self.dev), None
        imp_st = torch.stack([log_mkp, log_z], -1)[None]
        a_pos, a_imp, _ = self.policy.act_for_spec(
            self.spec, qp_t, qv_t, rq, rv, imp_state=imp_st,
            xpos=xpos, xmat=xmat, vel=vel, angvel=angvel,
            joint_phys=self.phys_tokens, tree_dist=self.tree_dist, tree_rel=self.tree_rel,
            joint_mask=self.joint_mask,
        )
        return a_pos, a_imp

    @torch.no_grad()
    def rollout(self, ref_qpos: np.ndarray, ref_qvel: np.ndarray,
                fall_z_frac: float = 0.40, fall_tilt: float = 0.80,
                record_qpos: bool = False) -> dict:
        """Roll out one reference clip in exact 960 Hz CPU MuJoCo and return tracking + physics metrics."""
        m = self.m
        # Save original gains to restore after rollout
        orig_gain = m.actuator_gainprm[:, 0].copy()
        orig_bias1 = m.actuator_biasprm[:, 1].copy()
        orig_bias2 = m.actuator_biasprm[:, 2].copy()
        try:
            act_q_idx = self.spec.act_qpos_idx.cpu().numpy()
            act_v_idx = self.spec.act_dof_idx.cpu().numpy()
            ref_q = np.asarray(ref_qpos, dtype=np.float32).copy()
            ref_v = np.asarray(ref_qvel, dtype=np.float32).copy()
            if self.joint_mask is not None:
                # Pin equality-locked & world-detached joints in the reference to their exact physical lock angle
                # (prevents frame-0 equality impulses, fighting locked actuators, and unreachable error inflation).
                locked = ~self.active_np
                ref_q[:, act_q_idx[locked]] = self.q_lock_np[locked]
                ref_v[:, act_v_idx[locked]] = 0.0

            d = mj.MjData(m)
            T = len(ref_q)
            d.qpos[:] = ref_q[0]
            d.qvel[:] = ref_v[0]
            mj.mj_forward(m, d)

            ref_q_t = torch.tensor(ref_q, dtype=torch.float32, device=self.dev)
            ref_v_t = torch.tensor(ref_v, dtype=torch.float32, device=self.dev)

            ctrl_prev = ref_q[0, act_q_idx].copy()
            log_mkp = torch.zeros(self.spec.n_act, device=self.dev)
            log_z = torch.zeros(self.spec.n_act, device=self.dev)
            kp_prev, kd_prev = universal_imp_gains(log_mkp, log_z, self.spec)

            errs_m, root_xy_errs_m, peak_bws, mean_bws = [], [], [], []
            zetas = []
            sim_q = [d.qpos.copy()] if record_qpos else None
            fell = False
            steps_done = 0

            for t in range(T - 1):
                qp_t = torch.tensor(d.qpos[None], dtype=torch.float32, device=self.dev)
                qv_t = torch.tensor(d.qvel[None], dtype=torch.float32, device=self.dev)
                idx = [min(t + 1 + k, T - 1) for k in range(self.k_goal)]
                rq = ref_q_t[idx][None]
                rv = ref_v_t[idx][None]
                xpos_cur0, xmat_cur0, vel_cur0, ang_cur0 = kintree_fk(self.spec, qp_t, qv_t)
                a_pos, a_imp = self.act(
                    qp_t, qv_t, rq, rv, log_mkp, log_z,
                    xpos=xpos_cur0, xmat=xmat_cur0, vel=vel_cur0, angvel=ang_cur0,
                )

                if a_imp is not None:
                    t_mkp, t_z = universal_imp_target(a_imp[0], self.spec)
                    log_mkp = log_mkp + self.imp_alpha * (t_mkp - log_mkp)
                    log_z = log_z + self.imp_alpha * (t_z - log_z)
                    if self.joint_mask is not None:
                        log_mkp = torch.where(self.joint_mask[0], log_mkp, torch.zeros_like(log_mkp))
                        log_z = torch.where(self.joint_mask[0], log_z, torch.zeros_like(log_z))
                kp_new, kd_new = universal_imp_gains(log_mkp, log_z, self.spec)
                if self.joint_mask is not None:
                    zetas.append(torch.exp(log_z[self.joint_mask[0]]).cpu().numpy())
                else:
                    zetas.append(torch.exp(log_z).cpu().numpy())

                # PD target relative to next reference frame (+ active-kp limb gravity feedforward)
                q_base = ref_q_t[min(t + 1, T - 1), self.spec.act_qpos_idx]
                ctrl_t = q_base + self.alpha * a_pos[0].clamp(-ACTION_CLIP, ACTION_CLIP)
                if self.gravity_feedforward:
                    jm0 = self.joint_mask if self.joint_mask is not None else None
                    ctrl_t = ctrl_t + kt_limb_gravity_offset(
                        self.spec, xpos_cur0, xmat_cur0, kp=kp_new[None], joint_mask=jm0
                    )[0]
                if self.joint_mask is not None:
                    ctrl_t = torch.where(self.joint_mask[0], ctrl_t, self.q_lock)
                ctrl_new = ctrl_t.cpu().numpy()

                kp0_np, kd0_np = kp_prev.cpu().numpy(), kd_prev.cpu().numpy()
                kp1_np, kd1_np = kp_new.cpu().numpy(), kd_new.cpu().numpy()
                f_l_sub, f_r_sub = [], []
                for s in range(SUBSTEPS):
                    frac = (s + 1) / SUBSTEPS
                    c = ctrl_prev + frac * (ctrl_new - ctrl_prev)
                    kp_s = kp0_np + frac * (kp1_np - kp0_np)
                    kd_s = kd0_np + frac * (kd1_np - kd0_np)
                    for i, a_id in enumerate(self.act_indices):
                        d.ctrl[a_id] = c[i]
                        m.actuator_gainprm[a_id, 0] = kp_s[i]
                        m.actuator_biasprm[a_id, 1] = -kp_s[i]
                        m.actuator_biasprm[a_id, 2] = -kd_s[i]
                    mj.mj_step(m, d)
                    fl, fr = self._foot_contact_fz_bw(d)
                    f_l_sub.append(fl)
                    f_r_sub.append(fr)

                ctrl_prev = ctrl_new
                kp_prev, kd_prev = kp_new, kd_new
                steps_done += 1
                if sim_q is not None:
                    sim_q.append(d.qpos.copy())
                peak_bws.append(max(max(f_l_sub), max(f_r_sub)))
                mean_bws.append((float(np.mean(f_l_sub)), float(np.mean(f_r_sub))))

                # Tracking error across physical non-world bodies (mass >= 0.01 kg)
                xpos_cur, _, _, _ = kintree_fk(self.spec, torch.tensor(d.qpos[None], dtype=torch.float32, device=self.dev))
                xpos_ref, _, _, _ = kintree_fk(self.spec, ref_q_t[t + 1:t + 2])
                pidx = self.spec.phys_body_idx
                err_m = float((xpos_cur[0, pidx] - xpos_ref[0, pidx]).norm(dim=-1).mean())
                errs_m.append(err_m)
                pb = self.spec.pelvis_body
                root_xy_errs_m.append(float((xpos_cur[0, pb, :2] - xpos_ref[0, pb, :2]).norm()))

                # Fall check (dimensionless in leg_length L)
                dz = abs(float(d.qpos[2] - ref_q[t + 1, 2]))
                R_cur = d.xmat[self.spec.root_body].reshape(3, 3)
                d_tmp_R = np.zeros(9)
                mj.mju_quat2Mat(d_tmp_R, ref_q[t + 1, 3:7])
                tz_diff = abs(float(R_cur[2, 2] - d_tmp_R.reshape(3, 3)[2, 2]))
                if (not math.isfinite(err_m)) or dz > fall_z_frac * self.spec.leg_length or tz_diff > fall_tilt:
                    fell = True
                    break

            mbw = np.array(mean_bws) if mean_bws else np.zeros((1, 2))
            rate = float(np.max(np.maximum(np.diff(mbw, axis=0) / DT, 0.0))) if len(mbw) > 1 else 0.0
            z_arr = np.stack(zetas, 0) if zetas else np.ones((1, self.n_active))
            max_err_m = float(max(errs_m)) if errs_m else 9.99
            L_eval = float(self.spec.pol_leg_length)
            out = {
                "robot": self.spec.name,
                "n_act": self.spec.n_act,
                "n_active": self.n_active,
                "mass_kg": round(self.spec.mass, 2),
                "leg_length_m": round(L_eval, 3),
                "tracked": not fell,
                "tracked_pos_50cm": (not fell) and (max_err_m <= 0.50),
                "tracked_pos_05L": (not fell) and (max_err_m <= 0.50 * L_eval),
                "survival_frac": round(steps_done / max(T - 1, 1), 4),
                "err_cm": round(float(np.mean(errs_m)) * 100.0, 2) if errs_m else 999.0,
                "max_err_cm": round(max_err_m * 100.0, 2),
                "err_norm_L": round(float(np.mean(errs_m)) / L_eval, 4) if errs_m else 9.9,
                "max_err_norm_L": round(max_err_m / L_eval, 4),
                "root_xy_end_L": round(float(root_xy_errs_m[-1]) / L_eval, 4) if root_xy_errs_m else 9.9,
                "root_xy_max_L": round(float(max(root_xy_errs_m)) / L_eval, 4) if root_xy_errs_m else 9.9,
                "peak_bw": round(float(max(peak_bws)) if peak_bws else 0.0, 2),
                "rate_bw_s": round(rate, 1),
                "zeta_mean": round(float(z_arr.mean()), 3),
                "zeta_sat_share": round(float((z_arr >= 1.70).mean()), 4),
            }
            if sim_q is not None:
                out["sim_qpos"] = np.stack(sim_q, 0).astype(np.float32)
            return out
        finally:
            m.actuator_gainprm[:, 0] = orig_gain
            m.actuator_biasprm[:, 1] = orig_bias1
            m.actuator_biasprm[:, 2] = orig_bias2


def _studio_robot_model(model_xml: Path) -> mj.MjModel:
    """Load a robot MJCF with studio 3-point lighting, sky gradient, and checkered floor while keeping
    every robot mesh, material, and original color 100% intact."""
    import xml.etree.ElementTree as ET

    root = ET.parse(model_xml).getroot()
    # Resolve meshdir to absolute path so from_xml_string finds all STL/OBJ meshes
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    mdir = Path(comp.attrib["meshdir"]) if "meshdir" in comp.attrib else model_xml.parent
    if not mdir.is_absolute():
        mdir = (model_xml.parent / mdir).resolve()
    comp.attrib["meshdir"] = str(mdir)

    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    hl.attrib.update({"ambient": "0.34 0.36 0.39", "diffuse": "0.42 0.42 0.42", "specular": "0.18 0.18 0.18"})
    v_rgba = vis.find("rgba")
    if v_rgba is not None:
        v_rgba.attrib["haze"] = "0.84 0.87 0.91 1.0"

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    for tex in list(asset.findall("texture")):
        if tex.attrib.get("type") == "skybox":
            asset.remove(tex)
    ET.SubElement(asset, "texture", {
        "name": "_kt_sky", "type": "skybox", "builtin": "gradient",
        "rgb1": "0.91 0.93 0.96", "rgb2": "0.76 0.80 0.86", "width": "512", "height": "512",
    })
    ET.SubElement(asset, "texture", {
        "name": "_kt_grid_tex", "type": "2d", "builtin": "checker",
        "rgb1": "0.74 0.76 0.79", "rgb2": "0.66 0.68 0.72", "width": "512", "height": "512",
        "mark": "edge", "markrgb": "0.58 0.61 0.66",
    })
    ET.SubElement(asset, "material", {
        "name": "_kt_grid_mat", "texture": "_kt_grid_tex", "texrepeat": "1 1", "texuniform": "true", "reflectance": "0.04",
    })

    wb = root.find("worldbody")
    if wb is not None:
        ET.SubElement(wb, "light", {"pos": "6 -8 10", "dir": "-0.45 0.55 -1", "directional": "true",
                                    "diffuse": "0.56 0.54 0.52", "specular": "0.22 0.22 0.22"})
        ET.SubElement(wb, "light", {"pos": "-8 6 8", "dir": "0.55 -0.45 -1", "directional": "true",
                                    "diffuse": "0.26 0.30 0.35", "specular": "0.10 0.10 0.14"})
        for g in wb.findall("geom"):
            if g.attrib.get("type") == "plane":
                g.attrib["material"] = "_kt_grid_mat"
                g.attrib.pop("rgba", None)
                g.attrib["size"] = "40 40 0.05"
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def render_kintree_video(model_xml: Path, leg_length: float, ref_qpos: np.ndarray,
                         sim_qpos: np.ndarray, out_mp4: Path, width: int = 480, height: int = 544) -> None:
    """Render studio-lit side-by-side (Left: Reference | Right: KinTree-Pi) 30 Hz MP4 keeping each
    robot's original real colors & visual meshes, scaled cleanly to any robot's leg length L."""
    import os

    import imageio_ffmpeg

    os.environ.setdefault("MUJOCO_GL", "egl")
    m = _studio_robot_model(model_xml)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    d = mj.MjData(m)
    r = mj.Renderer(m, height, width)
    opt = mj.MjvOption()
    # Keep visual meshes in original colors (groups 0..2); hide green/transparent collision proxies (groups 3..5)
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0
    opt.geomgroup[4] = 0
    opt.geomgroup[5] = 0
    cam = mj.MjvCamera()
    cam.distance = max(1.2, 3.2 * (leg_length / 0.95))
    cam.elevation, cam.azimuth = -12.0, 120.0
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    w = imageio_ffmpeg.write_frames(str(out_mp4), (2 * width, height), fps=30, codec="libx264", pix_fmt_out="yuv420p", quality=8)
    w.send(None)
    try:
        for t in range(len(ref_qpos)):
            panels = []
            for q, failed in ((ref_qpos[t], False), (sim_qpos[min(t, len(sim_qpos) - 1)], t >= len(sim_qpos))):
                d.qpos[:] = q
                mj.mj_forward(m, d)
                cam.lookat[:] = [q[0], q[1], 0.9 * leg_length]
                r.update_scene(d, cam, scene_option=opt)
                img = r.render().copy()
                if failed:
                    img[:, :, 0] = np.minimum(255, img[:, :, 0].astype(int) + 60)
                panels.append(img)
            frame = np.concatenate(panels, 1)
            frame[:, width - 1:width + 1, :] = 180  # crisp center divider
            w.send(np.ascontiguousarray(frame))
    finally:
        w.close()
        r.close()
