"""Run zero-shot 960 Hz closed-loop MuJoCo tracking with a Kin-Pi checkpoint on any prepared humanoid.

Examples:
    python scripts/demo.py --checkpoint checkpoints/kinpi_scaled.pt
    python scripts/demo.py --checkpoint checkpoints/kinpi_scaled.pt --robot out/my_robot/body_mjw.xml --ref out/my_robot/walk.npz --video out/demo.mp4
    python scripts/demo.py --checkpoint checkpoints/kinpi_scaled.pt --viewer
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from kinpi.kintree_eval import KinTreeTracker, render_kintree_video


def _launch_viewer(model_xml: Path, sim_qpos: np.ndarray, fps: float = 30.0) -> None:
    import mujoco.viewer

    m = mj.MjModel.from_xml_path(str(model_xml))
    d = mj.MjData(m)
    dt = 1.0 / fps
    print("Launching interactive MuJoCo viewer (close window to exit)...")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        t = 0
        while viewer.is_running():
            t0 = time.perf_counter()
            d.qpos[:] = sim_qpos[t % len(sim_qpos)]
            mj.mj_forward(m, d)
            viewer.sync()
            t += 1
            sleep_s = dt - (time.perf_counter() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run 960 Hz zero-shot Kin-Pi tracking on any humanoid MJCF.")
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/kinpi_scaled.pt"),
                    help="Path to a Kin-Pi .pt checkpoint (omit with --zero-action for open-loop PD baseline).")
    ap.add_argument("--zero-action", action="store_true", help="Run open-loop reference PD baseline without a policy.")
    ap.add_argument("--robot", type=Path, default=Path("assets/sample_humanoid/body.xml"),
                    help="Path to a prepared 960 Hz humanoid MJCF (see scripts/prepare_robot.py).")
    ap.add_argument("--ref", type=Path, default=Path("assets/samples/walk.npz"),
                    help="Reference motion .npz containing 30 Hz qpos [T, nq] and qvel [T, nv].")
    ap.add_argument("--foot-bodies", nargs=2, metavar=("LEFT", "RIGHT"), default=None,
                    help="Optional explicit left/right foot body names (auto-detected by default).")
    ap.add_argument("--video", type=Path, default=None,
                    help="Optional path to save a side-by-side Reference vs. Kin-Pi MP4 video.")
    ap.add_argument("--viewer", action="store_true", help="Play the closed-loop rollout in the interactive MuJoCo viewer.")
    ap.add_argument("--device", default="cpu", help="Inference device (cpu or cuda:0).")
    args = ap.parse_args()

    ckpt = None if args.zero_action else args.checkpoint
    if ckpt is not None and not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt}\n"
            "Run `python scripts/download_weights.py` first to download released weights."
        )

    z = np.load(args.ref)
    ref_qpos = z["qpos"].astype(np.float32)
    ref_qvel = z["qvel"].astype(np.float32)

    foot_bodies = tuple(args.foot_bodies) if args.foot_bodies else None
    tracker = KinTreeTracker(
        args.robot,
        checkpoint=ckpt,
        name=args.robot.parent.name,
        foot_bodies=foot_bodies,
        device=args.device,
    )
    sp = tracker.spec
    print(
        f"Loaded {sp.name}: mass={sp.mass:.1f} kg, L={sp.pol_leg_length:.2f} m, "
        f"active_dofs={tracker.n_active}/{sp.n_act}, "
        f"pelvis={sp.body_names[sp.pelvis_body]} (root={sp.body_names[sp.root_body]}), "
        f"feet=({sp.body_names[sp.foot_l]}, {sp.body_names[sp.foot_r]})"
    )

    need_q = bool(args.video or args.viewer)
    res = tracker.rollout(ref_qpos, ref_qvel, record_qpos=need_q)
    sim_q = res.pop("sim_qpos", None)
    print(json.dumps(res, indent=2))

    if args.video is not None and sim_q is not None:
        render_kintree_video(args.robot, float(sp.pol_leg_length), ref_qpos, sim_q, args.video)
        print(f"Saved side-by-side video -> {args.video}")

    if args.viewer and sim_q is not None:
        _launch_viewer(args.robot, sim_q)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
