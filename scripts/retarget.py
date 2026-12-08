"""Retarget a human reference motion (.npz) onto any prepared humanoid MJCF in Froude time.

Examples:
    python scripts/retarget.py --robot out/my_robot/body_mjw.xml --clip assets/samples/walk.npz --out out/my_robot/walk.npz
    python scripts/retarget.py --robot out/my_robot/body_mjw.xml --clip-dir assets/samples --out-dir out/my_robot/refs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from kinpi.kintree import KinTreeSpec
from kinpi.retarget import retarget_clip


def _retarget_one(
    human_spec: KinTreeSpec,
    robot_spec: KinTreeSpec,
    robot_model: mj.MjModel,
    clip_npz: Path,
    out_npz: Path,
    iters: int,
) -> dict:
    z = np.load(clip_npz)
    human_qpos = z["qpos"].astype(np.float32)
    res = retarget_clip(
        human_spec,
        robot_spec,
        human_qpos,
        iters=iters,
        robot_model=robot_model,
    )
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        qpos=res["qpos"].astype(np.float32),
        qvel=res["qvel"].astype(np.float32),
        fps=np.int32(30),
    )
    metrics = {k: v for k, v in res.items() if k not in ("qpos", "qvel", "landmarks_used")}
    metrics["frames"] = int(len(res["qpos"]))
    metrics["out"] = str(out_npz)
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Retarget human motion clips onto any prepared humanoid in Froude time.")
    ap.add_argument("--robot", type=Path, required=True, help="Path to prepared target robot MJCF (body_mjw.xml).")
    ap.add_argument("--source-xml", type=Path, default=Path("assets/sample_humanoid/body.xml"),
                    help="Source human MJCF matching the input clip format.")
    ap.add_argument("--clip", type=Path, default=None, help="Single input human clip .npz.")
    ap.add_argument("--out", type=Path, default=None, help="Output retargeted .npz (for --clip).")
    ap.add_argument("--clip-dir", type=Path, default=None, help="Directory of human .npz clips for batch retargeting.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for batch retargeting.")
    ap.add_argument("--foot-bodies", nargs=2, metavar=("LEFT", "RIGHT"), default=None,
                    help="Optional explicit left/right foot body names on the target robot.")
    ap.add_argument("--iters", type=int, default=100, help="LM solver iterations per frame.")
    args = ap.parse_args()

    if bool(args.clip) == bool(args.clip_dir):
        ap.error("Specify either --clip + --out, or --clip-dir + --out-dir.")

    hm = mj.MjModel.from_xml_path(str(args.source_xml))
    hs = KinTreeSpec.from_model(hm, name="human_source", device="cpu")
    rm = mj.MjModel.from_xml_path(str(args.robot))
    foot_bodies = tuple(args.foot_bodies) if args.foot_bodies else None
    rs = KinTreeSpec.from_model(rm, name=args.robot.parent.name, foot_bodies=foot_bodies, device="cpu")

    if args.clip is not None:
        out = args.out or args.robot.parent / f"{args.clip.stem}.npz"
        m = _retarget_one(hs, rs, rm, args.clip, out, args.iters)
        print(json.dumps(m, indent=2))
    else:
        assert args.clip_dir is not None
        out_dir = args.out_dir or args.robot.parent / "refs"
        clips = sorted(args.clip_dir.glob("*.npz"))
        if not clips:
            raise FileNotFoundError(f"No .npz clips found in {args.clip_dir}")
        for cp in clips:
            m = _retarget_one(hs, rs, rm, cp, out_dir / cp.name, args.iters)
            status = "PASS" if m["quality_pass"] else f"WARN({','.join(m['fail_reasons'])})"
            print(f"  {cp.stem:18s} -> {m['frames']:3d}f | skate={m['foot_skate_cm_s']:.1f}cm/s | {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
