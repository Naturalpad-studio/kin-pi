"""Standardize any floating-base humanoid MJCF or URDF for 960 Hz Kin-Pi control.

Examples:
    python scripts/prepare_robot.py --xml path/to/robot.xml --out out/my_robot
    python scripts/prepare_robot.py --xml path/to/robot.xml --out out/my_robot --mesh-floor-only --override-armature
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kinpi.prepare import prepare_robot


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare any humanoid MJCF/URDF for 960 Hz Kin-Pi control.")
    ap.add_argument("--xml", type=Path, required=True, help="Path to source robot MJCF (.xml) or URDF (.urdf).")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for body_mjw.xml and rig_meta.json.")
    ap.add_argument("--name", type=str, default=None, help="Optional robot name (defaults to parent directory name).")
    ap.add_argument("--scene", type=Path, default=None, help="Optional scene XML holding curated <contact><pair> rules.")
    ap.add_argument("--omega-hz", type=float, default=10.0, help="Target natural frequency (Hz) for motor-only models.")
    ap.add_argument("--override-armature", action="store_true",
                    help="Replace missing or extreme vendor armatures with dimensionless 5e-4 * M * L^2.")
    ap.add_argument("--mesh-floor-only", action="store_true",
                    help="Restrict non-foot STL collision meshes to floor contact only (fixes noisy mesh hulls).")
    ap.add_argument("--primitive-foot-box", action="store_true",
                    help="Replace collidable foot STL meshes with exact-footprint primitive boxes.")
    ap.add_argument("--lock", action="append", default=[],
                    help="Lock joints whose name contains this substring (repeatable, e.g. --lock wrist_).")
    ap.add_argument("--no-verify", action="store_true", help="Skip the 0.5 s neutral standing preflight check.")
    args = ap.parse_args()

    meta = prepare_robot(
        args.xml,
        args.out,
        name=args.name,
        scene_xml=args.scene,
        omega_hz=args.omega_hz,
        override_armature=args.override_armature,
        mesh_floor_only=args.mesh_floor_only,
        primitive_foot_box=args.primitive_foot_box,
        lock_substrings=tuple(args.lock),
        verify_stand=not args.no_verify,
    )
    summary = {k: v for k, v in meta.items() if k != "actuators"}
    print(json.dumps(summary, indent=2))
    if meta["unbounded_hinges"]:
        print(
            f"\n[WARN] {len(meta['unbounded_hinges'])} hinge joint(s) have limited=false: "
            f"{meta['unbounded_hinges'][:6]}. Add realistic joint range limits in your XML for best zero-shot accuracy."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
