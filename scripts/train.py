"""Train Kin-Pi across one or more humanoid embodiments (from scratch or fine-tuning from a checkpoint).

Examples:
    # Train on GPU (CUDA + mujoco-warp)
    python scripts/train.py --config configs/train_single_robot.yaml --out runs/my_run --device cuda:0

    # Fine-tune from a released 13 MB checkpoint on your own robot
    python scripts/train.py --config configs/train_single_robot.yaml --out runs/my_ft --init-from checkpoints/kinpi_scaled.pt --device cuda:0

    # Quick CPU smoke test
    python scripts/train.py --config configs/train_single_robot.yaml --out runs/smoke --iters 10 --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml

from kinpi.data import Dataset
from kinpi.kintree import KinTreeSpec
from kinpi.kintree_trainer import (
    CpuRigSim,
    KinTreeTrainConfig,
    KinTreeTrainer,
    MultiBodyHumanBank,
    MultiScaleRobotBank,
    RigEntry,
    RigReplay,
    SimpleRigBank,
    load_exclude_set,
    select_diverse_clips,
)
from kinpi.kintree_variants import KinTreeVariantBank, PiAugConfig, make_froude_scaled_models


def load_rig_bank(
    ref_dir: Path,
    device: torch.device,
    exclude_clips: set[str] | None = None,
    scales: list[float] | None = None,
) -> SimpleRigBank:
    drop = exclude_clips or set()
    npzs = [p for p in sorted(ref_dir.expanduser().glob("*.npz")) if p.stem not in drop]
    if not npzs:
        raise FileNotFoundError(f"No retargeted .npz clips found in {ref_dir}")
    qs, vs, names = [], [], []
    for p in npzs:
        z = np.load(p)
        qs.append(z["qpos"].astype(np.float32))
        vs.append(z["qvel"].astype(np.float32))
        names.append(p.stem)
    if scales is not None and len(scales) > 1:
        return MultiScaleRobotBank(qs, vs, scales, device, clip_names=names)
    return SimpleRigBank(qs, vs, device, clip_names=names)


def _resolve_human_bodies(ds: Dataset, rc: dict) -> list[str]:
    if "bodies" in rc:
        spec_list = [rc["bodies"]] if isinstance(rc["bodies"], str) else rc["bodies"]
        names: list[str] = []
        for b in spec_list:
            if b in ("train", "heldout"):
                names.extend(ds.split(b))
            else:
                grp = [n for n in ds.bodies if ds.bodies[n].group == b]
                names.extend(grp or [b])
        bodies = list(dict.fromkeys(names))
    else:
        bodies = [rc.get("body", "adult_avg")]
    allow_heldout = bool(rc.get("allow_heldout", False))
    if not allow_heldout and any(ds.bodies[b].split != "train" for b in bodies):
        bad = [b for b in bodies if ds.bodies[b].split != "train"]
        raise ValueError(f"Refusing to train on held-out bodies {bad} (use bodies: [train] or allow_heldout: true)")
    return bodies


def main() -> int:
    ap = argparse.ArgumentParser(description="Train or fine-tune a Kin-Pi humanoid policy.")
    ap.add_argument("--config", type=Path, required=True, help="YAML training configuration.")
    ap.add_argument("--out", type=Path, required=True, help="Output run directory for checkpoints and logs.")
    ap.add_argument("--minutes", type=float, default=None, help="Override wall-clock training budget (minutes).")
    ap.add_argument("--iters", type=int, default=None, help="Override max training iterations.")
    ap.add_argument("--device", default="cuda:0", help="Training device (cuda:0 or cpu).")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="Initialize from an existing Kin-Pi checkpoint (supports both 13 MB policy-only and full checkpoints).")
    args = ap.parse_args()

    raw = yaml.safe_load(args.config.read_text()) or {}
    if args.minutes is not None:
        raw["max_minutes"] = args.minutes
    if args.iters is not None:
        raw["max_iters"] = args.iters
    rig_cfgs = raw.pop("rigs")
    global_exclude = load_exclude_set(raw.pop("exclude_file", None))
    if raw.pop("cuda_expandable_segments", True):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(
            x for x in (os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""), "expandable_segments:True") if x
        )

    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        from kinpi.kintree_mjw import GpuRigSim
    else:
        raw["bf16"] = False
        raw["compile"] = False

    for k in ("wm_hidden", "v_hidden", "imp_explore_hold_s"):
        if k in raw and isinstance(raw[k], list):
            raw[k] = tuple(raw[k])

    cfg = KinTreeTrainConfig(**raw)
    rigs: list[RigEntry] = []

    for r_i, rc in enumerate(rig_cfgs):
        name = rc["name"]
        nworld = int(rc["worlds"])
        replay_steps = int(rc.get("replay_steps", 400))
        weight = float(rc.get("weight", 1.0))
        aug = PiAugConfig(**(rc.get("pi_aug") or {}))

        if rc.get("kind", "robot") == "human":
            lib = Path(rc["library"]).expanduser() if rc.get("library") else None
            data_root = Path(rc["data_root"]).expanduser() if rc.get("data_root") else None
            ds = Dataset(root=data_root, library=lib) if data_root else Dataset(library=lib)
            bodies = _resolve_human_bodies(ds, rc)
            xmls = [ds.bodies[b].model_xml for b in bodies]
            rig_exclude = global_exclude | load_exclude_set(rc.get("exclude_file")) | set(rc.get("exclude_clips") or ())
            max_clips = int(rc.get("max_clips", 0))
            if rc.get("clips"):
                clips = [c for c in rc["clips"] if c not in rig_exclude]
            elif lib and max_clips > 0:
                clips = select_diverse_clips(ds, max_clips, core_only=bool(rc.get("core_only", False)), exclude=rig_exclude)
            elif lib:
                clips = [c for c in ds.clips if c not in rig_exclude]
            else:
                clips = list(ds.clips)
            bank = MultiBodyHumanBank(ds, bodies, clips, dev)
            models = [mj.MjModel.from_xml_path(str(x)) for x in xmls]
            specs_cpu = [KinTreeSpec.from_model(m, name=b, device="cpu") for m, b in zip(models, bodies)]
            sp = specs_cpu[0].to(dev)
            q_lock_med = bank._dpos.median(dim=0).values.cpu().numpy()
            vb = KinTreeVariantBank(
                models, specs_cpu, aug, device=dev, seed=cfg.seed + 101 * (r_i + 1), q_lock_default=q_lock_med
            )
            sim = (
                GpuRigSim(xmls, nworld=nworld, spec=sp, device=str(dev), variants=vb)
                if dev.type == "cuda"
                else CpuRigSim(xmls, nworld=nworld, spec=sp, device=dev, variants=vb)
            )
            xml_primary = xmls[0]
        else:
            xml_primary = Path(rc["xml"]).expanduser()
            drop_clips = set(rc.get("exclude_clips") or ()) | global_exclude
            froude_scales = [float(s) for s in rc.get("froude_scales", [1.0])]
            models, specs_cpu, ordered_scales = make_froude_scaled_models(xml_primary, froude_scales, name=name)
            bank = load_rig_bank(
                Path(rc["refs"]).expanduser(),
                dev,
                exclude_clips=drop_clips,
                scales=ordered_scales if len(ordered_scales) > 1 else None,
            )
            sp = specs_cpu[0].to(dev)
            if sp.pelvis_body != sp.root_body and aug.allow_locks:
                aug.allow_locks = False
                print(
                    f"Rig {name}: inverted-root topology detected (pelvis != root); "
                    "disabling random joint-lock contraction.",
                    flush=True,
                )
            q_lock_med = bank.qpos[:, sp.act_qpos_idx].median(dim=0).values.cpu().numpy()
            vb = KinTreeVariantBank(
                models, specs_cpu, aug, device=dev, seed=cfg.seed + 101 * (r_i + 1), q_lock_default=q_lock_med
            )
            sim = (
                GpuRigSim(models, nworld=nworld, spec=sp, device=str(dev), variants=vb)
                if dev.type == "cuda"
                else CpuRigSim(models, nworld=nworld, spec=sp, device=dev, variants=vb)
            )

        rep = RigReplay(nworld=nworld, steps=replay_steps, spec=sp, device=dev)
        alpha = torch.minimum(sp.tau_max / sp.kp0, sp.alpha_cap)
        rig_wm_hidden = tuple(int(x) for x in rc["wm_hidden"]) if rc.get("wm_hidden") else None
        rigs.append(RigEntry(
            name=name,
            model_xml=xml_primary,
            spec=sp,
            bank=bank,
            sim=sim,
            replay=rep,
            alpha=alpha,
            weight=weight,
            group=str(rc.get("group", "")),
            variants=vb,
            ftargets=None,
            live_rec=None,
            live_n=0,
            wm_hidden=rig_wm_hidden,
        ))
        print(
            f"Rig {name:16s}: {nworld} worlds, {sp.n_act} DoF, {vb.stats['K_bodies']} bodies -> "
            f"{vb.stats['V_variants']} variants, {bank.C} clips / {bank.F} frames",
            flush=True,
        )

    tr = KinTreeTrainer(cfg, rigs, args.out, device=str(dev))
    if args.init_from is not None:
        tr.init_from(args.init_from)
        print(f"Initialized from {args.init_from}", flush=True)
    res = tr.train()
    (args.out / "train_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
