<p align="center">
  <img src="assets/naturalpad-logo.png" alt="NaturalPad" width="88">
</p>

<h1 align="center">Kin-π</h1>

<p align="center">
  <strong>Physics-Normalized Policies for Zero-Shot Humanoid Control</strong><br>
  Mohamed Adjel · NaturalPad (<code>mohamed.adjel@naturalpad.fr</code>)
</p>

<p align="center">
  <a href="https://naturalpad-studio.github.io/kin-pi/"><img src="https://img.shields.io/badge/Project%20Page-Live%20Demos-0f172a" alt="Project Page"></a>
  <a href="https://github.com/Naturalpad-studio/kin-pi/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Weights-v1.0.0%20(13%20MB)-2563eb" alt="Weights v1.0.0"></a>
  <a href="docs/new_embodiment.md"><img src="https://img.shields.io/badge/Tutorial-Try%20Your%20Robot-0d9488" alt="New Embodiment Tutorial"></a>
  <img src="https://img.shields.io/badge/Paper-Coming%20soon-64748b" alt="Paper Coming Soon">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-475569" alt="License Apache 2.0"></a>
</p>

<p align="center">
  <a href="https://naturalpad-studio.github.io/kin-pi/">
    <img src="assets/showcase_disco_fever.gif" alt="Sculpted human and 18 humanoid robots controlled zero-shot by one Kin-Pi policy" width="100%">
  </a>
</p>

<p align="center">
  <em>Trained on 40 humans and 6 robots, zero-shot generalizing to 12 unseen robots.<br>
  Interactive demos &amp; validation gallery: <a href="https://naturalpad-studio.github.io/kin-pi/">Project Page</a> · HD Clips: <a href="assets/showcase_disco_fever.mp4">Disco Fever (MP4)</a> · <a href="assets/showcase_ymca.mp4">YMCA (MP4)</a> · Motion Data by <a href="https://bones.studio/">Bones Studio</a>.</em>
</p>

---

## Overview

Trained on 40 humans and 6 robots in under 6 hours on a single RTX 4070 (12 GiB), **Kin-π** is a 3.25M-parameter kinematic-tree Transformer that zero-shot generalizes to 12 unseen humanoid robots spanning 16.1 to 171.7 kg and 12 to 52 active joints across walking, running, sprints, vertical jumps, squats, warrior lunges, and dancing. Rather than brute-forcing thousands of synthetic robots, Kin-π removes four arbitrary URDF/MJCF discrepancies by construction:

1. **Automatic LCA Pelvis Re-Rooting:** canonicalizes torso-rooted robots (e.g. Booster T1) at load time without editing XML files.
2. **Dimensionless Buckingham-Π `(M, L, g)` Scaling:** aligns 16.1 kg to 171.7 kg robots at matched Froude numbers.
3. **Exact $\mathbb{Z}_2^N$ Joint-Axis Sign Symmetry:** strictly invariant (`0.00 rad` error) to arbitrary hinge sign flips.
4. **Kinematic-Tree Attention & Random Joint Locking:** spans 12 to 52 active DoFs with 960 Hz variable-impedance control.

---

## Training & Zero-Shot Evaluated Robots

- **Trained on (40 humans + 6 robots):** 40 parametric humans (`24.8–112.1 kg`), Unitree G1, Unitree H1, Unitree H1-2, Fourier N1, Apptronik Apollo, PAL Talos.
- **Zero-shot tested (12 unseen robots):** Berkeley Humanoid (`16.1 kg`, 12 DoF), Unitree R1, Booster T1, Unitree G1 (No Waist), Unitree G1 (No Wrist), EngineAI PM01, AgiBot X2, Fourier GR1T2, PND Adam Lite, TienKung, SkeletonTorque, Atlas (`171.7 kg`, 27 DoF), alongside 9 unseen humans in paper benchmarks *(tilted-hip AgiBot X1 is documented as a known failure boundary)*.

---

## Install

```bash
git clone https://github.com/Naturalpad-studio/kin-pi.git
cd kin-pi
pip install -e .
```

Requires Python `>= 3.10`, `torch`, and `mujoco >= 3.10`.
For fast batched GPU training, also install the optional MuJoCo-Warp stack (`pip install -e ".[gpu]"`).

---

## Quickstart (30 seconds on CPU)

Download the default `13 MB` pretrained checkpoint and run a closed-loop 960 Hz rollout on the bundled humanoid and walking clip:

```bash
python scripts/download_weights.py
python scripts/demo.py --video out/walk_demo.mp4
```

Pass `--viewer` instead of `--video` to open the interactive MuJoCo viewer.

---

## Pretrained Models

All checkpoints are published under [Releases (`v1.0.0`)](https://github.com/Naturalpad-studio/kin-pi/releases/tag/v1.0.0) as lightweight `13 MB` deployment weights (`python scripts/download_weights.py --all`):

| Model | File | Size | Training | 12 Unseen Robots (No-Fall / Strict) | Best For |
|---|---|---:|---|---|---|
| **Kin-π Scaled** *(default)* | `kinpi_scaled.pt` | 13 MB | 1,168 clean clips (10.8 h, 1× RTX 4070) | **95.0% / 83.7%** *(100 clips)* | General zero-shot tracking & demos |
| **Kin-π Sim2Real-FT** | `kinpi_sim2real.pt` | 13 MB | +2 h noise & 33.3 ms lag fine-tuning | **95.4% / 82.0%** *(+32.5 pp stress)* | Noisy sensors, command lag & pushes |
| **Kin-π Base** | `kinpi_base.pt` | 13 MB | 230 clips (< 6 h, 1× RTX 4070) | **92.4% / 78.1%** *(24 clips)* | Reproducing single-GPU base training |

---

## Try Kin-π on Your Own Robot

See the concise step-by-step guide in **[docs/new_embodiment.md](docs/new_embodiment.md)**. In short:

```bash
# 1. Standardize your MJCF/URDF for 960 Hz control + preflight checks
python scripts/prepare_robot.py --xml path/to/robot.xml --out out/my_robot

# 2. Retarget a sample human motion in Froude time (no joint map needed)
python scripts/retarget.py --robot out/my_robot/body_mjw.xml --clip assets/samples/walk.npz --out out/my_robot/walk.npz

# 3. Run zero-shot Kin-π tracking
python scripts/demo.py --checkpoint checkpoints/kinpi_scaled.pt --robot out/my_robot/body_mjw.xml --ref out/my_robot/walk.npz --video out/my_robot/demo.mp4
```

---

## Training & Fine-Tuning

Train from scratch (single-robot starter config or multi-embodiment config) or fine-tune from any released `13 MB` checkpoint:

```bash
# Train from scratch (GPU with mujoco-warp, or --device cpu for small smoke tests)
python scripts/train.py --config configs/train_single_robot.yaml --out runs/single_robot --device cuda:0

# Fine-tune a released checkpoint on your own robot
python scripts/train.py --config configs/train_single_robot.yaml --out runs/finetune --init-from checkpoints/kinpi_scaled.pt --device cuda:0
```

See `configs/train_multi_robot.yaml` for the full multi-embodiment hyperparameter setup.

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```

Verifies exact `0.00 rad` $\mathbb{Z}_2^N$ sign-flip equivariance, Buckingham-Π invariance, automatic LCA pelvis re-rooting, retargeting, and end-to-end 960 Hz tracking.

---

## Citation

Preprint coming soon:

```bibtex
@misc{adjel2026kinpi,
  title   = {Kin-$\pi$: Physics-Normalized Policies for Zero-Shot Humanoid Control},
  author  = {Mohamed Adjel},
  year    = {2026},
  note    = {NaturalPad, preprint (coming soon)}
}
```

---

## Acknowledgments

Kin-π builds upon and thanks the authors of:

- [SuperMimic](https://github.com/HybridRobotics/supermimic) (differentiable world-model policy training)
- [ImpedanceMimic](https://github.com/ImpedanceMimic/ImpedanceMimic) (variable-impedance PD action space)
- [GMR](https://github.com/YanjieZe/GMR) and [OmniRetarget](https://arxiv.org/abs/2509.26633) (humanoid motion retargeting and self-collision avoidance)
- [Buckingham-Π RL](https://arxiv.org/abs/2510.08768), [Graphormer](https://github.com/microsoft/Graphormer), and [Body Transformer](https://github.com/carlosferrazza/BodyTransformer)
- [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo-Warp](https://github.com/google-deepmind/mujoco_warp), [CMU MoCap](http://mocap.cs.cmu.edu/), [AddBiomechanics](https://addbiomechanics.org/), and [Bones Studio](https://bones.studio/)

## License

Released under the [Apache 2.0 License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for bundled sample clip and video attributions.
