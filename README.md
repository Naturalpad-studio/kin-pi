<p align="center">
  <img src="assets/naturalpad-logo.png" alt="NaturalPad" width="88">
</p>

<h1 align="center">Kin-Π</h1>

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
  <em>Trained on 46 embodiments (40 humans and 6 robots), Kin-Π zero-shot generalizes to 21 unseen embodiments (13 shown dancing live on stage above).<br>
  Full 10-dance interactive stage &amp; 19-robot validation gallery: <a href="https://naturalpad-studio.github.io/kin-pi/">Project Page</a> · HD Clips: <a href="assets/showcase_disco_fever.mp4">Disco Fever (MP4)</a> · <a href="assets/showcase_ymca.mp4">YMCA (MP4)</a> · Motion Data by <a href="https://bones.studio/">Bones Studio</a>.</em>
</p>

---

## Overview

Trained on 46 embodiments (40 parametric humans and 6 humanoid robots) in under 6 hours on a single RTX 4070 (12 GiB), **Kin-Π** is a single 3.25M-parameter kinematic-tree Transformer that zero-shot generalizes to 21 unseen embodiments spanning 16.1 to 171.7 kg and 12 to 52 active joints across walking, running, sprints, turns, squats, balance holds, and dancing. Rather than brute-forcing thousands of synthetic robots, Kin-Π removes four arbitrary URDF/MJCF discrepancies by construction:

1. **Automatic LCA Pelvis Re-Rooting:** canonicalizes torso-rooted robots (e.g. Booster T1) at load time without editing XML files.
2. **Dimensionless Buckingham-Π `(M, L, g)` Scaling:** aligns 16.1 kg to 171.7 kg robots at matched Froude numbers.
3. **Exact $\mathbb{Z}_2^N$ Joint-Axis Sign Symmetry:** strictly invariant (`0.00 rad` error) to arbitrary hinge sign flips.
4. **Kinematic-Tree Attention & Random Joint Locking:** spans 12 to 52 active DoFs with 960 Hz variable-impedance control.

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
| **Kin-Π Scaled** *(default)* | `kinpi_scaled.pt` | 13 MB | 1,168 clean clips (10.8 h, 1× RTX 4070) | **95.0% / 83.7%** *(100 clips)* | General zero-shot tracking & demos |
| **Kin-Π Sim2Real-FT** | `kinpi_sim2real.pt` | 13 MB | +2 h noise & 33.3 ms lag fine-tuning | **95.4% / 82.0%** *(+32.5 pp stress)* | Noisy sensors, command lag & pushes |
| **Kin-Π Base** | `kinpi_base.pt` | 13 MB | 230 clips (< 6 h, 1× RTX 4070) | **92.4% / 78.1%** *(24 clips)* | Reproducing single-GPU base training |

---

## Try Kin-Π on Your Own Robot

See the concise step-by-step guide in **[docs/new_embodiment.md](docs/new_embodiment.md)**. In short:

```bash
# 1. Standardize your MJCF/URDF for 960 Hz control + preflight checks
python scripts/prepare_robot.py --xml path/to/robot.xml --out out/my_robot

# 2. Retarget a sample human motion in Froude time (no joint map needed)
python scripts/retarget.py --robot out/my_robot/body_mjw.xml --clip assets/samples/walk.npz --out out/my_robot/walk.npz

# 3. Run zero-shot Kin-Π tracking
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
  title   = {Kin-$\Pi$: Physics-Normalized Policies for Zero-Shot Humanoid Control},
  author  = {Mohamed Adjel},
  year    = {2026},
  note    = {NaturalPad, preprint (coming soon)}
}
```

---

## Acknowledgments & Related Works

Kin-Π builds directly on ideas and foundations from the robotics and physics-based character control community. We gratefully acknowledge and encourage citing these works:

- **SuperMimic:** Qiayuan Liao, Yiyang Shao, Junfeng Long, Kevin Zakka, Roberto Horowitz, Pieter Abbeel, and Koushil Sreenath. *"SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model"*, arXiv:2610.28480 (2026). Differentiable world-model policy optimization backbone.
- **ImpedanceMimic:** Matthias Jammot and Pembe Gizem Özdil. *"ImpedanceMimic: Learned Impedance as Action Space for Force-Accurate Motion Imitation"*, arXiv:2611.19153 (2026). Variable-impedance PD action space and log-space damping modulation.
- **GMR (General Motion Retargeting):** Joao Pedro Araujo, Yanjie Ze, Pei Xu, Jiajun Wu, and C. Karen Liu. *"Retargeting Matters: General Motion Retargeting for Humanoid Motion Tracking"*, arXiv:2510.02252 (2025). Geometry-aware humanoid motion retargeting formulation.
- **OmniRetarget:** Lujie Yang, Xiaoyu Huang, Zhen Wu, Angjoo Kanazawa, Pieter Abbeel, Carmelo Sferrazza, C. Karen Liu, Rocky Duan, and Guanya Shi. *"OmniRetarget: Interaction-Preserving Data Generation for Humanoid Whole-Body Loco-Manipulation and Scene Interaction"*, arXiv:2509.26633 (2025). Self-collision repulsion and contact-preserving retargeting.
- **Buckingham-Π RL & Kinematic Transformers:** Francisco Pascoa, Ian Lalonde, and Alexandre Girard (*"Zero-Shot Policy Transfer in Reinforcement Learning using Buckingham's Pi Theorem"*, arXiv:2510.08768, 2025); Chengxuan Ying et al. (*Graphormer*, NeurIPS 2021); Carmelo Sferrazza et al. (*Body Transformer*, CoRL 2025).
- **Simulation & Motion Data:** [MuJoCo](https://mujoco.org/) (Todorov et al., IROS 2012), MuJoCo-Warp, the CMU Graphics Lab Motion Capture Database, [AddBiomechanics](https://addbiomechanics.org/) (Werling et al., 2024), and [Bones Studio](https://bones.studio/) for showcase dance animation data.

## License

Released under the [Apache 2.0 License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for bundled sample clip and video attributions.
