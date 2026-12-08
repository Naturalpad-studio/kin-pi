# Trying Kin-Π on a New Humanoid Embodiment

Kin-Π requires no robot-specific joint table, no retraining, and no manual axis flipping. Any floating-base humanoid MJCF (or MuJoCo-loadable URDF) runs zero-shot in three steps.

## Prerequisites on your robot file

1. **Standing neutral pose (`qpos0`):** facing `+X` with `+Z` up and no self-collisions at neutral pose.
2. **Bounded hinge joints (`limited="true"`):** every actuated hinge should have realistic `range="lo hi"` limits (unbounded `[0, 0]` joints distort normalized limit features).
3. **Realistic physical properties:** link masses, inertias, and actuator torque caps (`forcerange`).
4. **Hinge-axis conventions:** arbitrary `±1` axis signs and torso-rooted floating bases (e.g. Booster T1) are handled automatically. Strongly oblique hip-pitch axes (e.g. `±45°` canted pitch–yaw coupling) remain a known limitation.

---

## Step 1 — Prepare the robot for 960 Hz control

```bash
python scripts/prepare_robot.py \
  --xml path/to/your_robot.xml \
  --out out/my_robot
```

This creates `out/my_robot/body_mjw.xml` and `out/my_robot/rig_meta.json`:
- sets 960 Hz `implicitfast` integration and `>= 20` solver iterations,
- adds a floor plane and imports `<contact><pair>` rules from an adjacent `scene.xml` if present,
- converts `<motor>` / `<position>` actuators into critically damped affine PD servos while keeping vendor torque limits,
- shifts `qpos0[2]` so the soles rest cleanly at `z = 0`,
- runs a preflight self-collision + 0.5 s standing check and prints the detected feet and pelvis body (including automatic LCA pelvis re-rooting if the floating base is on the torso).

**Common flags for tricky upstream CAD models:**

| Symptom | Flag to add |
|---|---|
| Self-collision errors from coarse STL hulls | `--mesh-floor-only` |
| Uneven STL foot meshes causing jitter | `--primitive-foot-box` |
| Missing or extreme vendor rotor armatures | `--override-armature` |
| Lock unused upper-body joints (e.g. wrists/hands) | `--lock wrist_ --lock finger_` |

---

## Step 2 — Retarget a reference motion in Froude time

Retarget any bundled sample clip (`assets/samples/walk.npz`, `step_turn.npz`, `charleston.npz`)—or a whole directory of clips—onto your prepared robot:

```bash
python scripts/retarget.py \
  --robot out/my_robot/body_mjw.xml \
  --clip assets/samples/walk.npz \
  --out out/my_robot/walk.npz
```

Time is automatically scaled by Froude ratio $\sqrt{L_{\text{robot}} / L_{\text{human}}}$ and root translation by $L_{\text{robot}} / L_{\text{human}}$. No per-robot joint map is needed.

---

## Step 3 — Run zero-shot tracking

First make sure you have downloaded the pretrained weights (`13 MB`):

```bash
python scripts/download_weights.py
```

Then run closed-loop 960 Hz control—either saving a side-by-side MP4 or opening the live MuJoCo viewer:

```bash
# Headless rollout + side-by-side MP4 video
python scripts/demo.py \
  --checkpoint checkpoints/kinpi_scaled.pt \
  --robot out/my_robot/body_mjw.xml \
  --ref out/my_robot/walk.npz \
  --video out/my_robot/walk_demo.mp4

# Live interactive MuJoCo viewer
python scripts/demo.py \
  --checkpoint checkpoints/kinpi_scaled.pt \
  --robot out/my_robot/body_mjw.xml \
  --ref out/my_robot/walk.npz \
  --viewer
```

If automatic foot detection picks the wrong link on an unusual model, pass `--foot-bodies LEFT_FOOT RIGHT_FOOT` to both `retarget.py` and `demo.py`.

---

## Optional — Fine-tune on your robot

To adapt a released 13 MB checkpoint to your robot's specific dynamics or actuator latency:

1. Retarget a folder of motions into `out/my_robot/refs/` using `--clip-dir`.
2. Copy `configs/train_single_robot.yaml`, point `xml` and `refs` to `out/my_robot/body_mjw.xml` and `out/my_robot/refs`, and launch:

```bash
python scripts/train.py \
  --config configs/my_robot.yaml \
  --out runs/my_robot_ft \
  --init-from checkpoints/kinpi_scaled.pt \
  --device cuda:0
```

Fresh per-topology world models and critics initialize automatically while preserving the pretrained Kin-Π policy and input normalizers.
