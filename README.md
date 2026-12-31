# SSR-mjlab

MJLab (`1.6.0`) reproduction of *SSR: Scaling Surefooted and Symmetric Humanoid Traversal Toward the Open World* (CoRL 2026) on the **AgiBot X2 Ultra** humanoid (`21` policy-controlled DoFs with `2` head joints excluded during training).

<p align="center">
  <img src="docs/auto_course.gif" alt="MuJoCo sim2sim auto-course demo: AgiBot X2 Ultra traversing slope, stairs, discrete blocks, gaps, and platforms" width="640">
</p>

## Key Features

- **Robot (`src/ssr_mjlab/robots/x2_ultra/`)**: Built from the vendored official AgiBot X2 Ultra MJCF/URDF (`assets/robots/x2_ultra/`) with `head_yaw_joint` and `head_pitch_joint` excluded (head inertia merged into `torso_link`), `waist_pitch/roll` and `6` wrist joints welded, fitted capsule collision geometry (including `7` parallel foot sole capsules), `HOME_KEYFRAME` default pose, and exact Table 14 PD gains and action scales (`50 Hz`).
- **Curriculum Terrains & Broadphase (`src/ssr_mjlab/terrains/`)**: `5` terrain families (`slope`, `stairs`, `discrete`, `gap`, `platform`) × `20` difficulty levels (`8 m × 4 m` tiles), `2.5 cm` vectorized GPU heightfield, and `TerrainBroadphase` (`NXN`) to avoid 4096-env sweep-and-prune overflow.
- **Depth Camera (`src/ssr_mjlab/sensors/`)**: NVIDIA Warp implementation of SSR Algorithm 1 supporting both the default waist-mounted D435i (`--camera waist`, `waist_yaw_link`, `50 deg` downward pitch) and the built-in head-mounted Orbbec Gemini 335 (`--camera head`, `torso_link`, `42.1 deg` factory pitch, `0–2` step depth delay DR, and `torso_link` housing self-occlusion exclusion) using decimated true link meshes (`< 15,000` triangles total).
- **Networks & Learning (`src/ssr_mjlab/models/`, `src/ssr_mjlab/learning/`)**: Exact $C_2$-equivariant recurrent cross-modal encoder (`EqMLP`, `EqCNN`, `EqGRU`), `VelocityEstimator`, 5-expert `MoEActor`, 3-head `MultiCritic`, `FootholdImaginationModel` (activated once `global_mean_terrain_level > 2`), Latent-Space Symmetry Augmentation, and a full 5-terrain Multi-Discriminator AMP implementation (disabled by default via `use_amp=False` since the paper did not release its motion dataset).

## Environment Setup & Asset Preparation

```bash
# Sync offline or online environment
./mjlab-env.sh sync cu130

# Generate decimated occluder STLs (<15k triangles total)
./mjlab-env.sh run python scripts/prepare_x2_assets.py
```

## Verification Tests

```bash
./mjlab-env.sh run python -m unittest discover -s tests -v
```

## Training & Evaluation

```bash
# Local smoke test (single GPU; saves under runs/ssr_x2_ultra/<YYYY-MM-DD_HH-MM-SS>/)
./mjlab-env.sh run python scripts/train.py --num-envs 64 --max-iterations 50 --no-broadphase

# Full training on 4x NVIDIA RTX 6000 Ada Pro (4096 total envs = 1024 envs/GPU)
./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 scripts/train.py \
  --num-envs 4096 --max-iterations 20000 --use-amp false --log-dir runs/ssr_x2_4gpu --run-name main

# Train with built-in head RGB-D camera (Orbbec Gemini 335; checkpoint records camera_preset=head)
./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 scripts/train.py \
  --camera head --num-envs 4096 --max-iterations 20000 --use-amp false --log-dir runs/ssr_x2_head

# Monitor TensorBoard across timestamped runs
tensorboard --logdir runs/ssr_x2_4gpu

# Export inference ONNX (EquivariantEncoder + VelocityEstimator + MoEActor)
./mjlab-env.sh run python scripts/export_onnx.py \
  --checkpoint runs/ssr_x2_4gpu/model_020000.pt --output runs/ssr_x2_4gpu/policy.onnx

# Evaluate SR, SFR, MSR, AP, and PFCF across all 5 terrain types
./mjlab-env.sh run python scripts/eval.py --checkpoint runs/ssr_x2_4gpu/model_020000.pt
```

## MuJoCo Sim2Sim (ROS 2 Humble + `aimdk_msgs`)

Dual-process interactive MuJoCo sim2sim (`200 Hz` physics + `50/60 Hz` offscreen `64×36 → 36×36` waist depth camera + `50 Hz` standalone ONNX Runtime policy) communicating over **ROS 2 Humble** using AgiBot's official [`aimdk_msgs`](https://github.com/chifongip/aimdk_msgs) interfaces (`/aima/hal/joint/{leg,waist,arm,head}/{state,command}`, `/aima/hal/imu/torso/state`, `/aima/mc/locomotion/velocity`, `/camera/depth/image_rect_raw`, `/joy`).

Sync the standalone Python 3.10 sim2sim environment and fetch prebuilt `aimdk_msgs` (leaves the root Python 3.13 MJLab training `.venv` untouched):

```bash
./sim2sim-env.sh setup
```

> **Safety Isolation**: By default, `./sim2sim-env.sh` clears `FASTRTPS_DEFAULT_PROFILES_FILE`, sets `ROS_LOCALHOST_ONLY=1`, and isolates `ROS_DOMAIN_ID=0` so local sim2sim traffic never leaks onto a physical X2 robot network. Pass `--inherit-ros-env` (or `SSR_SIM2SIM_KEEP_ROS_ENV=1`) to intentionally use the host's ROS 2 / DDS configuration.

Run the MuJoCo simulator and standalone 50 Hz SSR policy in two terminals (`--model-path` accepts either `.onnx` or a `.pt` checkpoint, auto-exporting `.pt` via `scripts/export_onnx.py`):

```bash
# Terminal 1: MuJoCo simulator (5-category 30 m course by default; auto-detects Xbox pad)
./sim2sim-env.sh sim
# Optional: flat ground, disable built-in joystick, custom spawn, 60 Hz D435i rate, or hide overlays
./sim2sim-env.sh sim --scene flat --no-joystick
./sim2sim-env.sh sim --spawn 8.0 0 0.68 --depth-fps 60
./sim2sim-env.sh sim --no-camera-viz --no-depth-overlay

# Head-mounted Gemini 335 sim2sim (uses ssr_sim2sim_head.yaml: 60 Hz, depth_delay=1)
./sim2sim-env.sh sim --camera head
./sim2sim-env.sh policy --camera head --model-path runs/ssr_x2_head/model_020000.pt

# Terminal 2: Standalone 50 Hz SSR ONNX policy
./sim2sim-env.sh policy --model-path runs/ssr_x2_4gpu/model_020000.pt
# Or with terminal keyboard control:
./sim2sim-env.sh policy --model-path runs/ssr_x2_4gpu/policy.onnx --input keyboard
```

| Action | Xbox controller (`/joy`) | Policy terminal (`--input keyboard`) |
| :--- | :--- | :--- |
| Initialize stand pose & reset GRU/history | `A` + `X` | `i` |
| Start SSR policy | `Start` | `]` |
| Stop policy (hold pose & reset GRU/history) | `B` + `Y` | `o` |
| Toggle stand / walk | `RT` (`R2`) | `=` |
| Zero velocity & clear fixed-X | `LT` (`L2`) | `z` |
| Drive forward/back (`vx`) & lateral (`vy`) | Left stick (`ly` / `lx`) | `w`/`s` (`vx`), `a`/`d` (`vy`) |
| Drive yaw (`wz`) | Right stick (`rx`) | `q`/`e` (`wz`) |
| Fixed forward speed / KP scale tuning | `A+up/down`, `LB+RB`, `Y/A+left/right`, `A+Y` | — |

In the MuJoCo window, `7`/`8` raise/lower the elastic band, `9` toggles/releases it, `3`–`6` move its anchor, and `R` toggles follow-camera recording to `runs/sim2sim/simulation.mp4`.

Headless validation & automated 5-category course testing (`slope`, `stairs`, `discrete`, `gap`, `platform`; ~`30 m` along `+X`):

```bash
# Run sim2sim unit & live ROS 2 loopback integration tests
./sim2sim-env.sh run pytest -v tests/sim2sim

# Quick headless closed-loop sanity check (JSON metrics + trajectory trace)
./sim2sim-env.sh run python scripts/check_sim2sim.py \
  runs/ssr_x2_4gpu/model_020000.pt --output runs/sim2sim/headless.json

# Full 30 m straight-line acceptance test with MP4 recording (works in both sim2sim-env.sh and mjlab-env.sh)
./sim2sim-env.sh run python scripts/sim2sim_auto_course.py \
  runs/ssr_x2_4gpu/model_020000.pt --speed 1.0 --record --output runs/sim2sim/auto_course.json
./sim2sim-env.sh run python scripts/sim2sim_auto_course.py \
  runs/ssr_x2_4gpu/policy.onnx --speed 1.0 --viewer --record
```

## Visual Inspection & Interactive Playback

```bash
# Inspect the 21-DoF robot model alone (visual meshes, G3 collision capsules, and sites)
./mjlab-env.sh run python scripts/inspect_scene.py --mode robot --viewer native --show-collisions --show-sites

# Inspect the robot on a specific curriculum terrain tile (7 columns: slope_smooth, slope_rough, stairs_up, stairs_down, discrete, gap, platform)
./mjlab-env.sh run python scripts/inspect_scene.py --mode scene --terrain stairs_up --level 10 --viewer native --show-collisions --show-sites
./mjlab-env.sh run python scripts/inspect_scene.py --mode scene --terrain stairs_down --level 10 --viewer native --show-collisions --show-sites

# Inspect over SSH in a browser using Viser on port 8080
./mjlab-env.sh run python scripts/inspect_scene.py --mode scene --terrain gap --level 12 --viewer viser --port 8080 --show-collisions --show-sites

# Export headless diagnostic PNGs (camera frustum, 36x36 Warp depth + H^b/H^f heightmaps, full 7-column terrain atlas)
MPLCONFIGDIR=/tmp/mpl ./mjlab-env.sh run python scripts/inspect_scene.py \
  --mode scene --viewer none --terrain stairs_down --level 10 \
  --camera-png out/camera_check.png --depth-png out/depth_check.png --atlas-png out/atlas_check.png

# Inspect the head-mounted Gemini 335 camera frustum and depth view headlessly
MPLCONFIGDIR=/tmp/mpl ./mjlab-env.sh run python scripts/inspect_scene.py \
  --mode scene --camera head --viewer none --terrain stairs_down --level 10 \
  --camera-png out/head_camera_check.png --depth-png out/head_depth_check.png

# Interactive policy playback (native MuJoCo viewer or Viser web viewer; full 7-column atlas by default)
./mjlab-env.sh run python scripts/play.py --checkpoint runs/ssr_x2_4gpu/model_020000.pt --terrain stairs_up --level 10 --viewer native
./mjlab-env.sh run python scripts/play.py --checkpoint runs/ssr_x2_4gpu/model_020000.pt --terrain slope_rough --level 10 --viewer viser --port 8080
```

## Documentation

- [IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)
- [RL_TASK_SETUP_AND_DEVIATIONS.md](docs/RL_TASK_SETUP_AND_DEVIATIONS.md)
