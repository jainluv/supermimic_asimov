# SuperMimic Asimov

Training and visualization code for reference-free, velocity-command locomotion of the 12-DoF Asimov humanoid using SuperMimic and MJLab.

## Overview

The scratch locomotion task trains the robot to move from velocity commands without a motion-reference dataset. The environment uses joint-position actions and observations containing projected gravity, base angular velocity, relative joint positions and velocities, previous actions, and the commanded base velocity.

SuperMimic learns a latent world model together with the policy. The native viewer can compare the MuJoCo robot with a blue one-step world-model prediction and a green closed-loop imagined rollout.

## Requirements

- Linux
- Python `>=3.13,<3.14`
- NVIDIA GPU with a CUDA-capable driver
- CUDA-enabled PyTorch environment (the project exposes the `cu128` extra)
- Git and [uv](https://docs.astral.sh/uv/)

The project expects the sibling `asimov-mjlab` directory because its package configuration references `../asimov-mjlab`.

## Installation

Clone the workspace repository so that both project directories remain siblings:

```bash
git clone https://github.com/jainluv/supermimic_asimov.git ~/supermimic_ws
cd ~/supermimic_ws/supermimic-asimov
```

Create the Python environment and install the CUDA-enabled project dependencies:

```bash
uv sync --extra cu128
```

Run subsequent commands from `~/supermimic_ws/supermimic-asimov`. The commands below use the environment created by `uv` at `.venv`. If you use a differently named environment, replace `.venv/bin/python` with its Python executable.

Confirm that the environment can import the main runtime dependencies:

```bash
.venv/bin/python -c "import torch, mujoco, warp; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('MuJoCo:', mujoco.__version__); print('Warp:', warp.__version__)"
```

## Validate the task

Run the task validation script before training:

```bash
.venv/bin/python src/supermimic/scripts/validate_scratch_locomotion.py
```

## Train

Start a headless training run with 64 parallel environments:

```bash
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=0 \
.venv/bin/python src/supermimic/scripts/train_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --runner.num-envs 64 \
  --runner.max-iterations 1000000 \
  --runner.save-interval 500 \
  --runner.headless True \
  --runner.use-wandb False \
  --device cuda
```

Checkpoints are written beneath:

```text
logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch/<run-directory>/
```

A complete viewer checkpoint contains both `actor.pt` and `world_model.pt`.

## Open the native viewer

The following command selects the most recently modified checkpoint containing both required model files and launches the native viewer:

```bash
LATEST=$(find logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch \
  -type f -name actor.pt -printf '%T@ %h\n' | sort -nr | \
  while read -r stamp dir; do
    if [ -s "$dir/actor.pt" ] && [ -s "$dir/world_model.pt" ]; then
      printf '%s\n' "$dir"
      break
    fi
  done)

test -n "$LATEST" || { echo "No complete checkpoint found"; exit 1; }
echo "Loading: $LATEST"

.venv/bin/python src/supermimic/scripts/play_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --checkpoint-dir "$LATEST" \
  --device cuda
```

The viewer presents the simulated robot alongside the learned model predictions. The blue ghost represents the one-step prediction; the green ghost represents the closed-loop imagined rollout.

## Task design

- **Control:** 12 joint-position targets
- **Command:** planar linear velocity and yaw rate
- **Physics timestep:** 0.005 s
- **Control timestep:** 0.02 s
- **Scene:** flat ground plane
- **Reference motion:** none

The task uses foot-contact information for gait-related rewards and contact prediction. It does not load motion clips or require an `asimov_ppo_rollout.npz` reference file.

## Troubleshooting

### CUDA is unavailable

Check the installed driver and the PyTorch build from the project environment:

```bash
nvidia-smi
.venv/bin/python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

### The viewer cannot find a checkpoint

Run the checkpoint search from the `supermimic-asimov` directory and confirm that a run directory contains both `actor.pt` and `world_model.pt`.

### Training runs out of GPU memory

Reduce `--runner.num-envs` (for example, from `64` to `32` or `8`) and restart training.

## License

See the repository license file.
