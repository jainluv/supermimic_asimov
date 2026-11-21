# SuperMimic-Asimov

Reference-free locomotion experiments for the Asimov 12-DoF biped. The active task, `SuperMimic-ScratchLocomotion-Asimov-12DOF`, learns from simulator experience using velocity commands and a learned world model. It does not load a motion-reference NPZ or prerecorded gait.

## Requirements

- Linux x86-64 and Python 3.13
- `uv`
- NVIDIA GPU and a working NVIDIA driver for CUDA training
- Desktop display session for the native MuJoCo viewer

Install `uv` if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Workspace layout

Keep the project beside the local MJLab fork:

```text
supermimic_ws/
├── asimov-mjlab/
└── supermimic-asimov/
```

`pyproject.toml` installs `../asimov-mjlab` as an editable dependency. The two directories must remain siblings.

## Install

```bash
cd ~/supermimic_ws/supermimic-asimov
uv venv mimic --python 3.13
source mimic/bin/activate
uv sync --active --python 3.13 --extra cu128 --no-dev \
  --default-index https://pypi.org/simple \
  --no-sources-package mujoco
```

Verify the environment and GPU:

```bash
mimic/bin/python -c "import torch, mujoco, mjlab; print('Torch:', torch.__version__); print('MuJoCo:', mujoco.__version__); print('CUDA:', torch.cuda.is_available()); print('MJLab:', mjlab.__file__)"
nvidia-smi
```

If CUDA reports `False`, check the driver before starting a GPU run.

## Train

Run from `~/supermimic_ws/supermimic-asimov`. Both commands start a **fresh run** with newly initialized models; they do not resume a previous checkpoint.

100-iteration test run:

```bash
mimic/bin/python src/supermimic/scripts/train_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --runner.max-iterations 100 \
  --runner.save-interval 100 \
  --runner.headless True \
  --runner.use-wandb False
```

10,000 iterations, saving every 500 iterations:

```bash
mimic/bin/python src/supermimic/scripts/train_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --runner.max-iterations 10000 \
  --runner.save-interval 500 \
  --runner.headless True \
  --runner.use-wandb False
```

`--runner.headless True` runs training without opening a viewer. `--runner.use-wandb False` disables W&B logging for this run. Keep the training terminal open until it finishes.

## Checkpoints

The runner saves `actor.pt`, `world_model.pt`, and `training_metadata.json` under:

```text
logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch/<timestamp>/
```

List runs newest first:

```bash
ls -td logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch/*/
```

## View a trained policy

For a specific run, replace `<timestamp>` with the checkpoint directory name:

```bash
mimic/bin/python src/supermimic/scripts/play_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --checkpoint-dir logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch/<timestamp> \
  --device cuda
```

To automatically select the newest complete checkpoint:

```bash
CKPT="$(find logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch \
  -type f -name actor.pt -printf '%T@ %h\n' | sort -nr | \
  while read -r stamp dir; do
    if [ -s "$dir/actor.pt" ] && [ -s "$dir/world_model.pt" ]; then printf '%s\n' "$dir"; break; fi
  done)"
test -n "$CKPT" || { echo "No complete checkpoint found"; exit 1; }
echo "Opening $CKPT"
mimic/bin/python src/supermimic/scripts/play_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --checkpoint-dir "$CKPT" --device cuda
```

Run playback in a desktop session with a working display. If training is still running, use a checkpoint after its save has completed and launch playback in a second terminal. The current scratch viewer shows the simulated robot; the original green/blue world-model ghost overlay has not yet been connected to this viewer.

## Main files

| File | Purpose |
|---|---|
| `src/supermimic/scripts/train_scratch_locomotion.py` | Training entry point. |
| `src/supermimic/runners/scratch_locomotion_runner.py` | Data collection, world-model and actor updates, checkpoint saving. |
| `src/supermimic/tasks/asimov_scratch_env_cfg.py` | Robot, scene, sensors and task configuration. |
| `src/supermimic/envs/scratch_locomotion_env.py` | Imagined locomotion environment, reward and termination logic. |
| `src/supermimic/utils/asimov_fk.py` | Differentiable leg forward kinematics. |
| `src/supermimic/scripts/play_scratch_locomotion.py` | Checkpoint playback in the native viewer. |

The Asimov robot model and MJCF assets are in `asimov-mjlab/src/mjlab/asset_zoo/robots/asimov/`.

## Scope

This is a SuperMimic-inspired, reference-free locomotion experiment, separate from the original motion-tracking project in `../supermimic`. Visible leg movement or a completed training run is not, by itself, evidence of stable walking; evaluate balance, falls, foot contact, slip and velocity tracking.
