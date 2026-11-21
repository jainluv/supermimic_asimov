# Asimov SuperMimic Workspace

This workspace contains the original [SuperMimic](https://github.com/HybridRobotics/supermimic) implementation, the Asimov-enabled [MJLab](https://github.com/mujocolab/mjlab) simulator, and the Asimov locomotion project.

> **Status: Under development.** The reference-free locomotion task and its evaluation are ongoing. Stable walking and hardware deployment have not yet been established.

## Projects

| Directory | Role |
|---|---|
| [`supermimic/`](supermimic/README.md) | Original SuperMimic motion-tracking implementation. |
| [`asimov-mjlab/`](asimov-mjlab/README.md) | MJLab fork containing the Asimov robot model and simulation assets. |
| [`supermimic-asimov/`](supermimic-asimov/README.md) | Active reference-free, command-conditioned locomotion experiment. |

Keep the three directories side by side. `supermimic-asimov` installs `asimov-mjlab` as an editable local dependency. The original `supermimic` checkout is separate and uses the `mjlab_research` path declared in its own `pyproject.toml` if you want to install that project independently.

## Set up the Asimov project

The tested setup is Linux x86-64 with Python 3.13, `uv`, and an NVIDIA driver for CUDA training. Install `uv` if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create the environment from the Asimov project directory:

```bash
cd ~/supermimic_ws/supermimic-asimov
uv venv mimic --python 3.13
source mimic/bin/activate
uv sync --active --python 3.13 --extra cu128 --no-dev \
  --default-index https://pypi.org/simple \
  --no-sources-package mujoco
```

The local dependency is `../asimov-mjlab`; do not move the two directories apart. Detailed setup and commands are in [`supermimic-asimov/README.md`](supermimic-asimov/README.md).

## Train Asimov

A quick 100-iteration run:

```bash
cd ~/supermimic_ws/supermimic-asimov
mimic/bin/python src/supermimic/scripts/train_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --runner.max-iterations 100 \
  --runner.save-interval 100 \
  --runner.headless True \
  --runner.use-wandb False
```

A 10,000-iteration run, saving every 500 iterations:

```bash
mimic/bin/python src/supermimic/scripts/train_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --runner.max-iterations 10000 \
  --runner.save-interval 500 \
  --runner.headless True \
  --runner.use-wandb False
```

Each command starts a fresh run. Checkpoints are saved under `supermimic-asimov/logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch/<timestamp>/`.

## Open the policy viewer

From a second terminal, select the newest checkpoint containing both required model files and open it in the native MuJoCo viewer:

```bash
cd ~/supermimic_ws/supermimic-asimov
CKPT="$(find logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch \
  -type f -name actor.pt -printf '%T@ %h\n' | sort -nr | \
  while read -r stamp dir; do
    if [ -s "$dir/actor.pt" ] && [ -s "$dir/world_model.pt" ]; then printf '%s\n' "$dir"; break; fi
  done)"
test -n "$CKPT" || { echo "No complete checkpoint found"; exit 1; }
mimic/bin/python src/supermimic/scripts/play_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --checkpoint-dir "$CKPT" --device cuda
```

The viewer displays the robot running the saved policy. The green/blue prediction ghosts from the original SuperMimic viewer are not yet part of this scratch playback script.
