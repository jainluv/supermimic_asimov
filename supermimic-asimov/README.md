# SuperMimic-Asimov

A reference-free locomotion research project for the Asimov 12-DoF biped, built on MJLab and a SuperMimic-inspired learned world-model architecture.

> **Status: Under development.** Training, stable locomotion, quantitative evaluation and visualization are active areas of work. A trained checkpoint or viewer playback should not be taken as evidence of robust walking or sim-to-real performance.

## Approach

The policy receives a velocity command `[vx, vy, wz]` and controls the robot's 12 leg joints. The training pipeline collects simulator experience, learns a dynamics model and improves an actor using imagined rollouts. The scratch task is reference-free: it does not load a motion-reference NPZ, demonstration clip or prerecorded gait.

## Workspace dependency

The project expects the sibling `../asimov-mjlab` checkout and declares it as an editable local dependency. Keep both directories at the same workspace level.

## Train

From an environment with the project dependencies installed (the workspace environment is named `mimic`):

```bash
cd ~/supermimic_ws/supermimic-asimov
mimic/bin/python src/supermimic/scripts/train_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --runner.max-iterations 10000 \
  --runner.save-interval 500 \
  --runner.headless True \
  --runner.use-wandb False
```

## Play a checkpoint

```bash
cd ~/supermimic_ws/supermimic-asimov
mimic/bin/python src/supermimic/scripts/play_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --checkpoint-dir logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch/<timestamp> \
  --device cuda
```

A checkpoint directory must contain `actor.pt` and `world_model.pt`. Training writes checkpoints under `logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch/`.

## Main implementation

- `src/supermimic/runners/scratch_locomotion_runner.py` — data collection, world-model and actor updates, checkpointing.
- `src/supermimic/tasks/asimov_scratch_env_cfg.py` — Asimov task and simulator configuration.
- `src/supermimic/envs/scratch_locomotion_env.py` — imagined locomotion environment and objectives.
- `src/supermimic/utils/asimov_fk.py` — leg forward kinematics.
- `src/supermimic/scripts/` — training, playback and validation entry points.

## Scope

This is a SuperMimic-inspired, command-conditioned locomotion experiment, not the original motion-tracking task. The current native viewer displays the simulated robot; the original green/blue ghost-motion overlay is not yet integrated. No hardware or sim-to-real result is claimed.
