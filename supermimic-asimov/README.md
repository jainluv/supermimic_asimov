# Asimov Reference-Free Locomotion with a SuperMimic-Inspired World Model

This directory contains the active Asimov 12-DoF scratch-locomotion implementation. It uses MJLab/MuJoCo-Warp for simulation and a learned world-model/actor training pipeline inspired by SuperMimic.

**This is the reference-free experiment.** Its objective is to learn command-conditioned locomotion from simulator interaction. It does not train against a walking-reference NPZ, demonstration clip, motion library, or copied gait. The older reference-conditioned GenCoord workflow may still exist elsewhere in the workspace, but it is a different task and is not the active scratch training objective.

> **Research status:** Experimental. A previous 1,000-iteration scratch run produced a reloadable `actor.pt` and `world_model.pt`. A fresh 10,000-iteration run is the current training target. Stable walking, robust command tracking, held-out world-model accuracy, and sim-to-real transfer remain to be demonstrated. The native viewer currently does not render the original green/blue ghost overlay.

## 1. Active task

```text
SuperMimic-ScratchLocomotion-Asimov-12DOF
```

The robot has 12 actuated joints, in this action order:

```text
left_hip_pitch_joint
left_hip_roll_joint
left_hip_yaw_joint
left_knee_joint
left_ankle_pitch_joint
left_ankle_roll_joint
right_hip_pitch_joint
right_hip_roll_joint
right_hip_yaw_joint
right_knee_joint
right_ankle_pitch_joint
right_ankle_roll_joint
```

The policy receives a velocity command with three values:

```text
[vx, vy, wz]
```

where `vx` is forward linear velocity, `vy` is lateral linear velocity, and `wz` is yaw rate. In the recorded 1,000-iteration run, the configured command ranges were:

```text
vx: [ 0.0,  0.6]
vy: [-0.1,  0.1]
wz: [-0.3,  0.3]
```

These are command-sampling ranges, not verified tracking limits. A policy must be evaluated against measured simulator velocities before claiming command tracking.

## 2. Training concept

The implementation follows this high-level loop:

1. The current actor acts in the Asimov MJLab environment.
2. The runner records simulator transitions and stores them in a replay buffer.
3. The world-model learner fits a neural dynamics model on replay windows.
4. The learned dynamics model is used to generate imagined rollouts.
5. The actor is optimised through those imagined rollouts using differentiable model dynamics and backpropagation through time (BPTT).
6. The runner periodically saves the actor and world-model parameters.

This is not a conventional PPO training entry point. The active script is `train_scratch_locomotion.py`, and the active runner is `ScratchLocomotionRunner`. Do not confuse this experiment with the legacy reference-conditioned `train.py` / `play.py` pipeline.

## 3. Important implementation files

```text
src/supermimic/
├── scripts/
│   ├── train_scratch_locomotion.py
│   ├── play_scratch_locomotion.py
│   └── validate_scratch_locomotion.py
├── envs/
│   └── scratch_locomotion_env.py
├── runners/
│   └── scratch_locomotion_runner.py
├── tasks/
│   └── asimov_scratch_env_cfg.py
└── utils/
    └── asimov_fk.py
```

The task configuration connects the Asimov MJLab robot to the scratch-locomotion environment. The runner owns replay collection, world-model and actor updates, run metadata, and checkpoint saving. The playback script reconstructs the configured model, loads the saved world model and actor, and executes the policy in a one-environment simulation.

## 4. Development environment

The current Linux workstation uses a Python 3.13 virtual environment named `mimic` inside this directory. The editable MJLab dependency is the sibling checkout `../asimov-mjlab/`.

Activate the existing environment:

```bash
cd ~/supermimic_ws/supermimic-asimov
source mimic/bin/activate
```

Or call the interpreter directly:

```bash
cd ~/supermimic_ws/supermimic-asimov
mimic/bin/python -c "import mjlab.tasks, supermimic.tasks; print('imports OK')"
```

For a fresh environment on the same Linux/CUDA setup, the workspace has used:

```bash
cd ~/supermimic_ws/supermimic-asimov
uv venv mimic --python 3.13
source mimic/bin/activate
uv sync --active --python 3.13 --extra cu128 --no-dev \
  --default-index https://pypi.org/simple \
  --no-sources-package mujoco
```

The explicit PyPI default and `--no-sources-package mujoco` are part of the dependency-resolution workaround used in this workspace. Check the project's current `pyproject.toml` and local source configuration before changing index settings. Do not run a plain `uv sync` as a blind repair step on an already working environment.

## 5. Start a fresh 10,000-iteration run

The following command starts a **new run from initialised parameters**. It does not resume a saved actor or world model:

```bash
cd ~/supermimic_ws/supermimic-asimov
mimic/bin/python src/supermimic/scripts/train_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --runner.max-iterations 10000 \
  --runner.save-interval 500 \
  --runner.headless True \
  --runner.use-wandb False
```

Configuration:

| Option | Value | Purpose |
|---|---:|---|
| `max_iterations` | `10000` | Training iteration target for this run. |
| `save_interval` | `500` | Periodic checkpoint interval. |
| `headless` | `True` | No training viewer window. |
| `use_wandb` | `False` | Local run without W&B logging. |

Keep the training terminal open while the process is running. To inspect output from another terminal, locate the run directory and log files under `logs/`. If you interrupt training, the latest periodic checkpoint may be available, but do not assume the runner can resume optimiser/replay-buffer state unless resume support has been explicitly implemented and tested.

### Run metadata

Every run should be inspected through its `training_metadata.json`. The previous development checkpoint recorded:

```json
{
  "task": "SuperMimic-ScratchLocomotion-Asimov-12DOF",
  "reference_free": true,
  "representation": "gencoord",
  "actor_obs": "rep_state",
  "history_length": 1,
  "latent_dim": 32,
  "max_iterations": 1000,
  "iteration": 999,
  "num_envs": 8,
  "save_interval": 100
}
```

That metadata describes the earlier 1,000-iteration run only. The new 10,000-iteration run should have a separate timestamped directory and metadata reflecting the new command-line overrides.

The same previous run recorded world-model hidden widths `(512, 512, 512)`, actor hidden widths `(512, 256, 128)`, critic hidden widths `(256, 128)`, replay buffer size `2000`, replay ratio `8`, and latent dimension `32`. Use the metadata from the actual checkpoint being evaluated rather than relying on defaults in the source code.

## 6. Checkpoints

Scratch checkpoints are written under:

```text
logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch/<timestamp>/
```

The playback script requires both files:

```text
actor.pt
world_model.pt
```

`training_metadata.json` is also important because it records the architecture and training configuration needed to reconstruct the actor/world model consistently.

List recent actor checkpoints:

```bash
cd ~/supermimic_ws/supermimic-asimov
find logs/SuperMimic-ScratchLocomotion-Asimov-12DOF \
  -type f -name actor.pt -printf '%TY-%Tm-%Td %TH:%TM  %p\n' \
  | sort -r | head -20
```

Before launching playback, verify that the same directory contains all required files:

```bash
CKPT="logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch/<timestamp>"
test -s "$CKPT/actor.pt" && test -s "$CKPT/world_model.pt" \
  && test -s "$CKPT/training_metadata.json" \
  && echo "Complete scratch checkpoint: $CKPT"
```

## 7. Play the trained policy in the native viewer

Open a second terminal so the training process can continue independently. Point playback at a complete checkpoint directory:

```bash
cd ~/supermimic_ws/supermimic-asimov
mimic/bin/python src/supermimic/scripts/play_scratch_locomotion.py \
  SuperMimic-ScratchLocomotion-Asimov-12DOF \
  --checkpoint-dir logs/SuperMimic-ScratchLocomotion-Asimov-12DOF/scratch/<timestamp> \
  --device cuda
```

The playback script uses the scratch task and loads `actor.pt` and `world_model.pt`. It does not need `--motion-file` and must not be pointed at a reference NPZ. Avoid using the older reference-conditioned `play.py` for this task.

### Native viewer versus ghost visualisation

The scratch playback implementation launches `mjlab.viewer.NativeMujocoViewer` and supplies a policy adapter that builds the actor input from the live environment observation, current twist command, and learned representation. This displays the actual MuJoCo robot and environment.

The green/blue ghost visualisation from the original SuperMimic viewer is not currently connected to this scratch playback path. The original viewer mixin expects reference-motion command data and replay-goal tables. Importing it unchanged would couple the reference-free experiment back to a reference-conditioned task. A proper overlay should be implemented separately by predicting future states from the live state using the learned world model and rendering those predictions without consulting any demonstration/reference data.

## 8. What counts as successful locomotion?

A viewer window opening or the robot moving its joints is not enough. Evaluate multiple fixed seeds and command sequences. At minimum, record:

- Fall/termination rate and time survived.
- Measured versus commanded `vx`, `vy`, and `wz`.
- Body/pelvis height and roll/pitch stability.
- Left/right leg alternation and step periodicity.
- Foot clearance, stance/swing timing, and ground contact.
- Horizontal drift and sliding.
- Action saturation, joint limits, and control effort.
- Performance across different reset seeds and command combinations.
- Held-out one-step and multi-step world-model prediction error against the real simulator.

A policy that attempts to move but falls is evidence of an early learned behaviour, not successful locomotion. Training duration alone does not establish success. Likewise, a completed 10,000-iteration run or low training loss does not replace evaluation.

## 9. Current limitations

- Stable walking and command tracking are not yet quantitatively demonstrated.
- A 10,000-iteration target is an experiment setting, not a guarantee that the policy will converge.
- The native scratch viewer currently has no green/blue predicted ghost overlay.
- World-model accuracy must be measured on held-out simulator transitions, including multi-step prediction.
- Contact timing, foot clearance, slip, and gait alternation need explicit evaluation.
- This is a simulation experiment; no hardware control or sim-to-real success is claimed.
- This task is reference-free and command-conditioned. It is not a motion imitation policy and does not reproduce a supplied human or robot motion clip.

## 10. Relation to upstream SuperMimic

The project takes inspiration from [HybridRobotics/SuperMimic](https://github.com/HybridRobotics/supermimic), which presents a differentiable-world-model approach for humanoid motion tracking. The Asimov scratch task changes the objective: it learns velocity-commanded locomotion without an external motion reference. That makes the project a SuperMimic-inspired reference-free locomotion experiment, not an exact reproduction of the upstream task or its reported motion-tracking metrics.
