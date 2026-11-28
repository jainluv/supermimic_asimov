# Asimov Reference-Free Locomotion

A reference-free locomotion project for the 12-DoF Asimov humanoid, built on [SuperMimic](https://github.com/jainluv/supermimic_asimov) and the MJLab simulation stack.

The policy learns to follow velocity commands directly in simulation. It does not require a motion clip, retargeted reference trajectory, or motion-library loader. SuperMimic's learned world model is trained alongside the policy and supports model-based prediction and imagined rollouts.

<p align="center">
  <img src="assets/asimov_scratch_locomotion.gif" alt="Asimov reference-free locomotion in the MuJoCo viewer" width="420">
</p>

## Project

- **Robot:** Asimov humanoid, 12 actuated degrees of freedom
- **Task:** velocity-command locomotion learned from scratch
- **Simulator:** MuJoCo through MJLab
- **Learning:** SuperMimic world model, policy learning, and backpropagation through time
- **Observations:** base orientation and angular velocity, joint position and velocity, previous actions, and velocity command

The simulation viewer can display the physical MuJoCo state together with the learned model's one-step prediction and closed-loop imagined rollout.

## Repository layout

```text
supermimic_ws/
├── asimov-mjlab/          # Asimov robot and MJLab integration
├── supermimic-asimov/     # SuperMimic training and viewer code
├── assets/                # README media
└── README.md
```

## Getting started

Use the detailed installation and usage guide in **[supermimic-asimov/README.md](supermimic-asimov/README.md)**. It covers environment setup, training, checkpoint selection, and the native viewer.

## Acknowledgements

Built on the SuperMimic learning framework and MJLab simulation infrastructure.
