# SuperMimic

This directory contains the original SuperMimic codebase, retained in this workspace as a reference for its learned world-model and policy-training architecture.

SuperMimic is a humanoid motion-tracking framework built on MJLab. Its original workflow trains a policy to follow supplied motion references using a learned differentiable world model.

## In this workspace

The original implementation is kept separate from the Asimov adaptation. The active Asimov project is in [`../supermimic-asimov/`](../supermimic-asimov/), and uses the local [`../asimov-mjlab/`](../asimov-mjlab/) package.

This checkout is primarily retained for source comparison. Its own `pyproject.toml` declares a separate sibling MJLab dependency for standalone installation; the Asimov scratch-locomotion project does not depend on this checkout.

## Upstream

- [SuperMimic project](https://github.com/HybridRobotics/supermimic)
- [Project website](https://supermimic.github.io/)

Refer to the upstream project for its original setup instructions, supported tasks and usage.
