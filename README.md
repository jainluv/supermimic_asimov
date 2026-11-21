# Asimov SuperMimic Workspace

An experimental robotics workspace bringing together the SuperMimic learning framework, an Asimov-specific MJLab simulation, and a reference-free locomotion project.

> **Status: Under development.** The Asimov locomotion pipeline, training stability, evaluation and visualization are still being developed.

## Projects

| Directory | Purpose |
|---|---|
| [`supermimic/`](supermimic/README.md) | Original SuperMimic implementation, retained as an architectural reference. |
| [`asimov-mjlab/`](asimov-mjlab/README.md) | MJLab fork containing the Asimov robot model, simulation assets and integration. |
| [`supermimic-asimov/`](supermimic-asimov/README.md) | Active Asimov 12-DoF reference-free locomotion project. |

`supermimic-asimov` uses `asimov-mjlab` as a local editable dependency. The original `supermimic` checkout is kept separately for reference and is not a runtime dependency of the Asimov scratch task.

## Current direction

The active task learns command-conditioned locomotion from simulator experience. It uses a learned dynamics model and actor, and does not require a motion-reference NPZ or demonstration gait.

See [`supermimic-asimov/README.md`](supermimic-asimov/README.md) for setup, training and playback commands.
