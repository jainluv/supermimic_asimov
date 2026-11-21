# SuperMimic

This is the original [HybridRobotics/SuperMimic](https://github.com/HybridRobotics/supermimic) codebase. It trains humanoid whole-body motion trackers using a learned differentiable world model. This checkout is kept as the upstream reference for the Asimov implementation.

The active Asimov scratch-locomotion project is in [`../supermimic-asimov/`](../supermimic-asimov/). It is a separate, reference-free velocity-commanded task. The commands in this README run the original reference-conditioned SuperMimic workflow.

## Dependency

This checkout's `pyproject.toml` points to a sibling `mjlab_research/` directory:

```toml
mjlab = { path = "../mjlab_research", editable = true }
```

To install the original project, `mjlab_research/` must exist beside `supermimic/`. This dependency is separate from the Asimov locomotion project, which uses `../asimov-mjlab`.

## Install

Install `uv` if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

With `mjlab_research/` available at the sibling path:

```bash
cd ~/supermimic_ws/supermimic
uv sync
```

## Train

The upstream README lists these G1 tasks:

- `SuperMimic-GenCoord-G1`
- `SuperMimic-MaxCoord-G1`

Train a policy (select the task and GPU for your machine):

```bash
CUDA_VISIBLE_DEVICES=0 uv run src/supermimic/scripts/train.py \
  SuperMimic-GenCoord-G1 --runner.run_name my_experiment
```

## Play

Play a run using its Weights & Biases run path:

```bash
uv run src/supermimic/scripts/play.py \
  SuperMimic-GenCoord-G1 --wandb-path <ENTITY/PROJECT/RUN_ID>
```

These commands are for the original G1 motion-tracking tasks. To train and view the Asimov scratch policy from local checkpoint files, use `supermimic-asimov/README.md`.

See the [upstream repository](https://github.com/HybridRobotics/supermimic) for project updates and details.
