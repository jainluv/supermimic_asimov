# Asimov MJLab

This is the MJLab fork used to simulate the Asimov biped. It contains the robot configuration, MJCF model, meshes, actuators, sensors and simulator integration.

## Dependency used by the locomotion project

`supermimic-asimov/pyproject.toml` installs this checkout as an editable local dependency:

```toml
mjlab = { path = "../asimov-mjlab", editable = true }
```

Keep `asimov-mjlab/` beside `supermimic-asimov/`. Install the Python environment from `supermimic-asimov/`; a separate environment in this directory is not needed for the scratch-locomotion task.

Check that the active environment imports this checkout:

```bash
cd ~/supermimic_ws/supermimic-asimov
mimic/bin/python -c "import mjlab; print(mjlab.__file__)"
```

The printed path should include `asimov-mjlab/src/mjlab/`.

## Robot assets

The Asimov robot configuration and assets are under:

```text
src/mjlab/asset_zoo/robots/asimov/
```

The active 12-DoF task configuration is in the sibling project at:

```text
supermimic-asimov/src/supermimic/tasks/asimov_scratch_env_cfg.py
```

## Train and view

This repository provides the simulator and robot model; the training and playback entry points live in `supermimic-asimov/`. Follow its [`README.md`](../supermimic-asimov/README.md) for installation, the 100-iteration test, the 10,000-iteration training command and the native MuJoCo viewer command.

For general MJLab documentation, see [mujocolab/mjlab](https://github.com/mujocolab/mjlab).
