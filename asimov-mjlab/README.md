# Asimov MJLab

An Asimov-specific MJLab codebase providing the robot model and simulation integration used by the locomotion project.

## Role

This repository contains the MJLab package, Asimov robot description, MJCF model, assets, actuator configuration and simulation components.

The active project, [`../supermimic-asimov/`](../supermimic-asimov/), installs this checkout as an editable local dependency:

```toml
mjlab = { path = "../asimov-mjlab", editable = true }
```

Keep this directory alongside `supermimic-asimov` so the local dependency path resolves.

## Upstream

This is the workspace's Asimov-specific MJLab fork. For the upstream simulator, see [MJLab](https://github.com/mujocolab/mjlab).
