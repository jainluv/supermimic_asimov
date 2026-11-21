# Asimov MJLab workspace fork

This local MJLab source tree is the simulator dependency used by the
`supermimic-asimov` project. It includes the MuJoCo-Warp environment stack and
the Asimov 12-DoF biped model under `src/mjlab/asset_zoo/robots/asimov/`.

The Asimov robot definition, actuator constants, MJCF, and mesh assets are
loaded from this source tree. Keep this directory beside `supermimic-asimov`
when installing the workspace because the SuperMimic project resolves `mjlab`
through the relative path `../asimov-mjlab`.

This package is a local workspace dependency, not a prebuilt wheel. Install it
through `uv sync` from the sibling `supermimic-asimov` project.
