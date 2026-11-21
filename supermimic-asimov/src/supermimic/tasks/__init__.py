"""Register SuperMimic tasks."""

from mjlab.tasks.registry import list_tasks, load_rl_cfg, register_mjlab_task

from .env_cfgs import gencoord_env_cfg, maxcoord_env_cfg

# We reuse the RL config from the base tracking task
BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-G1",
    env_cfg=gencoord_env_cfg(),
    play_env_cfg=gencoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-MaxCoord-G1",
    env_cfg=maxcoord_env_cfg(),
    play_env_cfg=maxcoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

# Reference-free Asimov locomotion tasks. The legacy GenCoord task ID is kept
# as an alias for local scripts, but it now resolves to this scratch task and
# therefore never loads a motion clip.
from .asimov_scratch_env_cfg import asimov_scratch_locomotion_env_cfg

_scratch_env_cfg = asimov_scratch_locomotion_env_cfg()
_scratch_play_env_cfg = asimov_scratch_locomotion_env_cfg(play=True)
_scratch_rl_cfg = load_rl_cfg(BASE_TASK_ID)

for _task_id in (
    "SuperMimic-ScratchLocomotion-Asimov-12DOF",
    "SuperMimic-GenCoord-Asimov-12DOF",
):
    # Do not catch ValueError broadly: it can hide a broken configuration.
    if _task_id not in list_tasks():
        register_mjlab_task(
            task_id=_task_id,
            env_cfg=_scratch_env_cfg,
            play_env_cfg=_scratch_play_env_cfg,
            rl_cfg=_scratch_rl_cfg,
        )
