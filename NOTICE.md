# NOTICE — provenance and third-party code

## What this repository is

This is a standalone extraction of one line of my research work. It was
developed inside a private research monorepo; the task code, environment
configs, training entrypoints, evaluation harnesses and documentation here are
mine. They have been lifted out, rewired to run on their own, and stripped of
internal infrastructure (cluster job submission, internal artifact storage,
credential handling, task registries for unrelated projects).

Only the code belonging to this project was extracted. No unrelated code from
the source repository is included.

## Vendored base environment — `src/g1_base/`

The tasks here are built on top of a shared Unitree G1 base environment: the
robot's articulation and actuator specification, and a flat-terrain
velocity-tracking environment that every task config in this repo derives from.
That base lived in a separate module in the source repository, so a **minimal
slice of it is vendored** into `src/g1_base/` — without it, nothing here would
import, let alone run.

What was vendored: the G1 constants, the base velocity environment config, and
the MDP terms (rewards, observations, terminations, curriculums, velocity
command) that config references. What was deliberately dropped: the task
registry, the PPO runner configuration, the standalone training and playback
entrypoints, and the cluster-bundling glue. `g1_base` is a dependency in this
repo, not a runnable project.

Per its own header, the physical G1 motor specification in that module
(rotor inertias, gear ratios, damping, armature, torque limits) was copied
verbatim from mjlab's `g1_constants.py`.

## Third-party

- **[mjlab](https://github.com/mujocolab/mjlab)** — the MuJoCo-Warp RL
  framework everything here runs on. Pinned to revision
  `c0e0648d21324aaf922467bfa67782ed877d8c19`, because later
  revisions change observation and reward plumbing in ways these trained
  configurations depend on.
- **[rsl_rl](https://github.com/leggedrobotics/rsl_rl)** — the PPO
  implementation. The custom algorithms here (`src/humanoid_carry_mjlab/rl/`)
  subclass it.
- **Unitree G1 model** — the MJCF and meshes ship inside mjlab's asset zoo and
  are **not** vendored here. `scripts/fetch_g1_assets.py` copies them out of
  your mjlab install.

Please consult the upstream projects for their own licence terms.
