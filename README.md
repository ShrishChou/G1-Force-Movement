# G1 Force-Reactive Locomotion

**Teaching a 29-DoF Unitree G1 to walk where it is told while its arms react to external forces it cannot feel.**

The target is a *task-agnostic* interface: command a base velocity and a hand pose relative to the torso, and
the robot walks in that direction while reacting appropriately at the hands — so pushing a trolley and
carrying a box become the same policy under different commands, not two training runs. The hardware
constraint that shapes everything here is that the G1 v1.5 has **no force sensing in the hands**, so applied
force has to be *inferred* from proprioception rather than measured.

Built on [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo-Warp) with PPO from
[rsl_rl](https://github.com/leggedrobotics/rsl_rl). Trained on a single RTX 4090.

> **Status: research in progress, reported honestly.** This is the working state of an active investigation,
> not a finished result with a clean headline number. Several of the most useful findings here are negative
> results or corrections to my own earlier conclusions, and they are labelled as such. See
> [docs/RESULTS.md](docs/RESULTS.md) for what is established, what is provisional, and what was retracted.

![force-reactive walking under hand load](docs/videos/carry_walk.gif)

*Locked dual-agent reference checkpoint, deterministic. Green is the commanded hand target, red the actual hand,
yellow the error, cyan the external wrench physics actually delivered to the wrist — the force the robot has no
sensor for. More clips, overlay legend and metrics: [docs/videos](docs/videos/README.md).*

---

## The approach

Prior work informing the design: [UniFP](https://unified-force.github.io/),
[ReLIC](https://arxiv.org/pdf/2506.07876),
[ForceControl (Pulkit Agrawal's group)](https://arxiv.org/abs/2405.01402), and
[SoftMimic](https://gmargo11.github.io/softmimic/).

Three ideas carry the architecture:

**1. Force fields during training, not force sensors.**
`mdp/force_field.py` applies a ramp-hold-ramp external wrench to each hand in simulation, in two regimes that
turn out to be genuinely different control problems: **carry** (sustained, mostly vertical load — the robot is
*resisting* a force) and **push** (horizontal resistance correlated with the commanded forward velocity — the
robot is *applying* one). A second, separate path (`mdp/torso_force_field.py`) applies sustained torso/pelvis
wrenches for Stage-1 push-recovery robustness. The true wrench is privileged: it reaches the critic and the
reward, never the actor.

**2. An MLP that learns to infer the force the robot cannot measure.**
`rl/force_estimator.py` trains a small MLP (256, 128) under privileged simulation supervision to predict the
per-hand external wrench **from actor observations only** — the same proprioceptive signals available on
hardware. At deployment only this predictor runs. Its output feeds back into the policy observation, so the
policy reacts to an *estimate* of force rather than a measurement.

**3. Staged curriculum, decomposed architectures.**
Stage 1 teaches walking while tracking independent hand-pose commands with no disturbance
(`env_cfg_stage1.py`). Stage 2 adds force/stiffness commands and the hand force fields
(`env_cfg_stage2.py`). Beyond that, several architectural variants exist to test *where* the competence should
live: a dual-agent upper/lower split (`rl/dual_agent_ppo.py`), a BC-residual policy
(`rl/bc_residual_ppo.py`), and "Architecture B" — an analytic IK-driven upper-body controller paired with an
RL lower body (`rl/analytical_upper_controller.py`, `env_cfg_archB.py`).

---

## Results

Full detail, provenance and caveats: **[docs/RESULTS.md](docs/RESULTS.md)**.

### The force estimator: separating magnitude from direction

The most useful architectural result here. Regressing the 6-number wrench under one combined loss learns
magnitude poorly. Splitting into a direction head (cosine loss) and a magnitude head (log1p + Huber) roughly
**tripled magnitude R²** — but sharing a trunk between the two heads destroyed left/right disentanglement.
Giving each head its own parameter stack fixed both at once.

![Force estimator architecture comparison](docs/figures/force_estimator.png)

Cosine loss and regularization were each tested and cleared as causes *before* shared parameters were
identified as the real failure mode. An oracle-direction check — the network's own magnitude combined with
ground-truth direction — localised the entire remaining gap to direction-head accuracy rather than to the
architecture.

### Force curriculum: relative accuracy improves as the task gets harder

Across a full Stage-2 run to `curriculum_scale = 1.0`, applied force magnitude grew **≈6.6×** while the
estimator's RMS error grew only **≈1.9×**. The estimator gets *relatively* more accurate as forces get larger,
which is the direction a curriculum needs.

### A solver that was diverging inside its own iteration budget

![IK solver divergence](docs/figures/ik_divergence.png)

The analytic upper controller's fixed-iteration IK returned its **last** iterate rather than its **best** one.
The residual bottomed out at iteration 7 and then got monotonically worse, so raising the iteration budget made
the controller *worse*. Per-env best-iterate tracking cut the nominal residual **0.1406 → 0.1020 m (−27%)** and
made the budget safe to raise from 12 to 24.

### Attributing a result to the right component

![Causal attribution](docs/figures/attribution.png)

A hand-error improvement was initially credited to retraining the lower-body policy. Independent re-derivation
showed the corrected *upper* controller produces essentially all of it — the old lower policy under the new
upper already reaches 0.0948 m — while retraining buys **balance only** (fall rate 0.2266 → 0.0026). This is
exactly the kind of error that survives self-review, which is why load-bearing claims in this project get
independently re-derived before they are written down as fact.

### Reward budget explains a gait pathology

![Reward budget](docs/figures/reward_budget.png)

The policy stands quietly for ~4.5 s and then breaks into a bouncing gait under a **zero** velocity command
(base height 0.765 → 0.742 m, hand error 0.03 → 0.08–0.13 m). The reward budget explains why: the `foot_gait`
term alone outweighs every uprightness term combined by 4.1×.

### Instrumentation before conclusions

Partway through, an audit found that the primary evaluation harness was averaging metrics over post-fall and
post-reset timesteps, that palm force was being applied at the wrist centre of mass with a **zero moment arm**,
and that no measured-force readback existed anywhere in the pipeline. Policy ranking and reward tuning were
suspended and a probe suite (A–H) was built to validate the chain input → physical action → observed output →
metric. Two real defects were found *by* the probes: the IK divergence above, and a 5-step observation history
against a measured **30.8-step** mean arm settling time. All force numbers from before that correction are
marked historical and are not comparable across it.

---

## Rollout videos

Deterministic rollouts of the locked reference checkpoint `model_3200_locked_reference.pt`. Full gallery,
overlay legend, per-clip metrics and the commands to regenerate them:
**[docs/videos/README.md](docs/videos/README.md)**.

### Walking on command while the hands are loaded

The clip at the top of this README is the core behaviour. The disturbance curriculum is pinned at **scale 0.275** — the
value this checkpoint's own sidecar JSON records as validated — so the load in the video is the load it was
evaluated under, not an invented one. `cmd vx 0.30 → measured 0.15 m/s`, wrench peak **14.6 N**, survival
**1.00** (0 of 48 envs fell), mean hand error **16.8 cm** left / **15.3 cm** right.

Hand tracking is the visible weakness and is not smoothed over here: the yellow error lines are long. The
[force estimator](#the-force-estimator-separating-magnitude-from-direction) and
[IK divergence](#a-solver-that-was-diverging-inside-its-own-iteration-budget) results above are the parts of
that story that are solved; the residual hand error is not.

### The gait pathology, under a zero velocity command

![zero velocity command gait pathology](docs/videos/stand_zerovel.gif)

The commanded velocity here is **exactly zero**. The policy stands quietly, then breaks into a stepping,
bouncing gait anyway from roughly 4 s. Across 48 envs, **2 fell** (survival 0.96) and the worst env reaches
64° of trunk tilt — under no command at all. This is the failure the
[reward budget](#reward-budget-explains-a-gait-pathology)
analysis explains — `foot_gait` alone outweighs every uprightness term combined by 4.1× — and it is in the
repository as a clip rather than only as a paragraph because it is obvious in one second of video and invisible
in the tables.

A third clip, the **push** regime (the robot *applying* force rather than resisting it), is in
[docs/videos](docs/videos/README.md). Push resistance scales as roughly
`15 × vx × curriculum_scale`, so it is only ~2 N at the validated scale and has to be driven past that scale to
be visible at all — which the clip states on its face.

Rendered headlessly with [`eval/render_force_reactive.py`](eval/render_force_reactive.py), added for this
purpose: `play_dual_agent.py` is an interactive Viser viewer that needs a browser and a human, and
`eval/visual_eval.py` covers Architecture B specifically.

---

## Repository layout

```
src/humanoid_carry_mjlab/       the project
  env_cfg_stage1.py             Stage 1: walk + independent hand-pose commands, no disturbance
  env_cfg_stage2.py             Stage 2: force/stiffness commands + hand force fields
  env_cfg_archB.py              Architecture B: analytic upper + RL lower
  mdp/force_field.py            hand force fields (carry / push regimes)
  mdp/torso_force_field.py      Stage-1 torso wrench disturbance
  mdp/strided_history.py        strided observation history [t, t-1, t-2, t-4, t-8, t-16, t-32]
  rl/force_estimator.py         the MLP force estimator
  rl/force_estimator_ppo.py     PPO with the estimator in the loop
  rl/dual_agent_ppo.py          dual-agent upper/lower PPO
  rl/bc_residual_ppo.py         BC-residual policy
  rl/analytical_upper_*.py      analytic IK upper-body controller (Architecture B)
src/g1_base/                    vendored G1 base env -- see NOTICE.md
eval/                           evaluation harnesses (ablation, force protocol, gates, video)
  render_force_reactive.py      headless rollout -> mp4 + metrics json (the docs/videos clips)
  visual_eval.py                Architecture-B visual eval (video + sheet + 9-panel graphs)
assets/dual_agent_checkpoints/  two committed reference checkpoints
docs/                           results, design notes, deployment contract, figures
  videos/                       rendered rollouts + per-clip metrics
train.py  train_dual_agent.py  train_analytical_upper.py  play.py  play_dual_agent.py
```

## Setup

Requires a **CUDA GPU** — mjlab simulates through MuJoCo-Warp and will not run on CPU.

```bash
pip install -e .
python scripts/fetch_g1_assets.py    # copies the G1 MJCF out of mjlab's asset zoo
python scripts/smoke_test.py         # imports + (on GPU) builds and steps an env
```

`smoke_test.py` runs its import checks on any machine; it skips environment construction when no CUDA device is
present, which is the expected result on a laptop.

```bash
# Stage 1 -- walk + hand-pose tracking
python train.py Humanoid-Bimanual-Reach-Flat-Unitree-G1 \
    --env.scene.num-envs 4096 --agent.max-iterations 4000

# Stage 2 -- force-reactive
python train.py Humanoid-ForceReactive-Flat-Unitree-G1 \
    --env.scene.num-envs 4096 --agent.max-iterations 8000

# Regenerate the figures above
python docs/figures/make_figures.py
```

## Provenance

Extracted from a private research monorepo. See [NOTICE.md](NOTICE.md) for what was vendored, what was
dropped, and third-party attribution.
