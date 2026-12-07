# Experiment log — baselines and diagnostics (2026-12-07 night)

Purpose: numbers that say why the current force-reactive controller fails and which fix comes first.
No new methods; no reward/architecture changes except the H4/H5 oracle-input finetunes.
Code at `6026f88` + uncommitted additions listed at the bottom. Compute: MIT Engaging, L40S.

Naming: **reach walker** = `Humanoid-Bimanual-Reach-Flat-Unitree-G1` without torso DR (README "Stage 1");
**torso-load walker** = same task, finetuned with torso-wrench DR ("Stage 1′");
**force-aware walker** = `Humanoid-ForceReactive-Flat-Unitree-G1` ("Stage 2", the v7 recipe).

---

## 0. Plan facts checked against the repo

| plan statement | verdict | detail |
|---|---|---|
| No checkpoints in the repo | **true**, but local runs exist | `logs/` (git-ignored) on this cluster holds `g1fm-s1-seed0` (reach walker, 4096 envs, 4000 it, HEAD) and `g1fm-s1p-seed0` (torso-load walker, 1024 envs, 10000 it). The workstation checkpoints `model_3200_locked_reference.pt` / `force-reactive-v7-resume/model_23949.pt` are **not** here; wandb has the v7-resume run (`humanoid-g1-carry/pu52dmus`) with its full config, used below to reconstruct the recipe. |
| `analysis/arm_load_budget.py` already written | **false** | did not exist anywhere (repo, Humanoid-Safety, G1-Balance-Push). Written tonight (`analysis/`). |
| `PLAN_LOG.md` available for env vars | **false** | not in the repo (referenced by comments only). Recipe reconstructed from the wandb config + train.py docstring. |
| Hand commands are 3-D positions only | true | `hand_pose_command.py`: `[x,y,z]` per hand, pelvis frame. |
| Loads are force fields, carry 2–8 kg split L/R, push tied to vx, `max_force_n` 25 N | true, with three things the plan omits | (1) **direction is uniform over the sphere for both regimes** — "carry" sets only the magnitude, it is not a downward weight (`force_field.py:_resample_command`). (2) Force acts at the **wrist_yaw_link CoM with zero moment arm** (`force_pos_ratio_range=(0,0)`, torque-aware clamp off) — no palm moment reaches the wrist joints. (3) Ramp(2–4 s)–hold(1.5 s)–ramp–zero(0.5 s) cycles, not sustained loads. Split is lever statics, `f∈[0.3,0.7]`; magnitude ×U(0.85,1.15); 25 N cap ⇒ 8 kg at 70/30 (55 N) is capped to 25 N. |
| Stage-2 actor history H=1, sees joint_pos/vel/last_action | true | `DEFAULT_OBS_HISTORY=1`; actor 112-d = Stage-1 104-d + F_cmd(6) + K_cmd(2). (RESULTS §3's 810-d strided contract belongs to the Architecture-B line, not this task.) |
| Arm PD gains | true | K = 14.25 N·m/rad (shoulders/elbow/wrist-roll, 25 N·m), 16.78 (wrist pitch/yaw, 5 N·m); D = 0.907 / 1.068; action scale 0.4386 / 0.0745 rad/unit. Physics 5 ms, policy 50 Hz. |
| Stage 2 has force (±40 N) and stiffness (150–700 N/m) commands, UniFP-style compliant target | true, with one omission | reward target is `x_cmd + clamp((F_ext − F_cmd)/K, ±0.12 m)` (std 0.15 m), **but F_cmd is sampled independently of the actual load** (uniform ±40 N/axis, 20 % zero). The actor never observes F_ext. |
| v7 lineage | plan says "from each Stage-1 seed" | v7 = v2-valid reach walker (4000 it) → torso-load walker (10000 it, 1024 envs) → force-reactive v7 (1050 it) + v7-resume (23950 it) = 25000 it at 1024 envs, seed 42. Rebuilt with the same lineage. |
| "8000 iters" for Stage 2 | **cannot reach v7's difficulty** | fall-gated curriculum advances ≤0.025 per 7200 env-steps (≈300 it). v7's own history: `curriculum_scale` = 0.375 at 8000 it, 1.0 at ≈22000 it. Runs go to 25000 it; the 8000-it checkpoint is evaluated as the plan's endpoint and the final one as the v7-equivalent. |

## 1. Part B — baselines

### Recipe (reconstructed v7)
- Reach walker: `CARRY_TORSO_DR=0`, 4096 envs, 4000 it.
- Torso-load walker: `CARRY_TORSO_DR=1`, 1024 envs, 10000 it, warm start from reach walker `model_3999`.
- Force-aware walker: `CARRY_OBS_HISTORY=1`, **`CARRY_HAND_POSE_RAW_WEIGHT=0`** (the raw hand-position reward was added after v7; v7's reward set has no `track_{left,right}_hand` term — turning it off reproduces v7's rewards), all other knobs default (= v7 values: fall-gated curriculum from 0.0, max force 25 N, push scale 15, spring prob 0), 1024 envs, 25000 it, warm start from torso-load walker final checkpoint (actor 104→112, critic 119→125 prefix load).
- Known deviation from v7: `HAND_WORKSPACE_VALID` (x 0.20–0.35, z 0.05–0.35) is HEAD's hand-target range; v7 sampled x 0.20–0.50, z −0.15–0.35. It is a constant, not an env var; kept as HEAD.
- Checkpoint every 500 it. Auto-resume: `baselines/train.sbatch` requeues itself on the 6 h cap / preemption; `baselines/run_segment.py` continues from the newest checkpoint as segment `<run>-r<k>` and shifts the launch-relative schedules (velocity-command curriculum step, torso-DR ramp start) so they continue rather than restart. Hand-disturbance curriculum state is restored from the checkpoint itself.
- Seeds 0/1/2 (`--agent.seed`). Seed-0 reach and torso-load walkers are the pre-existing `g1fm-s1-seed0` / `g1fm-s1p-seed0` (same HEAD, same recipe).
- wandb project `humanoid-g1-carry`, group = run name.

### Runs

| run id (wandb group) | walker | seed | SLURM job | warm start | envs | iters | wall time | s/iter | env-steps/s |
|---|---|---|---|---|---|---|---|---|---|
| g1fm-s1-seed0 (existing, 2026-12-03) | reach | 0 | — | scratch | 4096 | 4000 | 49 min | ≈0.74 | ≈133 k |
| g1fm-s1p-seed0 (existing, 2026-12-03) | torso-load | 0 | — | g1fm-s1-seed0/model_3999 | 1024 | 10000 | 88 min | ≈0.53 | ≈46 k |
| bl-s1-seed1 | reach | 1 | 32034479 | scratch | 4096 | 4000 | TBD | 0.77 | ≈128 k |
| bl-s1-seed2 | reach | 2 | 32034481 | scratch | 4096 | 4000 | TBD | 0.77 | ≈128 k |
| bl-s1p-seed1 | torso-load | 1 | 32034522 | bl-s1-seed1 final | 1024 | 10000 | TBD | | |
| bl-s1p-seed2 | torso-load | 2 | 32034524 | bl-s1-seed2 final | 1024 | 10000 | TBD | | |
| bl-s2-seed0 | force-aware | 0 | 32034445 | g1fm-s1p-seed0/model_9999 | 1024 | 25000 | TBD | 0.72 | ≈34 k |
| bl-s2-seed1 | force-aware | 1 | 32034523 | bl-s1p-seed1 final | 1024 | 25000 | TBD | | |
| bl-s2-seed2 | force-aware | 2 | 32034525 | bl-s1p-seed2 final | 1024 | 25000 | TBD | | |

Budget implied (one L40S): reach walker ≈ 50 min; torso-load ≈ 1.5 h; force-aware 25 k it ≈ 5 h (8 k it ≈ 1.6 h);
a 1500-it finetune ≈ 18 min; a Part C eval condition (256 envs, 20 s sim) ≈ 20–30 s + ~2 min env build/JIT.
Full pipeline per seed ≈ 7.5 h GPU. Per-user cap on `mit_normal_gpu` is 2 GPUs (6 h wall); the rest ran on
`mit_preemptable` (4 GPUs), which is why auto-resume exists.

## 2. Part A — physics budget

Run: `python analysis/arm_load_budget.py` (≈1.5 min CPU) and `analysis/arm_observer_check.py` (SLURM CPU jobs
32035893/32035894, 10 bias/noise draws). Model = mjlab entity compiled to plain MuJoCo (exact training gains,
limits, armature, grasp sites), pelvis fixed upright, waist 0, KNEES_BENT legs. Full tables:
`analysis/results/arm_load_budget.md`, `analysis/results/observer_summary.md`, `analysis/results/arm_modal.txt`.

### A.1 Load budget (static, τ = g(q) − Jᵀ F)

Postures (hand-site targets, pelvis frame, left hand; right mirrored): neutral (0.20, 0.20, 0.00);
close carry (0.30, 0.15, 0.10); extended carry (0.45, 0.15, 0.15); hug (0.33, 0.06, 0.12) with the load on the
**mid-forearm**; chest reach / door handle (0.40, 0.20, 0.30). "Default" = IK with wrists pulled to neutral;
"best" = same hand position, hand orientation searched over the arm null space (an upper bound — the best
orientations are often not a usable grasp, e.g. hand pointing down).

| posture | load (per hand) | max F/hand at ≤70 % util, default | limiting joint | best orientation | limiting joint |
|---|---|---|---|---|---|
| neutral | carry (down) at hand | 20 N | wrist pitch | 81 N | shoulder pitch |
| close carry | carry at hand | 21 N | wrist pitch | 49 N | shoulder pitch |
| extended carry | carry at hand | 20 N | wrist pitch | 28 N | shoulder pitch |
| chest reach | carry at hand | 26 N | wrist pitch | 33 N | shoulder pitch |
| **hug** | carry on **forearm** | **118 N** | shoulder pitch | 120 N (grid cap) | — |
| hug | same load at the hand site | 21 N | wrist pitch | 43 N | shoulder pitch |
| close carry | squeeze (palms pushed apart) | 33 N | wrist yaw | 71 N | wrist yaw |
| close carry | squeeze + 20 N carry | **8 N** | wrist pitch | 69 N | wrist pitch |
| hug | squeeze on forearm (+0 / +20 N carry) | 82 / 82 N | shoulder roll | 98 / 99 N | shoulder roll |
| extended carry | squeeze + 20 N carry | **0 N** (20 N carry alone is at 69 %) | wrist pitch | 24 N | wrist yaw |
| chest reach | door pull 2-hand / 1-hand (force on hand pointing away) | 35 / 35 N | wrist pitch | >120 N | — |

Plan's highlights, re-measured: extended carry wrist pitch **69 % at 20 N/hand, 100 % at 30 N/hand** ✔;
holding 20 N/hand there needs a wrist-pitch target offset of −0.21 rad = **−2.8 action units** ✔ and a shoulder
pitch offset of −0.97 rad, of which −0.60 rad is the load (−0.37 rad is the arm's own weight) ✔. Close carry
differs from the plan (96 % at 30 N, not ~50 %): wrist torque depends on hand orientation, which the plan's
script presumably fixed differently; the best-orientation column brackets it. Waist utilization reaches 59 %
(extended, 20 N/hand) and 77 % (30 N/hand) — the waist is the next limiter after the wrists.

**Conclusion A.1.** With load at the palm, every posture is wrist-limited at **≈20 N/hand (≈4 kg box at 50/50)**;
choosing a better hand orientation buys at most 1.4–2.4×. Moving contact to the forearms (hug) moves the limit to
the shoulders at **≈80–120 N/hand**. The 25 N/hand training cap already sits above the 70 % palm budget — but
training never loads the wrist joints, because the field acts at the wrist CoM (see §0). A combined squeeze+carry
at the palms is essentially infeasible in the extended posture.

### A.2 Observer accuracy (least-squares hand force from joint data, fixed targets, training PD)

| estimator, noisy sensors | close carry steady | close carry 20 ms / 100 ms / 200 ms after step | extended carry steady | extended carry 20 / 100 / 200 ms |
|---|---|---|---|---|
| quasi-static (gravity + PD torque) | 1.2–2.0 N (5–12 %) | 51 % / 14–23 % / 34–37 % | 2.9–5.3 N (13–29 %) | 86–89 % / 28–35 % / 65–95 % |
| + inertia (M·q̈ from finite-differenced q̇) | same | 11–16 % / 7–14 % / 6–12 % | same | 18–27 % / 17–30 % / 18–28 % |

100 ms impulses: quasi-static mean error inside the pulse 37–41 % (close) / 66–72 % (extended), and still
4–29 N wrong 100 ms *after* the pulse; with inertia 10–14 % / 17–29 %. Clean sensors: steady state ≤1.0 N
(static) / 0.09 N (dynamic) → steady-state error is almost entirely encoder bias (K·0.015 rad ≈ 0.2 N·m/joint).

Why transients are bad: the arm PD loop is **underdamped by design**. Gains were sized as K = armature·(2π·10 Hz)²,
D = 2·2·armature·ω (ζ = 2 assuming rotor inertia only, 0.0036 kg·m²), but the effective shoulder inertia at carry
postures is 0.10–0.19 kg·m². Coupled arm modes: **1.3–1.7 Hz, ζ ≈ 0.26–0.34** (shoulders), 4–5 Hz ζ ≈ 0.8–1.0
(elbow/shoulder-yaw); wrists are overdamped (ζ 1.4–1.9). Any 2 kg payload at the hand roughly doubles shoulder
inertia (f ≈ 1 Hz, ζ ≈ 0.2).

**Conclusion A.2.** A physics observer is good enough for *static* load (±1–5 N, bias-limited — a calibration
offset would remove most of it) but a quasi-static one is unusable for the first ~200 ms of any contact change
because the arm rings at ~1.5 Hz. Including the inertia term recovers 10–20 % accuracy in simulation (upper bound:
exact model, noise-free velocity). Decision: an observer is viable for the load-feedforward use case; for
contact-onset detection it needs the dynamic term (momentum observer) or a learned estimator — and stiffer
/ better-damped arm gains would shrink the problem at the source.

## 3. Part C — hypothesis tests

## 4. Code added tonight
- `analysis/g1_arm_model.py`, `analysis/arm_load_budget.py`, `analysis/arm_observer_check.py`, `analysis/h2_decompose.py`
- `baselines/run_segment.py`, `baselines/train.sbatch`, `baselines/eval.sbatch`
- `eval/baseline_eval.py` (Part C harness)
- `src/humanoid_carry_mjlab/mdp/oracle_force_observations.py` + `_add_oracle_force_observation` in `env_cfg_stage2.py`
  (gated by `CARRY_ORACLE_FORCE_OBS`, default off → no effect on any other run)
