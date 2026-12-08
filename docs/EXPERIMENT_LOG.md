# Experiment log — baselines and diagnostics (2026-12-07 night)

Purpose: numbers that say why the current force-reactive controller fails and which fix comes first.
No new methods; no reward/architecture changes except the H4/H5 oracle-input finetunes.
Training ran at `6026f88` (clean); the tooling listed at the bottom was committed in `94180b5`, except
`eval/curriculum_diag.py`, `analysis/h9_plot.py` and the figures (added after that commit). Compute: MIT Engaging, L40S.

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
| bl-s1-seed1 | reach | 1 | 32034479 | scratch | 4096 | 4000 | 53 min | 0.80 | ≈123 k |
| bl-s1-seed2 | reach | 2 | 32034481 | scratch | 4096 | 4000 | 56 min | 0.85 | ≈116 k |
| bl-s1p-seed1 | torso-load | 1 | 32034522 | bl-s1-seed1/model_3999 | 1024 | 10000 | 90 min | 0.54 | ≈45 k |
| bl-s1p-seed2 | torso-load | 2 | 32034524 | bl-s1-seed2/model_3999 | 1024 | 10000 | 90 min | 0.55 | ≈45 k |
| bl-s2-seed0 | force-aware | 0 | 32034445 | g1fm-s1p-seed0/model_9999 | 1024 | 25000 | 5.4 h | 0.78 | ≈31 k |
| bl-s2-seed1 | force-aware | 1 | 32034523 | bl-s1p-seed1/model_9999 | 1024 | 25000 | 5.6 h | 0.80 | ≈31 k |
| bl-s2-seed2 | force-aware | 2 | 32034525 | bl-s1p-seed2/model_9999 | 1024 | 25000 | 5.3 h | 0.77 | ≈32 k |
| bl-ft-{ctrl,true,expected}-seed{0,1,2} | H4/H5 finetunes | 0–2 | 32046064–69, 32062872–75, 32063446–48 | bl-s2-seed*/model_8000 | 1024 | 1500 | 20–24 min | 0.81–0.96 | ≈27 k |

All segments completed in one piece (no preemption or 6 h-cap requeue was needed). env-steps/s = envs × 24 / (s/iter).

Budget implied (one L40S): reach walker ≈ 50 min; torso-load ≈ 1.5 h; force-aware 25 k it ≈ 5.4 h (8 k it ≈ 1.7 h);
a 1500-it finetune ≈ 21 min; a Part C eval condition (256 envs, 20 s sim) ≈ 20–30 s + ~2 min env build/JIT.
Full pipeline per seed ≈ 7.5 h GPU. Per-user cap on `mit_normal_gpu` is 2 GPUs (6 h wall); the rest ran on
`mit_preemptable` (4 GPUs), which is why auto-resume exists.

### 1.1 Why the curriculum stalled (and what that means for every Part C number)

**Observation.** All three force-aware runs spent 25 k iterations between curriculum scale 0.10 and 0.375
(final 0.275 / 0.225 / 0.275); v7 reached 1.0 at ≈22 k. The gate (`force_field.py:_update_gated_curriculum`)
advances 0.025 when the EMA of *falls ÷ episode ends* in the **stochastic training rollouts** is < 0.10, retreats
above 0.25, at most once per 7200 env-steps. Our EMA wandered 0.08–0.37 — inside the dead band most of the
time. Action σ is not the cause (≈0.20 in both v7 and ours after the first few k iterations).

**What changed since v7.** v7 trained on 2026-07-14 (its wandb run stores config + the uncommitted diff,
(kept privately, not in this repo); the force-field sampling code itself lived in the private
monorepo commit and is not recoverable). HEAD's force field differs in two documented ways:
(1) **direction** sampled uniformly on the sphere for both regimes — the docstring dates this to
2026-07-15 and says the later asymmetry change "does not *reintroduce* task-specific direction sampling",
i.e. v7 used task-shaped directions; (2) **per-hand split** lever-statics f ~ U(0.3, 0.7) (2026-07-16)
instead of v7's `lateral_asymmetry_n = 5 N, prob 0.3`. Magnitudes per scale are the same (|F| ≈ 4 N at scale
0.25–0.3 in both logs), but our runs logged as many falls at scale ≈0.25 as v7 did at 0.5–1.0.

**Test** (`eval/curriculum_diag.py`, final checkpoints, training env with pushes/DR, fixed scale, training-style
Gaussian actions, 1024 envs × 55 s ≈ 3 000 episode ends per cell). Statistic = exactly what the gate reads.

| scale | HEAD (sphere + 30/70) | task-shaped dirs (carry −z, push −x heading) | symmetric split | both |
|---|---|---|---|---|
| 0.275 | 0.093 ± 0.024 (0.074 / 0.127 / 0.077) | 0.054 ± 0.018 | 0.086 ± 0.023 | 0.055 ± 0.014 |
| 0.5 | **0.433 ± 0.092** (0.340 / 0.558 / 0.402) | **0.165 ± 0.071** | 0.420 ± 0.087 | 0.174 ± 0.075 |

Deterministic actions (seed 0, 0.275): 0.043 (HEAD) / 0.025 (task-shaped) vs 0.074 / 0.045 stochastic.

**Conclusion.** The stall is caused by the post-v7 switch to **uniform-sphere force directions**: at the same
magnitude they produce 1.7× (scale 0.275) to 2.6× (scale 0.5) more falls than task-shaped directions —
even for policies trained only on sphere directions — because a horizontal pull at hand height has a far
longer lever about the feet than a vertical load. With HEAD sampling the gate statistic is ≈0.09 at scale
0.275 (right at the 0.10 advance threshold) and ≈0.43 at 0.5 (well past the 0.25 retreat threshold), so the
gate's equilibrium is ≈0.3 — exactly where all three runs sat. The 30/70 split change is irrelevant (sym ≈
HEAD in every cell). Gating on the stochastic rollout adds ≈1.7× on top. Not reproduced: v7's exact direction
law (assumed carry ↓ / push backward) and its torso-rotated force frame.

**Consequence for Part C.** These walkers trained on loads of ≈3 N/hand *mean* and ≤ ≈12 N/hand peak (scale
0.275 × field magnitude), in random directions. The H7 cliff at 4 kg (19.6 N/hand) is therefore also an
out-of-distribution cliff, and H4/H5's oracle inputs were tested where loads were small. Every Part C verdict
below is about the controller this recipe produces today, not about v7.
**Fix options for the rebuild** (not run tonight): gravity-aligned carry loads with random directions as a
separate, lower-magnitude DR regime; or gate on the deterministic eval (`CARRY_CURRICULUM_USE_DETERMINISTIC_EVAL`)
with thresholds re-tuned for the distribution. A 1.7 h confirmation run (seed 0, 8 k it, task-shaped
directions via the same patch) would show whether the curriculum then climbs.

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
at the palms is essentially infeasible in the extended posture. This is a *static, plausible* limit; it
is not the failure observed in Part C, where falls (balance) come first and arm torque saturation stays
≤ 1 % (H7). Buying a stronger wrist would be premature until a controller survives the loads where the
wrist limit would bind.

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

### Protocol
- Harness `eval/baseline_eval.py`, one fresh process per (checkpoint, hypothesis); `baselines/submit_partc.py`.
  256 envs, deterministic policy (mean action), scenario seed 1234, play env (no random pushes, no obs noise,
  no timeout), all commands pinned (no resampling): hand targets (0.30, ±0.15, 0.15) m pelvis frame,
  F_cmd = 0, K_cmd = 700 N/m (stiffest → intended compliance ≤ F/700). Loads are constant world-frame vectors
  driven through the training force field (so privileged/oracle observations stay consistent), onset 1 s,
  1 s ramp, cap lifted to 1000 N, curriculum pinned at 1. Metric window 5–20 s.
- Every metric uses only pre-fall samples of each env; fall rate (any termination in 20 s) is next to every
  number; oscillation/spectra use envs that survive the window. Applied force is read back from
  `xfrc_applied` (`measured_force_w`); the harness aborts if the readback is missing — **delivery error was
  exactly 0.000 N in every condition of every run**. Raw per-step logs for 3 envs/condition: `*_raw3.npz`.
- Reproducibility: the same checkpoint/condition evaluated in two different processes (H7 vs H9 jobs)
  agrees to ±0.008 fall rate (1–2 envs) and ±0.0003 m hand error → the noise floor for single numbers.
- Two checkpoints per seed: **8k** (the plan's endpoint; curriculum scale 0.15–0.25) and **25k** (v7 length;
  scale 0.225–0.275). Mean ± std over 3 seeds. Outputs: `eval_out/partc/{it8000,final,ft_*,h9}/` (git-ignored),
  summaries `eval_out/partc/<tag>/summary_H*.md`, figures copied to `docs/figures/baselines_2026-12-07/`.

### Results table (25k checkpoints unless noted; mean ± std over 3 seeds)

| ID | test | key numbers | verdict |
|---|---|---|---|
| H1 | 20 s zero command, standing flag vs `pin_velocity` | foot-contact switches/s after 2 s: **10.5 ± 2.4 vs 10.6 ± 2.4** (8k: 11.4 vs 11.3); hand err 0.047 vs 0.047 m; base height 0.756 m; no falls | **confirmed: trained behaviour, not an eval artifact**; cause open (`foot_gait` is inactive at zero command) |
| H2 | error decomposition at 0/10/20/30 N/hand | of the **load-induced** hand error: arm PD sag **82 / 76 / 82 %**, waist **32 / 31 / 20 %**, policy target **−14 / −7 / −2 %** (counteracting); hand drops 10.7 / 17.6 / 20.7 cm | **confirmed: sag dominates**; the policy cannot move its targets — they sit at the action bound even at 0 N (addendum) |
| H3 | constant load, action delay 0 vs 20 ms, FFT | joint-position and action spectra peak at the **same** frequency (±0.2 Hz) in 20/21 seed×condition cases (8k: 18/20): 2.1–2.3 Hz unloaded, 1.7–1.9 Hz loaded; 20 ms delay: arm osc RMS +28 % (0.018→0.023 rad), action osc +17 %, peak → 1.5–1.7 Hz, falls 0→2 % (0 N), 0→28 % (10 N), 21→84 % (20 N) | **confirmed (policy-in-the-loop on an underdamped arm)**; huge latency sensitivity |
| H4 | finetune 1500 it with true hand force in actor obs | loaded (1–4 kg) hand err 0.168 ± 0.006 vs ctrl 0.169 ± 0.006 → **−0.9 ± 1.9 %**; loaded falls 8.6 vs 5.0 % | **null at < 15 %**, but uninformative: the arm actions are already at their bound (addendum) |
| H5 | same with expected (specified) load | −3.0 ± 4.2 % hand err; falls 10.9 vs 5.0 % | **≈ H4 ≈ 0** — same caveat (addendum) |
| H6 | 4 kg as rigid point mass at the palms vs force field | standing 50/50 falls: field@wrist-CoM **26 ± 16 %**, field@palm 36 ± 21 %, **mass@palm 71 ± 22 %**; walking 20 vs 36 %; 70/30 standing 37 vs 68 %, walking 16 vs 42 % (8k: 55 vs 74 %) | **confirmed: large transfer gap** |
| H7 | weight sweep 0–8 kg × split × stand/walk | standing 50/50 hand err 0.047 / 0.103 / 0.155 / 0.232 / 0.275 / 0.321 m, falls 0 / 0 / 0 / **19 ± 13** / **82 ± 21** / 98 % at 0/1/2/4/6/8 kg (8k: 0/0/1/52/97/100 %) | **confirmed: a cliff between 2 and 4 kg** |
| H8 | torso impulses during 4 kg carry | backward falls 15 / 20 / **46** / 94 / 99 % at 0 / 5 / 10 / 20 / 30 N·s; lateral 14 / 20 / 43 / 93 / 99 %; peak hand error +3 cm (10 N·s), +8 cm (20 N·s) | **confirmed** |
| H9 | 4 kg, every 500-it checkpoint | late-training (≥15k) standing fall rate per seed 0.25 ± 0.19 / 0.64 ± 0.23 / 0.29 ± 0.25; adjacent checkpoints differ by up to **0.56–0.65**; best checkpoints 0.004–0.023 at iterations 4k–17k; hand error flat (0.23 m) | **confirmed: strongly non-monotone** (≫ 0.01 noise floor) |

### Per-hypothesis conclusions

**H1 — confirmed, but the mechanism in the plan is wrong.** At zero command the policy steps in place at
~10 contact switches/s for the whole 20 s whether the standing flag is set or not. The two conditions are
identical because the policy cannot tell them apart: the phase observation is zeroed whenever ‖cmd‖ < 0.1
(`g1_base/mdp/observations.py:phase`), so `is_standing_env` never reaches the actor. `foot_gait` is also
multiplied by `1[‖cmd‖ > 0.1]` (`rewards.py:feet_gait`), so it is **inactive** at zero command — it cannot
be what trains the stepping. **The cause is open.** What is settled: the eval was fine, and gating
`foot_gait` would change nothing. Candidates not yet tested: (a) no term active at zero command discourages
stepping (`stand_still`, weight −1, penalizes only squared joint deviation from the default pose — not contact
changes or base motion), (b) stepping is
the policy's balance strategy under the training disturbances (pushes, base-CoM DR, hand fields), (c) it is
inherited from the reach/torso-load walkers. Tests: per-term reward contributions on stepping vs
double-support rollouts at zero command; contact-switch rate of the reach and torso-load walkers; fall rate
when stepping is suppressed (feet pinned in contact by a constraint) under the H8 pushes. Note that standing
with a load falls about as often as walking with it (4 kg: 19 vs 25 % at 25k, 52 vs 35 % at 8k), so (b) is
plausible and a stand-still objective could cost stability — do not add one before (b) is checked.

**H2 — confirmed: PD sag dominates.** Exact FK split of the hand error vector (`analysis/h2_decompose.py`,
32 envs × 10 Hz, FK reproduces logged hands to 0.000 m). Load-induced error at 10/20/30 N/hand is
11/19/24 cm, 75–82 % of it arm sag (q ≠ q_target) and 20–32 % waist deflection; the policy's targets lift the
hands by a roughly constant 2 cm regardless of load (−2 to −14 % share). Effective hand stiffness ≈ 10 N /
0.107 m ≈ **95 N/m** — close to what the arm PD alone gives — against a commanded K_cmd of 700 N/m. The policy
does not produce the 0.3–0.6 rad target offsets Part A shows are needed. Decision: for **hand accuracy**,
load feedforward is the first lever to test (model-based, no learning). Raising arm stiffness is *not* implied:
H2 explains hand error, while the observed failure under load is balance loss (H7, H8), and a stiffer arm
transmits more of the load disturbance into the torso. Damping (ζ ≈ 0.3, Part A) and feedforward have to be
tested against both objectives at once — see `docs/NEXT_CONTROLLER_COMPARISON.md`. Reward redesign (the
0.15 m tracking std and the F_cmd-independent-of-load sampling make sag almost free) comes after.
Figures: `fig_H2_decomposition_{it8000,final}.png`.

**H3 — confirmed: the oscillation runs through the policy.** In 20 of 21 surviving seed×condition cases (8k: 18/20) the action
spectrum peaks within 0.2 Hz of the joint spectrum (1.7–2.3 Hz), just above the underdamped
shoulder modes from Part A (1.3–1.7 Hz, ζ ≈ 0.3). Adding one 20 ms step of latency raises arm and action
oscillation, pulls the peak down to 1.5–1.7 Hz and multiplies falls (10 N/hand: 0 → 28 %; 20 N/hand:
21 → 84 %). Training has **no latency randomization at all** (no delay/latency terms in any env cfg). The
25k checkpoints also carry ~2× the action jitter of the 8k ones (action osc RMS 0.30 vs 0.17 units at 0 N)
with similar joint oscillation. Decision: smoothness/action-rate regularization + action history + latency
DR in training, *and* fix the physical damping (ζ ≈ 0.3 by design) — the loop needs both ends. With the
deterministic policy in the loop the two contributions cannot be cleanly separated; a stiffer/damped-gain
rebuild would.

**H4 — refuted (< 15 %): a perfect force signal does not help *this* policy.** 3 seeds × 1500 it finetune from
the 8k checkpoint, true hand force (the critic's privileged term) appended to the actor obs (112 → 118 dims,
prefix load, verified): loaded hand error −0.9 ± 1.9 %, falls slightly worse. Decision per plan: the
bottleneck is elsewhere; don't build a fancy detector yet. Caveat that limits the claim: during the finetune
the curriculum sat at 0.225–0.3 (mean applied force ≈ 3–5 N/hand), and the reward barely penalizes sag
(std 0.15 m; F_cmd is independent of the load). The policy had little reason to use the signal. H4 says force
information has no value under the current objective, not that it cannot have value.

**H5 — ≈ H4 ≈ 0.** Expected (specified) load: −3.0 ± 4.2 % hand error, falls +5.9 ± 8.4 pts. Also relevant:
giving the load through the *existing* interface (F_cmd = applied load, H7 `fcmd` variant) changes nothing
(4 kg falls 20 ± 14 % vs 19 ± 13 %), because F_cmd was trained to be independent of the load. Decision: v1
demos cannot rely on telling the current policy the load; if specified loads are the v1 interface they need
to be trained in (F_cmd correlated with the actual load) — and H2 says feedforward is what's missing.

**H6 — confirmed: big transfer gap.** A 4 kg payload attached as rigid point masses at the palm sites
(`body_mass`/`body_ipos` per env, `set_const`; COM offsets as the 70/30 split) falls 2–3× as often as the
training force field of the same weight. Moving the field's application point to the palm (adds the wrist
moment arm) accounts for ~10 pts; the rest is the payload's inertia moving with the arm. Hand error is
similar (0.25 vs 0.23 m); arm oscillation +30 %. Caveat: this is not the planned welded box (no closed
chain between the hands, no squeeze, inertia tensor not updated). Decision: **train with physical payloads
from now on** — the field at the wrist CoM under-represents both the wrist moment (Part A: wrist pitch is
the binding joint at ~20 N/hand) and the inertia.

**H7 — confirmed: the headline curve.** Hand error grows ~5 cm per kg up to 2 kg (≈1 cm per N per hand),
then saturates near the ±0.12 m compliance clamp + PD limit while falls jump: standing 50/50 0 % at 2 kg,
19 ± 13 % at 4 kg, 82 ± 21 % at 6 kg, 98 % at 8 kg (25k); the 8k checkpoints are worse (52 / 97 / 100 %). 70/30
splits behave like 50/50; walking 0.3 m/s is similar (4 kg 25 ± 21 %). Arm torque saturation is ≤ 1 % of steps
even at 8 kg — **falls are a whole-body balance failure, not an arm-torque failure** (with the field at the
wrist CoM). Figures: `fig_H7_weight_sweep_{it8000,final}.png`. **This is the curve the final system must beat:
4 kg at < 5 % falls and < 5 cm hand error would be a clear win.**

**H8 — confirmed.** Carrying 4 kg, a 10 N·s torso push roughly triples falls (15 → 46 %), 20 N·s kills
94 %; direction (backward vs lateral) barely matters. Peak hand excursion grows by 3–8 cm. Bracing target
for the rebuild: survive 20 N·s while carrying 4 kg (currently 6 %).

**H9 — confirmed: checkpoint quality is strongly non-monotone.** Every 500-it checkpoint, 4 kg standing:
adjacent checkpoints differ by up to 0.65 in fall rate (60× the 0.01 noise floor); seed 1 is worse late in
training (0.64 ± 0.23 after 15k) than at 4–5k (0.02). The final checkpoint is a draw from this distribution
(25k: 0.33 / 0.23 / 0.02). Hand error does not move (0.23 m at every checkpoint). Decision: **the eval gate
must use checkpoint curves** (or a held-out selection rule on a fixed eval set), never the last checkpoint;
per-seed "final" numbers above carry this variance. Figure: `fig_H9_checkpoint_curves.png`.

### Addendum (2026-12-08): the arm actions are pinned at their bound

Found while sizing feedforward for the next experiment. The policy's arm action is clipped to ±1 and mapped to
target = default + scale·a (scale 0.4386 rad for shoulders/elbow/wrist roll, 0.0745 rad for wrist pitch/yaw;
`clip_actions = 1`). Measured from the logged processed targets (`*_decomp.npz`, alive samples):

- **Unloaded**, at all 9 targets of a 3 × 3 grid spanning `HAND_WORKSPACE_VALID`
  (x 0.20 / 0.275 / 0.35, z 0.05 / 0.20 / 0.35, `eval_out/partc/final_ws/`, new `WS` group), final
  checkpoints, 3 seeds: shoulder pitch and elbow at the bound on **100 %** of steps, wrist yaw 100 %,
  wrist pitch 84–87 %; shoulder roll/yaw and wrist roll never. The raw policy output for those joints is
  |a| ≈ 2.4–3.9 (it asks for 2–4× the available range). The 8k checkpoints are the same (shoulder pitch
  0.99–1.00, elbow 0.81–1.00).
- Unloaded hand error over the grid is 6–24 cm and grows with target height (z 0.05 → 0.35).
- The bound is the gravity problem: at the hold posture the shoulder sags +0.20 rad and the elbow +0.13 rad
  below their targets with no load, so `default − scale` is just enough to hold the arm's own weight.

Consequences for Part C:
- **H2**: "the policy barely moves its targets" is because it cannot — they are already at the bound at
  0 N. The load-induced sag is not something the current action space lets the policy correct.
- **H4/H5**: a force signal cannot help joints with no action range left; the null result says nothing
  yet about the value of force information. Re-test only after the action space has headroom.
- **Feedforward must enter below the action clip.** Sized at the policy's hold posture (mass at the palm,
  `analysis/results/ff_feasibility.txt`): 2 kg total needs Δq = −0.24 / −0.20 / −0.089 rad (shoulder pitch /
  elbow / wrist pitch) = 0.55× / 0.45× / **1.2×** the policy's whole range; 4 kg needs **1.1×** / 0.9× /
  **2.4×**. All within joint limits; wrist pitch then at 68 % of its 5 N·m limit at 4 kg.
- Arm self-weight gravity compensation below the clip (or a larger arm action scale) would return the range
  to the policy. It is a separate intervention from load feedforward and is kept out of the 2 × 2.

### Where this leaves the two objectives
The goal has two measurable parts, and Part C points to different bottlenecks for each:
- **Hand accuracy under load:** arm PD sag dominates (H2, 75–82 % of load-induced error); the policy does
  not compensate.
- **Whole-body stability while executing the command:** balance loss (H7, H8), latency sensitivity (H3) and
  limited exposure to load during training (§1.1, H6) dominate. Arm torque is not the binding constraint.

A change can improve one and worsen the other (e.g. stiffer arms reduce sag but couple more load into the
torso), so the next experiment scores both on the same rollouts: a **matched controller comparison** at a
load the baseline survives (current controller / load feedforward / retuned damping / both), with 20 ms delay
in the evaluation from the start. Plan: `docs/NEXT_CONTROLLER_COMPARISON.md`. Retraining with physical palm
payloads follows it; force estimation is not the bottleneck now (H4/H5), and the deployable estimate enters
first as the feedforward source (Part A: static observer 1–5 N).

## 4. Matched controller comparison under the frozen policy (2026-12-08)

Design: `docs/NEXT_CONTROLLER_COMPARISON.md`. Harness: `eval/baseline_eval.py` groups `CMP`, `PRE`, `LAT`, `WHY`,
`GAIN`; analysis `analysis/cmp_analyze.py` (tables: `eval_out/partc/cmp_tables.md`), pre-check
`analysis/precheck_2x2.py`. Physical palm payload attached at 3 s, released at 13 s (18 s trials), 256 envs,
deterministic policy. 2 × 2 = load feedforward off/on × arm damping nominal/retuned (ζ = 1 at 1 kg/hand), stiffness
unchanged. 15 policies (3 seeds × checkpoints 23k–25k); paired effects with a hierarchical bootstrap (seeds,
then checkpoints). Failed trials stay in every rate's denominator.

### 4.1 Pre-checks
1. **Bare upper body (plain MuJoCo, fixed pelvis, the policy's pinned hold targets):** arm-only feedforward makes
   sag *worse* (1 kg/hand: 14 → 24 cm), because the arms stay extended and the load moves into the waist (waist
   pitch +0.99 rad; at 2 kg/hand the waist folds to its +0.52 rad limit with or without arm feedforward).
   Feedforward on the **whole chain (waist + arms)** cancels static sag (0.2–0.3 cm). The comparison therefore
   uses chain feedforward, plus an arm-only cell at 2 kg standing as a check (`analysis/results/precheck_2x2.json`).
2. **Mid-episode attach** reproduces the equivalent palm-site force step: sag within 0.2 cm, hold error within
   0.4 cm; the mass adds ≈2.5 cm of onset peak and 2–10 % falls (inertia).
3. **Feedforward delivery:** processed target = clipped policy target + Δq_ff, max error 0.000 in every run.
4. **Regression:** the modified harness reproduces the frozen H7 4 kg numbers within 0.012 fall rate.
Waist actions saturate too under load (waist-pitch target at the bound 58–77 % of steps at 10–20 N/hand).

### 4.2 The 2 × 2 (15 policies)

| cell | controller | falls | load-induced sag (z) | hold hand error | release peak | 1–2.5 Hz arm RMS |
|---|---|---|---|---|---|---|
| 2 kg stand | baseline | 8.7 % | −12.2 cm | 17.6 cm | 18.1 cm | 0.024 rad |
| | damping | 9.6 % | −12.2 | 17.4 | 14.6 | 0.011 |
| | **feedforward** | 8.8 % | **−2.7** | **8.2** | 6.2 | 0.021 |
| | both | 9.8 % | −2.7 | 7.9 | 5.7 | 0.010 |
| | arm-only feedforward | **51 %** | −6.2 | 11.5 | 9.8 | 0.024 |
| 2 kg walk 0.3 | baseline / feedforward | 3.4 % / **13.3 %** | −12.2 / −3.1 | 17.7 / 8.7 | | |
| 4 kg stand | baseline / feedforward | 75 % / **100 %** | −18.9 / — | 25.1 / — | | |
| 4 kg walk 0.3 | baseline / feedforward | 47 % / **100 %** | | | | |
| 2 kg stand, 20 ms delay | all four controllers | 54–63 % | | | | |

Main effects with 95 % CI at 2 kg standing: feedforward sag +9.5 [+8.3, +11.1] cm, hold error −9.4 [−10.9, −8.4] cm,
falls +0.1 [−6.5, +4.7] pts; walking falls +9.5 [+2.3, +15.1] pts. Damping: arm oscillation −0.012 [−0.019, −0.007] rad
(≈ −50 %), hold jitter −0.9 cm, release peak −2.0 cm, hold error −0.3 cm, falls +0.9 [−4.9, +6.1] pts. At 0 kg
feedforward is inert (C10 = C00), and damping costs ≈ 0.03 m/s of walking speed (CI includes 0). Stepping at zero
command (7–9 contact switches/s) is unchanged by either mechanism. One-policy previews (damping cutting falls 18
→ 5 %) did not survive the 15-policy test.

### 4.3 Why feedforward topples the robot (`WHY`, `GAIN`; 6 policies)
- **Not the onset transient.** Ramping feedforward in over 1 s removes the onset pitch kick (8–32° → 6–10°) and
  the early CoM excursion, and delays falls by ≈1 s, but falls barely change (3 kg stand 84 → 76 %; 4 kg 100 %).
- **Not a hidden load cue.** Subtracting Δq_ff from the joint positions the policy observes (so it sees the sag it
  expects) makes it worse: 100 % falls everywhere, earlier, with 19–47° onset kicks. The policy's response to
  observed arm sag is itself destabilizing.
- **Not a static support-polygon violation.** Whole-body CoM relative to mid-foot (payload included): baseline
  drifts ≈ +2.5 cm in the first second and the policy recovers to ≈ 0 by leaning back 3–4°; feedforward survivors
  end at the same place (−0.6 cm, lean −3.8°). Holding the hands up moves the whole-body CoM by < 1 cm by geometry.
  Feedforward failures instead keep drifting forward (+12 to +39 cm just before the fall) and topple forward
  (76–100 % of falls), 1.2–2.9 s after attach.
- **The frozen lower body tolerates about half the compensation.** Feedforward gain sweep
  (`docs/figures/baselines_2026-12-07/fig_FF_gain_tradeoff.png`): at gain 0.5, hold error drops ≈ 30 %
  (2 kg 17.4 → 11.8 cm; 3 kg 21.8 → 15.9 cm) with falls unchanged (2 kg 8 → 4 %, 3 kg 38 → 39 %); at gain 1.0 falls
  rise to 10–21 % (2 kg) and 85–87 % (3 kg), and walking speed at 3 kg drops 0.17 → 0.11 m/s.

### 4.4 Where the latency fragility lives (`LAT`, final checkpoints)
A 20 ms delay on the **leg** actions alone reproduces the full effect: 2 kg standing falls 6 → 47 % (baseline) and
17 → 59 % (feedforward + damping); the same delay on the waist + arm actions gives 16 %. Unloaded, any of these
delays costs ≤ 2 % falls. The latency-fragile loop is the loaded balance loop, not the arm loop — consistent with
damping halving the arm oscillation without changing falls.

### 4.5 Limitations and problems this establishes
1. **Hand accuracy is limited by the action space, and the limit is removable below the policy.** The arm and
   waist actions are at their bound even unloaded (addendum), so the policy cannot compensate sag; chain
   feedforward below the clip removes 78 % of load-induced sag and halves hold error.
2. **Stability is limited by the lower body's closed-loop balance, which was trained on a sagging, ≈ 3 N/hand
   world (§1.1).** It cannot absorb a load-compensating upper body: full compensation adds +10 pts falls when
   walking at 2 kg and fails at ≥ 3 kg; about half the compensation is tolerated. The failure is a slow forward
   topple in the closed loop, not an onset transient, not a missing load cue and not a static CoM limit.
3. **Latency kills the loaded balance loop.** 20 ms on the legs alone gives 47–59 % falls at 2 kg; training has
   no latency randomization.
4. **Arm damping is a hand-quality fix, not a stability fix.** It halves the 1.5–2 Hz arm oscillation and cuts
   release overshoot, but does not change falls anywhere.
5. **Arm-only compensation is worse than none for balance** (51 % vs 9 % falls at 2 kg): the waist is the weak
   link (Part A pre-check: it folds to its limit at 2 kg/hand with fixed targets).

Decision (table in the plan): "feedforward cuts sag at 2 kg and destabilizes at 4 kg" — a load-compensating upper
body needs a lower body trained to anticipate its reaction. The concrete next experiment is to retrain the legs
(or the whole policy) with chain feedforward in the loop, physical palm payloads on their own difficulty axis
(§1.1), widened arm/waist action range or feedforward below the clip, and 0–20 ms latency DR, then rerun
this exact comparison. Until then, half-gain feedforward is a safe interim improvement for hand accuracy.

## 5. Code added
- `analysis/g1_arm_model.py`, `analysis/arm_load_budget.py`, `analysis/arm_observer_check.py`, `analysis/h2_decompose.py`
- `baselines/run_segment.py`, `baselines/train.sbatch`, `baselines/eval.sbatch`
- `eval/baseline_eval.py` (Part C harness), `eval/curriculum_diag.py` (§1.1)
- `baselines/submit_partc.py`, `baselines/submit_finetunes.sh`
- `analysis/partc_aggregate.py`, `analysis/h45_compare.py`, `analysis/h9_plot.py`
- `src/humanoid_carry_mjlab/mdp/oracle_force_observations.py` + `_add_oracle_force_observation` in `env_cfg_stage2.py`
  (gated by `CARRY_ORACLE_FORCE_OBS`, default off → no effect on any other run)
