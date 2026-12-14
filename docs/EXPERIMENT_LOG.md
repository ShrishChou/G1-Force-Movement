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

## 5. Milestone: 2 kg carry at 0.3 m/s with both palms within 2 cm (2026-12-08)

Milestone and steps from the review: (1) absolute accuracy with the pelvis fixed, (2) does it survive standing and
walking, (4) score the task itself. Harness groups `ACC`, `BAL`, `ARMS`; tables `eval_out/partc/{acc,bal,arms}/`;
`analysis/acc_table.py`, `analysis/ref_controller_tune.py`.

**Task metric** (`summarize_task`): a trial succeeds only if the robot is upright the whole trial, its achieved
speed is within 20 % of the command (standing: drift < 0.06 m/s), and both palms are simultaneously within 2 cm for
≥ 95 % of the settled carry window (5–13 s; payload attached at 3 s, released at 13 s). Success fraction is over
all trials (failed trials in the denominator). Pickup and release peaks reported separately.

**Reference upper body** (`Rig.setup_ref/compute_ref`): IK posture for the commanded palms (waist at −0.30 rad, the
policy's habitual lean), plus gravity compensation of waist + arms from the simulator's bias forces (an attached
payload is part of the model, so this is known-load compensation), plus a slow integral Cartesian palm
correction (k_i = 0.01 per 20 ms step; ≥ 0.03 rings once a payload lowers the arm mode). Targets enter below the
action clip, clamped to joint limits. **Fixed pelvis** = pelvis lifted 5 cm, teleported each step, the whole
robot's gravity wrench applied at the pelvis (otherwise the base free-falls between teleports and the arms feel
reduced gravity), legs held at default.

### 5.1 Step 1 — absolute accuracy, pelvis fixed (3 × 3 grid, 3 seeds; steady hold 10–13 s)

| | targets passing (both palms ≤ 2 cm, ≥ 95 % of steady hold) | mean worst-palm error |
|---|---|---|
| policy upper body, 0 kg | 0 / 9 | 5.7–30.3 cm |
| policy + chain known-load feedforward, 2 kg | 0 / 9 | 5.5–29.3 cm |
| **reference controller, 0 kg** | **9 / 9** (100 % of samples) | 0.0–0.2 cm |
| **reference controller, 2 kg** | **7 / 9** | 0.0–0.1 cm at the 7; 0.5, 2.0, 6.7 cm at (0.35, 0.20) / (0.275, 0.35) / (0.35, 0.35) |

Where the error enters (signed, pelvis frame, both hands; `eval_out/partc/acc/acc_table.md`):
- **Policy:** the palm barely moves with the command. Actual x stays at 0.30–0.31 m for commanded x 0.20–0.35 m, and
  actual z at 0.06–0.09 m for commanded z 0.05–0.35 m. Both parts are wrong. **Aim** (FK of the commanded joints
  vs command) is off in x in proportion to the target (+12.7 / +5.2 / −2.5 cm at x 0.20 / 0.275 / 0.35), because the
  commands sit at the action bound (addendum §3). **Reach** (actual vs FK of the command) adds 11–14 cm of downward
  sag. Known-load feedforward removes the load part but not the self-weight sag.
- **Reference controller:** aim error ≤ 0.4 cm and reach error ≤ 1.1 cm at every target unloaded.
- **The 2 kg failures are a waist-range limit, not torque.** Compensating 1 kg/hand at x = 0.35 m through the
  waist's soft position loop (K = 28.5 N·m/rad) needs a waist-pitch target of −0.586 rad at (0.35, 0.20) and
  −0.632 rad at (0.35, 0.35), beyond the ±0.52 rad joint range; (0.275, 0.35) needs −0.519. The torque involved,
  8–9.5 N·m, is well inside the 50 N·m effort limit. Arm joints stay ≤ 36 % of their limits. Fix: waist
  stiffness (or torque commands), not a stronger motor.
- Convergence: the blend from the policy's targets plus the slow integral take ≈ 2 s to settle (first entry into
  the 2 cm band 0.5–2.6 s); pickup peaks 1–7 cm (up to 15–40 cm at the failing far targets).

### 5.2 Step 2 — fixed pelvis → standing → walking (centre target (0.275, ±0.15, 0.20), 3 seeds)

| upper body | fixed pelvis | free standing | walking 0.3 m/s |
|---|---|---|---|
| policy (+ half-gain chain feedforward at 2 kg) | 0 % success; 13–15 cm (0 kg), 18–20 cm (2 kg) | 0 %; 8.5–9.6 / 15.6–16.2 cm; upright 100 / 96 % | 0 %; 8.5–10.1 / 15.7–16.7 cm; upright 100 / 99 %; 0.28–0.29 m/s |
| **reference controller** | **100 % success; 0.4 cm** (0 and 2 kg, 0 and 20 ms) | **0 % upright** | **0 % upright** |

With a 20 ms delay the policy at 2 kg drops to 63 % upright standing and 82 % walking; its hand error is unchanged.
Policy palm error is flat across gait phases (2 kg walking: 17.2 cm double support, 16.8 / 17.9 cm single support),
so its error is static sag, not a single-support effect.

**Why the accurate upper body cannot stand on the current walker** (`BAL` hold variants, `ARMS`; 3 seeds):

| what replaces the policy's upper-body actions | upright 0 kg stand / walk | upright 2 kg stand / walk |
|---|---|---|
| nothing (policy) | 100 / 100 % | 96 / 99 % |
| policy's own mean targets, arms only, held constant | 91 / 100 % | 32 / 90 % |
| policy's own mean targets, waist only, held constant | 1 / 69 % | — |
| policy's own mean targets, waist + arms, held constant | 0 / 16 % | — |
| arms: policy posture + gravity compensation | 4 / 86 % | 0 / 1 % |
| arms: + palm feedback, or IK posture, or full reference | 0 / 0 % | 0 / 0 % |

All runs blend from the policy's targets over 2 s and solve the IK at the policy's own waist lean, so these are not
switching transients. The falls come at 1.6–1.9 s, as the blend reaches 80–95 %.

1. **The walker uses its waist as a balance actuator.** Freezing the waist at the policy's own mean target kills
   standing (1 % upright) and hurts walking (69 %, 0.19 vs 0.29 m/s).
2. **It also depends on its arms behaving like its own sagging, compliant limbs.** Freezing the arms at its own
   posture is tolerated (91–100 % unloaded), but making them hold their weight (gravity compensation) or track
   (feedback, IK posture) is not: pelvis-pitch oscillation jumps from 1–4° to 10–15° and the robot falls, even
   unloaded.

### 5.3 Decision (step 2 branch)
The fixed robot reaches 2 cm (9 / 9 targets unloaded, 7 / 9 at 2 kg, centre target 0.4 cm at 2 kg) and the standing
robot loses it entirely. The loss is not gradual degradation from balance motion; the current walker cannot host
an accurate upper body at all. So:
- **Reward tuning on the current walker cannot reach the milestone.** The arms are at their action bound, and any
  arm behaviour other than the policy's own destabilizes it.
- **The next experiment is step 3: retrain balance around the deployed upper body.** Use the reference controller
  as the arm (and waist-compensation) layer during locomotion training, so the lower body learns with an accurate,
  load-compensating upper body in the loop, and so the waist's dual role (balance actuator vs load carrier) is
  learned with the arms' true behaviour. Add physical palm payloads on their own difficulty axis, 0–20 ms action
  delay, and the task success metric above for curriculum advancement and evaluation.
- **Prerequisite:** waist stiffness (or torque-mode waist compensation) so far-reach 2 kg poses don't run out of
  waist range; the reward 2 × 2 from the review comes after the upper body has authority.
- **Milestone baseline to beat:** 0 % success at 2 kg / 0.3 m/s (palms 15.7–16.7 cm off, 99 % upright, 0.28 m/s);
  with 20 ms delay 82 % upright.

### 5.4 Removing the cap, and sharing the waist (`UNCAP`, 3 seeds)
Which limits are physical: the action range (±0.44 rad arms, ±0.074 rad wrist pitch/yaw) and the PD stiffnesses
are software choices; the waist-pitch joint range (±0.52 rad) comes from the robot model; effort limits are
motor limits. The §5.1 waist failure came from applying compensation as a setpoint offset τ/K and clamping that
setpoint to the joint range; the joint itself never reached the range, and the torque needed (8–9.5 N·m) is far
below the 50 N·m limit. Applying the same compensation as feedforward joint torque (`ref_comp="torque"`,
`qfrc_applied`, clipped to effort limits; on hardware a feedforward-torque term in the low-level command):
- **Pelvis fixed, 2 kg:** (0.35, 0.35) 6.7 → 0.7 cm, (0.35, 0.20) 0.4 cm (success 100 %), (0.275, 0.35) 0.7 cm.
  Remaining shortfall is settling after pickup (88–93 % of the hold within 2 cm vs the 95 % bar; pickup peaks
  5–6 cm), not steady-state error.
- **Shared waist:** the walker keeps its waist setpoint and the known payload's waist torque is added on top. It is
  tolerated (96–100 % upright at 2 kg) but does not help the palms, which still sag 17–18 cm under the policy's arms.
- **Reference arms in torque mode, walker owning the waist (plus the added waist torque): 0 % upright,** even
  unloaded. Same with the reference owning the whole upper body.

So the falls are not two controllers fighting over the waist: with the waist fully owned by the walker, and only
an additive torque on it, accurate arms alone still topple it. The walker's balance is tied to the behaviour of
its own arms (sagging, saturated commands; §5.2). The workable sharing contract for a retrain is
"walker setpoint + additive load torque on the waist", which this test shows is tolerated.

## 6. Retrained "uncapped" walker (2026-12-08/09)

**Setup** (`CARRY_UNCAPPED=1`, `src/humanoid_carry_mjlab/mdp/uncapped.py`, stage `s2u` in `baselines/run_segment.py`):
- gravity compensation of the waist and arms as feedforward joint torque from the simulator's bias forces,
  every physics substep, clipped to effort limits (an attached payload is part of the model, so the known load is
  included);
- wrist pitch/yaw action range raised from ±0.074 to ±0.44 rad; the policy keeps the waist;
- per-episode palm payload 0–m_max kg (20 % empty, split 40–60 %); m_max curriculum +0.25 kg when the fall EMA
  < 0.10 and the hand-error EMA < 5 cm, −0.25 kg when falls > 0.25, cap 6 kg; state persisted across resumes;
- 0 / 20 ms action delay per episode (50 %); a 2 cm-sensitive tracking reward (std 0.03) next to the old one;
  force field and force command off.
- Warm start from the torso-load walkers, 1024 envs, 16 000 it, seeds 0/1/2 (SLURM 32326659–61), 4.6–4.9 h each
  at 1.03 s/it. Final payload curriculum m_max 5.3 / 2.9 / 4.7 kg.

**Evaluation:** validation (VAL: target (0.30, ±0.15, 0.15), 1.5 kg walking 0 / 20 ms, 3 kg standing) on every 1000-it
checkpoint; selection by smoothed VAL success (`analysis/select_ckpt.py`); held-out test (MILE: milestone target, 0–4
kg, stand / walk, 0 / 20 ms; 9-target grid at 2 kg walking; 10 / 20 N·s torso pushes) on the selected, final and 4k
checkpoints, and on the baseline walkers. `analysis/milestone_compare.py` → `eval_out/partc/milestone_summary.md`,
`fig_milestone_load_sweep.png`, `fig_milestone_frames_s0.png`; per-condition breakdown
`eval_out/partc/milestone_breakdown.txt`. 267 videos (4 matched trials × 4–6 conditions × each policy) in
`eval_out/partc/{mile_base,mile_unc_4k,mile_unc_sel,mile_unc_final}/seed*/videos/`; file names carry the palm
outcome (SUCCESS = upright and both palms ≤ 2 cm for ≥ 95 % of the carry; speed is not in the file label).

### 6.1 Results (3 seeds; 2 kg walking at 0.3 m/s unless noted)

| | baseline | new, 4k (before vel. curriculum switch) | new, VAL-selected | new, final 16k |
|---|---|---|---|---|
| palm error | 21 cm | **1.0–1.5 cm** | 1.1–1.3 cm | 1.3–1.4 cm |
| time both palms ≤ 2 cm | 0 % | 76 % | 85 % | 74 % |
| achieved speed (cmd 0.3) | 0.27 m/s | 0.21–0.28 m/s | 0.02–0.21 m/s | ≈ 0 m/s |
| upright | 93 % | 100 % | 100 % | 100 % |
| upright, 20 ms delay | 76 % | 100 % | 100 % | 100 % |
| upright, 4 kg walking | 40 % | 75 % (s2 25 %) | 97 % | 100 % |
| upright, 20 N·s push | 17 % | 39 % | 34 % | 53 % |
| strict task success | 0 % | 2 % (9 % unloaded) | 2 % | 0 % |

### 6.2 What this shows
1. **The uncapped plant solves palm accuracy and much of the stability problem.** Across every load (0–4 kg),
   stand/walk and delay, palm error is 1–2.3 cm against 8.5–29 cm for the baseline, and it stays upright far
   more (100 % vs 76 % with 20 ms delay at 2 kg).
2. **Walking collapses at iteration ≈ 5000 in all three seeds**, exactly when the inherited velocity curriculum
   (`CARRY_VEL_CURRICULUM_STEP`, default 5000 it) widens the command range to v_x up to 2 m/s and v_y ±1 m/s. In
   training, planar velocity error jumps 0.7 → 2.0 and the velocity reward 0.29 → 0.10; the policy stops walking
   and keeps the hand reward. Checkpoints after the switch stand still when asked to walk (−0.12…+0.08 m/s). The
   selection rule could not rescue this because strict success is near zero everywhere on VAL.
3. **Before the switch the walker carries while walking**, but still misses the milestone on two criteria:
   speed (0.20–0.28 vs the 0.24–0.36 m/s band) and palm consistency (within 2 cm 76 % of the carry, not 95 %;
   mean 1.0–1.5 cm with excursions).
4. Pushes remain weak (20 N·s: 34–53 % upright, from 17 %).

### 6.2a What these evaluations do and do not test (2026-12-09)
- **The payload is welded, not held.** "Payload" in `MILE`/`BAL`/`CMP`/`H6` is extra rigid mass added to each
  `wrist_yaw_link` with its CoM at the palm site. The hand feels the mass's weight and inertia, but there is no
  object, no contact and no friction. It cannot slip or drop however hard or softly the hands press. Nothing in
  these trials measures or requires an inward (squeeze) force.
- **The hands are position-controlled only.** The command is a palm position per hand. The uncapped walker's
  force command is fixed at zero, and its rewards score position tracking only. (Stage-2's `hand_wrench` force /
  stiffness command exists, but in training it was sampled independently of any real contact, and it is off in
  the uncapped walker.)
- **Push directions are world-frame, not body-frame.** `torso_push` applies the impulse in the world frame
  (`write_external_wrench_to_sim`), and resets randomize the robot's heading over ±180°. So "back" and "lat" are
  both effectively random horizontal directions relative to the robot. The H8 statement "backward vs lateral
  barely matters" and the `push*_back/lat` labels in §6 must be read that way. Magnitudes are right (10 / 20 N·s
  as 100 / 200 N for 0.1 s on the torso).

### 6.3 Next iteration
Pin the velocity curriculum to the easy range for the whole run (`CARRY_VEL_CURRICULUM_STEP` beyond the run length;
the milestone needs 0.3 m/s), add walking speed to the payload-curriculum gate so load cannot advance while the
robot stops walking, and select checkpoints on the task metric's components (speed and palm time) instead of
strict success. Same seeds, same budget, same evaluation.

## 8. Forces on the hands in every direction, with full information (2026-12-09)

**Question.** If the robot is told exactly what force acts on its hands, can it keep walking with the palms in
place, for forces in any direction (down for a box, backward for pushing a trolley, forward for pulling, up, sideways
and everything in between)? Scope: the hands only have to hold their position against the force; how much torque the
arms need is reported but not treated as a limit.

**Force model.** A force per hand at the palm site (`{side}_hand_grasp`, on `wrist_yaw_link`, so the wrist joints
carry it), in the robot's heading frame (yaw only), "force ON the hand": box weight = down, pushing a trolley =
backward on the hands, pulling = forward. This replaces the welded payload (§6.2a) as the load model.

### 8.1 Computed limits (static, whole body; `analysis/wholebody_force_limits.py`)
For each direction (30° azimuth × 15° elevation, 134 directions), both hands the same force: the largest force per
hand for which a balanced whole-body posture exists. The balance strategy is searched: pelvis shift fore/aft ±12 cm,
sideways ±15 cm, height −12/+3 cm, lean ±20° pitch / ±14° roll, feet planted (legs by IK), hands fixed in the pelvis
frame at the task target (arms by IK). For a posture, static equilibrium with point contacts at the sole corners is
linear in the contact forces and the force size, so the limit is one LP (Nelder–Mead over the posture, 3 starts +
restart). Constraints are added in layers to name the limiting part: tip (CoP inside the feet) → + friction (μ = 0.6,
MuJoCo's pyramid) → + 12 leg joint torque limits → + 3 waist joints (= whole robot, arms excluded). Stances: both
feet (standing), staggered feet (one foot 15 cm ahead), single support on the worse foot (the hardest instant of a
step; a static lower bound for walking, since a walker can also step). Three hand targets: `carry` (milestone,
palms ~0.96 m high), `low` (~0.81 m), `reach` (~1.06 m). 3752 LPs-optimisations, 40 min on 32 CPUs. Full tables:
`analysis/results/wholebody_limits/summary.md`; figures `docs/figures/wholebody_limits/fig_limit_{maps,parts,slices}.png`.

| force on the hands (`carry`) | standing | limited by | staggered feet | single support | arm torque needed at that limit |
|---|---|---|---|---|---|
| down (box) | 130 N | waist pitch torque (tip/slip: none) | 130 | 128 | 1.9 × rating (wrist pitch) |
| up | 80 | tipping | 91 | 70 | 1.2 × |
| forward (pull) | **35** | tipping (toes) | 50 | 35 | 0.7 × |
| backward (push trolley) | 51 | tipping (heels) | 64 | 48 | 0.5 × |
| left / right | 45 | foot slipping | 47 | **10** | 0.2 × |
| forward-down 45° | 52 | tipping | 75 | 53 | 1.6 × |
| backward-down 45° | 155 | waist pitch torque | 200 | 150 | 1.7 × |
| forward-up 45° | 55 | tipping | 72 | 53 | 0.6 × |
| backward-up 45° | 43 | tipping | 51 | 40 | 1.0 × |

- Standing, the weakest direction is a straight **forward pull (35 N/hand)**; the median over all directions is
  65 N/hand and every direction allows ≥ 20 N. Horizontal and upward forces are limited by **tipping** (the CoP
  reaching the toe or heel edge), not by any motor; sideways forces by **friction**. Only down and backward-down are
  limited by a motor, the **waist pitch** (50 N·m), at 130–155 N/hand — leg torque would allow 300–600 N.
- A **staggered stance** raises the fore/aft limits by 25–45 % (pull 35 → 50, push 51 → 64): stepping one foot back
  is the cheapest balance strategy for trolley work.
- **Single support** (the worst instant of a step) is the same as standing for fore/aft and vertical forces but
  collapses sideways (45 → 10 N/hand): a ~7 cm-wide foot cannot resist a lateral pull at hand height without
  stepping. A walker must handle lateral forces by foot placement, not by leaning — the static bound is
  pessimistic there.
- Lower hands help slightly (`low`: pull 43 N), higher/further hands hurt (`reach`: pull 30 N).
- The arms would need up to ~2 × their rating for the large downward loads (wrist pitch, 5 N·m) — the arm budget
  of Part A, deliberately not limiting here.
- The balance strategy found is the expected one: lean and shift against the force (pull: pelvis 12 cm back, CoM
  7 cm behind the feet centre; push: pelvis forward, 20° forward lean, CoM 17 cm ahead).

### 8.2 The current walker with full arm information (`eval/wrench_sweep.py`, no training)
The uncapped walker (§6, 4k checkpoints, 3 seeds), with the exact −JᵀF feedforward on waist + arms (the arms are
told the force; the legs are not — this walker has no force input). Grid: 42 directions (45° azimuth × elevations
±60/±30/0 + up + down) × 0–80 N/hand × 3 trials, force ramped in over 1 s and held 9 s, walking 0.3 m/s or standing.
`analysis/results/wholebody_limits/sweep_unc4k.md`, `docs/figures/wholebody_limits/fig_sweep_unc4k_{curves,maps}.png`,
videos `~/orcd/scratch/G1FM/wrench_unc4k/` (20 N, 10 directions).

| force per hand (walking, feedforward on) | 10 N | 20 N | 30 N |
|---|---|---|---|
| down | 100 % upright | 78 % | 22 % |
| up | 100 % | 100 % | 56 % |
| forward | 100 % (dragged to 0.93 m/s) | 0 % | 0 % |
| backward | 22 % | 0 % | 0 % |
| sideways | 33 % | 0 % | 0 % |

While upright the palms stay within 1.2–2.5 cm and oscillate < 2 cm: **the arm feedforward works; the body does
not resist.** A horizontal force drags the walker (10 N forward → 0.93 m/s; backward → −0.9 m/s) and it falls,
because it was never trained to lean into a hand force. Without the feedforward everything is worse (10 N down:
67 % upright, palm error 9.5 cm). The walker reaches ~25–60 % of the static standing limit downward and ~0–20 %
horizontally.

### 8.3 Walker trained with full information (`CARRY_PALM_WRENCH=1`, stage `s2w`)
`src/humanoid_carry_mjlab/mdp/palm_wrench.py`: palm forces in all directions (uniform on the sphere; both hands the
same 55 %, one hand 15 %, independent 20 %, none 10 %), ramp 0.1–1 s / hold 2–6 s / release, repeating. Magnitude
= ρ × the static standing limit for that direction (capped 100 N), ρ ~ U(0, ρ_max); ρ_max curriculum +0.05 when
falls < 10 %, hand error < 4 cm AND velocity error < 0.25 m/s (the load may not grow while the robot stops walking,
§6.2). Full information: the actor and critic observe both hands' force (heading frame), and the −JᵀF feedforward
cancels it on the waist + arms (gravity part clipped at the rating as before; the JᵀF part up to 4 × rating). Palm
steadiness reward exp(−|v_palm,pelvis|²/0.1²). Walking command range pinned to the easy stage for the whole run.
Warm start from the 4k uncapped walkers, 12 000 it, seeds 0/1/2 (SLURM 32405756/68/76), wandb `wr-s2w-seed*`;
sweeps (walk, stand, walk + 20 ms delay) chained after each run.

**First attempt (`wr-s2w-seed*`, cancelled at ~1.5k it).** Two problems. (1) The force curriculum never advanced:
the velocity gate (0.25 m/s) was below this walker's normal velocity-tracking error with almost no force (≈ 0.30
m/s), so ρ_max fell to its floor (0.05, ~1 N mean force). (2) Seed 2 collapsed at it ≈ 1020 (episode length 900 →
40, every episode a fall) with ~1 N forces: the per-update policy KL grew 0.07 → 0.5 → 17 → 800 over 1000 it under the
recipe's **fixed learning rate** (3e-4) with action std ≈ 0.15. The same creep exists in the uncapped run (KL ≈ 0.1
for most of it, 78 at 15k, episode length dipping) — it is a recipe instability, made faster here by the fresh
optimizer (the observation size changed). **Relaunch (`wr2-s2w-seed*`, SLURM 32408935/41/47):** adaptive learning
rate (rsl_rl schedule, desired KL 0.01; `CARRY_LR_SCHEDULE`, `CARRY_DESIRED_KL`) and velocity gate 0.40 m/s
(`CARRY_PALM_ADV_VEL_ERR`); everything else unchanged.

**Interim (2026-12-09 15:30): curriculum and a mid-run test.** Stable (KL ≈ 0.015, no collapse). ρ_max rose 0.1 →
0.35–0.45 by it ≈ 4000 and has oscillated there since (training fall rate 0.06–0.34 around the 0.10 / 0.25 gate):
the curriculum plateaus at ~40 % of the static limit. Sweep of the 7500-it checkpoints (walking, 3 seeds; full
table `analysis/results/wholebody_limits/sweep_s2w_it7500.md`), upright fraction by elevation band, all azimuths:

| force per hand | 10 N | 20 N | 30 N | 45 N |
|---|---|---|---|---|
| down | 1.00 (before 1.00) | 1.00 (0.78) | 1.00 (0.22) | 0.78 (0) |
| −30° | 1.00 (0.83) | 1.00 (0.03) | 0.64 (0) | 0.10 |
| horizontal | 1.00 (0.64) | 0.89 (0.10) | 0.24 (0) | 0.03 |
| +30° | 1.00 (0.72) | 0.99 (0.22) | 0.43 (0) | 0 |
| up | 1.00 (1.00) | 1.00 (1.00) | 1.00 (0.56) | 0 |

Palms: 0.7–0.9 cm, oscillation 0.5 cm, within 2 cm 99–100 % of the hold at 0–10 N in every direction; 75–90 % at 20 N.
Pushing (backward on the hands) 10–20 N: walks at 0.24–0.25 m/s, palms 1.0–1.4 cm (before: fell at 10 N). Pull
(forward) 20 N: 0.32 m/s (before: dragged to 0.93 m/s at 10 N, fell at 20). **New problem: walking speed.** Unloaded
0.21 m/s (commanded 0.30; before 0.27), and under a downward load it slows and then walks backward (10 N +0.08, 20 N
−0.08, 30 N −0.24 m/s) — the global velocity-error gate (EMA ≈ 0.33 over all commands) does not see it. Sideways is
the weakest direction (20 N: palms within 2 cm 46 % of the time, 0.12 m/s; 30 N falls), as the single-support bound
predicted.

### 8.4 Why the full-information walker falls (`eval/fall_diag.py`, `analysis/fall_hazard.py`)
Training env (random omnidirectional commands vx −0.5…1.0, vy ±0.5, yaw ±1 rad/s, heading targets; random pushes
every 1–3 s up to 0.5 m/s; friction 0.3–1.2; CoM / encoder DR), 8k checkpoints of seeds 0 and 1, force level fixed,
2048 envs × 40 s; a 1 s window kept before each fall (3033 falls at ρ = 0.4).

| condition | falls per env-minute |
|---|---|
| no hand force | 0.07 |
| ρ = 0.4 (training level), pushes off | 0.43–0.56 |
| ρ = 0.4, pushes on | 0.54–0.69 |
| ρ = 0.8 | 3.8 |

Hazard ratios (condition 0.5 s before the fall vs ordinary moments): force 20–30 N/hand 4.1×, 30–45 N 10.5×
(< 10 N: 0.2×); downward-diagonal forces (el −30° … −90°) 2.0–2.2× (they are also the largest in N), upward 0.2–0.5×;
sideways / back-diagonal horizontal 1.2–1.4×; force direction relative to the walking command: no effect (0.9–1.2);
commanded speed > 0.8 m/s 1.4×, turn rate > 0.75 rad/s 1.4×; leg torques never above 80 % of rating. **Foot slip
precedes the falls**: slip > 0.2 m/s in 33 % of falls 1 s before (10 % of ordinary moments), 57 % at −0.5 s, 65 % at
−0.26 s, while base speed rises 0.61 → 1.02 → 1.43 m/s (median command 0.48) and the robot is on one foot 84 % of the
time. Mechanism: the force drags or tips the walker, it hurries its steps, a stance foot slides (friction down to
0.3 in training; the static limits assumed 0.6), and it falls. Hand forces, not the random pushes, cause the falls;
motors are not the limit.

Literature (see the answer of 2026-12-09): FALCON (arXiv 2505.06776, G1): no force/CoM/ZMP input, 3D torque-limit-
aware force curriculum, saturates at 0.6 of the feasible force; HULK (arXiv 2610.08970, G1): force-aware capture
point ξ_f = ξ + Δp_CoP as a training-time barrier + MPC centroidal guidance, privileged critic (base velocity, foot
contact forces, CoM references), balance metric −35.7 %, max push 110 → 130 N; Murooka et al. (arXiv 2505.24116):
closed-form extended ZMP for hand forces, ẑ = κz − γ, κ = 1 − Σf_z/(mg), γ = Σ[p_z f_xy − p_xy f_z]/(mg). For the G1
(m g = 327 N, palms 0.96 m): the CoM must sit 5.9 / 11.7 / 17.6 / 26.4 cm from the ZMP at 10 / 20 / 30 / 45 N per hand
horizontal, against a 21 × 7 cm foot.

### 8.5 Final results of the full-information walker (12 000 it, 3 seeds)
All three seeds finished. The curriculum stayed at ρ_max = 0.45 from it ≈ 4000 to the end, blocked by the fall gate
(final training fall EMA 0.10 / 0.23 / 0.15; hand-error EMA 0.03; velocity-error EMA 0.31–0.32). Full tables:
`analysis/results/wrench_sweep/s2w_final.md` (walk, stand, walk + 1-step delay, it7500 for comparison).

Both hands the same force, walking forward at 0.3 m/s (upright / largest force ≥ 90 % upright):
down 45 N (30 N: 100 %, palms 1.5 cm, but vx −0.08 m/s, i.e. walking backward); up 30 N; forward (pull on the
robot) 20 N, at 30 N 22 % upright and dragged to 0.50 m/s; backward (push) 20 N; sideways 10–20 N; back-down 30°
30 N. Median over 42 directions: 20 N upright, 10 N "held" (palms ≤ 2 cm and ≥ 0.2 m/s). Standing is **not**
better than walking: sideways 10 N standing against a 45 N static limit, so the gap there is learned, not physical.
A 20 ms observation delay costs little (upright median unchanged). Compared with it7500, the final checkpoint gains
about one magnitude step in a few directions (down 30 → 45 N, back-down held 10 → 30 N).

**Omnidirectional walking** (`eval_out/wrench/s2w_omni`, 8 walking headings × 26 force directions × 0–30 N × 2
trials × 3 seeds = 4992 runs). Upright fraction is the same for every walking heading (0–20 N: 91–100 %; 30 N:
45–58 %), so walking direction is not the problem; force size is. Speed along the command drops from 0.21–0.26
(0 N) to 0.07–0.23 m/s (30 N); palm error 0.8 → 2.2 cm. By force class at 30 N: down 100 %, up 75 %, diagonal
53 %, horizontal 29 %.

Videos (30 N, seed 0): `~/orcd/scratch/G1FM/wrench_s2w/`.

### 8.6 Second Stage-1 run: per-direction curriculum, carried mass, and a balance model (2026-12-09)
Two variants, 3 seeds each, warm-started from the final s2w walkers (`model_11999.pt`), 12 000 it, adaptive LR.
The earlier s2w runs are the "nothing changed" reference.

Both variants (`CARRY_PALM_V2=1`, `mdp/palm_wrench.py`):
- **One force level per direction band** (down, down-diagonal, horizontal front/back, horizontal sideways,
  up-diagonal, up), starting at 0.4 of the static limit. Every 150 iterations each band moves ±0.05 on its own falls
  per loaded env-minute (advance < 0.4, retreat > 1.0); a fall counts against the band whose load was on, or had
  just been released. FALCON's feasibility-normalised curriculum, per direction (§8.5: the global level was held
  back by the hardest directions).
- **Speed gate along the command**, per band: the band may grow only if, under its load, the walker stays within
  0.10 m/s of its unloaded speed along the command (§8.3: it walked backward under downward loads).
- **Carried-mass episodes** (20 %): a real mass at each palm for the whole episode, up to the down band's level ×
  the downward limit / g, so the load includes m·a as well as m·g. No palm force in those episodes; the force
  observation reports the weight.

Balance-model variant only (`CARRY_PALM_BALANCE=1`, `mdp/palm_balance.py`):
- **Actor + critic observation**: extended-ZMP terms of Murooka et al., [2(κ − 1), 5 (static ZMP − feet
  midpoint)] in the heading frame, from the known forces, hand positions and whole-body CoM.
- **Critic only**: CoM relative to the pelvis, CoM velocity, force-aware capture point relative to the nearest
  support point, foot friction, carried mass.
- **Reward**: force-aware capture point ξ_f = c + ((v − v_cmd)/ω + γ)/κ kept within 5 cm of the support (segment
  between the feet in contact), −1 × (1 − exp(−excess²/0.1²)); HULK's barrier as a reward. The velocity is taken
  relative to the command, so walking as commanded is free but being dragged is penalised.
- **Foot slip penalised at every command**, −1 × Σ_contact |v_foot|² (the stock term is off when standing).

Stages `s2w2` (balance) and `s2w2c` (control) in `baselines/run_segment.py`; launcher `baselines/submit_s2w2.sh`;
runs `wr3-bal-seed*`, `wr3-ctl-seed*`; sweeps to `eval_out/wrench/wr3_{bal,ctl}[_omni]/`.
Check before launch (`eval/smoke_balance.py`, robot held at its default pose, hands 0.63 m high): 30 N forward or
sideways per hand moves the predicted ZMP 0.116 m = 2 h F / (M g); 30 N down per hand gives κ = 1.183 = 1 + 60/327.
40-iteration training test of both variants from the s2w checkpoint: new inputs zero-padded (actor 118 → 121, critic
131 → 144), per-band levels moved independently, mass episodes active. (The estimator losses are NaN, as in every
earlier run: the force-estimator head gets no samples in this plant; policy and value losses unaffected.)
Launched 2026-12-09 ~19:00: training SLURM 32450137/41/45 (balance), 32450149/53/57 (control); sweeps chained.

**Interim (2026-12-09 23:45).** Balance seeds 0 and 2 finished; balance seed 1 at 7.5k, control seeds at 1.5k / 9.0k
/ 8.5k (repeated preemptions). Training-time picture, both variants alike:
- The per-band levels settled within ~1000 it and barely moved after: down 0.35–0.40, down-diagonal 0.30–0.35,
  front/back 0.45–0.50, sideways 0.35–0.40, up-diagonal 0.50–0.55, up 0.50–0.60 of the static limit. Falls per
  loaded env-minute sit at 0.4–0.9, between the advance (0.4) and retreat (1.0) thresholds, and do not fall with
  training. The speed gate is not what holds them (loaded minus unloaded deficit 0.01–0.06 m/s).
- Balance vs control: the same fall fraction per episode (0.20–0.28), episode length (~930 of 1000) and foot slip
  (0.075–0.08 m/s). In the balance runs the capture point's excess beyond the support fell from 0.17 m to 0.06 m
  (not measured in the control runs).
- **The adaptive learning rate sits at 1–2 × 10⁻⁵ for almost the whole run, in these runs and in the s2w runs**
  (the recipe's fixed rate is 3 × 10⁻⁴): with action std ≈ 0.10–0.11, desired KL 0.01 throttles the step size
  15–30×. This is a likely reason neither run improves after the first ~1000 it.

**Learning-rate test (launched 2026-12-10 ~00:10).** The finished balance walkers (seeds 0, 2) continued for 3000 it,
curriculum resumed where each ended: `s2w2k` desired KL 0.03 (adaptive), `s2w2f` fixed LR 1 × 10⁻⁴ with the action
std floor raised 0.10 → 0.15 (`CARRY_LR`, `CARRY_ACTION_STD_MIN`). Runs `lrk-bal-seed{0,2}` (SLURM 32474386/90),
`lrf-bal-seed{0,2}` (32474393/99); walk and all-directions sweeps chained (`eval_out/wrench/lr{k,f}_bal[_omni]`).
Reference: the same runs' last 3000 it, over which the levels moved by at most one 0.05 step. Success = the band
levels climbing and falls per loaded minute dropping, without a KL blow-up.

**Balance walker, final sweeps (12 000 it, 3 seeds; 2026-12-10 ~02:15).** Compared with s2w (seeds 0–2, delay-0 files
only). Fixed 0.3 m/s command; "v" = mean along-command speed of the episodes that stayed upright.

| sweep | 0 N up / v | 20 N up / v | 30 N up / v | 30 N by class (down / diag / horiz / up) | 45 N up |
|---|---|---|---|---|---|
| s2w, forward walk | 100 % / 0.26 | 98 % / 0.14 | 64 % / 0.13 | 100 / 59 / 19 / 75 % | 16 % |
| balance, forward walk | 100 % / 0.17 | 99 % / 0.19 | 78 % / 0.20 | 96 / 74 / 43 / 96 % | 21 % |
| s2w, 8 walking headings | 100 % / 0.24 | 94 % / 0.17 | 49 % / 0.15 | 100 / 53 / 29 / 75 % | – |
| balance, 8 walking headings | 100 % / 0.15 | 94 % / 0.14 | 63 % / 0.14 | 100 / 63 / 53 / 100 % | 14 % |

- At 30 N the balance walker stays up more often (+14 points forward, +14 points all headings), mostly from
  horizontal (19 → 43 %, 29 → 53 %) and upward forces. Its speed under load holds (0.19–0.20 at 20–30 N vs 0.13–0.14).
- Hand error is unchanged (0.9 cm at 0 N, ~2.1–2.3 cm at 30 N).
- **Regression: unloaded it walks slower (0.17 vs 0.26 m/s forward, 0.15 vs 0.24 across headings).** The "held"
  medians in `wrench_report.py` drop to 0 N because "held" needs ≥ 0.2 m/s. The control arm will show whether this
  comes from the balance terms or from the new curriculum and carried-mass episodes.
- Per-direction limits are unchanged within one sweep step: down 45 N, up 30 N, forward/backward 20 N, sideways
  10–20 N walking; standing sideways still 10 N against a 45 N static limit.

**Control arm and learning-rate tests (2026-12-10).** Same tables (upright % / along-command speed; 30 N by class
down / diag / horiz / up):

| walker | fwd 0 N | fwd 30 N | 8 headings 30 N | 8 headings 30 N by class | stand 30 N |
|---|---|---|---|---|---|
| s2w | 100 % / 0.26 | 64 % | 49 % | 100 / 53 / 29 / 75 | 44 % |
| control (new curriculum + mass, no balance terms) | 100 % / 0.28 | 68 % | 54 % | 100 / 54 / 45 / 92 | 59 % |
| balance | 100 % / 0.17 | 78 % | 63 % | 100 / 63 / 53 / 100 | 60 % |
| balance seeds 0, 2 (parents of the LR tests) | 100 % / 0.17 | 81 % | 64 % | 100 / 63 / 56 / 100 | – |
| + 3000 it, desired KL 0.03 (lrk) | 100 % / 0.26 | 74 % | 61 % | 100 / 63 / 49 / 100 | – |
| + 3000 it, fixed LR 1e-4, std floor 0.15 (lrf) | 100 % / 0.24 | 77 % | 60 % | 100 / 62 / 48 / 100 | – |

- The new curriculum + carried mass gives about +5 points at 30 N, the balance terms about +10 more.
- The unloaded slowdown is in the balance arm only and seed-dependent: unloaded forward speed 0.24 / 0.15 / 0.10 m/s
  (balance seeds 0–2) vs 0.34 / 0.22 / 0.28 (control). Suspect: the capture-point reward measures single support
  against the stance foot alone, so it also charges an ordinary step.
- **The learning rate is not the bottleneck.** Neither variant raised the force levels (lrf seed 0 gained one step in
  3 bands, the rest none) or the 30 N upright rate; with KL 0.03 the training falls per loaded minute rose
  (0.47 → 0.61–0.90).

### 8.8 Bottleneck tests (2026-12-10)

**Fall budget in the training distribution** (`eval/fall_budget.py`, final levels fixed, 2048 envs × 60 s; each
fall charged to the conditions 0.5 s before it). Control seed 0 (others queued):

- Moments when a hand force exceeds the **walking (one-foot) static limit** are 12 % of the time but **47 % of the
  falls** (1.1 falls/min at 1–1.5× the limit, 2.9 above 1.5×). Without them the rate is 0.26 falls per env-minute,
  below the 0.4 advance threshold. The sampler scales by the standing limit, so sideways forces at ρ = 0.4 reach 1.8×
  the walking limit.
- Low friction (μ < 0.45): 17 % of the time, 39 % of the falls (0.97/min; 9/min above 1.5× the limit).
- 71 % of the falls come within 1 s of a base-speed jump > 0.25 m/s (counted as a push; some may be the start of the
  fall itself — the no-push run will separate these).
- Command speed matters less (> 0.7 m/s: 27 % of the time, 37 % of the falls); no load: 0.08 falls/min.
- Conclusion: the curriculum statistic is dominated by moments that cannot be held, so the levels cannot advance
  whatever the policy learns.

**Short training tests** (from balance seed 0, 3000 it, KL 0.03; matched control lrk-bal-seed0), forward / 8
headings at 30 N: relative-hand constraint with loose absolute targets (rx) 75 % / 62 % vs 74 % / 59 %, palm error
2.9 vs 2.8 cm; posture tolerances ×3 (px) 74 % / 64 %. Neither moved the force levels. Within 3000 it, relaxing the
absolute hand targets does not buy force capacity; px's +5 points across headings is about 2 standard errors.

**All fall budgets** (falls per env-minute; "feasible" = without moments above the walking static limit):

| walker | falls/min | share above the walking limit | feasible only | no load |
|---|---|---|---|---|
| balance seed 0 / seed 2 | 0.43 / 0.52 | 39 / 29 % | 0.30 / 0.42 | 0.11 / 0.18 |
| balance seed 0, pushes off | 0.28 | 46 % | 0.17 | 0.05 |
| control seed 0 / seed 1 | 0.43 / 0.38 | 47 / 43 % | 0.26 / 0.25 | 0.08 / 0.07 |
| + KL 0.03 / relative hands / posture ×3 (seed 0) | 0.62 / 0.54 / 0.57 | 39 / 38 / 38 % | 0.44 / 0.38 / 0.40 | 0.18 / 0.15 / 0.19 |

Pushes cause about a third of the falls (0.43 → 0.28 with pushes off); the "push in the last 1 s" flag is not clean
(it still marks 46 % of falls with pushes off: the fall itself makes the speed jump). Without pushes and without
moments above the walking limit the balance walker falls 0.17 times per minute, well under the 0.4 advance threshold.

### 8.7 Full-sphere force-capacity maps (`eval/sphere_sweep.py`, `analysis/sphere_report.py`)
Ramp to failure: 184 force directions (15° grid) × 9 walking conditions (stand, 8 headings at 0.3 m/s) × 2 trials per
seed; force on both palms ramps at 2 N/s per hand from t = 3 s. A ramp measures the force at which it fails within a
few seconds, not a sustained hold (the 9 s hold sweeps are stricter), so use it to compare directions and walkers.
Report: `analysis/results/sphere/sphere_report.md`; maps: `docs/figures/sphere/`.

| walker | fall (median, N/hand) | palm err > 2 cm | separation > 1 cm | left−right > 2 cm | speed halves | directions < 30 N |
|---|---|---|---|---|---|---|
| s2w | 39 | 24 | 25 | 23 | 23 | 13 % |
| control | 40 | 22 | 21 | 19 | 23 | 10 % |
| balance | 42 | 20 | 23 | 18 | 15 | 7 % |
| + KL 0.03 / fixed LR (seeds 0, 2) | 43 / 43 | 16 / 20 | 17 / 19 | 11 / 20 | 13 / 13 | 7 / 7 % |
| + relative hands (seed 0) | 43 | 11 | 21 | 27 | 16 | 13 % |
| + posture ×3 (seed 0) | 43 | 20 | 19 | 17 | 19 | 9 % |

- **Walking direction does not matter**: of the variance of the balance walker's fall capacity over (force direction ×
  walking direction), force direction explains 78 %, walking direction 1 %, and the force direction relative to the
  walking direction almost none of the rest.
- **Where it is weak: two continuous regions**, sideways forces from horizontal to ~20° up (azimuth ≈ 90° and ≈ 270°),
  each 2–8 % of the sphere, plus a few sharp isolated dips at backward-downward diagonals (az 135–235°, el −15…−30°).
  Moran's I 0.53–0.65 (a smooth field); neighbour contrast 4–11× the replicate noise (the dips are real).
- The balance walker loses walking speed early: along-command speed halves at 15 N (s2w, control 23 N).
- Hand constraint: ~60 % of the palm error is both hands moving together; the distance between the palms stays within
  1 cm to ~21–25 N. **The relative-hands test learned its target in 3000 it**: left−right error passes 2 cm at 27 N
  instead of 20 N (2.1 vs 2.8 cm at 30 N) while the absolute palm error, now loosely rewarded, passes 2 cm at 11 N.
  Its fall capacity is unchanged.

### 11. Plan: randomized mechanical loads (C) and the object-trained comparison (D) (2026-12-10)
Research question: can a walker trained only on randomized mechanical behaviour at its palms handle unfamiliar
physical systems, without object-specific training? Comparison table (equal budgets: 3000 it from the same parents,
seeds 0 and 2):

| walker | trained on | stage |
|---|---|---|
| A | prescribed force fields (+ orientation, stance, rate-limited loads) | B4 = `s2w2o` |
| B | A + carried masses | (A already includes 20 % carried-mass episodes) |
| C | A + randomized mechanical loads at the palms (`mdp/mech_load.py`) | `s2w2m` |
| D | A + real simulated objects (comparison baseline only, never the proposed method) | `s2w2d` (to build) |
| E | C + interaction-history encoder (only if the tests show history matters) | later |

**D, designed to be a fair comparison to C:**
- **Base and budget:** the same base (B4), budget, seeds, observations and feedforward as C. The force input is the
  measured grasp force with the squeeze between the hands removed and a 0.05 s low-pass (the §9 trolley tests showed
  the unfiltered feedback runs away).
- **Training objects = the physical counterparts of C's mechanisms:**

  | C mechanism | D object |
  |---|---|
  | box | rigid box held by both hands |
  | cart | cart on rolling casters, handle gripped |
  | pendulum | bucket on a two-hinge pendulum under a bar |
  | anchor | drawer or door: a block on a slide joint with a spring |

  Parameters (mass, friction, stiffness, length) are drawn from the same ranges as C. As in C, 30 % of load cycles
  stay prescribed forces.
- **Mechanics in training:**
  - every env contains all four objects; per load cycle one is active: placed on the hands at cycle start with its
    grasps on, while the others stay parked away with grasps off;
  - weight fades in by gravity compensation at the cycle's rate (N/s); release at cycle end;
  - object parameters are drawn at episode reset (one constant recompute per reset batch), the object choice per cycle.
- **Evaluation:**
  - in-distribution for D: box, trolley, bucket;
  - held out for both C and D: water box, tray, sled, wheelbarrow, stretcher, pole, sidecart, swivel trolley;
  - also report simulation throughput (steps/s) and wall time, since sample efficiency and cost are part of the
    comparison.
- **Build order:**
  1. move the object builders from `eval/tasks_sim.py` into a shared `src/humanoid_carry_mjlab/objects.py`;
  2. the training-env option `CARRY_TRAIN_OBJECTS=1`;
  3. a 40-iteration test plus a throughput check;
  4. the full runs.

  Starts after the object-test physics validation (D reuses that physics) and after the B0–B4 results fix the base
  (default B4).

### 12. Overnight queue (2026-12-11): 2 x 2, actuator limits, history, sensing; four evaluations
All runs start from the balance walker (`wr3-bal-seed{0,2}`, model_11999), 3000 iterations, seeds 0 and 2;
checkpoints every 500 iterations.

| run | stage | contents |
|---|---|---|
| B4 | `s2w2o` | rate-limited loads, stance, orientation, palm torques (done) |
| B5 | `s2w2v` | B4 + velocity trackers weight 2.0, std 0.25 (done) |
| C | `s2w2m` | B4 + mechanical loads (`mdp/mech_load.py`) |
| C1 | `s2w2mv` | B5 + mechanical loads (completes the 2 x 2 with B4, B5, C) |
| T0 | `s2w2vt` | B5 + enforced motor limits (`CARRY_MOTOR_LIMIT=1`) |
| T1 | `s2w2mvt` | C1 + enforced motor limits |
| H0 | `s2w2mvth` | T1 + interaction history (`mdp/interaction_history.py`) |
| N0 | `s2w2mvtn0` | T1, actor's palm force / torque noisy (3 N), biased (5 N / episode), delayed 0-80 ms |
| N1 | `s2w2mvtn1` | T1, no palm force / torque in the actor and no load feedforward (gravity compensation only) |

**Enforced motor limits.**
- *Before:* the gravity compensation and load feedforward were written as an external joint torque on top of the
  PD actuator, whose own output is clamped at the rating. The sum could exceed what the motor can produce: in the
  §9 pole test, waist + arm peak torques reached a median 2.1x the rating.
- *Now:* every substep, for each waist and arm motor, the PD torque predicted from the current state is summed with
  the compensation and clamped at the rating, then converted back into a PD target so the motor itself delivers it.
  The external joint torque on those joints is zero, so the simulator's actuator clamp bounds the total.
- *Ratings:* the mjlab G1 limits (25 / 88 / 139 / 5 N m; waist pitch / roll and ankles 50) are Unitree's peak
  torques. Continuous ratings are lower, so a walker inside the peak limits can still overheat motors on hardware.

**Interaction history (H0).** Five past snapshots, 0.08-0.40 s back, appended as the last actor input:
- joint positions and velocities, and previous actions;
- palm forces and torques;
- hand position and orientation errors;
- base angular velocity, gravity direction and the velocity command.

**Sensing (N0, N1).** Only the actor's copy of the load is degraded, including the force inside the balance
features; the critic and rewards stay exact. N1 also turns off the load feedforward, so no privileged force reaches
the robot by any route. One known leak remains: a carried mass's weight still enters the total mass used by the
balance features.

**Evaluations** (`eval/submit_overnight.sh`; one job per walker per evaluation, because of the 64-job submit limit;
`eval/seq.sbatch` runs the commands in order):
- **A, object matrix, development suite** (box, tray, pole, trolley, bucket, sled):
  - 48 robots each = 4 load levels x 4 paths x 3 trials;
  - four ways of handling the load: field (the object's static load prescribed, object parked away), known, measured,
    blind;
  - walkers: original, B4, B5, C, C1, T1.
  - The held-out suite (water, wheelbarrow, stretcher, sidecart, swivel trolley, dropped cargo) is reserved for the
    frozen final walker.
- **B, velocity tracking** (`wrench_sweep.py`, one sweep per commanded speed):
  - speeds 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7 and 1.0 m/s, in 8 headings;
  - 0-30 N in six directions (down, up and four horizontal);
  - walkers: original, B4, B5, C1, T0, T1.
- **C, feedforward ablation** (`tasks_sim.py`):
  - modes ff0 (gravity only), ff1 (+ known static load), ff2 / ff3 / ff4 (+ 25 / 50 / 100 % of the measured dynamic
    remainder), ff5 (+ filtered and capped at 20 N);
  - the observation is the same in all six, set via a separate `ff_override` used only by the feedforward;
  - tasks: pole, trolley, bucket, sled, tray; walkers: original and B4.
- **D, changing loads while walking** (`eval/change_sweep.py`):
  - 12 scenarios, each with a step change at t = 8 s, walking forward or left, 4 trials;
  - recovery time = palm error back within max(2.5 cm, 1.5x pre-change) and speed along the command at least 70 %
    of pre-change, both held for 1 s;
  - falls after the change and unrecovered episodes are counted separately;
  - walkers: all.
- **Harness changes for these:**
  - light trolley levels raised to 20 kg (GPU-only blow-up at 10 kg);
  - drop check skipped in field mode;
  - palm-orientation error, peak total torque / rating, time over rating and peak joint speed / limit logged per run;
  - numerical blow-ups (`nan`) reported separately from falls.

**Results (2026-12-11 morning; seed 0; full tables in `analysis/results/overnight/report.md` from
`analysis/overnight_report.py`):**

1. **B5 (velocity emphasis) is the best walker.** Its speed is 77-86 % of the command from 0.3 to 1.0 m/s
   (B4: 53-56 %) and holds under 30 N. Mean object success in known mode is 39 % (B4 22 %): bucket 98 %, sled 96 %,
   pole field 100 %. It recovers best from changing loads (72 %, mostly in under 1 s).
2. **Mechanical-load training (C, C1, as built) made everything worse** after 3000 iterations:
   - training episodes were 550-610 steps (B4 / B5: 920-940);
   - the per-band curriculum collapsed to its floor (down 0.05, sideways and up 0.10);
   - the mechanisms produced forces far above the curriculum budget (force cap 250 N, 3000 N/m couplings,
     cart inertia).

   Needs redesign (forces bounded by the band budget) before it can be judged.
3. **The real-object gap on the pole is the arm feedforward, not the walker.** With the same observation, the
   feedforward ablation gives:

   | arm compensation | pole success |
   |---|---|
   | static load only (ff1) | 94 % |
   | static load + 25-50 % of the measured dynamic part (ff2, ff3) | 88-97 % |
   | static load + all of it (ff4) | 0 % (median peak torque 5x the rating) |
   | gravity only (ff0) | 22 % |

   "known" mode (static + 0.5 s low-passed full dynamic part) gave 19 %. The bucket follows the same pattern (ff1
   75 %, ff0 6 %). Full dynamic compensation of rigid coupled objects runs away; static compensation is what helps.
4. **Motor limits.** T1 never exceeds a rating (0 % of time over; B4 / B5 21-22 %). T0 tracks velocity as well as B5
   (0.82 m/s at 1.0 commanded) with slightly lower survival at 30 N and high speed.
5. **Orientation is poorly tracked:** mean palm error in the tasks is 43-57 deg and the training orientation reward
   stayed low. Palms-up box and tray fail with the real object (0 % everywhere) and succeed only as a prescribed force
   (B5: 77 / 100 %).
6. **History (H0) gave no gain on load changes** (47 % recovered vs T1 48 %). N0 and N1 finished training but were not
   evaluated.
7. **The trolley harness is unreliable:** 70-81 of 192 episodes per walker blew up numerically. No trolley
   conclusions.
8. **Changing loads.** Asymmetric transfer (at most 12 % recovered), moving centre of mass (only B5 100 %), turning
   under load (at most 50 %) and obstructions (falls 38-88 %) are the weak scenarios for every walker.

### 13. Frozen objective, fixed benchmarks, and the next round (2026-12-11)
**Objective (frozen).** One G1 whole-body controller that keeps commanded hand poses (position + orientation) and
omnidirectional walking under arbitrary, physically feasible, time-varying hand forces, and generalizes to objects it
never saw in training.
- *Commands:* walking velocity and turn rate, left / right hand position and orientation, and an interaction mode
  where needed.
- *Everything else is a candidate method:* rewards, compensation, wrench observations, mechanical randomization,
  history, estimation.

**Fixed benchmarks (unchanged from here on):**
1. Omnidirectional force resistance: 184 directions x walking headings, speeds, magnitudes, symmetric and asymmetric
   loads.
2. Dynamic adaptation: `eval/change_sweep.py`.
3. Object matrix: all 12 objects, both seeds, one universal compensation (`eval/submit_matrix.sh`; field / uni /
   blind; uni = static load + 25 % of the measured dynamic part, the best general setting in §12 C).
4. Deployment realism: oracle vs noisy vs no force, motor limits, latency, model mismatch.

**Fixes:**
- *Trolley:* while placed on the hands each step, the side-damper velocity was finite-differenced across the
  placement jump (tens of m/s, so kN forces): 40 % of episodes blew up. Resistance forces are now off during
  placement and the point velocities are clamped to 3 m/s.
- *N1:* the feedforward-off setting is no longer overridden by the evaluation.

**Orientation diagnosis (CPU inverse kinematics, left arm, hands 0.20-0.35 m forward and 0.05-0.35 m above the
pelvis):**
- every commanded grip is reachable: palms in, up and down with 0 deg error; "pushing" only fails at the extreme
  corners;
- the 43-57 deg task errors are a learning problem: the reward exp(-e^2 / 0.3^2) is effectively 0 beyond about
  40 deg, so a policy far from the target gets no signal.

**Runs** (warm-started from T0 = `t0-bal-seed*`, model_2999; 3000 iterations; seeds 0 and 2):

| run | change from T0 |
|---|---|
| G0c | none (matched-budget reference) |
| G2 | multi-scale orientation reward (fine std 0.25 rad x 2.0, coarse std 1.0 rad x 1.0) |
| W1 | + net external wrench observation (`mdp/net_wrench.py`, 19 values, appended last) |
| W2 | + changing-load curriculum (`CARRY_CHANGE=1`; walking commands every 2-5 s) |
| W3 | W1 + W2 |
| M1 | + mechanical loads capped at 1.5x the curriculum budget, 1000 N/m couplings, carts up to 30 kg |

- *W1 input:* net force and net moment about the whole-body CoM, from the actor's sensed force; their change from a
  0.2 s low-pass; foot contacts; feet relative to the CoM; capture-point margin.
- *W2 load patterns per cycle* (after the 10 % "none" share): sustained 20, gradual change 15, sudden change 10,
  left/right redistribution 15, direction rotation 10, oscillation 10, motion-dependent drag 10.

The object matrix (benchmark 3) runs for all ten existing walkers (original, B4, B5, C, C1, T0, T1, H0, N0, N1) on
both seeds.

### 14. Phase: characterize, validate, compare (2026-12-11)
Objective and benchmarks unchanged (§13). Checkpoints every 200 iterations from now on (`SAVE_INTERVAL`, default 200
in `baselines/run_segment.py`), so preemption costs at most 200 iterations.

**Runs:**
- G0c, W1, W2, W3, M1 and G2 (§13) are finishing on both seeds.
- New, all from T0 (seeds 0 and 2, 3000 iterations), clean force-information comparison with the network separated
  from the compensation:

  | run | stage | actor sees | arm compensation |
  |---|---|---|---|
  | N0t | `s2w2tn0` | force noisy 3 N, biased 5 N, delayed 0-80 ms | full |
  | N1t | `s2w2tn1` | no force | none |
  | N1at | `s2w2tn1a` | no force | kept |

**Evaluations:**
- **Object matrix (benchmark 3):**
  - for T0, B5, G0c, W1, W2, W3, M1, G2, N0t, N1t and N1at, both seeds (`eval/submit_matrix.sh`, `DEP=` for walkers
    still training);
  - videos now show the controller, commanded vs achieved velocity, palm position and orientation error, and are
    filed by walker and object.
- **Walking capability** (`eval/capability_sweep.py`, screening):
  - base set: speeds 0, 0.3, 0.5 and 1.0 m/s x 8 headings x 14 force directions x 10 / 20 / 30 N, load onset at 4
    gait phases;
  - extras set: asymmetric (70/30) and single-hand loads, and turning +-0.5 rad/s under 0 / 20 N;
  - metrics: v_par, drift, yaw error, palm position and orientation error, foot slip, step width, step frequency,
    motor saturation;
  - success = upright AND speed within 10 % of the command (0.05 m/s at low speed) AND palms within 2 cm;
  - walkers: T0, B5, G0c, W1, W2, W3, M1, G2.
- **Palms-up carrying diagnosis** (`tasks_sim.py --palm-geom plate`, `--palm-override on`, `--grasp-mode connect`):
  - box, water box, dropped ball, tray x {mitten, 9 x 7 cm palm plate} x {learned, ideal orientation} + gripped
    upper bound;
  - standing and walking 0.3 m/s; G2 and T0.
- **Training-load statistics** (`eval/force_stats.py`): T0, W2, M1, C in their own load streams with their final
  curriculum restored; force, force rate, net moment, falls, motor saturation.

**Object validation without the walker** (`eval/object_validation.py`): kinematic hands; supported objects carried by
a servo-driven carrier with real velocity (mocap bodies have none, so friction cannot carry an object on them);
implicit-fast integrator as in the evaluations. CPU results (`analysis/results/objects/validation_cpu.json`):

| check | simulated | expected |
|---|---|---|
| pole, force per hand | 19.62 N | 19.62 N |
| pole, yaw torque | 0.975 N m | 0.994 N m |
| bucket, period | 1.355 s, 80 % amplitude after 8 s (light damping) | 1.348 s |
| trolley 40 kg, rolling resistance | 10.3 N | 10.1 N |
| trolley 40 kg, at 0.5 m/s^2 | 30 N | 26.5 N (casters and handle mass not in the estimate) |
| sidecart, rolling resistance | 19.1 N | 18.9 N |
| wheelbarrow, handle load | 78.01 N | 78.01 N (lever rule) |
| dropped ball, impact speed | 3.09 m/s, box stays on the supports | 2.97 m/s |

Supported on two G1 mitten capsules (8 cm long), static drift is 0.4 cm, and the objects hold up to:

| object | forward acceleration | pitch |
|---|---|---|
| box | 1.9 m/s^2 | 19.8 deg (tipping over the capsule ends; theory 18.4 deg) |
| water box | 0.77 m/s^2 | 9 deg |
| tray with ball | 0.37 m/s^2 | 5.4 deg |

So the palms-up failures are not a simulation error: the walkers' 43-57 deg orientation errors are far outside these
margins, and the mitten gives an 8 cm support base. The GPU (MuJoCo-Warp) comparison of the passive cases is
queued.

**Curriculum comparability (saved band levels, fraction of the static limit):**
- T0: 0.30-0.60; W2: 0.25-0.50; M1: 0.20-0.50;
- old C: 0.05-0.15.

The budget-capped mechanical training keeps the curriculum near the prescribed-force levels; the uncapped one
collapsed. Force distributions, force rates and moments are being measured.

**Harness fixes this phase:**
- stretcher in field mode follows the route (it waited for a partner pull that does not exist without the object);
  stretcher field results before this fix are invalid;
- task-specific force parsers accept ':' (job environments split on ',').

**§14 results (2026-12-12).** Tables: `analysis/results/matrix/matrix.md`, `analysis/results/capability/capability.md`;
figures: `docs/figures/capability/`.

1. **Object matrix, uni (12 objects, 2 seeds; mean / per seed):**

   | walker | mean | seed 0 / seed 2 |
   |---|---|---|
   | G0c | 38 | 40 / 35 |
   | W1 | 36 | 39 / 34 |
   | B5 | 35 | 34 / 37 |
   | W3 | 35 | |
   | T0 | 32 | |
   | W2 | 32 | |
   | G2 | 31 | |
   | M1 | 26 | |
   | N0t | 14 | |
   | N1at | 10 | |
   | N1t | 8 | |

   - Field: G0c 81, W3 80, G2 78, T0 75.
   - Every walker gets 0 % on the four palms-up objects and ~0 % on the stretcher with its real partner (field
     66-84 % after the route fix). Outside those, the best walkers reach 55-60 %.
   - Best per object: pole 98 (B5), bucket 95 (B5), swivel trolley 88 (W2), sled 83 (G0c), sidecart 72 (G0c),
     trolley 60 (W2), wheelbarrow 27 (H0).
   - Failure split for G0c: fell 37 %, dropped 12 %, stalled 13 %. No numerical blow-ups after the trolley fix.
2. **Force information** (all from T0, compared with G0c):

   | walker | real objects (uni) | prescribed force (field) |
   |---|---|---|
   | G0c (exact force + compensation) | 38 % | 81 % |
   | N0t (noisy 3 N / biased 5 N / delayed 0-80 ms) | 14 % | 51 % |
   | N1at (no force to the network, compensation kept) | 10 % | 45 % |
   | N1t (no force anywhere) | 8 % | 28 % |

   The network needs the force, the compensation alone adds little, and realistic sensor error more than halves
   real-object success.
3. **Force resistance (all-directions sweep, 0.3 m/s; upright at 30 N):** W1 71 %, W3 70 %, W2 67 %, G2 65 %,
   G0c 64 %, B5 64 %, M1 44 %. The net-wrench observation adds ~6-7 points (both seeds); speed and hand error are
   unchanged.
4. **Changing loads** (recovered %, seeds 0 / 2): W2 77 (seed 2), W1 65 / 72, W3 55 / 75, G0c 40 / 72, T0 64,
   M1 55. Seed spread is as large as the differences between walkers. Asymmetric transfer and moving CoM: 0 %
   for every new walker; only B5 recovered the moving CoM.
5. **Walking capability (screening, seed 0):**
   - no load: 78-90 % of the commanded speed (G0c: 0.25 / 0.45 / 0.81 m/s at 0.3 / 0.5 / 1.0), lateral drift
     0.02-0.05 m/s, yaw-rate error ~0.2 rad/s;
   - survival at 20 N 92-100 %, at 30 N 41-73 %;
   - strict success (speed within 10 % AND palms within 2 cm) is low: at 0.5 m/s, 12-62 % unloaded and <= 8 % at
     20 N, limited by speed (78-90 % of the command) and by palm error (1.4-2.0 cm unloaded, 2.2-2.7 cm at 20 N,
     3.0-3.5 cm at 30 N);
   - palm orientation error (inward command) 12-25 deg unloaded, 17-37 deg at 30 N; W2 and M1 are the most
     accurate (12-21 deg);
   - asymmetric and single-hand loads: <= 19 % success, 72-97 % upright;
   - turning +-0.5 rad/s: 88-100 % upright, yaw error ~0.2 (0 N) and ~0.4-0.7 rad/s (20 N);
   - motors never at their limit (T0-based walkers).
6. **Palms-up carrying (G2, T0, walking 0.3 m/s):**
   - the support objects fall off at 2-3 s, during the load-up, whichever contact (mitten or palm plate);
   - G2 does not turn its palms up (~100 deg error under the "up" command), so the orientation reward did not
     achieve this grip;
   - the box centred on the hands overlaps the torso (no torso / forearm contact in the scene), so it tips back
     through the body;
   - forcing the palms up with the wrist override makes the walker fall (100 %), so that diagnostic is
     confounded;
   - gripped (upper bound): 56-84 % success.

   Standing runs are being redone (zero-speed episode-length bug).
7. **Validation:** CPU and GPU agree on box, tray, bucket and pole (within 0.1 %). The water box (40 spheres) blows
   up on the GPU even at rest; the matrix blow-up flag only watches the robot, so water results need re-checking.
   Training loads: T0 / W2 / M1 have the same force magnitudes (p50 6.5-7.7 N, p90 15-16 N) and moments; M1's
   force rate is 3-4x higher. The old C: p90 151 N, 617 N/s, 2.2 falls per minute, 12 % motor saturation.

### 15. Next phase: diagnostics, evaluation validity, hybrid runs (2026-12-12)
Plan: `docs/NEXT_PHASE_PLAN.md`. Objective and the four benchmarks unchanged (§13). Frozen G0c and W1 (seed 0) unless noted.

**Priority 1: why G0c stays upright but misses the task.** `eval/capability_sweep.py` now records success split into speed,
hand position, orientation (<= 10 deg), net yaw (<= 0.1 rad/s), drift (<= 0.05 m/s) and all six together, plus the
palm-error split into bias, oscillation, common-mode and left-right (`analysis/results/diag/capability.md`).

| at 0.5 m/s, G0c | 0 N | 10 N | 20 N | 30 N |
|---|---|---|---|---|
| speed ok % | 50 | 45 | 26 | 9 |
| hand position ok % | 100 | 80 | 16 | 3 |
| orientation ok % | 0 | 4 | 0 | 0 |
| upright % | 100 | 100 | 93 | 44 |
| palm error: bias / oscillation cm | 0.9 / 1.1 | 1.2 / 1.2 | 1.7 / 1.8 | 2.4 / 2.5 |

- **Speed.** The actor has no base-velocity observation (only the critic does). A PI outer loop on the command
  (`--vel-fb 1.0:0.5:0.3`, no retraining) brings speed to 0.89-0.99 of the command and speed-ok from 45 to 98 % (10 N)
  and 26 to 73 % (20 N) at 0.5 m/s; success 38 -> 68 % at 10 N. It costs upright at 1 m/s (79 -> 61 %) and 20 N (93 -> 86 %).
  So the speed shortfall is calibration/observability, not capacity (R2 tests putting velocity in the actor).
- **Hand position is then the binding failure:** hand-ok 12-16 % at 20 N with or without velocity feedback. Bias and
  oscillation grow equally with load; they are each about half of the error.
- **Orientation is not tracked at all.** Orientation set (4 grips x 9 hand positions x 0/0.3 m/s): G0c's palm-normal error
  is 17-21 deg for "inward" (its default pose) and 83-110 deg for up, down and forward, i.e. it ignores the command.
- **Yaw.** The first yaw metric averaged |instantaneous yaw rate| and measured gait twist (0.22 rad/s); fixed to the net
  (signed mean) rate, with the twist reported as `yaw_osc`. Net turning is still 0.12 rad/s at 0 N and 0.29 rad/s at 20 N
  (yaw ok 37 % / 29 %). 6-D success is 0 % in every cell.
- **Asymmetric loads** (`change_sweep --scenarios asym|asymc|asymfix:<total N>`, 0.3 m/s): G0c and W1 never fall and
  keep walking (walking_after 100 % up to 50 N total). Hand recovery fails above ~40 N total, but equally in the
  constant 50/50 and constant 70/30 controls, so the earlier "0 % asymmetric" was a hand-accuracy-at-that-load
  limit, not an inability to adapt to the change. n = 8 per cell; W1 cells are noisy.
- **Sensing** (G0c vs N0t, one degradation at a time; walking omni sweep + the six transferring objects, uni mode):

  | G0c actor sees | upright 20 N / 30 N % | objects mean % |
  |---|---|---|
  | exact | 95 / 64 | 73 |
  | noise 3 N | 93 / 58 | 73 |
  | delay 20 / 40 / 80 ms (fixed) | 96 / 69, 93 / 70, 96 / 69 | 79, 79, 73 |
  | bias 2 N | 94 / 62 | 65 |
  | bias 5 N | 76 / 46 | 44 |
  | 3 N + 5 N + 0-80 ms | 73 / 43 | 34 |

  Noise and delay cost nothing; a constant bias is what breaks the force-observing walker. N0t (no force in the actor)
  is unaffected by every degradation but sits at 32 %. (The first bias runs also put a 5 N·m bias on the palm-torque
  observation, beyond the 3 N·m training range; `CARRY_TORQUE_NOISE_SCALE`, set to 0.1 above, separates the two.)

**Priority 2: evaluation validity.**
- **Water.** The 40-sphere water went NaN on the GPU at rest with condim 1 / friction 0, condim 3 / 0.05 and 0.2. Replaced
  by the standard equivalent mechanical slosh model (`TASK_WATER_MODEL=slosh`, default): half the liquid on a 0.14 m
  two-hinge pendulum (1.3 Hz, the first lateral mode of the half-full tank), half rigid. CPU and GPU agree (static drift
  0.41 cm, slip/tip at 1.96 m/s² / 24.7 deg on both); no NaN in the G0c task run; field 88 %, uni 0 % (falls off the palms).
- **Palms-up objects with body contact.** Torso, elbow and wrist collision geoms now collide with supported objects and
  the object starts 6 cm ahead of the hands (`--body-contact 1 --support-fwd 0.06`). Box, ball-in-box and tray still drop
  100 % at 2.1-3.3 s, during the load-up and before walking, for G0c and G2, standing or walking; forcing the palm-up
  wrist pose ("ideal") makes every robot fall. The four palms-up objects stay a reported failure of the mitten hand +
  current policies, not a simulation artifact.
- NaN detection now covers the whole scene (qpos and qvel of every body).

**Priority 3: hybrid analytical + RL.**
- `CARRY_ARM_IK=full|residual` (`palm_wrench._arm_ik`): damped least squares on each 7-joint arm toward the commanded palm
  position and orientation, written as the arm PD targets every physics step. First check on frozen G0c: the IK
  math is right (inward grip 3-5 deg vs G0c's 17-21 deg) but the target was re-based on the current joint angles each
  step with 0.2 rad steps (~40 rad/s) and the residual offset never settled, and the frozen walker fell (0-44 % upright).
  Now a persistent target moving at <= 3 rad/s (`CARRY_ARM_IK_RATE`), kept within 0.3 rad of the joint, inside the soft
  limits, with the residual added as 0.25 x the policy's own arm action. Re-check (standing, 0 N, trace with
  `CARRY_ARM_IK_DEBUG=1`): the IK closes the start-up gap (hand 29 cm below the commanded height at reset) to 0.7 cm / 1.6
  deg by 1.1 s, but the frozen G0c still falls at ~1.5-2.5 s: its own arm actions saturate against arms that no longer
  follow them (out-of-distribution observations). A frozen policy cannot test the hybrid, so R3/R4 were launched
  (seeds 0 and 2) rather than gated on it. The IK target now also follows the command's active frame (torso or pelvis).
- Matrix water results of G0c and W1 from the sphere model were moved to `tasks_water_spheres.json` and rerun with the
  slosh model (also used for every R walker).
- Training (from G0c model_2999, seeds 0 and 2, 3000 iterations; R0-R2 done 2026-12-12, R3/R4 launched 2026-12-13): R0 `s2w2r0` (same budget, no change), R1 `s2w2r1`
  (net-wrench observation + load coverage 0-95 % of each direction's limit), R2e/R2n `s2w2r2e|n` (actor gets base
  linear velocity, exact / ±0.1 m/s noise).

**R0-R2 capability (seed 0, frozen sweep):** 3000 more iterations of G0c (R0) lower unloaded speed tracking (success at
0.5 m/s 50 -> 18 %); exact base velocity in the actor (R2e) gives the best unloaded speed (speed ok 62 %, success 61 % at
0.5 m/s, 78 % at 0.3) but the gain is gone by 20 N (4 %); ±0.1 m/s noisy velocity (R2n) is in between and has the
lowest net yaw (0.06 rad/s, yaw ok 82 % at 0 N); net-wrench + 0-95 % load coverage (R1) is worse on hand accuracy
(3.7 cm at 20 N vs 2.4-2.7). No walker meets the 2 cm hand target at 20 N more than ~20 % of the time.

**Arm action range (found 2026-12-13).** Orientation error for up / down / forward grips is 89-105 deg for G0c and every
R walker: `clip_actions=1.0` (rl_cfg) x the arm action scale 0.4386 lets each arm joint move only ±0.44 rad from its
default, so those grips (~90 deg of forearm/wrist rotation) are outside the action space. This, not the reward, is why
orientation was never learned, and it bears on the palms-up carry failures. `CARRY_ARM_ACTION_CLIP=k` widens the arm
joints to ±k (legs and waist stay ±1); R6 `s2w2r6` (k = 4, ±1.75 rad) and R6g `s2w2r6g` (+ G2's orientation reward) launched
from G0c, seeds 0 and 2. R3 (IK arms) bypasses the clip and is the reachability check.

**R3/R4 (2026-12-13), the architecture question.** R3 (IK drives the arms, trained 3000 iterations from G0c) holds the
commanded palm normal within 3-4 deg for inward, up and down and 26 deg for forward, palms 1.4-1.7 cm (orientation set);
orientation ok 100 % at 0-10 N, 77 % at 20 N. Its palm bias is ~0 (0.2-0.7 cm); what is left is oscillation (2.0 cm at
0.5 m/s, 0 N). Locomotion is worse than G0c (success 15 % at 0.5 m/s, 0 N). R4 (IK + 0.25 x learned arm offset) is worse
on every count: the learned offset adds a 3 cm bias.

**Immediate diagnostics (plan of 2026-12-13).**
- *Reachability* (`analysis/ik_reach.py`, kinematic, pelvis fixed, arms only, best of restarts): with the walkers' arm
  range (default ±0.44 rad) no up / down / forward palm pose is reachable at any of 9 hand positions, and position alone
  only at 3 of 9 (not the default target, z +0.20 m); the walkers reach position by leaning (pelvis / waist), which
  cannot turn a palm up. Widened ±1.75 rad (R6): position 100 %, full pose inward 100, up 89, down 89, forward 56 % (the
  forward grip is limited by the joint limits themselves, 56 % with full limits too).
- *Arm range and motors* (`capability_sweep` arm_dev / arm_at_limit / upper_tq_util; the measured target includes the
  folded gravity compensation): no arm joint target within 0.05 rad of a joint limit; mean upper-body torque 4-5 % of
  rating at 0 N and 14-15 % at 20 N; never saturated. R3 uses more range (target up to 1.0 rad from default) still
  inside the limits.
- *Gait-phase locking* (palm deviation about its mean, 10 bins of the left-foot cycle): walking at 0.5 m/s, 61-76 % of
  the oscillation energy is repeatable with gait phase (G0c, R2e, R2n, R3), standing 0-19 %. The walking oscillation is
  mostly a predictable per-step disturbance, the target for a phase-aware feedforward.
- *Velocity + heading feedback* (`--vel-fb 1.0:0.5:0.3 --yaw-fb 2.0:0.5`, frozen walkers): heading feedback alone brings
  yaw-ok to 97-100 % at 0-10 N (70-80 % at 20 N) at no cost; with velocity feedback G0c succeeds 100 / 89 % at 0.3 m/s and
  99 / 51 % at 0.5 m/s (0 / 10 N), R2n 100 / 87 and 100 / 68 %. At 20 N success stays 11-29 %: the hands
  (hand-ok 11-29 %) are the limit. At 1 m/s feedback costs upright (G0c 88 -> 74 % at 0 N).
- *Ideal-follower feasibility* (`object_validation.py --only feasibility`, mocap hands exactly on each path at 0.3 m/s):
  straight paths need 14-28 N (trolley 40-80 kg), 15-28 N (sled), 28-50 N vertical (wheelbarrow, its weight share). With
  the hands' heading held square to the path, turns need 170-310 N (trolley, swivel) and 1-2 kN (wheelbarrow arcs): the
  wheel 1 m ahead cannot follow a rigid heading. Final version below.

**R6 / R6g (2026-12-13): a wider arm range alone does not give orientation.** R6 = G0c + arm action clip 4 (±1.75 rad,
the range under which the reach check finds up/down poses); R6g = R6 + orientation reward weight 2.0, std 0.25 and a
coarse term (std 1.0, weight 1.0). Both use the range (arm target up to 1.0 rad from default, p95 1.0; never within
0.05 rad of a limit; upper-body torque 11-12 % mean on the orientation set, 21 % at 30 N, never saturated), but for
*position*: palm error on the orientation set 1.5-2.1 cm vs G0c 4.2-4.5 cm. Orientation is unchanged from G0c
(up 102-111 deg, down 77-96, forward 89-93, inward 14-22; orientation-ok 0-11 %). The orientation reward stays near 0
through training (track_hand_orient 0.0001 -> 0.02-0.03; R6g's coarse term 0.27): the policy never finds a
palm-turning motion, so the reward gives it nothing to follow. Caveat: R6 seed 0 stopped at iteration 2198 (preempted,
resumed run ended early); seed 2 and both R6g seeds ran 3000. [Corrected in §16: seed 0 ran 801 + 2199 = 3000
iterations over two segments; the "2198" was the second segment's local count.]
Walking (base set, seed 0): R6 / R6g stand like G0c (hand-ok 100 % at 0 N, 88-96 % at 10 N, 44-49 % at 20 N) and walk
like G0c (success 29-32 % at 0.5 m/s, 0 N, limited by speed). With velocity + heading feedback R6 succeeds 100 / 74 / 27 %
at 0.3 m/s and 88 / 62 / 18 % at 0.5 m/s (0 / 10 / 20 N), R6g 100 / 87 / 27 and 80 / 60 / 16 %: R6 at 0.5 m/s, 10 N is
G0c 51 %, R3 18 %. 30 N standing: upright 71-74 %, hand-ok 7-10 %.

**Object matrix, uni (12 objects, seeds 0 + 2).** G0c 38 (40 / 35), R6 38, R6g 38, R2n 41, R2e 38, W1 36, R0 32, R1 27,
R4 21, R3 15 (fell 48 %, vs 25-33 % for the others). Field mode: G0c 81, R6 83, R6g 80, R2e 84, R2n 81, R3 40, R4 49. Box,
water, drop and tray are 0 for every walker under uni, including R3, which can turn its palms up; R6g's sidecart drops
to 39 % (field). No architecture changes object generalisation; R3's orientation gain is cancelled by its falls.

**Architecture answer.** Of the four, only the analytical path (R3, IK drives the arms) gives 6-D hand control; RL with
the range made available (R6, R6g) does not discover orientation with this reward, and an RL offset on top of IK (R4)
spoils the IK. R3's cost is locomotion (falls, speed, 2 cm phase-locked oscillation): the policy trained from G0c no
longer controls the arms it used for balance. Candidate for R7: IK arms (R3) with the arm reaction fed forward to the
legs, not more RL arm range.

**Ideal-follower feasibility, final (`--only feasibility` + `feasibility_fix`, hand force p95 per hand, 0.3 m/s).** Three
heading modes: *rigid* (hands square to the path), *object* (hands turn with the object, lagged), *lead* (the wheel /
fixed axle drives the route, heading = route tangent there, hands one wheelbase behind it, off the route; for the
stretcher the robot follows the partner 1.2 m behind on the partner's track, as tasks_sim already models it).
- straight: trolley 14 / 28 N (40 / 80 kg), sled 15 / 28, wheelbarrow 28 / 50 (weight share), stretcher 28-46: feasible.
- wheelbarrow arcs / s-curve: rigid 1.0-2.0 kN, lead 53-134 N (steady roll + yaw couple from wheel scrub, ~20 N
  fore-aft, 50 N vertical difference). Feasible only if the walker steers by moving the handles off the path.
- stretcher turns: rigid 1.8-7.9 kN (hands forced along the robot's path squeeze the stretcher against the partner),
  object 32-331 N, follower 36-62 N: feasible when the robot follows.
- sled turns: object 44-68 N; sidecart (sideways) 63-133 N; trolley_swivel turns: object 77-161 N.
- fixed-axle trolley turns: 137-304 N in every mode, including lead. Unresolved: the slide-mounted handle and caster
  model are the suspects; treat these cells as not yet validated.
Current walkers handle ~20 N per hand. The turning cells are 2-7x beyond that even for an ideal follower, so their 0-50 %
scores measure force capacity, not generalisation.

**Code:** `eval/capability_sweep.py` (`--set orient`, `--vel-fb`, `--tag`, split success, error decomposition, net yaw),
`eval/change_sweep.py` (asym scenarios, walking_after), `eval/tasks_sim.py` (slosh water, body contact, support offset,
scene NaN, speed-0 runs), `palm_wrench.py` (ARM_IK, LOAD_COVERAGE, fixed delay, torque noise scale),
`env_cfg_stage2.py` (`CARRY_ACTOR_LINVEL`), stages `s2w2r0-r4` in `baselines/run_segment.py`,
`analysis/capability_report.py` (sections 3b/3c, string fields), `eval/object_validation.py` (feasibility: rigid / object / lead
modes, partner as in tasks_sim, `--only feasibility_fix`, merges into an existing --out), `analysis/ik_reach.py`.

### 16. R7 factorial on the IK arms, support ladder, trolley validation, calibrated benchmark (2026-12-13)

Objective and the four benchmarks unchanged (§13). R8-R12 not started until these results are reviewed.

**Design (R7).** 2 x 2 on R3 (IK arms): R7a R3 continued; R7b + exact base velocity in the actor; R7c + predicted arm
reaction wrench; R7d both. Every run starts from the same parent (r3-bal-seed0 model_2999), 3000 iterations, seeds
0 / 1 / 2 (RL seed; one parent), Adam reset in all four (`CARRY_RESET_OPTIMIZER=1`; without it R7a alone would keep
the parent's optimizer state, because only its observation size is unchanged). New observation columns are appended
last and zero-initialised (rl/checkpoint_loading.py), so all four start from the identical policy. Reference
controllers kept as is: G0c, R2n, R6 (and R3, the parent), seeds 0 and 2.

**Predicted arm reaction wrench (`mdp/arm_reaction.py`, `CARRY_ARM_REACTION_OBS=1`, actor + critic, 12 values).**
Per arm, the force and moment its own weight and commanded motion put on the torso, torso frame: torso-fixed arm
dynamics M_aa qdd = Kp (q_ik - q) - Kd qd with M_aa from the link Jacobians, masses, inertias and armature, then
F = sum m_b (g - a_b), T = sum r_b x m_b (g - a_b) - I_b alpha_b.
- Causal: uses only the state at decision time and the IK target already written in the previous step.
- No double counting: the external palm wrench is excluded (it is already observed by palm_force_obs /
  palm_torque_obs and fed forward); the PD part is taken from the unfolded IK target, not the motor target into
  which CARRY_MOTOR_LIMIT folds the gravity / load compensation.
- Consistency: `CARRY_ARM_REACTION_CHECK=1` compares the predicted inertial force with the realized change of the
  arm's joint-driven momentum (Σ m J_v q̇) over the next decision (result below).

**Constraints.** mjlab does not clamp joint targets. With the IK arms the target is clamped to the soft joint limits,
moves at most 3 rad/s and stays within 0.3 rad of the joint; CARRY_MOTOR_LIMIT clamps every upper-body torque
(PD + compensation) to the actuator rating. R6's widened action is not clamped to the limits; in the orientation set no arm target came within
0.05 rad of a limit (arm_at_limit 0 %), in the force set 4 % of the time, almost all in falling episodes at 30 N
(audit below). Every R7 evaluation records arm_at_limit, torque
saturation and upper-body torque use.

**Fixed-axle trolley validation.** The 137-304 N turning forces of §15 are not minimum requirements:
- the hinge casters (sphere on two stacked hinges) gimbal-lock once they have rolled sideways, then slide at the
  floor friction 1.0. With frictionless casters (condim 1 by geom priority, `TASK_CASTER_MODEL=frictionless`;
  stable on CPU MuJoCo and MuJoCo-Warp) and the rolling resistance still applied, the 40 kg trolley's left90 turn
  needs 29 N p95 per hand (22 N averaged over 0.1 s), the s-curve 10 N; 80 kg: 46 / 21 N;
- the trajectory: with the hands' heading rigid or following the object, the fixed axle is dragged sideways
  (107-125 N even with frictionless casters); steering the axle along the route (wheel-led) removes it;
- not the cause: the axle damping (0 instead of 400 N s/m: 185 vs 166 N) or chatter (0.1 s average p95 160 N
  vs raw 167 N). A rigid handle (no slide) makes it worse (308-337 N, peaks 740-800 N).
The existing benchmark is kept unchanged (hinge casters); its trolley / swivel / sidecart cells therefore include
the caster artefact.

**Calibrated difficulty benchmark (`analysis/calibrate_bench.py`, `TASK_LEVEL_TABLE`, eval_out/calib).** Same 12
objects and paths, frictionless casters, four levels per object and path whose masses make a perfect walker
(ideal follower, lowest-force strategy, 0.3 m/s) need 10 / 20 / 30 / 40 N per hand p95; carried objects by weight
share. Every walker sees identical masses, paths and physics; field and uni modes. Table:
`analysis/results/objects/calibrated_levels.md`. Levels that cannot be reached at 2 kg are flagged (stretcher
turns need 34 N + 1.5 N/kg; sled turns 9 N + 2.6 N/kg; sidecart 14 N + 1 N/kg).

**Predictor check (R3 + IK, capability base sweep, 0 / 0.5 / 1.0 m/s x 0 / 20 N; job rxcheck2).** Predicted arm
inertial force Σ m a (from the PD toward the IK target, at decision time) against the realized change of the
joint-driven arm momentum over the following 20 ms decision:
- right sign and scale: R² 0.51 / uncentred correlation 0.72 over the first 100 decisions (standing), falling to
  R² 0.27 / 0.52 once walking (700 decisions, 2.9 M samples); rms predicted 2.9-3.2 N vs realized 4.0-5.8 N;
- what it leaves out, by construction: velocity-product (Coriolis / centripetal) terms, the torso's own rotation
  and acceleration, and the IK target moving within the 20 ms (it is re-solved every substep at up to 3 rad/s);
- causal: only the state at the decision and the IK target already written are used; the external palm wrench and
  the folded compensation are excluded, so nothing in the existing force observation or feedforward is counted
  twice.
The feature carries about half of the arm's own reaction when standing and a quarter when walking. R7c / R7d test
whether that is useful as an input; a velocity-product term would be the first improvement if it is.

**Support ladder for R3 (box, water, drop, tray; uni; `analysis/ladder_report.py` → eval_out/r7/ladder/R3/ladder.md).**
Rungs: ideal still hands (validation, §15) → pelvis pinned (IK arms, real object) → standing → walking 0.3 m/s.
- *Ideal still hands hold every object* (drift 0.4 cm).
- *First failure: pelvis pinned, before any walking.* 98-100 % dropped at 3-5 s with the pelvis kinematically fixed
  (0 % fell). Standing and walking add falls (42-100 %) but no new drop mechanism.
- *The cause is the hand–object contact, not gait oscillation or load size:*
  - before any load (0-1.5 s, support force 0) the palms never reach the support pose: 15-23 cm from the target and
    80-100° from palm-up, with the IK target pinned at its 0.3 rad leash (the joints do not follow). In the
    capability sweep the same targets are held at 1.5 cm / 4°. The object placed 6 cm ahead of the palms and in
    contact with the torso and forearms blocks the arms;
  - without torso / forearm contact (`--body-contact 0`) the pose improves (7-10 cm, 35°, 14° just before the load)
    but once the weight ramps in at ~2 s tracking collapses within 0.5-1 s (7 → 31 cm, palm normal 14° → 108°),
    18-45 N of horizontal contact force appears, the object tilts and slides off at 2.4-3.1 s — also at the
    lightest level (2 kg box, ~10 N per hand, half of what R3 holds as a prescribed force);
  - the same weights as a prescribed palm force (field mode) are carried: R3 seed 0 box 56 %, water 60 %, drop 85 %,
    tray 77 % (seed 2 falls in every mode).
- So the earlier hypothesis (2 cm step-phase hand oscillation exceeding the objects' slip thresholds) is not the
  first failure; the support pose under real contact is. A palm-up IK target also does not make the hands push up
  against the object: the arms track a pose, and a loaded flat palm under a free object is not a stable contact for
  a position-tracking arm without force control at the contact.
Videos: ~/orcd/scratch/G1FM/r7/ladder/R3/{L1_fixed,L1b_fixed_nobody,L2_stand,L3_walk}/<task>/ (envs 0, 4, 5, 10, 15;
level = env % 4).

**Constraint audit (capability, all walkers; analysis/results/r7/r7.md).** Torque saturation 0.7-1.4 % of time and
peak upper-body torque p95 0.27 of rating for every walker. Arm targets at a soft limit 4-7 % of time for R6 / R3 /
R7 (0-0.1 % for G0c / R2n): with the IK arms almost all of it is (a) episodes that are falling at 30 N (the arm
swings to a stop; 70 % of those episodes fall) and (b) the palm-forward grip, which is at the edge of the wrist
range (the IK holds the clamped target; residual error 7-22°). Limits are never exceeded.

**R7 results (all 12 runs, 3000 iterations each; analysis/results/r7/{r7,factorial}.md, matrix/matrix.md,
calib/calib.md).** References G0c / R2n / R6 seeds 0 and 2 (R6 seed 0 finished to 3000: 801 + 2199 iterations);
R7a-d seeds 0-2. Four runs were preempted and resumed from their last checkpoint (R7b s0, R7c s0, R7c s1, R6 s0);
each still totals 3000 iterations, but with `CARRY_RESET_OPTIMIZER=1` the resume reset Adam a second time (a
small handicap, two of them in R7c). Effects below: main effect = mean of the 6 runs with the factor − mean of the
6 without, ± pooled seed SE (8 dof); * p < 0.05.

| metric | G0c / R2n / R6 | R3 | R7a | R7b (V) | R7c (A) | R7d (V+A) | effect V | effect A |
|---|---|---|---|---|---|---|---|---|
| capability + outer loop, 0 N: full 6-D success (pos + speed + yaw + palm normal + finger) | 0 / 0 / 0 | 53 | 63 | 61 | 76 | 72 | −3 ± 7 | +12 ± 7 |
| same, 10 N | 0 / 0 / 0 | 29 | 46 | 42 | 57 | 49 | −7 ± 5 | +9 ± 5 |
| same, 4-D success (no orientation), 0 N | 93 / 100 / 97 | 54 | 63 | 62 | 78 | 73 | | |
| hand position ≤ 2 cm, 10 N, outer loop | 71 / 75 / 78 | 48 | 49 | 50 | 63 | 56 | −3 ± 5 | +10 ± 5 |
| palm normal / finger error (median °, 0 N) | 18-23 / 24-27 | 4 / 5 | 3 / 5 | 3 / 5 | 3 / 4 | 3 / 4 | | |
| no outer loop, 0 N: speed ok | 40 / 38 / 33 | 14 | 23 | 13 | 23 | 23 | −5 ± 3 | +5 ± 3 |
| B1 held at 10 N / upright limit (N) | 61 / 76 / 57; 25-28 | 31; 20 | 57; 20 | 48; 20 | 63; 20 | 57; 20 | −8 ± 7 | +8 ± 7 |
| B1 held at 20 N | 32 / 46 / 37 | 16 | 31 | 24 | 31 | 29 | −5 ± 2 * | +3 ± 2 |
| B2 recovered / walking after | 56 / 76 / 72; 93-97 | 37; 72 | 45; 90 | 47; 94 | 44; 94 | 40; 90 | −1 ± 5 | −4 ± 5 |
| B4 combined (noise + bias + delay + torque): pole / bucket uni | 34/30, 55/47, 47/41 | 20 / 23 | 24 / 19 | 27 / 21 | 22 / 19 | 31 / 28 | +6 ± 4 | +2 ± 4 |
| B3 matrix uni, mean of 12 | 38 / 41 / 38 | 15 | 17 | 26 | 26 | 29 | +6 ± 2 * | +6 ± 2 * |
| B3 matrix field, mean of 12 | 81 / 81 / 83 | 40 | 63 | 72 | 71 | 78 | +8 ± 5 | +7 ± 5 |
| B3 blind, mean of 12 | 1 / 4 / 5 | 0 | 0 | 0 | 0 | 1 | | |
| calibrated uni, mean of 12 | 49 / 53 / 51 | 25 | 34 | 42 | 41 | 43 | +5 ± 3 | +5 ± 3 |
| calibrated field, mean of 12 | 84 / 87 / 89 | 45 | 70 | 81 | 78 | 85 | +9 ± 5 | +6 ± 5 |

- *Orientation is solved by the analytical arms and stays solved*: every R7 cell holds palm normal and finger axis
  within 2-8° (median) on all four grips, 56-66 % of the palm-forward grip (wrist range edge) and 89-94 % of the
  others within 10° on both axes. The references never get the palm up (86-107°).
- *The predicted arm reaction (A) is the more useful input*: it raises hand-position accuracy and the combined
  success with the outer loop by 9-13 points and object success by 5-7 points, with no cost elsewhere. Exact base
  velocity (V) helps the objects about as much (+6 matrix uni, significant) but slightly hurts yaw (−5 *) and B1 at
  20 N (−5 *); the two are sub-additive on the objects (interaction −3 ± 2). R7a vs R3 shows part of every
  R7 gain is simply 3000 more iterations (matrix uni 15 → 17, field 40 → 63, outer-loop 6-D 53 → 63).
- *Locomotion remains weak*, in every cell and on every benchmark: open-loop speed tracking 13-23 % vs 33-40 %;
  B1 upright limit 20 N vs 25-28 N; B2 recovery 40-47 % vs 56-76 %; object matrix uni 17-29 % vs 38-41 % and
  calibrated uni 34-43 % vs 49-53 %. The best cell (R7d / R7c) closes about half of the object gap to the
  references, none of the force-resistance gap.
- *Constraints*: torque saturation 1.2-1.4 % of time, upper-body torque p95 0.26-0.27 of rating, arm targets at a
  soft limit 5.5-7.4 % of time (same pattern as R3: falling 30 N episodes and the palm-forward grip); no limit
  exceeded in any run.
- Matched videos for each comparison (same object, mode, path, level, env): `analysis/r7_videos.py` →
  ~/orcd/scratch/G1FM/r7/matched/<comparison>/<case>/ and analysis/results/r7/videos.md. Matrix / calib videos
  are stored per walker, not per seed; the script attributes each file to its seed from the job logs.
- *Supported objects (box, water, drop, tray) are 0 % in uni for every walker, references included* (G0c / R6
  also fall or drop at ~3 s; matched clips in r7/matched/support_drop). The ladder below concerns R3, but the
  failure is not specific to the IK arms.
- Not covered by B4 here: model mismatch (mass / friction / actuator gain errors); B4 as run is sensing noise,
  bias, delay and torque noise.

**Support ladder, follow-up (R3 seed 0, 48 envs; eval_out/r7/ladder/R3/ladder.md).**
- *No torso / forearm contact, pelvis pinned* (`--body-contact 0`): still 100 % dropped, earlier (median 1.9-2.8 s
  vs 3.0-3.1 s with contact). Video (L1b_fixed_nobody/box, 2 kg): the box sits level on the palms until the
  weight ramps in (~2.0 s); then the legs kick (pelvis pinned, feet off the ground), the torso pitches back, the
  box tips forward off the palms and the arms swing up.
- *Is the trigger the contact-force signal?* Diagnostic mode `static` (eval/tasks_sim.py): the same real object,
  but the walker observes and compensates only the known static load (weight split by the lever rule, no
  contact dynamics), i.e. the same smooth input it gets in field mode. Result: no change: still 98-100 %
  dropped, pinned and standing; drops 0.2-0.3 s later; falls when standing 75-79 % (vs 44-75 %), about 1 s later.
  When standing, the fall follows the drop (box: drop 2.5-2.7 s, fall 3.3-4.8 s; tray falls with the drop).
- So with the observation and feedforward identical to field mode, where the same weights are carried (box
  56 %), the only remaining difference is physical: the load arrives through the palm–object contact (spread
  over palm and fingers, with moments about the wrist and a free object that can slide or tip) instead of as a
  force at the palm site. The position-tracking arm and the policy do not keep the palms under a free object
  once it carries weight. Not yet separated: wrist compliance / moment vs object tipping vs the policy's
  whole-body reaction to the arm being pushed. Next diagnostics (for review, not run): field mode with the
  support diagnostics at the pinned rung (palm motion under a palm-site load of the same size), and a
  stiffened-wrist or welded-palm rung.

## 7. Code added
- `analysis/r7_report.py`, `analysis/r7_factorial.py`, `analysis/r7_videos.py`, `analysis/ladder_report.py` (§16);
  `eval/tasks_sim.py` mode `static` (§16 ladder diagnostic)
- `analysis/g1_arm_model.py`, `analysis/arm_load_budget.py`, `analysis/arm_observer_check.py`, `analysis/h2_decompose.py`
- `baselines/run_segment.py`, `baselines/train.sbatch`, `baselines/eval.sbatch`
- `eval/baseline_eval.py` (Part C harness), `eval/curriculum_diag.py` (§1.1)
- `baselines/submit_partc.py`, `baselines/submit_finetunes.sh`
- `analysis/partc_aggregate.py`, `analysis/h45_compare.py`, `analysis/h9_plot.py`
- `analysis/precheck_2x2.py`, `analysis/cmp_analyze.py` (§4); `analysis/ref_controller_tune.py`, `analysis/acc_table.py` (§5)
- `eval/baseline_eval.py` groups `CMP`, `PRE`, `LAT`, `WHY`, `GAIN` (§4) and `ACC`, `BAL`, `ARMS` (§5): payload attach/release,
  chain feedforward, damping, delay localization, fixed pelvis, reference upper-body controller, task success metric
- `src/humanoid_carry_mjlab/mdp/oracle_force_observations.py` + `_add_oracle_force_observation` in `env_cfg_stage2.py`
  (gated by `CARRY_ORACLE_FORCE_OBS`, default off → no effect on any other run)
- §8: `analysis/wholebody_force_limits.py` (+ `wholebody.sbatch`), `analysis/wholebody_report.py`,
  `analysis/wrench_report.py`, `eval/wrench_sweep.py` (+ `wrench.sbatch`), `eval/debug_palm_nan.py`,
  `src/humanoid_carry_mjlab/mdp/palm_wrench.py` + `_apply_palm_wrench` in `env_cfg_stage2.py` (gated by
  `CARRY_PALM_WRENCH`, default off), stage `s2w` in `baselines/run_segment.py`, `baselines/submit_s2w.sh`
