# DEPLOYMENT_CONTRACT.md

Deployment and evaluation pipeline validation. Governing rule: before judging a
policy, verify that every commanded action produces the intended physical
output, every observation measures the intended quantity, and every evaluation
metric reflects actual behaviour.

**Status (2026-07-26): Phase 1 complete. All 14 registered defects resolved or
consciously deferred (see register). Probes A, B, C, D, F PASS; Probe E force
delivery PASS (torque validation outstanding); Probe G partial; Probe H is the
only wholly unrun probe. Two real defects were found and fixed by the
probes themselves (IK divergence, 5-step history too short for the measured arm
transient). Actor observation contract is now 810 dims (strided history).
A 3-seed Stage-1 zero-force retrain under that contract is in flight; Phase 5
reference rebuild follows it.**

Evidence tier for every claim below is marked:

- `[CODE]` — established by reading source. NOT an input-output experiment.
- `[MEASURED]` — established by a probe with a live positive control.
- `[UNVERIFIED]` — asserted by a name, comment, or prior log only.

`[CODE]` findings are hypotheses for Phase 2 to confirm or refute. Per the
governing rule they do **not** discharge a probe. Two `[CODE]`-looking
conclusions were already falsified this session by exactly this distinction
(see the caching defect D-11).

---

## Phase 1 — signal contract

Frequency: `step_dt` = 0.02 s (50 Hz control) unless noted. "Deployable" = the
real G1 v1.5 can produce this signal (no hand force sensors, no foot force
sensors, no reliable base linear velocity estimate).

| # | signal | producer | units / frame | physics | actor | critic | reward | eval | deployable | tier |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Cartesian hand target | `BimanualHandPoseCommand`, `hand_pose_command.py:28` | m, **torso_link** in ArchB (`torso_relative=True`, `env_cfg_archB.py:325`) | no | yes (`hand_pose_cmd_*`) | yes | yes | yes | yes | `[CODE]` |
| 2 | raw IK joint target | `_solve_arm_global`, `analytical_upper_controller.py:242` | rad, joint space | no | no | no | no | diag | n/a | `[CODE]` |
| 3 | effective post-limit arm target | same loop, `:277` `clamp(joint_lower, joint_upper)` | rad | yes | `analytical_arm_joint_target` | no | no | yes | n/a | `[CODE]` |
| 4 | lower-policy action | PPO actor | normalized, 15 dims (legs 12 + waist 3) | yes | `previous_lower_action` | yes | yes | yes | yes | `[CODE]` |
| 5 | composed actuator command | `compose_action`, `multi_agent_runner.py:56` | 29 dims: legs 0-11, waist 12-14, L arm 15-21, R arm 22-28 | yes | no | no | no | yes | yes | `[CODE]` |
| 6 | `external_palm_force_gt` | `HandForceFieldCommand`, applied `force_field.py:1013` | **N, world frame** in CARRY (no rotation); ArchB applies it at **`hand_grasp`**, moment arm **0.0466 m** (`force_pos_ratio_range=(1.0,1.0)`), NOT at the wrist CoM | **yes** | **no** (verified) | yes (`hand_force_gt_*`) | yes | yes | n/a (sim only) | `[MEASURED]` |
| 7 | `expected_palm_force_cmd` | `BimanualForceStiffnessCommand`, `force_stiffness_command.py:57` | N | no | yes (`hand_force_cmd_*`) | no | no | no | would need estimator | `[MEASURED]` |
| 8 | `palm_impedance_cmd` | same term, `:71-77` | N/m, log-uniform | no | yes (`hand_stiffness_cmd_*`) | no | no | no | n/a | `[MEASURED]` |
| 9 | `desired_contact_wrench` | **DOES NOT EXIST** | — | — | — | — | — | — | — | `[CODE]` |
| 10 | measured applied palm force | **EXISTS** (2026-07-26) — `robot.data.body_external_wrench` (`entity/data.py:319`) → `measured_force_w` / `measured_torque_w` + `force_delivery_err_left/right`. No fallback to the request. | N / N·m, world | no (readback) | no | no | no | yes (delivery-error metric) | n/a (sim only) | `[MEASURED]` |
| 11 | measured hand position | `site_pos_w[left/right_hand_grasp]` | m, world → active frame | no | via error | yes | yes | yes | approx via FK | `[CODE]` |
| 12 | hand tracking error | `_hand_error`, `observations.py:171` + **3 reimplementations** | m | no | yes | yes | yes (own path) | yes (own path) | yes | `[CODE]` |
| 13 | torso pose / ang vel | `projected_gravity`, `base_ang_vel` | rad, body | no | yes | yes | yes | yes | yes (IMU) | `[CODE]` |
| 14 | base linear velocity | `base_lin_vel` | m/s, body | no | **no** | yes | yes | yes | **no** | `[CODE]` |
| 15 | foot contact | `foot_contact`, `foot_contact_forces` | bool / N | no | **no** | yes | yes | yes | **no** (no sensors) | `[CODE]` |
| 16 | CoP / ZMP / CP / support | `BalanceComputer`, `balance_computer.py:167` | m, world | no | no | yes | yes | yes | no | `[CODE]` |
| 17 | termination / reset state | `bad_orientation` @ 70°, `time_out` | bool | yes | no | no | yes (`is_terminated` −200) | yes | n/a | `[CODE]` |
| 18 | arm joint torque | `arm_joint_torque` (`observations.py`), `actuator_force[arm] / effort_limit` | **signed**, clipped [−1,1], 14 joints × 5 strided slots = 70 | no | **yes** | yes | no | yes | **yes** (G1 joint-current estimate — NOT a hand force/tactile sensor) | `[MEASURED]` |
| 19 | IK solver residual | `last_solver_residual_left/right`, cached by `analytical_upper_controller` | m, Cartesian | no | no | no | no | diag | n/a | `[MEASURED]` |

### Observation contract history — three different actor dims appear in the log

Do not read these as inconsistent measurements of one thing; the contract
changed twice on 2026-07-26. `[MEASURED]` at each step.

| actor dims | when / why |
|---|---|
| **875** | contract as of Probe F. `CARRY_BLIND_FORCE` was made dim-preserving so it stayed 875 in both modes. |
| **584** | bloat removal. `actions` (145), `analytical_arm_tracking_error` (70) and history on slow terms (44) each proven **exactly** redundant by measurement (max abs diff 0.0, r = 1.000). `analytical_arm_saturation` replaced by the signed `arm_joint_torque`. |
| **810** | strided history, forced by Probe C. Slots `[t, t−1, t−2, t−4, t−8, t−16, t−32]` (7 slots, 0.64 s) applied to the 9 transient-critical terms; the other 8 stay at history 1. Critic 185, unchanged. |

Critic went 151 → 185 in the 584 step (added `analytical_arm_joint_target`,
`hand_tracking_error_*`, `arm_joint_torque`) and has stayed there.
`_EXPECTED_ACTOR_DIM` in the gate was re-pinned at each step: 875 → 584 → 810.

### Balance-reward mode names — "formerly Ablation A/B/C/D"

`--balance-reward-mode` / `build_analytical_upper_env_cfg(balance_reward_mode=)`
choice strings were renamed on 2026-07-27 from opaque letters to descriptive
names. `PLAN_LOG.md` is append-only, so its historical entries still use the
letters; this is the mapping.

| old label | old choice string | current choice string | reward terms added |
|---|---|---|---|
| Ablation A | `none` | `no_balance_shaping` | none (A also had `include_balance_observations=False`) |
| Ablation B | `none` | `no_balance_shaping` | none (B differed from A only by `--include-balance-observations`) |
| Ablation C | `zmp_only` | `zmp_only` | `zmp_margin_reward` |
| Ablation D | `full` | `zmp_cp_roll` | `zmp_margin_reward` + `capture_point_margin_reward` + `signed_roll_reward` + `foot_load_symmetry_reward` |
| "combined" | `combined` | `balance_gated_hand_priority` | the `*_v2` constraint-style set + `roll_penalty` + `roll_bias_penalty`, plus `_add_combined_hand_rewards` |

Note `zmp_cp_roll` is a three-word shorthand for a FOUR-term set — foot-load
symmetry is in it too. A and B are the same reward mode; the A/B distinction
was never a reward difference, only an observation one.

### Conflations to fix

- Signal 7 + 8 share one tensor `hand_wrench` (8 dims). Concepts 2 and 4 of the
  taxonomy are conflated in one variable.
- Signal 9 (`desired_contact_wrench`) has no representation. The system has no
  notion of a task-level force the robot should *produce* — only forces applied
  *to* it. Trolley-pushing as a target task is therefore not yet expressible.
- Signal 6 is named `target_force_b` (`_b` = body frame) but in the CARRY regime
  is applied **unrotated as world frame** (`force_field.py:965-978`). The name
  is wrong. `[CODE]`

---

## Defect register

Severity: **S1** invalidates existing published numbers · **S2** breaks a
probe/contract requirement · **S3** correctness risk, bounded impact.

| id | sev | defect | evidence | tier |
|---|---|---|---|---|
| D-01 | **S1** | FIXED 2026-07-26 | alive mask applied to every aggregate except `fall_rate`; `*_alive` + `*_n_alive` counts; `time_to_failure`; NaN (not 0.0) on zero alive samples. Original keys preserved so old/new are distinguishable. | `[MEASURED]` (synthetic self-test) |
| D-02 | **S1** | FIXED 2026-07-26 | support validity = contact AND total GRF > 1 N AND upright (same 70 deg as `fell_over`); capture point and polygon bounds now masked too. | `[CODE]` |
| D-03 | **S1** | FIXED 2026-07-26 (ArchB only) | `force_pos_ratio_range = (1.0, 1.0)` in `env_cfg_archB.py`: palm force now acts at `hand_grasp`. Moment arm 0.0 -> **0.0466 m**; measured wrist torque **-0.4595 N-m** at 10 N vs 0.466 predicted. CHANGES PHYSICS -- all pre-2026-07-26 force numbers are historical. Stage-1/2 unchanged. | `[MEASURED]` |
| D-04 | **S2** | FIXED 2026-07-26 | genuine readback via `robot.data.body_external_wrench`; `measured_force_w`/`measured_torque_w` + delivery-error metrics. No fallback (a fallback made the residual zero by construction). **Probe E: 12/12 conditions, delivery err 0.00000.** | `[MEASURED]` |
| D-05 | **S2** | RESOLVED 2026-07-26 | `_schedule_scale` deduplicated (verified byte-equivalent, max diff 0.0 over 10k triples) into shared `ramp_hold_ramp_scale`. Divergent full-base-quat convention documented, deliberately NOT changed (Stage-1 only, popped in Stage 2). | `[MEASURED]` |
| D-06 | **S1** | FIXED 2026-07-26 | just-respawned envs (`episode_length_buf <= 1`) get zeroed CoM velocity instead of a teleport-derived one. | `[CODE]` |
| D-07 | **S1** | FIXED 2026-07-26 | success = alive AND **absolute** hand error < 0.10 m AND \|roll\| < 15 deg, all alive-masked via new per-env `amv()`. Delta-e demoted to diagnostic. **Residual hole:** `stage2.py` stores both hands as one mean, so 0.02/0.17 m averages to 0.095 and passes a criterion neither hand meets. Per-hand storage is a follow-up. | `[MEASURED]` |
| D-08 | **S2** | FIXED 2026-07-26 | `validate_hand_tracking.py` rewritten: resolves the active frame from the command term's own `torso_relative` flag, asserts the pin took exactly (aborts if not), freezes hand_pose AND twist resampling, measures via the shared `_hand_error`. Was silently invalid for ArchB (pinned `hand_pose_b` while the policy tracks `hand_pose_torso`, measured in pelvis frame). | `[MEASURED]` |
| D-09 | **S3** | Hand error has **four** implementations: `_hand_error`, `_constellation_error` (rewards), `hand_pose_command.py:145` (logged, time-averaged), `track_c_benchmark.py:123` (eval), `stage2.py:226` (eval, averages both hands into one scalar so per-hand asymmetry is unrecoverable). Numerically equivalent *today* only because `CARRY_HAND_TRACKING_CONSTELLATION=0`. | as cited | `[CODE]` |
| D-10 | **S3** | If `CARRY_HAND_TRACKING_CONSTELLATION=1`, the **reward** silently becomes a 4-point orientation-sensitive error while every logged and eval metric stays pure position. Whether any ArchB run set it is undetermined. | `rewards.py:45-46` | `[CODE]` |
| D-11 | **S2** | `ObservationManager.compute()` returns a cached `_obs_buffer` unless `update_history=True`. Any same-step perturbation test reads a stale tensor and measures exactly 0.0, indistinguishable from "no dependence". Killed two leak tests *including their positive controls* this session. | mjlab `observation_manager.py` `compute()` | `[MEASURED]` |
| D-12 | **S3** | Matched-rollout comparison across env slices is unachievable: with qpos/qvel/all 144 manager tensors mirrored and actor obs bit-identical at step 0, qpos still diverges at step 0 with zero force in both halves. Per-step per-env stochasticity. | `logs/curric/first_divergence_v3.json` | `[MEASURED]` |
| D-13 | **S3** | FIXED 2026-07-26 | `_force_scale` confirmed write-only by repo-wide grep (incl. dynamic-access check) and removed. | `[MEASURED]` |
| D-14 | **S3** | Arm path has three undocumented smoothing stages: 0.02 m re-solve deadband, 0.3 s joint-space interpolation, and a ±0.05 rad Jacobian-transpose "reactive trim". Probe B/C must account for these or they will read as tracking error. | `analytical_upper_controller.py:289-291,307-309,311-323` | `[CODE]` |

### Cleared

- **Probe F — actor force visibility: PASS.** `[MEASURED]`
  Positive control: perturbing `hand_wrench` moves `hand_force_cmd_left/right`
  by 37.000004 and `hand_stiffness_cmd_left/right` by 37.0. Second positive
  control: perturbing `hand_disturbance` moves critic `hand_force_gt_left/right`
  by 37.0. Leak test: perturbing `hand_disturbance` moves **no** actor term.
  Blind mode (`CARRY_BLIND_FORCE=1`): all four force/stiffness channels exactly
  0.0, actor dim unchanged at **875** (checkpoint compatible), critic gt
  bit-identical across modes (9.2100830078125). Artifacts:
  `logs/curric/obs_contract_v2.json`, `logs/curric/direct_leak_test_v1.json`
  (marked invalid), `logs/curric/first_divergence_v{1,2,3}.json` (invalid).
- **Positive control for `physical_arm_action=True`:** the arm command box is
  `mid ± 0.98 × half-range` of the true joint range, i.e. a joint-limit box, not
  a narrow RL window — so the analytical path is expressible without hidden RL
  clipping, as required. With the flag **False** the narrow
  `default_q ± G1_ACTION_SCALE` box binds hard (wrist_pitch saturated 98-100% of
  steps). `[CODE]`

---

## Phase 2 probe status

| probe | subject | status |
|---|---|---|
| A | Cartesian → raw IK (`e_solver`) | **RUN — PASS**, with a divergence caveat now **FIXED** |
| B | raw IK → effective actuator target (`e_command`) | **RUN — PASS**; surfaced the uncompensated `encoder_bias` |
| C | effective target → measured motion (`e_tracking`) | **RUN — PASS**; produced the settling-time finding that forced the observation-contract change |
| D | lower action → actuator command (ordering, sign, scale) | **RUN — PASS**; command path clean, physical waist→arm coupling real |
| E | applied palm force, 6 directions | force delivery **PASS** (12/12); **torque validation still to do** |
| F | actor force visibility | **PASS** — automated as `validate_observations.py` |
| G | observation caching + history | **partial** — caching automated; strided sweep done, history-1 terms not swept |
| H | reward / evaluator agreement | **NOT RUN — the only wholly unrun probe** |

### A — Cartesian → raw IK (`e_solver`). PASS. `[MEASURED]`

`logs/deploy/probe_A.json`, `logs/deploy/probe_A_after_bestiterate.json`.
Positive control (target = measured FK pose) `e_solver` mean **5.9e-05 m**;
±1 cm perturbations tracked with FK displacement 0.0090 m against a commanded
0.0100 m, no NaN/Inf.

**Caveat found — the fixed-iteration solver DIVERGED, now FIXED.** At target
(0.45, 0.05, −0.10) the residual bottomed at **0.101 m at iteration 7** then got
monotonically worse: **0.139 m at iter 12** (the shipped budget), **0.216 m at
16**. Fix: per-env best-iterate tracking (running minimum of the Cartesian
residual). Measured 0.1406 → **0.1020 m (−27%)**, and the stronger property
proven exactly: `after@k == min_{j<=k} before@j`, deviation **0.0** over
24 budgets × 4 targets × 4 envs. Positive control **improved** (0.084 →
0.031 mm) rather than regressing; cost +1.4% worst-case step time. Budget
raised 12 → **24**, safe only because the iterate is now monotone.

Consequence: the earlier "target B residual ≈ 0.145 m is probably workspace
saturation" claim is **RETRACTED** — `e_solver` alone was 0.139–0.140 m at that
exact target, i.e. essentially the whole residual was solver divergence, before
the servo or the policy.

### B — raw IK → effective actuator target (`e_command`). PASS. `[MEASURED]`

`logs/deploy/probe_B.json`. Replica positive control max abs diff **0.0 rad**;
`q_target` matches the measured raw IK to **0.0 rad**;
`q_cmd == interp + trim` to **0.0 rad**. D-14's three smoothing stages
accounted for: interpolator active **55%** of steps, re-solve deadband **6.7%**,
reactive trim ≤ 0.0037 rad. Every inner-solve clamp binds **0%**.

**Finding: an uncompensated `encoder_bias`.** `JointPositionAction.apply_actions`
subtracts a per-env randomized offset (max **0.0150 rad**, mean 0.0074) that the
analytical controller never compensates — it reads unbiased `joint_pos`. Binds
**100% of steps**, contributes a persistent **4.6 mm** Cartesian bias and is the
dominant term in the **5.1 mm** steady-state `e_command`. **Deliberately left in
place**: real encoders have offsets and compensating in sim would be optimistic.
Documented so it is not re-diagnosed as a controller fault later.

### C — effective target → measured motion (`e_tracking`). PASS. `[MEASURED]`

`logs/deploy/probe_C.json`. Gains verified exactly as expected (shoulder_pitch
and elbow Kp **14.2506**, Kd **0.90722**). Zero-load `e_tracking` left
**0.0378 m** / right **0.0449 m**.

**The finding that gated everything:** mean settling **30.85 control steps
(0.62 s)**, worst joint **125.75 steps (2.52 s)**, fastest (wrist_yaw) 7.4
steps — `exceeds_5_steps: true`. **0 of 14 arm joints settle within the 5-step
(100 ms) actor history, in any condition.** The policy was seeing ~8% of a
shoulder step response. Arms are under-damped (ζ ≈ 0.27), overshoot to **80%**
under 10 N, steady-state error to 0.172 rad.

Consequence: the strided observation history (584 → 810). Running this probe
**before** the 3-seed retrain is what stopped a wasted 3-seed run under the
5-step contract.

### D — lower action → actuator command. PASS. `[MEASURED]`

`logs/deploy/probe_D.json`. All 15 lower dims compose **bit-exactly**:
`all_composition_exact: true`, command cross-talk **0.0**, arm-slice
perturbation **0.0**, actuator-target formula error **0.0 rad**, signs correct
**15/15**, ±1 clipping correct at v = ±0.5/1.0/2.0/−2.0. Negative control
(dim 3 checked against joint 4's formula) correctly fails, residual 0.219 rad.

**But the physical coupling is real:** `waist_yaw` leaks **0.0658 rad** into arm
posture (**42%** of its own commanded motion). Not a fault in the command path
— it is the mechanism by which the lower policy disturbs hand tracking. Worth
knowing before any reward rewards waist motion.

### E — applied palm force. Force delivery PASS; torque validation OUTSTANDING.

`[MEASURED]` for delivery. D-04 is closed by a **genuine** readback
(`robot.data.body_external_wrench`, no fallback), and all 12 conditions
(6 directions × 2 magnitudes × 2 hands) give requested **==** measured with
`delivery_err = 0.00000` on both hands. Sign, axis, magnitude and hand routing
all correct.

**What remains.** Explicit torque validation was deliberately deferred until
force-only validation passed. It now has, and the palm moment arm is live
(0.0466 m, wrist torque **−0.4595 N·m** at 10 N vs 0.466 predicted, 1.4%
agreement — a single spot check, not a sweep). Still to do: the same
6-direction × 2-magnitude × 2-hand sweep on **`measured_torque_w`**, checking
`τ_measured == r × F` in sign and magnitude at every condition, so that the
moment arm is validated as a contract rather than at one operating point.

### G — observation caching + history. PARTIAL. `[MEASURED]`

- **Caching: automated.** `validate_observations.py` carries an explicit
  assertion that `compute()` caches within a step, so D-11 cannot silently
  resurface.
- **History, strided terms: effectively complete.** Ramp positive control exact
  at every offset (0/1/2/4/8/16/32, all delta 0.000e+00); the full invariant
  `slot_k == gt[max(t−k, reset_t)]` verified over **9 terms × 7 offsets ×
  8 envs × 90 steps = 0 mismatches**; plus a 12-staggered-reset test with
  **0 pre-reset values in any post-reset slot** (the main risk, since a 33-deep
  buffer carries stale data 6× longer than a 5-deep one).
- **History, `history_length=1` terms: NOT swept.** The 8 non-strided actor
  terms and the critic's terms have not been put through the same invariant.
  Probe G stays partial until they are.

### H — reward / evaluator agreement. NOT RUN.

The only probe with no measurement at all, and therefore **the main open item in
Phase 2**. Subject: on deterministic states, do the reward terms and the
evaluator metrics compute the same quantity? D-01/D-02/D-06/D-07/D-09 were
static `[CODE]` predictions; their fixes are verified individually but the
reward-vs-evaluator *agreement* itself is still unmeasured.

---

## Phase 4 progress -- regression tests

Two of the required automated tests now exist in
`.claude/skills/mujoco-humanoid-evaluator/`, both with PASS/FAIL exit codes:

- `validate_observations.py` -- actor deployability contract, blind-mode
  enforcement, dual positive controls, leak test, actor-dim check, and an
  explicit assertion that `compute()` caches (so D-11 cannot resurface
  silently). Exit 0 PASS / 1 FAIL / 2 INDETERMINATE. **Measured: FAIL
  unblinded, PASS with `CARRY_BLIND_FORCE=1`** -- the unblinded failure is the
  intended signal, since the four force/stiffness channels are random.
- `validate_hand_tracking.py` -- rewritten; D-08 fixed. Resolves the active
  frame from the command term, asserts the target pin took exactly, freezes
  both resampling timers, and measures through the shared `_hand_error`.

Covers these items from the Phase 4 list: blind actor force channels,
privileged critic force channel, observation cache positive control, actor
dimension (`_EXPECTED_ACTOR_DIM`, re-pinned 875 → 584 → **810**), hand-target
frame round trip. The gate needed a real fix at the 810 step, not just a dim
bump: the strided wrapper re-draws noise per direct call, so 4 noisy terms
showed false "leaks" of exactly **2× their noise bounds**; `raw_terms()` now
unwraps to `_base_func`.

The eight primary evaluation harnesses (`archB_ablation_eval.py`,
`archB_ablation_eval_v2.py`, `stage2.py`, `track_c_benchmark.py`,
`force_protocol.py`, `archB_gate_analysis.py`, `visual_eval.py`, `pareto.py`)
were living in the **session scratchpad** and are now persisted in
`eval/`. That was the root cause of repeated
cross-session re-derivation of the same tooling.

Discharged by the A-D probes rather than by a standing test: IK-to-FK residual
(A), analytical command clipping (B), joint ordering/sign (D),
requested-vs-measured force (E, D-04 now closed), history reset (G, strided
terms). Still to build as automated regression tests: reward/evaluator equality
(Probe H), fallen-state masking, checkpoint loading, `measured_torque_w` sweep,
and the history invariant for the `history_length=1` terms.

---

## Reward joint-scope register

Every ACTIVE reward term of the Architecture B `zmp_cp_roll` config
(`build_analytical_upper_env_cfg(include_balance_observations=True,
balance_reward_mode="zmp_cp_roll")`, 26 terms) that reads joint state —
position, velocity, acceleration, torque, limits, or the action tensor —
classified by which joints it can actually be influenced by. The lower actor
controls **ids 0..14** (`LEG_WAIST_SLICE`, legs 0-11 + waist 12-14);
**ids 15..28** are driven every step by the frozen analytical upper controller
and the policy cannot influence them at all.

Established 2026-07-27. Evidence: `logs/deploy/reward_scope_fix.json`,
regenerated by `eval/reward_scope_gate.py` (arm-perturbation bit-identity test,
`gate_pass: true`). Absolute magnitudes vary a few percent between runs because
the settled state is not bit-reproducible across processes; the gate quantities
(exactly 0.0 vs non-zero) are not sensitive to that.

| term | file:line (registration) | reads | scope | tier |
|---|---|---|---|---|
| `pose` (`variable_posture`) | `env_cfg_archB.py:_restrict_joint_terms_to_lower` (base: `g1_base/velocity_env_cfg.py:295`) | `joint_pos[joint_ids]` vs default | **LOWER-CONTROLLED** (15) — **fixed 2026-07-27**, was all 29 | `[MEASURED]` |
| `stand_still` | `env_cfg_archB.py:_restrict_joint_terms_to_lower` (base: `velocity_env_cfg.py:363`, fn `g1_base/mdp/rewards.py:397`) | `joint_pos[joint_ids]` vs default | **LOWER-CONTROLLED** (15) — **fixed 2026-07-27**, was all 29 | `[MEASURED]` |
| `joint_acc_l2` | `env_cfg_archB.py:_restrict_joint_terms_to_lower` (base: `velocity_env_cfg.py:319`, fn `mjlab/envs/mdp/rewards.py:50`) | `joint_acc[joint_ids]` = `qacc[joint_v_adr][joint_ids]` | **LOWER-CONTROLLED** (15) — **fixed 2026-07-27**, was all 29 | `[MEASURED]` |
| `joint_pos_limits_legs_waist` | `env_cfg_archB.py:_add_analytical_upper_rewards` | `joint_pos[joint_ids]` vs soft limits | **LOWER-CONTROLLED** (15) — verified: resolved `joint_ids == [0..14]` | `[MEASURED]` |
| `lower_action_rate` | `env_cfg_archB.py:_add_analytical_upper_rewards` (fn `mdp/rewards.py:action_rate_l2_slice`) | `action[0:15] - prev_action[0:15]` | **LOWER-CONTROLLED** (15) — verified bit-identical under an `action[15:29]` perturbation | `[MEASURED]` |
| `body_orientation_l2` | `velocity_env_cfg.py:290` | `projected_gravity_b` (pelvis frame) | **WHOLE-BODY PHYSICAL** — body orientation, no joint indexing | `[MEASURED]` |
| `body_ang_vel` | `velocity_env_cfg.py:308` | `body_link_ang_vel_w[torso_link]` | **WHOLE-BODY PHYSICAL** — body-frame rate | `[CODE]` |
| `angular_momentum` | `velocity_env_cfg.py:313` | `robot/root_angmom` sensor | **WHOLE-BODY PHYSICAL** — centroidal momentum | `[CODE]` |
| `self_collisions` | `g1_base/env_cfg.py:133` | self-collision contact sensor | **WHOLE-BODY PHYSICAL** — contact | `[CODE]` |
| `is_terminated` | `velocity_env_cfg.py:318` | termination buffer | **WHOLE-BODY PHYSICAL** | `[CODE]` |
| `foot_gait` / `foot_clearance` / `foot_slip` / `soft_landing` | `velocity_env_cfg.py:322/334/344/354` | foot contact sensors + foot site positions | **WHOLE-BODY PHYSICAL** — contact/site kinematics, no joint indexing | `[CODE]` |
| `track_linear_velocity` / `track_angular_velocity` / `track_base_velocity_comp` | `velocity_env_cfg.py:280/285`, `env_cfg_stage2.py:417` | root twist | **WHOLE-BODY PHYSICAL** | `[CODE]` |
| `track_left/right_hand`, `track_left/right_hand_compliant` | `env_cfg_stage2.py:345/356/382/387` | hand **site** positions (FK of arms) | **WHOLE-BODY PHYSICAL** — Cartesian outcome; deliberately kept whole-body (the lower policy influences it indirectly via base/torso pose, which is the point), and already down-weighted 5× by `CARRY_ARCHB_HAND_REWARD_SCALE` | `[MEASURED]` |
| `relative_hand_geometry` | `env_cfg_archB.py:_add_analytical_upper_rewards` (fn `mdp/rewards.py:bimanual_relative_hand_error`) | hand site positions + hand-pose command | **WHOLE-BODY PHYSICAL** — Cartesian relative geometry | `[MEASURED]` |
| `zmp_margin_reward` / `capture_point_margin_reward` / `signed_roll_reward` / `foot_load_symmetry_reward` | `env_cfg_archB.py:_add_balance_reward_terms` | `BalanceComputer` (CoM, GRF, foot corners, root roll) | **WHOLE-BODY PHYSICAL** — CoM/contact/orientation | `[CODE]` |

Terms with **no** joint-state input at all: `is_terminated`,
`track_*_velocity`, `soft_landing`. They are listed for completeness so the
register is exhaustive over the 26 active terms rather than only over the ones
that looked suspicious.

### What the scope fix changed

`pose`, `stand_still` and `joint_acc_l2` previously spanned all 29 joints, so
arm behaviour the policy cannot influence entered its return directly. Measured
arm share before the fix: **23.8%** of `pose`'s exponent, **23.8%** of
`stand_still`'s sum, **35.7%** of `joint_acc_l2`'s sum. Perturbing only the 14
arm joints moved whole-body `stand_still` by **0.591** and whole-body
`joint_acc_l2` by **282** while the fixed versions moved by **exactly 0.0**.
Whole-body `pose` was additionally **saturated near zero** (9.3e-8 in the
settled zero-command state, driven there by arm deviation from the default
posture); the lower-scoped version reads 1.2e-3 — four orders of magnitude
larger and now a function of controllable joints only.

Still open, flagged not fixed: even after the rescope `pose` sits at ~1e-3 in
this state, i.e. its `std_standing = 0.05` tolerance is tight enough that the
term is weakly-gradient for the legs too. That is a pre-existing calibration
question, separate from the scope bug.

Implementation note: the fix is a **config-level `asset_cfg` override** in the
ArchB builder, not a project-local sliced wrapper, because all three upstream
implementations already index by `asset_cfg.joint_ids`, and `joint_acc` is
already reduced out of nv-space by `qacc[:, indexing.joint_v_adr]`
(`mjlab/entity/data.py:379`) — so `joint_ids` is the correct index space and the
`qfrc_bias` nv(35)/nq(36) trap does not apply. `pose`'s three per-joint std
dicts are re-keyed onto the 15 exact joint names (`_lower_std_dict`), which is
required because `resolve_matching_names_values` raises on an unmatched pattern
and returns one value per matched joint. Stage-1 and monolithic Stage-2 are
untouched (verified in the same JSON: both still show `pose`/`stand_still`
scope `.*`, `joint_acc_l2` at the all-joint default, and all 14 arm std keys).

### Dead terms removed (2026-07-27)

| term | why dead | action |
|---|---|---|
| `track_left_hand_force`, `track_right_hand_force` | gate `clamp((curriculum_scale − 0.3)/0.7)` is identically 0 while `curriculum_scale <= 0.3`; under `curriculum_gate_mode="fixed"` the scale is pinned to `curriculum_start_scale` forever (`force_field.py:425`), and the ArchB default is `fixed` + start `0.0` | **conditionally unregistered** (`_force_track_terms_are_dead`): dropped only when provably dead for the whole run. Under the `falls`/`steps` modes they stay registered and the in-term gate keeps zeroing them until the curriculum passes 0.3, so they return automatically with no config change. |
| `coupled_hand_separation` | measured identically **1.0** in all 5 sampled zero-force states — its carry gate needs \|Fz_L\|+\|Fz_R\| > 1 N — i.e. a constant +0.0012/step with zero gradient | **redefined**, ArchB only, as `relative_hand_geometry` = `exp(−‖d_meas − d_cmd‖² / std²)` over the inter-hand VECTOR (`bimanual_relative_hand_error`). Live at zero force. Weight carried over unchanged (0.3 → 0.06 after the hand scale, ≤ 0.0012/step), so the measured reward-magnitude balance is unaffected; only the gradient is new. Stage-2 keeps the old term. |

`relative_hand_geometry` controls (`logs/deploy/reward_scope_fix.json`):

| control | expected | measured |
|---|---|---|
| **positive** — displace ONE hand command by +0.05 m in x | term changes; new value = `exp(−‖r₀ − Δ‖²/std²)` | 0.7020 → 0.4570 (mean \|Δ\| 0.295); closed-form prediction 0.45705, **max abs prediction error 2.09e-7** |
| **negative** — translate BOTH hand commands rigidly by (0.05, 0.03, −0.02) m | no change (relative geometry identical) | max abs change **7.5e-8** = 1.6e-7× the positive control, i.e. float32 round-off |
| **negative 2** — translate the whole ROBOT root by (0.25, −0.15, 0) m | no change (both measured hands move together) | max abs change **1.4e-6** = 3.0e-6× the positive control |

### Arm-perturbation bit-identity test

`logs/deploy/reward_scope_fix.json`, 16 envs, 40 settle steps, twist pinned to
zero. Full state snapshot → perturb → `mjwarp.kinematics` (never
`mjwarp.forward`: CUDA assert) → re-evaluate all 26 terms. Scenarios: `null`
(determinism control, **max diff 0.0 across every term**), `arm` (+0.10 rad
qpos / +0.20 qvel / +5.0 qacc on the 14 arm dofs **and** +0.15 on
`action[15:29]`), `lower` (same magnitudes on the 15 lower dofs and
`action[0:15]`), `lower_big` (+0.60 rad lower qpos, to exercise the joint-limit
term). Result: **PASS** — every LOWER-CONTROLLED term is bit-identical (max abs
diff exactly 0.0) under the arm perturbation and changes under the lower one.

| term | scope | baseline (mean) | Δ arm-only | Δ lower-only | Δ lower-big | verdict |
|---|---|---|---|---|---|---|
| `pose` | LOWER | 1.16e-3 | **0.0** | 5.36e-3 | 5.47e-3 | PASS |
| `stand_still` | LOWER | 0.377 | **0.0** | 0.272 | 6.13 | PASS |
| `joint_acc_l2` | LOWER | 296.9 | **0.0** | 590.3 | 0.0 (qpos-only scenario) | PASS |
| `joint_pos_limits_legs_waist` | LOWER | 1.34e-2 | **0.0** | 0.100 | 2.00 | PASS |
| `lower_action_rate` | LOWER | 0.0 | **0.0** | 0.3375 | 0.0 (qpos-only scenario) | PASS |
| `pose` (pre-fix, all 29) | — | 9.31e-8 | 1.11e-5 | 6.77e-7 | 1.31e-6 | would FAIL |
| `stand_still` (pre-fix, all 29) | — | 1.521 | 0.591 | 0.272 | 6.13 | would FAIL |
| `joint_acc_l2` (pre-fix, all 29) | — | 356.8 | 282.0 | 590.3 | 0.0 | would FAIL |
| `track_left/right_hand`, `..._compliant` | WHOLE-BODY | 0.770 / 0.636 | 0.473 / 0.507 | ~2e-6 | ~2e-6 | expected — hand **site** position is FK of the arm joints |
| `relative_hand_geometry` | WHOLE-BODY | 0.702 | 0.485 | 6.1e-6 | 3.6e-6 | expected — same reason; the ~1e-6 on lower is fp32 round-off, not a lower-joint dependence |
| `body_orientation_l2` | WHOLE-BODY | 0.200 | 0.0 | 0.138 | 0.730 | expected — pelvis orientation is unaffected by arm joint angles |
| `zmp_margin_reward` | WHOLE-BODY | 0.866 | 0.0 | 1.50e-2 | 0.819 | see harness caveat |
| `capture_point_margin_reward` | WHOLE-BODY | 0.420 | 0.0 | 0.904 | 0.912 | see harness caveat |

**Harness caveat (recorded in the JSON as `harness_limitations`).**
`mjwarp.kinematics` refreshes `xpos`/`xquat`/`site_xpos`/`geom_xpos` only — it
does **not** refresh `subtree_com`, `cvel`, contact sensors, the angular-momentum
sensor, or termination buffers. Thirteen terms
(`track_linear_velocity`, `track_angular_velocity`, `body_ang_vel`,
`angular_momentum`, `is_terminated`, `foot_gait`, `foot_clearance`, `foot_slip`,
`soft_landing`, `self_collisions`, `track_base_velocity_comp`,
`signed_roll_reward`, `foot_load_symmetry_reward`) therefore read 0.0 in EVERY
scenario; that is a harness artifact, **not** evidence of arm-invariance. The
ZMP/capture-point margins respond only through their kinematic half (ankle and
foot-corner positions); their CoM half is stale. None of this weakens the gate:
the five LOWER-CONTROLLED terms read `joint_pos`/`joint_acc`/`action` directly,
all of which the harness does perturb, and each is shown to respond to the
lower-only positive control.
