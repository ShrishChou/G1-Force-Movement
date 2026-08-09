# Dual-Agent (FALCON-Style) Design Spec — Phase 1

Status: design spec, not yet implemented. Written per explicit review
before any code (per CLAUDE.md's own PLAN.md/PLAN_LOG.md discipline, this
document is the design-doc equivalent for a change large enough to
warrant its own file rather than inflating PLAN.md). Referenced from
PLAN.md; full narrative/reasoning trail in PLAN_LOG.md (2026-07-21
entries: FALCON verification, whole-body-residual Case-4 finding, Phase 0
gate).

Motivating evidence (not re-derived here, see PLAN_LOG.md):
- Whole-body residual (frozen base + arm+leg/waist residual) genuinely
  fixed the frozen-legs architecture's catastrophic-collapse failure mode
  (curriculum reached 0.375 vs. 0.10 ceiling, no sharp-jump-no-plateau
  signature) but did NOT solve the actual task: a 2000-iteration
  fixed-scale consolidation at 0.225 showed fall rate flat, hand-tracking
  error worse by ~20%, KL small and stable (ruling out optimization
  instability), residual saturation not worsening (ruling out a
  newly-introduced authority ceiling) — a clean **Case 4 (objective
  conflict)**: the policy learns to survive longer while sacrificing the
  commanded task, not a curriculum-pacing problem.
- Phase 0 (infrastructure feasibility): confirmed directly (not assumed)
  that `RolloutStorage`/`RewardManager` are single-agent by construction,
  but `PPO`'s core methods carry no shared/global state, so two
  independent instances can run side by side under a new coordinating
  runner. Synthetic gate passed both directions (freeze one, only the
  other's real update() changes it).

---

## 0. What this is, precisely

Two separate, fully-trainable actor-critic pairs, **collecting one
synchronized rollout together**, composing their actions into one
29-dim command before a single `env.step()`, each with its own reward
stream and value function, **updated only after both have finished
collecting the same rollout** — not two independent learners each
treating the other as a stationary part of the environment. The
lower-body agent's policy is part of the upper-body agent's environment
dynamics and vice versa; both are moving targets during training. This
spec preserves that coupling explicitly (synchronization requirements in
§9), per the correction to the original coordinator sketch.

## 1. Joint partition (locked)

Reusing this project's own existing, verified indexing
(`residual_actor.py`):

```python
LEG_WAIST_SLICE = slice(0, 15)   # 0-5 left leg, 6-11 right leg, 12-14 waist
ARM_SLICE = slice(15, 29)        # 15-21 left arm, 22-28 right arm
ACTION_DIM = 29
```

- **Lower agent**: legs + waist. `a_L ∈ R^15`.
- **Upper agent**: arms only. `a_U ∈ R^14`.

Waist is deliberately given to the lower agent only, not split or
shared. Waist is highly coupled to balance and was previously identified
in this project as a hand-tracking shortcut (the torso/waist-rotation
cheat, independently confirmed by FALCON's own M-WB-RL ablation). Giving
waist to both agents would require arbitration/additive composition and
would make the first dual-agent experiment harder to interpret. Revisit
only after the base two-agent split is validated.

## 2. Observation groups

### 2a. Shared actor observation (both agents read this — new `dual_actor_shared` group)

Per-step content, stacked over history H (see §3):
- All 29 joint positions, all 29 joint velocities (both agents need the
  other's joint state: external arm loading affects balance; support
  phase/body reaction determines how arms should regulate).
- Base angular velocity, projected gravity.
- Previous **composed** action (the full 29-dim vector actually sent to
  `env.step()`, not each agent's own raw output alone) — critical: an
  agent conditioning on its own previous action alone cannot see how the
  other agent's contribution changed the realized state.
- Twist command (commanded linear/angular velocity).
- Left/right desired hand positions (existing `hand_pose_command_left/right`).
- Left/right hand-tracking error — **new observation term**, not
  currently exposed as an input (only as a `Metrics/hand_pose/error_*`
  metric computed by the metrics manager for logging). Add
  `hand_tracking_error_left/right` to `mdp/observations.py`: current site
  position minus commanded target, matching the metric's own computation
  so the two stay consistent. Feeding tracking error back as an
  observation is standard closed-loop control, not a leakage concern.

Both agents' actors read the **identical** `dual_actor_shared` group —
no separate "lower sees only legs" / "upper sees only arms" restriction.
This matches the corrected framing: each agent needs whole-body context
to reason about the other's effect on shared dynamics.

### 2b. Asymmetric critic privilege (training only, never fed to either actor)

- **Upper critic**: shared actor obs, plus ground-truth `F_L`, `F_R`
  (already exists: `left_hand_external_force_b`/
  `right_hand_external_force_b`, already wired into the existing
  `critic.terms["hand_force_gt_left/right"]` — reuse directly), plus
  contact/application point. **Open implementation gap, flag explicitly**:
  `HandForceFieldCommand` currently applies force at a fixed hand site,
  not a randomized/tracked contact point along the wrist link — FALCON's
  own force-position randomization (§ torque-limit curriculum, item 5)
  needs this added before a genuine "contact point" critic input exists.
  Until then, use the fixed hand-site position as a placeholder input,
  explicitly logged as a known simplification, not silently treated as
  the real thing.
- **Lower critic**: shared actor obs, plus the same ground-truth `F_L`/
  `F_R`, plus foot contact/ground-reaction forces (need to confirm the
  exact existing sensor/observation this project's `foot_clearance`/
  `foot_slip`/`foot_gait` rewards already read from — reuse that
  channel), plus base linear velocity (`root_link_lin_vel_w`, already
  available, not currently in the actor-facing group by design).

Privileged variables never reach either actor's input — verified by a
hard gate (§10) before any training, not assumed from the group naming
alone (this project has been burned before by trusting an observation
group boundary without checking it directly).

## 3. Temporal history: H=5, a fresh decision

Start with **H=5** (policy steps), matching FALCON's own validated
choice, on its own merits. Explicitly **not** inherited from this
project's earlier H=1-vs-H=8 finding — that investigation concerned
whether a *force-direction estimator* generalizes better with longer
context, a different network solving a different problem (disentangling
force direction from confounding gait signal). It says nothing about how
much history a closed-loop, force-adaptive *policy* needs. Treat H as an
open hyperparameter to revisit later (H=1, H=5, recurrent GRU/LSTM) only
after the base H=5 dual-agent mechanism is validated — not folded into
the first comparison.

## 4. Upper agent's force-input variant (A/B/C) — scoped, not decided

- **Variant A (implicit, FALCON-matched)**: shared actor obs only, no
  estimator. Primary/default variant for the first validation.
- **Variant B (estimator-augmented)**: A + the existing frozen
  estimator's output (`hand_force_estimate`, `CARRY_FROZEN_ESTIMATOR_CKPT`
  — reuse directly, already-validated infrastructure).
- **Variant C (oracle, diagnostic only)**: A + ground-truth force —
  never for deployment, establishes an upper bound only.

**Do not run this ablation until the base dual-agent mechanism (Variant
A) is confirmed stable and shows genuine task-quality improvement at a
settled curriculum level** — running A/B/C before the base mechanism
works would stack two unresolved variables, exactly the pattern this
project has paid for before (ground-truth-force detour, BC+RL
noise-floor chase, etc.).

## 5. Reward split

Existing Stage-2 reward terms (`env_cfg_stage2.py` + inherited base
locomotion terms), reassigned by agent. Two terms need genuine
implementation changes to split cleanly (flagged, not glossed over):

| Term | Assignment | Note |
|---|---|---|
| `track_linear_velocity`, `track_angular_velocity`, `body_orientation_l2`, `body_ang_vel`, `angular_momentum`, `foot_gait`, `foot_clearance`, `foot_slip`, `soft_landing`, `stand_still`, `self_collisions` | Lower | unchanged, already whole-body-appropriate |
| `joint_pos_limits` | **split into two** | `joint_pos_limits(env, asset_cfg)` already accepts `asset_cfg.joint_ids` (verified directly, `mjlab/envs/mdp/rewards.py`) — register `joint_pos_limits_legs_waist` and `joint_pos_limits_arms` as two separate reward terms with `asset_cfg.joint_names` scoped to each slice's actual joint names. No new reward function needed, just two registrations. |
| `action_rate_l2` | **split into two, new function needed** | Existing `action_rate_l2(env)` sums over the FULL action tensor with no slice parameter (verified — unlike `joint_pos_limits`). Add a small new function to `humanoid_carry_mjlab/mdp/rewards.py`, e.g. `action_rate_l2_slice(env, action_slice)`, computing the same L2 rate penalty restricted to one action slice. Register once per agent. |
| `is_terminated` (fall) | **duplicated, not split** | Both agents receive their own copy of the same fall signal, independently weighted (`w_fall` for lower, `w_fall,U` for upper, `w_fall,U` deliberately smaller — see below). This is a shared safety signal, not something to attribute to one agent. |
| `track_left_hand`, `track_right_hand`, `track_left_hand_compliant`, `track_right_hand_compliant`, `track_left_hand_force`, `track_right_hand_force`, `coupled_hand_separation` | Upper | unchanged |
| `pose` (upper-body posture) | Upper | reuse if scoped to arm joints already; verify its `asset_cfg` before assuming |

**Lower reward** (weights unspecified here — a tuning question for
Phase 2, not Phase 1):
```
r_L = w_v * r_velocity + w_ω * r_yaw + w_g * r_upright + w_h * r_base_height
    + w_f * r_foot_behavior - w_τ * c_torque - w_a * c_action_rate_legs_waist
    - w_fall * c_fall + ε_h * r_hand   (ε_h ≪ w_v — small coupling term, see §6)
```

**Upper reward**:
```
r_U = w_p * r_hand_position + w_o * r_hand_orientation + w_q * r_upper_posture
    - w_τ,U * c_arm_torque - w_a,U * c_action_rate_arms - w_limits * c_joint_limits_arms
    - w_fall,U * c_fall
```

Upper reward keeps a fall penalty — otherwise it could aggressively
track hands in a way that destabilizes the robot and let the lower agent
absorb all consequences — but `w_fall,U` must not dominate hand-tracking
so strongly that it recreates the exact survival-over-task behavior just
diagnosed in the whole-body-residual result. Start conservative and
check via the multi-metric segment analysis (§11), not by assumption.

## 6. Cross-agent coordination terms

Separate rewards do not automatically produce cooperation — small,
deliberately minor cross-terms (not a re-merge of the two objectives):

- **Lower agent receives**: penalty for hand error caused by body
  motion (the `ε_h * r_hand` term above); penalty for excessive torso
  motion relative to the current hand command.
- **Upper agent receives**: penalty for actions producing excessive base
  angular acceleration; penalty for large upper-body action-driven
  momentum change.

First-version approximation, not a full centroidal-momentum model:
penalize upper-body action-rate (already present via `c_action_rate_arms`)
and torso-relative hand acceleration. Keep these terms' weights small —
their purpose is coordination, not re-merging the objectives back into
one.

## 7. Action space: absolute, held fixed

Absolute joint-position targets, matching the whole-body-residual run,
for direct comparability. The relative/delta-action thread is a
separate, already-closed investigation (reproducible collapse, root
mechanism never identified) — do not reopen it inside this same
comparison. Test delta actions later, as an isolated follow-up, only
after the dual-agent baseline itself is validated.

## 8. Actor initialization

Both agents warm-start from the **same existing checkpoint** already
used throughout this investigation —
`CARRY_ROLEINVERTED_BASE_CKPT`
(`humanoid_bimanual_reach/2026-07-13_11-34-38_bimanual-reach-v2-valid/model_3999.pt`)
— since it already embodies both good walking (lower agent's target
behavior) and good precise reaching (upper agent's target behavior),
validated repeatedly as the frozen base throughout the residual/
role-inversion work. Reuse the existing `DemonstrationPolicy` class
(`rl/demo_policy.py`, already used as `role_inverted_actor.py`'s
`demo_base`) as the BC teacher for a short warm-start:

- **Lower actor**: short BC warm start against `DemonstrationPolicy`'s
  own `LEG_WAIST_SLICE` action output.
- **Upper actor**: short BC warm start against `DemonstrationPolicy`'s
  own `ARM_SLICE` action output.

Direct layer-copy (rather than BC warm-start) only applies if the new
agents' hidden-layer architecture is deliberately matched to the
checkpoint's own — do not assume this; BC warm-start is the default,
safer path. **Neither actor is frozen after warm-start** — both need an
adaptation pathway from the start. Use a smaller initial learning rate or
a KL-to-warm-start constraint if behavior preservation during the
zero/low-force phase needs protecting, but this is a training-schedule
knob, not a frozen/trainable architectural choice.

Staged schedule:
1. Warm-start both actors at zero force (BC).
2. Jointly fine-tune (independent PPO, synchronized rollout) at zero/very
   low force until task metrics recover to near warm-start quality.
3. Introduce the torque-aware force curriculum (§10).
4. Gradually relax any behavior-preservation constraint from step 2.

## 9. Synchronized rollout / update procedure

The critical property: **no agent updates mid-rollout while the other
continues collecting under its old policy.** Both collect the identical
rollout, observe the same resulting states, and update only after both
have finished.

```python
for step in range(num_steps_per_env):
    lower_action = lower_ppo.act(shared_obs)   # a_L, shape (N, 15)
    upper_action = upper_ppo.act(shared_obs)   # a_U, shape (N, 14)
    full_action = compose(lower_action, upper_action)  # (N, 29), exact slice ordering verified (§10 gate)

    obs, _, dones, extras = env.step(full_action)
    shared_obs = obs  # both agents read the same next observation

    term_rewards = env.unwrapped.reward_manager.get_step_reward_terms()  # see below, not _step_reward directly
    lower_reward = reward_partition.lower(term_rewards)
    upper_reward = reward_partition.upper(term_rewards)

    lower_ppo.process_env_step(obs, lower_reward, dones, extras)
    upper_ppo.process_env_step(obs, upper_reward, dones, extras)

lower_ppo.compute_returns(shared_obs)
upper_ppo.compute_returns(shared_obs)
lower_ppo.update()
upper_ppo.update()
```

Required properties, each independently hard-gated before any training
(§10): same rollout horizon; same transitions; same done masks; different
rewards/critics; no mid-rollout update; no gradient path between agents
(re-verifies Phase 0's synthetic gate under the ACTUAL coordinator, not
just the standalone two-runner test).

### RewardManager access — don't leave the final system on a private attribute

Phase 0 found `_step_reward` (private, single-underscore) as a usable
per-term breakdown. For the first hard-gated prototype, reading it
directly is acceptable — but add a small public method to mjlab's
`RewardManager` before this becomes the standing mechanism:

```python
def get_step_reward_terms(self) -> dict[str, torch.Tensor]:
    return {name: self._step_reward[:, i] for i, name in enumerate(self.active_terms)}
```

This avoids the dual-agent runner silently breaking if `RewardManager`'s
internals change later — same discipline this project already applies
to every other cross-module dependency.

## 10. Torque-limit-aware force curriculum

Adopt FALCON's mechanism directly rather than an arbitrary fixed force
range:

```
τ_ext = J(q)^T F_ext
|τ_nominal + τ_ext| ≤ α * τ_max      (α starts with meaningful safety margin)
```

Compute the end-effector Jacobian at each hand at the current pose,
combine with joint torque limits and current gravity-compensation
torque, to bound the admissible force per Cartesian axis before
sampling — not after, so the curriculum can never present a physically
infeasible interaction and then misread the resulting failure as
insufficient learning (a real, distinct failure mode from what's been
diagnosed so far).

Sampling: direction via Dirichlet across x/y/z, magnitude uniform within
the torque-feasible bound per axis, scaled by the existing fall-gated
curriculum's global scale factor (reuse that gating mechanism —
already validated, battle-tested — only the *bound computation* changes,
not the advance/retreat logic itself, except for the multi-metric gate
below).

Rollout order for the first version (progressively harder), matching
the existing disturbance model's structure where possible:
1. Fixed contact at the hands (current default).
2. Slowly varying persistent forces.
3. Random onset time.
4. Independent left/right forces (already exists — asymmetric per-hand
   magnitude, verified in `force_field.py`'s `_resample_command`).
5. Force reversal — only after basic performance works.
6. Broader directions / contact modes — later, not first version.
Confirm which of 1-4 the existing `HandForceFieldCommand` already
implements before assuming a gap (some, like independent L/R magnitude,
are already present) — do not re-implement what already exists.

## 11. Multi-metric advancement gate — the direct fix for the Case-4 finding

**Do not gate on fall rate alone — the 0.225 consolidation run is
direct, causal evidence this produces exactly the wrong behavior**
(policy learns to survive by sacrificing the task). Extend
`HandForceFieldCommand`'s existing gate (which already has an unused
`curriculum_retreat_vel_xy_error`/`curriculum_advance_vel_xy_error`
mechanism from the earlier floor-probe ablation work — currently
disabled via 0.0 defaults) to a genuine composite:

```
S = 1[fall_rate < ε_f  ∧  E_hand < ε_h  ∧  E_v < ε_v]
```

Implementation: track separate EMAs for fall rate, hand error, and
velocity error (the velocity-error EMA mechanism already exists; hand-
error EMA needs the same treatment added, following the identical
pattern). **Advance only when all three pass their respective
thresholds. Retreat if any one crosses its own (looser) safety
threshold.** This directly targets the failure mode just measured, not a
new, unrelated design choice.

## 12. Logging requirements

Per iteration, both agents:
- Total reward and every individual term (lower and upper, separately).
- Value loss, KL, entropy/action-std (both agents — reuse the
  already-implemented KL/residual-style logging pattern from
  `force_estimator_ppo.py`, generalized to two agents instead of one).
- Gradient norms (lower and upper, separately — a new check, not
  currently logged anywhere in this codebase).
Task/environment metrics (shared): hand error, velocity error, fall
rate, force curriculum scale, force magnitude/direction, action
saturation rate by group (reuse the just-added `residual_sat_rate_arm`/
`residual_sat_rate_leg_waist` pattern, generalized from "residual vs.
base" saturation to "each agent's own composed-action saturation"),
joint-torque saturation (new).

---

## Stop conditions before any training (hard gates, in order)

1. Lower-agent gradients never touch upper parameters, and vice versa —
   re-verify Phase 0's synthetic gate (`dualagent_phase0_gate.py`) under
   the actual coordinator loop (§9), not just the standalone two-runner
   version already passed.
2. Composed action ordering is exact — `full_action[..., LEG_WAIST_SLICE]
   == lower_action`, `full_action[..., ARM_SLICE] == upper_action`,
   verified index-by-index, not assumed from slice arithmetic alone.
3. Reward terms are partitioned correctly — spot-check that
   `get_step_reward_terms()`'s per-term values sum back to the original
   combined `reward_manager.compute()` output (a direct numerical
   consistency check, not just "the term names look right").
4. Both storages receive identical done masks and transition counts.
5. Privileged critic observations cannot enter either actor's input —
   direct tensor-identity/shape check on the actor's `obs_groups`
   resolution, not just a naming-convention assumption.
6. Curriculum cannot advance when hand or velocity error fails its
   threshold, even if fall rate alone looks fine — a direct synthetic
   test of the new composite gate (§11), same spirit as the original
   fall-rate gate's own hard gates.
7. Zero-force initialized (post-BC-warm-start) behavior is close to the
   source Stage-1 checkpoint's own behavior — a quick offline check, not
   assumed from the BC loss curve alone.
8. Force/torque limits are respected by the curriculum sampler — verify
   directly against a few sampled poses, not just trust the derivation.

Only then:
1. Zero-force smoke test.
2. Low fixed-force smoke test.
3. Short curriculum test.
4. Full validation run — with the segment-level, fixed-difficulty
   analysis applied **from the start**, not as a correction after the
   fact (the discipline that caught the whole-body-residual run's false
   "recovering" read).
