# FALCON reference-implementation analysis and porting plan

Status: research complete (paper + actual GitHub source), synthesis below.
Not yet implemented — this is the design-doc-style checkpoint before any
further changes, matching this project's own convention for major
architecture decisions (DUAL_AGENT_DESIGN.md before Phase 2, etc.).

Sources: paper (arXiv 2505.06776, PDF fetched and read in full), actual
code (`github.com/LeCAR-Lab/FALCON`, built on HumanoidVerse/ASAP,
IsaacGym-based). Both read directly, not summarized from memory.

## What we already got right (confirmed, not guessed)

1. **Synchronized rollout architecture is exactly right.** FALCON's
   `_rollout_step`: both agents act on the SAME shared obs each step,
   actions concatenated into one command, ONE `env.step()`, both agents'
   transitions processed from the same dones/infos, returns/advantages
   computed per-agent only after the full rollout completes. This is
   byte-for-byte the same structure as `MultiAgentOnPolicyRunner.learn()`.
2. **H=5 actor history, H=1 critic history** — exact match
   (`obs.history_length: {actor_obs: 5, critic_obs: 1}`).
3. **Shared actor observation for both agents, asymmetric privileged
   critic** (base_lin_vel + ground-truth EE force, critic-only) — exact
   match in spirit (their critic also adds `base_orientation`, which we
   could add too, minor).
4. **Torque-limit-aware curriculum core math**: their Eq. 4
   (`f_i^max = min_j (τ_j^lim - τ_j^g)/|J_ji|`) is exactly
   `torque_feasible_force_bound`'s per-joint-min-of-headroom/Jacobian
   logic. Independently derived, confirmed identical.
5. **Declarative reward-group split** (`reward_groups.lower_body` /
   `upper_body` name lists) — exact same pattern as our
   `LOWER_REWARD_TERMS`/`UPPER_REWARD_TERMS`.
6. **Implicit-only force adaptation as the primary/default variant**
   (no explicit force estimator fed to the RL policy) — matches our
   Variant A default; their own ablation (`A.3 Lower-RL-Upper-IK with
   Force Estimator`) found the same limitation we'd flagged: an explicit
   estimator's compensation term breaks down when the contact point
   shifts (changes the effective Jacobian), consistent with why they
   (and we) prefer implicit adaptation as the default.

## Key differences found, and what to do about each

### 1. Termination is NOT fed to the upper-body agent at all

`reward_groups.upper_body` has **no `termination` term whatsoever** —
only `lower_body` gets it (`-250.0`). Our own design duplicated
`is_terminated` into both streams (1.0 lower / 0.5 upper) per the
original design doc's "shared safety signal" framing.

**This is very likely a more elegant, more direct fix for our own
Case-4 finding** (whole-body-residual: fall rate improving while hand
tracking silently got worse) and the low-force-smoke-test's own
zero-force regression than our composite multi-metric gate: if the
upper agent never feels a termination penalty, it has no incentive to
trade tracking for survival in the first place — the failure mode is
removed architecturally, not policed after the fact.

**Recommendation: remove `is_terminated` from `UPPER_REWARD_TERMS`
entirely** (keep it in `LOWER_REWARD_TERMS` only). This directly
contradicts the original design doc's explicit instruction to duplicate
it — flagging clearly since that instruction predates this research and
should be revisited in light of it, not silently overridden.

### 2. No cross-agent coupling reward terms in the real implementation

FALCON's reward groups have zero artificial coupling terms — no
"upper agent penalized for causing base angular velocity," no "lower
agent rewarded for hand-position coupling." Coordination comes purely
from (a) shared observation, (b) synchronized joint training dynamics,
(c) real physics coupling (arm force genuinely affects base dynamics).

**Recommendation: remove `lower_hand_coupling_left/right`,
`upper_base_angvel_coupling`, `upper_momentum_coupling`** from our
reward partition. These were speculative additions (from the original
design doc, before this research) with small weights (0.02) that likely
don't do much either way, but removing them simplifies toward the
validated source design rather than carrying unvalidated complexity.

### 3. Per-arm Jacobian scope (not full 29-joint body)

`_calculate_max_ee_forces` restricts the Jacobian to `left_arm_dof_indices`
/`right_arm_dof_indices` (7 each) — **waist and legs are excluded
entirely** from the per-EE torque-feasibility computation, and the two
arms' index sets are disjoint by construction. Our own implementation
used the FULL 29-joint Jacobian (including waist), which is EXACTLY why
we found the "both hands load the waist simultaneously" cross-coupling
bug in #86 — a bug that literally cannot arise in FALCON's own scoping,
because waist was never in the considered joint set for this mechanism
to begin with. (Their code even has the fix we independently built —
`_scale_forces`'s commented-out waist-torque scaling block — written
and then left disabled, suggesting it wasn't needed once the Jacobian
was properly scoped to arm-only.)

**Recommendation: scope `build_joint_torque_limits`/`HandJacobianComputer`
to each arm's own 7 joints only** (not all 29). This is a simplification
that matches the source exactly and would let us **remove the
`headroom_fraction=0.5` hands-split hack** (no longer needed once waist
isn't double-counted) — though the cross-AXIS split (dividing by 3, or
better, Dirichlet — see below) is still required regardless of scope,
since that's a property of a single hand's own 3D force vector, not a
hands-interaction artifact.

### 4. Dirichlet-sampled axis ratio, not a fixed 1/3 split

Confirmed exactly: `force_xyz_scale = Dirichlet([1,1,1]).sample()`,
resampled per env at each force resample, then each axis's own
independently-computed max/min is multiplied by that axis's own
Dirichlet fraction before sampling the actual force within
`[γ_i·f_i^min, γ_i·f_i^max]`. This is mathematically the same guarantee
our fixed 1/3-per-axis split provides (Σγ_i=1 ⟹ worst-case combined
torque still ≤ full headroom), but randomized rather than fixed, giving
more varied training signal (sometimes almost all force on one axis,
sometimes evenly spread) instead of always exactly 1/3 each.

**Recommendation: replace our fixed 1/3 split with a per-resample
Dirichlet(1,1,1) sample**, matching Eq. 5 exactly.

### 5. Hyperparameters that differ

| Parameter | FALCON | Ours (current) | Note |
|---|---|---|---|
| `entropy_coef` | 0.01 | 0.0 | Ours was zeroed specifically because of THIS project's own established clipped-action entropy-runaway finding (single-agent Stage-2). FALCON's own action-clipping convention may differ enough that 0.01 is safe for them but not us — **do not blindly copy this one**; if tried, must be re-validated against our own std-floor-pinning finding, not assumed safe. |
| `actor_learning_rate` / `critic_learning_rate` | 1e-4 each, **separate optimizers** | 3e-4, single combined optimizer (rsl_rl convention) | A real structural difference — FALCON never shares one Adam instance across actor+critic. Worth adopting; requires restructuring `_build_agent`'s optimizer construction (currently inherited from rsl_rl's `PPO.__init__`, which always builds one combined optimizer over `chain(actor.parameters(), critic.parameters())`). |
| `weight_decay` | 1e-2 (AdamW-style) | none | Not currently applied at all. |
| `init_noise_std` | lower=0.8, upper=0.6 | 0.5 both | Directly relevant to our std-floor-pinning finding — a HIGHER init for both (esp. lower body) gives more room before hitting a floor. |
| Network hidden dims | [512,256,128], ELU | same | Already matches. |
| `num_steps_per_env` | 24 | 24 | Matches. |
| `clip_param`/`gamma`/`lam`/`value_loss_coef`/`max_grad_norm`/`schedule`/`desired_kl` | 0.2/0.99/0.95/1.0/1.0/adaptive/0.01 | same | Already matches (inherited from the same `unitree_g1_ppo_runner_cfg()` base, apparently converged on similar values independently). |

### 6. Force application details we don't have at all

- **Force position randomization**: applied at a randomized point along
  the wrist-yaw-to-distal-segment link (`apply_force_pos_ratio_range`),
  not a fixed hand site — improves robustness to contact-point shift.
  We apply at a fixed site only.
- **Force duration**: `randomize_force_duration: [150, 250]` steps
  (3-5s @ 50Hz) per phase-cycle, with a continuously-oscillating
  triangle-wave phase (`update_apply_force_phase: True`) rather than our
  discrete ramp→hold→ramp→zero→loop cycle. Different temporal profile,
  same general idea (avoid an instant on/off step).
  the actual used config has this ON.
- **Asymmetric Z range**: `apply_force_z_range: [-50, 5]` (heavily
  biased downward, i.e. payload weight) vs symmetric X/Y `[-40,40]` —
  reflects their specific task mix (payload carrying dominant); we
  already have an equivalent via the carry/push regime split, just
  structured differently (regime-conditioned magnitude vs a fixed
  asymmetric range).
- **Per-axis zero-force probability** (`zero_force_prob: [0.25,0.25,0.25]`)
  — each axis independently has a 25% chance of being force-free that
  cycle, on top of the torque-derived sampling. We don't have this;
  worth considering as an easy addition (more zero/near-zero exposure
  without a separate curriculum stage).

### 7. Curriculum gate: simpler, single-metric (episode length)

`force_scale_curriculum` advances/retreats based on
`num_compute_average_epl` (average episode length) crossing
`force_scale_up_threshold: 210` / `down_threshold: 200` — a SINGLE
metric, not our 3-way composite (fall/hand/vel). This is simpler than
what we built for #84, and plausibly sufficient for FALCON precisely
*because* finding #1 above (no termination signal reaching the upper
agent) already removes the specific failure mode our composite gate was
built to catch. If we adopt #1, our composite gate may become
belt-and-suspenders rather than strictly necessary — **recommend
keeping our composite gate for now** (it's already built, hard-gated,
and strictly more conservative) rather than downgrading to match, but
noting the two are not equally necessary once #1 is adopted.

### 8. Task-level difference that limits how literal a "port" can be

FALCON's upper-body goal is **joint-angle tracking** against AMASS
mocap reference poses (`ref_upper_dof_pos`), with the actual action
being a **residual on top of that reference** (`residual_upper_body_action:
True`) — not Cartesian end-effector position tracking. Our task
(bimanual carry: track a Cartesian hand/grasp target, react to box
force) is a genuinely different upper-body objective. This means:
- The exact upper-body reward terms (`tracking_upper_body_dofs`,
  `penalty_ee_lin_acc/ang_acc`) don't transfer literally — we
  correctly need our own Cartesian-tracking reward
  (`track_compliant_hand_position` etc.), already built and already
  matching the *principle* (implicit compensation, no explicit
  force-tracking term).
- A wholesale reward-table replacement (their ~30 lower-body terms) is
  NOT proposed here — that reward set reflects extensive sim-to-real
  tuning specific to their own robot/gait convention, and this
  project's own locomotion reward set (inherited from `g1_base`)
  already produces working basic locomotion. Replacing it wholesale
  would be a large, risky undertaking disconnected from the actual
  problems we've found (Case-4 regression, std-floor-pinning,
  upper-agent not improving) — none of which trace to "the base
  locomotion reward set is wrong."

## Proposed priority order (not yet implemented)

1. Remove `is_terminated` from `UPPER_REWARD_TERMS` (direct architectural
   fix for the Case-4-style pattern, small change, high expected value).
2. Remove the 4 cross-agent coupling reward terms (simplification,
   matches source, low risk).
3. Rescope torque-limit Jacobian to per-arm-only (7 joints, not 29) +
   switch to Dirichlet-sampled axis ratio (removes the hands-split hack,
   matches Eq. 5 exactly, still needs its own hard-gate re-verification
   given #86's history of catching real bugs here).
4. `init_noise_std` per agent (lower=0.8, upper=0.6) instead of uniform
   0.5 — directly relevant to the std-floor-pinning finding, cheap to
   test.
5. Separate actor/critic optimizers + learning rates (1e-4 each) +
   weight decay (1e-2) — a real structural change to `_build_agent`,
   moderate effort.
6. Force position randomization along the wrist-to-distal link — new
   mechanism, moderate effort, improves realism but not urgent given
   current findings.
7. `entropy_coef` — explicitly NOT recommended to blindly copy (0.01);
   worth a controlled test only after 1-4 land, re-checking against the
   std-floor finding rather than assumed safe.

Items 1-2 are cheap, direct, and target our actual observed problems.
Items 3-5 are moderate-effort, well-motivated, and match the source
faithfully. Item 6 is a nice-to-have. Item 7 needs its own careful test,
not a blind copy.
