# Results

Everything below is from simulation on a Unitree G1 (29 actuated DoF, floating base) in mjlab / MuJoCo-Warp,
trained on a single RTX 4090.

## A note on provenance, before any numbers

This project's evaluation JSONs and training logs live in gitignored `logs/` directories on the workstation the
training ran on and are **not in this repository**. The numbers on this page are transcribed from dated
experiment records, and are not recomputed when `docs/figures/make_figures.py` runs. Treat them as a faithful
report of measurements taken, not as artifacts you can re-derive from this checkout alone. (The companion
[G1-Balance-Push](https://github.com/ShrishChou/G1-Balance-Push) repository *does* ship its raw eval JSONs, and
its figures are generated from them.)

Two things follow from how this project was run, and they matter for reading everything else:

**Pre-2026-07-26 force numbers are historical.** The palm force application point was corrected from the wrist
body centre of mass to the `hand_grasp` site — a moment arm change from **0.0 to 0.0466 m**, which at 25 N is a
1.17 N·m wrist moment that simply did not exist in earlier experiments. Numbers measured across that boundary
are not comparable. This is scoped to Architecture B; Stage 1 and Stage 2 kept the old behaviour so their own
historical numbers stay internally reproducible, which also means Stage 1/2 and ArchB are not cross-comparable.

**Load-bearing claims were independently re-derived before being recorded.** Self-review shares the author's
blind spots. Over one working period this project produced four confidently-wrong-but-plausible numbers that
were only caught by independent re-derivation, so that became the standing rule for any result that was
decision-changing, surprising, or contradicted a prior baseline. Two of the corrections below came from that
process, not from self-review.

## The two committed checkpoints

`assets/dual_agent_checkpoints/` holds the only trained weights in this repository, and their status needs
stating plainly:

- **`zeroforce_locked_v1.pt`** — the locked zero-force dual-agent reference.
- **`model_3200_locked_reference.pt`** (+ its `.json` metadata) — a locked Stage-1 reference that **predates
  the 810-dim observation contract**. `load_partial_lower_actor` assumes the new actor observation is a strict
  prefix-superset of the checkpoint's, which is false at 810 dims with a changed layout, so the loader raises
  loudly rather than loading wrong. Warm-starting from it is no longer available without an explicit remap.
  It is kept because it is the reference every pre-2026-07-26 measurement descends from, not because it is a
  drop-in starting point.

---

## 1. The learned force estimator

The robot has no hand force sensing, so the estimator has to infer the applied wrench from the same
proprioceptive signals available on hardware. Evaluated offline on logged rollouts; the live PPO pipeline was
untouched during these comparisons.

| variant | magnitude R² ↑ | cross-talk leak ratio ↓ | L/R correlation ↑ |
|---|---|---|---|
| single combined 6-vector head | 0.27 / 0.26 (L/R) | 0.15 | — |
| two heads, **shared** trunk | 0.74 / 0.76 | 0.99 / 0.96 | — |
| two heads, **separate** trunks | **0.94** | **0.054 / 0.052** | **0.813** |

**What the split fixed.** A single 6-number regression loss learns magnitude badly. A direction head (cosine
loss, masked where true magnitude < 0.1 N) plus a magnitude head (log1p + Huber) roughly tripled magnitude R².

**What sharing a trunk broke.** With a shared trunk the leak ratio went to ~0.97 — near-total left/right
leakage. Diff-mode R² on the reconstructed vector collapsed (carry 0.18 → −2.88), because the direction head
never learned: validation loss sat flat near chance for the entire run.

**Diagnosing it.** Two plausible causes were ruled out first. Loss-scale imbalance: the direction loss was
actually the *larger* term, not a starved one. Degenerate masking: a corrected per-row gradient check confirmed
masking contributed exactly 0.0 for masked samples — the first check's apparent leak was the *other* hand's
legitimate gradient flowing through the same shared layer. The decisive isolation test was training direction
alone with no magnitude competing: training loss fell cleanly 1.12 → 0.32 while validation loss rose. The
direction head was overfitting, not broken.

**The fix, and its honest limit.** Separate trunks (own `Linear` stack per head, zero shared parameters,
regularization applied only to the direction trunk) produced the best leak ratio *and* the best magnitude R² of
any variant tested, including the plain single-head baseline. Coupled-regime diff-mode R² (−0.51 carry /
−1.39 push) still trailed the baseline's numbers at first look. An oracle-direction check — the separate-trunk
model's own magnitude combined with **ground-truth** direction — resolved that: common-mode jumps to 0.97–0.98
and carry diff-mode flips to 0.685, beating the baseline. So the remaining gap is downstream of the direction
head's own still-modest accuracy (~0.45 average cosine similarity), not an architecture flaw.

**Unconfirmed residual.** Push diff-mode stays negative even under oracle direction (−0.46, though 3× smaller
in magnitude). Plausibly an R² pathology on a near-constant target — push's true L/R differential may be small
and noisy — but this was not verified and was not chased further.

**Caveat.** A later DAgger-integration pass found this ranking had been measured against a **stale validation
set** and needs re-validation. It is a real, load-bearing result; it is not a settled final ranking.

---

## 2. Force curriculum

Stage 2′ (force-reactive, hand disturbances) ran to `curriculum_scale = 1.0` (settled 0.90) with stable
numerics throughout. Checkpoint `force-reactive-v7-resume/model_23949.pt`.

The result worth reporting: as the curriculum advanced, applied **force magnitude grew ≈6.6×** while the
estimator's **RMS error grew only ≈1.9×**. Relative estimator accuracy *improves* with task difficulty.

Stage 1′ (torso/pelvis disturbance-recovery DR) passes cleanly once a velocity-curriculum confound is
controlled for: full-intensity torso disturbance costs **9–15%** velocity-tracking degradation, against a
confounded initial read of 43–59%. Hand tracking is unaffected and falls are ~0%.

A `floor-probe-v2` confirmatory retest held for the full 8000 iterations. The original floor probe's apparent
"base-gait collapse under sustained load" was the same velocity-curriculum confound, not a capability gap —
so the planned H=8/32 observation-history escalation was **not** warranted.

---

## 3. Instrumentation: the audit that paused the project

Policy ranking, PPO tuning, reward tuning and architecture comparison were all suspended after an audit found
three problems with the measurement chain rather than with any policy:

1. The primary Architecture-B eval harness averaged metrics over **post-fall and post-reset timesteps**.
2. Palm force was applied at the wrist centre of mass with a **zero moment arm**.
3. **No measured-force readback existed anywhere** — nothing verified that the force requested was the force
   delivered.

Every "which policy is better" number produced before this was being read off uncalibrated instruments. A
probe suite A–H was built to validate input → physical action → observed output → metric.

| probe | result |
|---|---|
| A — IK solver behaviour | **FAIL → fixed.** Solver was diverging (see §4) |
| B — encoder bias | PASS. An uncompensated bias ≤ 0.0150 rad binds 100% of steps and dominates the 5.1 mm steady-state command error. **Deliberately left in** — real encoders have offsets |
| C — arm settling vs observation history | **FAIL → contract changed.** 0 of 14 arm joints settle within the 5-step actor history (mean 30.8 steps / 0.62 s, worst 125.75 / 2.52 s) |
| D — lower-action command path | PASS, bit-exact and sign-correct 15/15. But `waist_yaw` physically leaks **0.0658 rad (42% of its own motion)** into arm posture |
| E — force delivery | PASS 12/12, delivery error 0.00000. Torque validation still outstanding |
| F | PASS |
| G — observation sweep | Partial: strided terms swept, `history_length=1` terms not |
| H — reward/evaluator agreement | **NOT RUN.** The one wholly unrun probe |

Probe C forced an observation-contract change: **875 → 584 dims** (removing proven-redundant terms) **→ 810**
(adding strided history `[t, t−1, t−2, t−4, t−8, t−16, t−32]` on the 9 transient-critical terms). Critic 185.
Running probe C *before* the retrain saved a wasted 3-seed run. A consequence: checkpoint transfer from
`model_3200` is dead, because the loader assumes the new actor observation is a strict prefix-superset of the
checkpoint's, which is false at 810 dims with a changed layout. It raises loudly rather than loading wrong.

**Probe E deserves a specific note.** The first force readback used `robot.data.xfrc_applied`, which does not
exist, hit an `except AttributeError: measured = requested`, and reported `delivery_err = 0.0` across all 12
conditions — a perfect-looking PASS produced by a fallback in a measurement path. It was caught only because
`readback_available: false` was also logged. A measurement path must fail loudly; it must never substitute the
request for the measurement.

---

## 4. The IK solver was diverging, not converging

Measured at target (0.45, 0.05, −0.10) m:

| iteration budget | residual |
|---|---|
| 7 | 0.101 m |
| 12 (shipped) | 0.139 m |
| 16 | 0.216 m |

The residual bottoms out at iteration 7 and then gets monotonically worse — **raising the budget made the
solver worse**, because returning the last iterate is not the same as returning the best one. Per-env
best-iterate tracking cut the nominal residual **0.1406 → 0.1020 m (−27%)** and made it safe to raise the
budget from 12 to 24.

A related discipline note: a 0.145 m residual at another target was first explained as "probably workspace
saturation." That was **retracted** — `e_solver` alone was 0.139–0.140 m at that exact target, so essentially
the whole residual was solver divergence, upstream of the servo and the policy. A residual is unattributed
until it has been decomposed into measured terms.

---

## 5. What retraining actually bought

| configuration | hand error | fall rate |
|---|---|---|
| baseline (posture weight 0.3) | 0.1877 m | not measured under the corrected pipeline |
| corrected upper only (pw 0.03, **old** lower policy) | 0.0948 m | 0.2266 |
| corrected upper + retrained lower policy | 0.0971 m | **0.0026** |

The improvement was originally attributed to retraining the lower-body policy. Independent verifiers overturned
that: the corrected **upper** controller produces essentially all of the hand-error reduction, and retraining
buys **balance only**.

A second correction from the same review: a reported "arm saturation → 0.0" was the **action-clip rate**, not
actuator saturation. True actuator saturation is roughly unchanged, 0.0380 → 0.0405.

**Why precision IK alone is not the answer.** Dropping posture weight 0.3 → 0.03 halves nominal hand error
(0.1877 → 0.0888 m) but destabilises the frozen lower policy. The cause is **arm-mass relocation**, not
actuator limits — torque sits at 3.7–4.3% of limit with saturation exactly 0.0, while dCOM/dHand = 0.265 and
corr(dHand, residual) = +0.9985. Posture-shape probes cut the COM shift only 9–14% while costing real
precision. There is no IK-side fix; a rendered visual check confirms it (at pw 0.03 the hands coincide with the
target but the legs go to 36% double support with a foot lifted 36 cm — the robot is not standing).

**Stability across seeds is the open problem.** Hand error is nearly seed-invariant (0.6% CV); stability is
not. Across 3 seeds, `fixed_symmetric` fall rates were 0.0039 / 0.0000 / **0.0312** (σ 0.0139 > mean). Gate
passage is **non-monotone** — seed 1 has a whole-body destabilization window at model_1000–2000 peaking at a
**26.6%** fall rate, then recovers to a clean final checkpoint. A final-checkpoint-only read conceals this
entirely. Only 1 of 3 seeds is clean throughout. This route is **parked**: the missing evidence is a mechanism
for the mid-training destabilization, not a 4th seed.

---

## 6. Reward budget and the zero-command gait

Under a **zero** velocity command the policy stands quietly for ~4.5 s and then spontaneously breaks into a
bouncing gait: base height 0.765 → 0.742 m, |lower action| 0.30 → ringing 0.2–1.0, hand error 0.03 → 0.08–0.13 m.

| reward group | share of total |
|---|---|
| locomotion tracking (of which `foot_gait` alone: 12.2%) | 67.5% |
| hand tracking | 10.7% |
| uprightness | 3.0% |

`foot_gait` alone outweighs every uprightness term combined by **4.1×**. This is the most likely single
contributor to the residual 9.6 cm hand error. One caveat before treating it as a pure reward-weighting bug:
`pin_velocity` sets `is_standing_env[:] = False`, so the condition may be testing "walk at 0 m/s" rather than
"stand still."

---

## 7. Known measurement traps in this environment

Recorded because each one cost real time and each one produced a plausible wrong answer first.

- **`ObservationManager.compute()` returns a cached buffer** unless called with `update_history=True`. A test
  that perturbs state and calls it twice in one control step reads the same stale tensor both times and
  measures exactly 0.0 — indistinguishable from "no dependence." This silently killed two leakage tests
  *including their positive controls*; only the dead control exposed it. Call term functions directly, and
  always include a positive control that must fire.
- **A wrapper that re-draws noise per call fakes leaks of exactly 2× the noise bound.** Two independent draws
  differ by up to 2× the bound even with zero state dependence. Unwrap to the base function before probing.
- **In-training `fall_rate_ema` is not a validity signal** — it reads 0.95–1.0 for known-good checkpoints in
  the harsh `play=False` env. Use fresh-process eval.
- **The eval harness is nondeterministic on `condition_D`** at ~0.0234 fall-rate points (6/256 envs), measured
  on an md5-identical policy at a fixed seed. That is 1.2× the 0.02 gate threshold, so per-seed `first_pass`
  iteration is not a reliable statistic. The other three conditions are bit-identical across processes.
- **`model_init.pt` is saved pre-gradient-update**, so it is md5-identical across training seeds warm-started
  from the same checkpoint. Its eval rows are repeat measurements of one policy — a free noise floor, never
  independent seed replicates.
- **Matched-rollout comparison across env slices is not achievable here.** Even with qpos/qvel/all manager
  tensors mirrored and observations bit-identical at step 0, qpos diverges at step 0 with zero force in both
  halves, from per-step per-env stochasticity in interval events and force-application-point randomization.
- **Cross-checkpoint correlation cannot find an asymmetry driver** — every candidate drifts monotonically with
  iteration, so all mutually correlate (r up to 0.94, meaning nothing). Use decomposition or intervention.

## 8. Closed as negative results

- **"Persistent signed roll bias"** — refuted. The sign flips between seeds (−0.836 vs +0.690 on condition_D)
  *and* within one seed across checkpoints (+0.884 … −0.836), at ~30× replicate noise, with every value inside
  the ±2.0° gate.
- **Right-hand drift under frozen-neutral targets** — real but unexplained. The R−L gap grows 0.0037 → 0.0259
  (seed 0) / 0.0285 (seed 1), and *reverses* to −0.040 on `independent_lr_hand`. Condition-specific; mechanism
  unknown; open.
