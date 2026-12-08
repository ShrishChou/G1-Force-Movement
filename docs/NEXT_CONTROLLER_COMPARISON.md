# Next experiment: 2 × 2 controller comparison under a frozen policy

Status: **run 2026-12-08 — results in `docs/EXPERIMENT_LOG.md` §4.** Deviation from this plan, from pre-check 1:
feedforward covers the whole chain (waist + arms); arm-only feedforward is kept as one check cell.

## Question

The goal has two measurable parts: **hands stay at the commanded position under load** and **the body stays
upright while executing the commanded motion**. Part C points to different mechanisms for each:

- hand error: uncompensated arm sag (H2, 75–82 % of load-induced error), and the arm actions are already at
  their bound at 0 N (addendum), so the policy cannot correct it;
- falls: balance (H7, H8), latency (H3), little load exposure in training (§1.1); arm torque is not binding.

Change exactly two things underneath one frozen policy and score both objectives on the same trials:

| | damping nominal | damping retuned |
|---|---|---|
| **feedforward off** | C00 (baseline) | C01 |
| **feedforward on** | C10 | C11 |

Stiffness K is held at its trained value throughout so the damping effect is identifiable. No retraining.

## Factors

**Load feedforward (FF).** Each policy step, per arm: τ_ff = −J_palm(q)ᵀ · (m_hand · g), the torque that holds
the attached payload at the current posture. It is added to the position targets as Δq_ff = τ_ff / K
**after** the action clip (the policy's range is already used up; FF needs up to 1.1–2.4× that range at
4 kg, `analysis/results/ff_feasibility.txt`), then clipped to joint limits. FF turns on at the attach step and
off at the release step: it uses the **known** load in this experiment. Only the payload is compensated, not
the arm's own weight.
Follow-up in the same harness: replace the known load with the deployable estimate (Part A static observer:
least squares on g(q) − K(q_t − q) + D·q̇ with q_t including Δq_ff, encoder bias ±0.015 rad, 5 % torque noise,
1 Hz low-pass so it does not feed the 1.5 Hz arm mode back). Run it only in the cells where known-load FF helped.

**Arm damping.** Actuator kd raised to ζ = 1 at the 1 kg/hand hold posture (Part A modal analysis), K unchanged:
shoulder pitch / roll / yaw 0.907 → 4.0 / 2.8 / 2.7, elbow 0.907 → 2.55, wrist pitch / yaw 1.068 → 1.48 / 1.12,
wrist roll unchanged. Training uses `implicitfast`, so actuator damping is integrated implicitly and this is
stable at 5 ms. On the G1 this is the low-level kd, so it is deployable.

## Trials

- **Payload:** rigid mass at each palm site (H6 mechanism), 50/50. **0 kg (unloaded control), 2 kg, 4 kg**
  total. 2 kg leaves balance room to see a hand-control effect (baseline falls ≈ 0 % with the field, to be
  confirmed with mass); 4 kg exposes the tradeoff (baseline 71 % falls with mass, H6).
- **Timeline (every variant, including 0 kg):** 0–3 s settle → attach at 3 s → hold to 13 s → release at
  13 s → 5 s after. At 0 kg attach/release are no-ops, which makes the unloaded control the reference for
  damping costs on unloaded tracking and stepping.
- **Motion:** standing (zero command) and walking v_x = 0.3 m/s.
- **Latency:** every cell at 0 and 20 ms action delay.
- **Policies:** the frozen final checkpoint (25k) of each of the 3 seeds is primary. Because of H9, the same
  grid is also run on the 4 preceding saved checkpoints (23k–24.5k), and the spread across those 5 is reported
  next to every effect. 15 policies.
- **Envs:** 256 per cell, scenario seed fixed, deterministic policy.

Grid per policy: 4 controllers × 3 loads × 2 motions × 2 delays = 48 cells, ≈ 20 GPU-min. All 15 policies
≈ 5 GPU-h, about 1 h wall on 6 GPUs.

## Measurements

Task frame = the commanded hand frame (pelvis frame, where the command lives). **Failed trials stay in the
denominator** of every rate. Hand and torque metrics are computed on pre-fall samples and always reported next
to the survival rate of the same cell.

| question | decisive measurement | definition |
|---|---|---|
| **Does FF correct the identified mechanism?** | steady-state load-induced sag | mean hand position during hold (8–13 s) minus the same controller's 0 kg value, in the task frame (vector and vertical) |
| | total hand error | ‖hand − command‖, task frame, hold window |
| | actual wrist and arm torque | `actuator_force`: mean \|τ\| / limit per joint, fraction of steps at the effort limit (wrist pitch is the Part A limit) |
| | attribution | H2 split at hold (sag / waist / policy target); fraction of steps with arm actions at the bound |
| **Does damping address the oscillation?** | onset / release peak displacement | max ‖e(t) − e_before‖ within 1 s after attach / release |
| | settling time | time after attach / release until the hand error stays within ±1 cm of its next steady value for 0.5 s |
| | oscillation near the shoulder mode | band-limited RMS (1.0–2.5 Hz) of shoulder pitch and elbow angles during hold |
| | robustness | all of the above, and falls, scored separately at 0 and 20 ms delay |
| **Does better arm control help the whole robot?** | falls | fraction of trials that terminate, over all trials |
| | stepping at zero command | foot-contact switches/s during hold, standing trials (H1) |
| | achieved walking speed | heading-frame distance travelled ÷ trial duration, fallen trials counted with the distance reached before the fall |
| | torso response | peak torso pitch and base-height excursion within 1 s of attach / release |

Statistics: for each policy, paired differences against C00 in the same cell. Report the FF main effect,
the damping main effect and their interaction, with a 95 % bootstrap CI over the 15 policies, resampling
seeds first.

## Pre-checks (before any policy run)

1. **Plain-MuJoCo arm** (Part A model): retuned kd gives ζ ≈ 1 step responses at 0 / 1 / 2 kg per hand;
   FF with the known load cancels static sag to < 5 mm in the arm alone.
2. **Mid-episode attach/release**: writing `body_mass` / `body_ipos` + `set_const` at one step reproduces the
   hand trajectory of the equivalent palm-site force field (onset) to within 1 cm.
3. **FF delivered below the clip**: logged processed target = clipped policy target + Δq_ff, every step.
4. **Regression**: C00 with the force field reproduces the frozen H7 numbers within the 0.01 noise floor.

## Decisions (fixed before running)

| result | reading | next step |
|---|---|---|
| FF cuts sag at 2 kg **and** destabilizes at 4 kg (more falls, lower achieved speed, larger torso response) | a compelling RL problem has been isolated: a load-compensating upper body produces reactions the current lower body cannot absorb | train the lower body to anticipate the reaction to a load-compensating upper body (FF in the loop during training) |
| FF improves **both** precision and balance | the sag was costing stability too | adopt FF as the new baseline; test transfer to unfamiliar loads (masses, COM offsets) and swap in the estimated load |
| even known-load FF **barely changes** sag | the torque is not reaching the hand | inspect torque delivery (actuator_force vs K(q_t − q)), actuator clipping (effort limits), target feasibility (joint limits) before retraining |
| damping cuts onset/release peaks and settling ≥ 30 % with falls not worse, especially at 20 ms | the 1.5 Hz oscillation is partly physical | adopt the retuned kd as the plant for retraining |
| damping does not help or adds falls | the oscillation is learned | smoothness / action history / latency DR in retraining |

Every outcome advances the project; none of them requires guessing which retraining to do.

## Out of scope for this experiment

Arm stiffness, wrist strength, arm self-weight compensation and a larger action scale (all candidates, but
they change more than one thing); reward changes; retraining. The policy has never seen FF or retuned kd,
so a mechanism that only helps after retraining shows up here as "no gain". That is acceptable, and the
decision table routes it.

## Afterwards (brief)

- **Retrain** against progressively heavier physical palm payloads, with downward carry load and lateral /
  random-direction disturbances as **separate** difficulty axes (§1.1). Include the 20 ms delay in
  evaluation from day one. The task-shaped seed-0 rerun (`eval/curriculum_diag.py` patch, ≈ 1.7 h) checks
  whether the v7 curriculum climbs again; treat it as a curriculum check, not as evidence about carrying.
- **Checkpoint rule (H9)**: select per seed on validation routes and loads using a smoothed checkpoint
  curve, then evaluate once on held-out conditions across seeds and report the variability of the
  neighbouring checkpoints next to the selected result.

## Implementation checklist

- `eval/baseline_eval.py`: `Cond` fields `ff` (off / known / estimated), `kd_table` (nominal / retuned),
  `attach_t`, `release_t`, `payload_kg`; per-step hand-error, torque and torso traces for the onset/release
  metrics; achieved-speed metric that includes fallen trials.
- Mid-episode payload events: `set_payload` at the attach/release steps (already exists for whole-episode
  payloads).
- FF hook: wrap the `joint_pos` action term so Δq_ff is added after `process_actions`. The policy's
  `last_action` observation stays the clipped policy action.
- Damping: `expand_model_fields(("actuator_biasprm",))`, write −kd into `biasprm[:, arm_actuators, 2]`.
- Pre-checks 1–4 as scripts under `analysis/` and `eval/`.
