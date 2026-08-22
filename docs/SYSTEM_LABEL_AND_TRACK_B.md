# System Label and Track B: Frozen Checkpoints

Status: Track B deliverable (freeze + document), written 2026-07-23 after
the native-FALCON evaluation (Track A, summarized in PLAN_LOG.md and not
re-derived here). Referenced from PLAN.md; full checkpoint-selection
narrative in PLAN_LOG.md's 2026-07-22/23 entries.

## Required label

**This system must be called: "FALCON-inspired Cartesian force-adaptive
controller."**

**Do not refer to it as an exact FALCON reproduction.** Track A's native
evaluation (running the authors' own released G1 checkpoint and locomotion
baseline through their own MuJoCo sim2sim harness) confirmed the two
systems solve materially different tasks at the upper body — FALCON
optimizes 14-dim joint-angle tracking against motion-capture references;
this system optimizes independently-commanded Cartesian hand targets. They
share the dual-agent (decoupled lower/upper PPO) architectural idea, ported
deliberately and faithfully where it applies (see FALCON_PORT_ANALYSIS.md
and DUAL_AGENT_DESIGN.md), but differ in task objective, command
interface, force-application mechanism, and simulator.

## Full feature list (what this system actually is)

- **Simulator**: MJLab (MuJoCo), not IsaacGym/HumanoidVerse (FALCON's
  training simulator) and not the authors' own sim2real MuJoCo deployment
  harness (their evaluation-only environment).
- **Robot**: G1 v1.5, this project's own joint/actuator model and 3-finger
  hand geometry — not the `fakehand` rigid proxy FALCON trains against.
- **Upper-body command interface**: independently-commanded Cartesian hand
  targets (left/right), torso-relative, not joint-angle references.
- **Upper-body tracking objective**: Cartesian position tracking via a
  multi-point constellation reward (recalibrated to the measured natural
  wrist tilt), not joint-angle tracking.
- **Lower-body command interface**: commanded `vx`/`vy`/`yaw`, same
  general idea as FALCON's own locomotion command.
- **Force mechanism**: torque-aware hand force field with a custom
  force estimator (MLP, trained to infer applied force from
  proprioception since this hardware has no hand force sensors), not
  FALCON's own force-application/estimation code.
- **Warm start**: BC warm-start for both actors from an existing
  demonstration policy (`current_step_stage1_slice`, history-stacking-
  aware), not part of FALCON's own published training recipe.
- **Architecture**: dual, independently-parameterized PPO agents (lower:
  R^15 legs+waist, upper: R^14 arms), synchronized rollout, composed
  action — a deliberate, hard-gated port of FALCON's own decoupled
  actor-critic idea (`MultiAgentOnPolicyRunner`), not a novel design.
- **Curriculum**: custom deterministic multi-metric advancement gate
  (fall rate AND hand-tracking error AND velocity error must all pass to
  advance; any one failing triggers retreat), a genuine departure from
  FALCON's own simpler single-metric episode-length gate — built
  specifically to catch the Case-4 objective-conflict failure mode this
  project's own single-agent lineage first surfaced.
- **Behavior-preservation anchor**: optional lower-only anchor loss
  against a frozen reference actor (`model_3200_locked_reference.pt`) —
  not part of FALCON's own method; a project-specific intervention to
  contain the stability/precision trade-off found in this project's own
  diagnostics (see PLAN_LOG.md, 2026-07-22 "lower-agent behavior
  diagnostic" entries).

## Frozen checkpoints (Track B)

All four checkpoints below are locked (`chmod 444`) under
`assets/dual_agent_checkpoints/`, each with a companion `.json` recording
its exact source run, intervention, and known evaluation results. None are
DVC-tracked yet (each 16.8MB, over the 300KB threshold; left for explicit
confirmation, per this project's large-binary policy).

| Checkpoint | File | Role |
|---|---|---|
| Reference | `model_3200_locked_reference.pt` | Frozen behavior reference (Stage-4 composite-best); resume point for all three branches below |
| Branch B (anchor) | `B_anchor_final_locked.pt` | Lower-only behavior-preservation anchor vs. the reference's own lower actor |
| Branch C (vx-reward) | `C_vxreward_final_locked.pt` | `track_linear_velocity` reward weight increase, no anchor |
| Combined B+C | `Combined_BC_final_locked.pt` | **Composite-selected best checkpoint** (2026-07-23 Step 6 decision) — both interventions together |

**Composite selection is condition-dependent, not a single "best"
checkpoint claim.** Combined B+C has the best vx tracking of every
checkpoint evaluated across the whole investigation and preserves real
phase-differentiated force-reactive lower-action structure, but has the
*worst* fall rate of the four under randomized-onset force — worse than
Branch C alone, the checkpoint it was meant to improve on. See
`Combined_BC_final_locked.json`'s `known_open_issue_do_not_resume_without_
reading` field before using this checkpoint for anything beyond
evaluation — a moving-curriculum resume from it previously collapsed due
to a since-fixed gate-dwell bug plus an unresolved yaw-threshold
miscalibration specific to this checkpoint.

## Deterministic-evaluation settings (for reproducing any comparison above)

256 envs, `torch.manual_seed(12345)`, deterministic actions, 900-step
continuous rollout with 150-step burn-in — this project's standing
diagnostic protocol, used for every composite-selection number in the
table above and cited throughout PLAN_LOG.md's 2026-07-22/23 entries.
