# Next phase plan (received 2026-12-12; start when the usage limit resets, 5 pm)

Core finding to solve: G0c at 0.5 m/s, 20 N/hand stays upright 96 % but meets speed + hand accuracy in only 4 %.
Balance is largely solved at moderate load; accurate command execution under load is not. Objective unchanged (§13).

## Priority 1 — diagnose G0c and W1 without big training runs
1. Split strict success into speed-only and hand-only (and add orientation, yaw, lateral drift to the metric;
   current `capability_sweep.py` success = upright & |v-v*| <= max(0.1 v*, 0.05) & worst-hand mean err <= 2 cm, no
   orientation).
2. Velocity command calibration: commanded vs achieved (v ~ 0.85 v_cmd everywhere) — can it physically reach v*?
3. Outer-loop velocity feedback (no retraining): v_policy = v_d + Kp e + Ki ∫e, bounded, anti-windup, blocked-motion
   handling.
4. Hand error decomposition: bias + gait-periodic + transient; relative (left-right) vs common-mode; under 0-30 N.
5. Asymmetric-load magnitude sweep: totals 10/20/30/40/50/60 N, 50/50 -> 70/30, each vs a constant-distribution
   control (current test is 60 N total = 42/18 N peak, beyond the ~20 N/hand wrist estimate). Report upright /
   still-walking separately from the strict 1 s recovery criterion.
6. Force-sensing degradations separately (eval-time on N0t/G0c, or training): white noise 3 N, bias 5 N, delay
   20/40/80 ms, combined, filtered, learned estimator. Note: noise is comparable to the typical 7 N training load.
7. Orientation command response: does the actor respond to each grip at all (G2 ~100 deg off for palms up)?
8. Check whether the actor sees base linear velocity (critic does; actor probably not) — see R2.

## Priority 2 — evaluation validity
- Palms-up objects: place the box forward of the torso; add torso / forearm collision with objects.
- Water box: fix the GPU instability (40 spheres NaN at rest); detect NaN anywhere in the system, not just robot.
- Validate partner (stretcher) following; check rolling / turning command feasibility (wheel orientation, handle
  error, lateral force, internal grasp force, turning radius).
- `capability_report.py`: max sustainable force must report "none" when even 0 N fails the 80 % bar.
- Screening has one trial per heading x force cell (phases spread): replicate before directional claims.

## Priority 3 — targeted training comparisons (matched budgets, then >= 3 seeds for the best)
| run | change |
|---|---|
| R0 | G0c continued (matched budget) |
| R1 | W1 net wrench + training-load coverage by capacity fraction: unloaded 15 %, 0-25 % 15 %, 25-50 % 25 %, 50-75 % 25 %, 75-95 % 20 % (track the actual applied distribution; current p50 7 N / p90 15 N vs 20-30 N evaluation) |
| R2 | actor gets base linear velocity (V1 exact = diagnostic; V2 noisy estimate; V3 + tracking error; V4 + bounded integral) |
| R3 | analytical 6D hand tracking (Cartesian pose controller, IK; waist coordinated) |
| R4 | analytical hand tracking + learned whole-body residuals |
| R5 | best hybrid + mixed force uncertainty |
Also consider separate objectives for accuracy at moderate load, robustness near the limit, and infeasible-task
recovery. Orientation: compare fine-tune vs analytical reference vs dedicated upper-body controller vs analytical +
residual (favoured).

## Priority 4 — defer
Compositional mechanical training until moderate prescribed-force commands are executed reliably (M1 force rates were
3-4x higher, so magnitude matching alone is not enough).

## Working hypothesis for the paper
Analytical task-space tracking + load compensation + learned whole-body coordination gives better precision and force
robustness than learning every objective through rewards. Central figure: force sustainable while still executing
the task accurately, vs speed and direction.
