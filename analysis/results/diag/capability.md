# Walking capability under hand loads (screening, seed 0)

Command held from 1 s; load ramps on over 0.5 s at 4 s + gait phase; metrics 7-15 s. Success = upright AND speed along the command within 10 % (0.05 m/s at low speed) AND palm error <= 2 cm. Loads are per hand.

## 1. Speed tracking without load (mean over 8 headings)

Cell: achieved speed along the command m/s / success %.

| walker | cmd 0 | cmd 0.3 | cmd 0.5 | cmd 1 | lateral drift at 0.5 m/s | yaw-rate error at 0.5 |
|---|---|---|---|---|---|---|
| G0c | -0.00 / 100 | 0.25 / 50 | 0.45 / 50 | 0.81 / 25 | 0.03 | 0.22 |
| R0 | 0.00 / 100 | 0.22 / 21 | 0.42 / 18 | 0.77 / 12 | 0.03 | 0.10 |
| R2e | 0.00 / 100 | 0.26 / 78 | 0.46 / 61 | 0.82 / 9 | 0.02 | 0.14 |
| R2n | 0.00 / 100 | 0.25 / 38 | 0.44 / 33 | 0.83 / 15 | 0.01 | 0.06 |
| R3 | 0.00 / 100 | 0.24 / 41 | 0.42 / 15 | 0.68 / 0 | 0.05 | 0.14 |
| R4 | 0.00 / 0 | 0.18 / 0 | 0.44 / 0 | 0.79 / 0 | 0.06 | 0.14 |

## 2. Success under load (all 14 force directions and 8 headings pooled)

Cell: success % (upright %).

| walker | speed | 0 N | 10 N | 20 N | 30 N |
|---|---|---|---|---|---|
| G0c | 0 | 100 (100) | 87 (100) | 39 (99) | 9 (65) |
| G0c | 0.3 | 50 (100) | 51 (100) | 8 (97) | 0 (73) |
| G0c | 0.5 | 50 (100) | 38 (100) | 4 (93) | 2 (44) |
| G0c | 1 | 25 (88) | 6 (79) | 0 (54) | 0 (20) |
| R0 | 0 | 100 (100) | 99 (100) | 50 (97) | 18 (54) |
| R0 | 0.3 | 21 (100) | 22 (100) | 6 (97) | 2 (61) |
| R0 | 0.5 | 18 (100) | 18 (100) | 5 (88) | 1 (50) |
| R0 | 1 | 12 (86) | 5 (74) | 0 (48) | 0 (18) |
| R2e | 0 | 100 (100) | 84 (100) | 46 (99) | 5 (72) |
| R2e | 0.3 | 78 (100) | 42 (100) | 10 (95) | 1 (71) |
| R2e | 0.5 | 61 (100) | 26 (100) | 4 (91) | 1 (54) |
| R2e | 1 | 9 (75) | 4 (71) | 0 (46) | 0 (23) |
| R2n | 0 | 100 (100) | 100 (100) | 54 (95) | 12 (65) |
| R2n | 0.3 | 38 (100) | 49 (100) | 14 (95) | 3 (62) |
| R2n | 0.5 | 33 (100) | 38 (100) | 10 (88) | 1 (52) |
| R2n | 1 | 15 (82) | 4 (76) | 0 (44) | 0 (20) |
| R3 | 0 | 100 (100) | 100 (100) | 60 (92) | 23 (54) |
| R3 | 0.3 | 41 (100) | 13 (100) | 2 (90) | 0 (40) |
| R3 | 0.5 | 15 (100) | 3 (100) | 0 (79) | 0 (35) |
| R3 | 1 | 0 (85) | 0 (76) | 0 (47) | 0 (12) |
| R4 | 0 | 0 (100) | 0 (100) | 0 (99) | 0 (54) |
| R4 | 0.3 | 0 (100) | 0 (100) | 0 (88) | 0 (54) |
| R4 | 0.5 | 0 (99) | 0 (94) | 0 (83) | 0 (43) |
| R4 | 1 | 0 (86) | 0 (79) | 0 (45) | 0 (16) |

## 3. Largest load sustained while doing the commanded motion (success >= 80 %, all directions pooled)

| walker | cmd 0 | cmd 0.3 | cmd 0.5 | cmd 1 |
|---|---|---|---|---|
| G0c | 10 N | none (fails at 0 N) | none (fails at 0 N) | none (fails at 0 N) |
| R0 | 10 N | none (fails at 0 N) | none (fails at 0 N) | none (fails at 0 N) |
| R2e | 10 N | none (fails at 0 N) | none (fails at 0 N) | none (fails at 0 N) |
| R2n | 10 N | none (fails at 0 N) | none (fails at 0 N) | none (fails at 0 N) |
| R3 | 10 N | none (fails at 0 N) | none (fails at 0 N) | none (fails at 0 N) |
| R4 | none (fails at 0 N) | none (fails at 0 N) | none (fails at 0 N) | none (fails at 0 N) |

## 3b. Split success (0.5 m/s): speed / hand position / orientation <= 10 deg / yaw / drift / all six

| walker | load | speed ok | hand ok | orientation ok | yaw ok | drift ok | 6D success |
|---|---|---|---|---|---|---|---|
| G0c | 0 N | 50 | 100 | 0 | 0 | 88 | 0 |
| G0c | 10 N | 45 | 80 | 4 | 1 | 56 | 0 |
| G0c | 20 N | 26 | 16 | 0 | 0 | 44 | 0 |
| G0c | 30 N | 9 | 3 | 0 | 0 | 18 | 0 |
| R0 | 0 N | 18 | 100 | 0 | 62 | 88 | 0 |
| R0 | 10 N | 20 | 85 | 7 | 48 | 82 | 0 |
| R0 | 20 N | 14 | 18 | 0 | 30 | 47 | 0 |
| R0 | 30 N | 14 | 4 | 0 | 15 | 20 | 0 |
| R2e | 0 N | 62 | 99 | 0 | 25 | 98 | 0 |
| R2e | 10 N | 38 | 60 | 6 | 38 | 74 | 0 |
| R2e | 20 N | 21 | 13 | 0 | 36 | 52 | 0 |
| R2e | 30 N | 19 | 2 | 0 | 17 | 31 | 0 |
| R2n | 0 N | 33 | 100 | 0 | 82 | 98 | 0 |
| R2n | 10 N | 45 | 80 | 7 | 54 | 80 | 0 |
| R2n | 20 N | 32 | 21 | 6 | 36 | 57 | 0 |
| R2n | 30 N | 12 | 3 | 1 | 18 | 23 | 0 |
| R3 | 0 N | 36 | 42 | 100 | 34 | 51 | 3 |
| R3 | 10 N | 23 | 26 | 100 | 37 | 50 | 2 |
| R3 | 20 N | 11 | 9 | 77 | 10 | 26 | 0 |
| R3 | 30 N | 2 | 4 | 34 | 5 | 12 | 0 |
| R4 | 0 N | 36 | 0 | 98 | 32 | 37 | 0 |
| R4 | 10 N | 27 | 0 | 50 | 32 | 45 | 0 |
| R4 | 20 N | 14 | 0 | 19 | 13 | 26 | 0 |
| R4 | 30 N | 6 | 0 | 7 | 6 | 10 | 0 |

## 3c. Palm error decomposition (0.5 m/s, upright): bias (constant) / oscillation (RMS about the mean) / common-mode / left-right (cm)

| walker | 0 N | 10 N | 20 N | 30 N |
|---|---|---|---|---|
| G0c | 0.9 / 1.1 / 0.5 / 1.1 | 1.2 / 1.2 / 0.7 / 1.2 | 1.7 / 1.8 / 1.1 / 1.8 | 2.4 / 2.5 / 1.4 / 2.5 |
| R0 | 0.9 / 1.0 / 0.6 / 1.0 | 1.1 / 1.3 / 0.7 / 1.2 | 1.5 / 1.8 / 0.9 / 1.6 | 2.0 / 2.4 / 1.3 / 2.0 |
| R2e | 1.2 / 1.0 / 0.8 / 1.3 | 1.5 / 1.2 / 0.9 / 1.5 | 1.9 / 1.8 / 1.1 / 2.1 | 2.4 / 2.4 / 1.5 / 2.4 |
| R2n | 1.0 / 0.9 / 0.7 / 0.8 | 1.2 / 1.2 / 0.8 / 1.2 | 1.7 / 1.7 / 1.0 / 2.0 | 2.4 / 2.2 / 1.3 / 2.9 |
| R3 | 0.2 / 2.0 / 0.1 / 0.2 | 0.3 / 2.3 / 0.2 / 0.2 | 0.4 / 2.8 / 0.3 / 0.3 | 0.7 / 3.5 / 0.5 / 0.5 |
| R4 | 3.0 / 1.7 / 2.0 / 2.7 | 3.1 / 1.8 / 2.2 / 2.6 | 3.3 / 2.8 / 2.4 / 2.7 | 3.4 / 3.4 / 2.6 / 2.5 |

## 4. By force direction (20 N per hand, 0.5 m/s, 8 headings)

Cell: success % (upright %).

| walker | fwd | back | left | right | up | down | diag |
|---|---|---|---|---|---|---|---|
| G0c | 0 (100) | 12 (100) | 0 (88) | 0 (75) | 0 (100) | 38 (100) | 2 (92) |
| R0 | 0 (88) | 0 (100) | 0 (62) | 0 (62) | 0 (100) | 25 (100) | 6 (91) |
| R2e | 0 (100) | 12 (100) | 0 (62) | 0 (50) | 0 (100) | 25 (100) | 3 (95) |
| R2n | 12 (100) | 0 (100) | 0 (38) | 0 (50) | 12 (100) | 38 (100) | 9 (92) |
| R3 | 0 (100) | 0 (75) | 0 (12) | 0 (25) | 0 (100) | 0 (100) | 0 (86) |
| R4 | 0 (88) | 0 (100) | 0 (25) | 0 (62) | 0 (100) | 0 (88) | 0 (88) |

## 5. Hand accuracy vs load (0.5 m/s, upright robots)

Cell: palm position error cm / palm orientation error deg (inward-palm command).

| walker | 0 N | 10 N | 20 N | 30 N |
|---|---|---|---|---|
| G0c | 1.5 / 20 | 1.8 / 27 | 2.6 / 33 | 3.5 / 37 |
| R0 | 1.4 / 24 | 1.7 / 26 | 2.4 / 31 | 3.2 / 33 |
| R2e | 1.6 / 19 | 1.9 / 26 | 2.7 / 32 | 3.5 / 34 |
| R2n | 1.4 / 19 | 1.7 / 26 | 2.5 / 30 | 3.3 / 32 |
| R3 | 2.0 / 4 | 2.3 / 4 | 2.9 / 5 | 3.6 / 6 |
| R4 | 3.4 / 8 | 3.6 / 10 | 4.4 / 21 | 4.9 / 28 |

## 6. Gait and actuators (0.5 m/s, 0 N / 20 N)

| walker | foot slip m/s | step width m | step frequency Hz | time at a motor limit % |
|---|---|---|---|---|
| G0c | 0.05 / 0.08 | 0.18 / 0.21 | 1.70 / 1.90 | 0.0 / 0.0 |
| R0 | 0.06 / 0.08 | 0.19 / 0.22 | 1.87 / 2.09 | 0.0 / 0.0 |
| R2e | 0.05 / 0.09 | 0.19 / 0.21 | 1.77 / 2.10 | 0.0 / 0.0 |
| R2n | 0.06 / 0.10 | 0.19 / 0.20 | 1.76 / 1.97 | 0.0 / 0.0 |
| R3 | 0.06 / 0.12 | 0.19 / 0.21 | 1.84 / 2.16 | 0.0 / 0.0 |
| R4 | 0.07 / 0.11 | 0.20 / 0.21 | 1.91 / 2.19 | 0.0 / 0.0 |

## 7. Asymmetric and single-hand loads (20 N, 0.5 m/s); turning under load (0.3 m/s, +-0.5 rad/s)

| walker | asym 70/30 success (upright) | single-hand success (upright) | turning 0 N: upright / yaw err | turning 20 N: upright / yaw err |
|---|---|---|---|---|

## Figures

- `docs/figures/capability/speed_polar.png` achieved speed by walking direction (no load)
- `docs/figures/capability/heading_x_force.png` success by walking x force direction (R2n, 20 N, 0.5 m/s)
- `docs/figures/capability/success_vs_load.png` success vs load at 0.5 m/s
- `docs/figures/capability/hand_error_vs_load.png` palm error vs load (2 cm target dashed)

