# R7 matched videos

Each case: identical object, mode, path, level and env index (same initial conditions) for every walker. File name: <walker>_s<seed>_<outcome>.mp4; seed '?' = could not be attributed (concurrent seeds). Seed 0 preferred. Source: analysis/r7_videos.py.

## arm_reaction_A (matrix)

main effect of the predicted arm reaction (R7a vs R7c), uni objects with the largest gain

- `~/orcd/scratch/G1FM/r7/matched/arm_reaction_A/sled_ff2_back_lvl20_e15`: R7a s0: OK; R7c s1: OK
- sidecart ff2: no case filmed for all of R7a, R7c
- `~/orcd/scratch/G1FM/r7/matched/arm_reaction_A/trolley_swivel_ff2_scurve_lvl60_e10`: R7a s0: OK; R7c s0: FELL14.9s

## velocity_V (matrix)

main effect of exact base velocity (R7a vs R7b)

- `~/orcd/scratch/G1FM/r7/matched/velocity_V/sled_ff2_back_lvl20_e15`: R7a s0: OK; R7b s2: OK
- `~/orcd/scratch/G1FM/r7/matched/velocity_V/trolley_swivel_ff2_right90_lvl80_e15`: R7a s0: FELL23.0s; R7b s2: OK

## factorial_all (matrix)

parent and all four R7 cells, same initial conditions

- `~/orcd/scratch/G1FM/r7/matched/factorial_all/pole_ff2_omni_lvl8_e15`: R3 s0: OK; R7a s0: OK; R7b s2: OK; R7c s1: OK; R7d s1: OK
- `~/orcd/scratch/G1FM/r7/matched/factorial_all/bucket_ff2_omni_lvl8_e15`: R3 s0: OK; R7a s0: FELL17.2s; R7b s0: OK; R7c s1: OK; R7d s1: OK
- sidecart ff2: no case filmed for all of R3, R7a, R7b, R7c, R7d

## best_R7_vs_refs (matrix)

best R7 cell against the independent references

- `~/orcd/scratch/G1FM/r7/matched/best_R7_vs_refs/pole_ff2_omni_lvl8_e15`: G0c s?: OK; R2n s0: OK; R6 s0: OK; R7d s1: OK
- sidecart ff2: no case filmed for all of G0c, R2n, R6, R7d
- `~/orcd/scratch/G1FM/r7/matched/best_R7_vs_refs/wheelbarrow_ff2_straight_lvl15_e0`: G0c s0: FELL15.4s; R2n s0: FELL8.5s; R6 s0: OK; R7d s0: FELL24.0s
- `~/orcd/scratch/G1FM/r7/matched/best_R7_vs_refs/box_field_omni_lvl8_e10`: G0c s0: OK; R2n s0: OK; R6 s0: FELL16.5s; R7d s2: OK
- `~/orcd/scratch/G1FM/r7/matched/best_R7_vs_refs/collab_field_right90_lvl18_e15`: G0c s0: OK; R2n s0: OK; R6 s0: OK; R7d s2: OK

## support_drop (matrix)

supported objects: every walker drops them in uni

- `~/orcd/scratch/G1FM/r7/matched/support_drop/box_ff2_left90_lvl5_e5`: G0c s?: FELL3.7s; R6 s0: DROP3.0s; R3 s0: FELL3.0s; R7c s0: FELL2.8s; R7d s0: DROP3.0s
- `~/orcd/scratch/G1FM/r7/matched/support_drop/tray_ff2_left90_lvl3_e5`: G0c s?: DROP2.9s; R6 s0: FELL2.7s; R3 s0: FELL1.7s; R7c s0: FELL2.1s; R7d s0: FELL2.2s

## calib_refs_vs_R7 (calib)

calibrated benchmark, identical masses and frictionless casters

- `~/orcd/scratch/G1FM/r7/matched/calib_refs_vs_R7/sled_ff2_back_lvl20_e15`: G0c s0: OK; R2n s2: OK; R6 s2: OK; R7a s0: OK; R7c s1: OK; R7d s2: OK
- sidecart ff2: no case filmed for all of G0c, R2n, R6, R7a, R7c, R7d
- `~/orcd/scratch/G1FM/r7/matched/calib_refs_vs_R7/trolley_ff2_scurve_lvl60_e10`: G0c s0: OK; R2n s2: OK; R6 s2: OK; R7a s0: FELL17.9s; R7c s1: OK; R7d s0: FELL11.9s

