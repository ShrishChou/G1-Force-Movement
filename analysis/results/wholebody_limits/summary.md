# Whole-body static hand-force limits (both hands, same force; N per hand)

μ = 0.6, torque limit = 100 % of the motor rating, arms not limiting (reported). Balance posture optimised per direction (pelvis shift/height/lean, feet planted). 'stand' = double support; 'walk' = single support on the worse foot (static bound for the worst instant of a step).

## Posture `carry` (hand target [0.275, 0.15, 0.2] m, pelvis frame)

| force on the hands | stand: limit | limited by | stand, staggered feet | walk: limit | limited by | walk: tip / slip / legs / +waist | CoM shift (walk, cm fwd / left) | pelvis pitch / roll (walk, deg) | arm torque needed (× rating, walk) |
|---|---|---|---|---|---|---|---|---|---|
| down (box weight) | 130 | waist torque (waist_pitch_joint) | 130 | **128** | waist torque (waist_pitch_joint) | 1500 / 1500 / 311 / 128 | -1.4 / 9.9 | -20 / 9 | 1.9 (right_wrist_pitch_joint) |
| up (lift / push up) | 80 | tipping (CoP at the foot edge) | 91 | **70** | tipping (CoP at the foot edge) | 69 / 70 / 73 / 70 | 12.5 / 12.2 | -12 / -0 | 1.2 (left_wrist_pitch_joint) |
| forward (pulled toward a trolley / door) | 35 | tipping (CoP at the foot edge) | 50 | **35** | tipping (CoP at the foot edge) | 35 / 35 / 35 / 35 | -6.7 / 12.3 | 8 / -0 | 0.7 (left_wrist_pitch_joint) |
| backward (pushing a trolley) | 51 | tipping (CoP at the foot edge) | 64 | **48** | tipping (CoP at the foot edge) | 51 / 48 / 44 / 48 | 17.2 / 11.0 | 20 / -3 | 0.5 (right_wrist_pitch_joint) |
| left | 45 | foot slipping (friction 0.6) | 47 | **10** | tipping (CoP at the foot edge) | 10 / 10 / 10 / 10 | 7.4 / 13.5 | 20 / -14 | 0.2 (left_wrist_yaw_joint) |
| right | 45 | foot slipping (friction 0.6) | 47 | **10** | tipping (CoP at the foot edge) | 10 / 10 / 10 / 10 | 7.4 / 13.5 | 20 / -14 | 0.2 (left_wrist_yaw_joint) |
| forward-down 45 | 52 | tipping (CoP at the foot edge) | 75 | **53** | tipping (CoP at the foot edge) | 53 / 53 / 53 / 53 | -9.7 / 11.3 | -20 / 1 | 1.6 (right_wrist_pitch_joint) |
| backward-down 45 | 155 | waist torque (waist_pitch_joint) | 200 | **150** | waist torque (waist_pitch_joint) | 221 / 217 / 217 / 150 | 16.1 / 10.4 | 9 / -0 | 1.7 (left_shoulder_pitch_joint) |
| forward-up 45 | 55 | tipping (CoP at the foot edge) | 72 | **53** | tipping (CoP at the foot edge) | 54 / 53 / 53 / 53 | -4.7 / 12.1 | 20 / 4 | 0.6 (right_shoulder_pitch_joint) |
| backward-up 45 | 43 | tipping (CoP at the foot edge) | 51 | **40** | foot slipping (friction 0.6) | 42 / 40 / 40 / 40 | 16.9 / 11.0 | 20 / 0 | 1.0 (right_wrist_pitch_joint) |
| forward-left 60° az | 47 | foot slipping (friction 0.6) | 53 | **11** | tipping (CoP at the foot edge) | 11 / 11 / 11 / 11 | 4.9 / 13.5 | 20 / -14 | 0.2 (right_wrist_pitch_joint) |
| backward-left 120° az | 49 | foot slipping (friction 0.6) | 50 | **11** | tipping (CoP at the foot edge) | 11 / 11 / 11 / 11 | 9.8 / 13.4 | 20 / -13 | 0.2 (left_wrist_yaw_joint) |

- double: weakest direction az 0°, el 0° → 35 N/hand; median over the sphere 65 N/hand; 100 % of directions ≥ 20 N, 97 % ≥ 40 N

- walk: weakest direction az 90°, el 15° → 10 N/hand; median over the sphere 27 N/hand; 63 % of directions ≥ 20 N, 36 % ≥ 40 N

## Posture `low` (hand target [0.25, 0.15, 0.05] m, pelvis frame)

| force on the hands | stand: limit | limited by | stand, staggered feet | walk: limit | limited by | walk: tip / slip / legs / +waist | CoM shift (walk, cm fwd / left) | pelvis pitch / roll (walk, deg) | arm torque needed (× rating, walk) |
|---|---|---|---|---|---|---|---|---|---|
| down (box weight) | 118 | waist torque (waist_pitch_joint) | nan | **117** | waist torque (waist_pitch_joint) | 1500 / 1500 / 260 / 117 | 0.4 / 9.1 | -20 / 12 | 3.3 (right_wrist_pitch_joint) |
| up (lift / push up) | 84 | tipping (CoP at the foot edge) | nan | **82** | tipping (CoP at the foot edge) | 83 / 83 / 83 / 82 | 16.1 / 11.3 | 20 / -14 | 2.3 (left_wrist_pitch_joint) |
| forward (pulled toward a trolley / door) | 43 | tipping (CoP at the foot edge) | nan | **43** | tipping (CoP at the foot edge) | 44 / 43 / 43 / 43 | -7.5 / 12.1 | 8 / -0 | 0.5 (right_shoulder_pitch_joint) |
| backward (pushing a trolley) | 59 | tipping (CoP at the foot edge) | nan | **55** | foot slipping (friction 0.6) | 59 / 58 / 55 / 55 | 16.2 / 10.8 | 18 / -0 | 0.7 (left_shoulder_pitch_joint) |
| left | 55 | foot slipping (friction 0.6) | nan | **11** | tipping (CoP at the foot edge) | 11 / 11 / 12 / 11 | 7.9 / 13.4 | 20 / -14 | 0.2 (left_wrist_yaw_joint) |
| right | 55 | foot slipping (friction 0.6) | nan | **11** | tipping (CoP at the foot edge) | 11 / 11 / 12 / 11 | 7.9 / 13.4 | 20 / -14 | 0.2 (left_wrist_yaw_joint) |
| forward-down 45 | 61 | tipping (CoP at the foot edge) | nan | **61** | tipping (CoP at the foot edge) | 61 / 61 / 61 / 61 | -9.9 / 11.5 | -19 / 1 | 1.8 (right_wrist_pitch_joint) |
| backward-down 45 | 146 | waist torque (waist_pitch_joint) | nan | **145** | waist torque (waist_pitch_joint) | 302 / 278 / 239 / 145 | 14.0 / 11.1 | -3 / -1 | 2.7 (left_wrist_pitch_joint) |
| forward-up 45 | 64 | tipping (CoP at the foot edge) | nan | **61** | foot slipping (friction 0.6) | 64 / 61 / 61 / 61 | -5.7 / 11.8 | 20 / -7 | 1.5 (left_wrist_pitch_joint) |
| backward-up 45 | 49 | tipping (CoP at the foot edge) | nan | **48** | tipping (CoP at the foot edge) | 49 / 48 / 48 / 48 | 16.2 / 11.4 | 20 / -10 | 0.7 (left_wrist_pitch_joint) |
| forward-left 60° az | 60 | foot slipping (friction 0.6) | nan | **13** | foot slipping (friction 0.6) | 13 / 13 / 13 / 13 | 5.3 / 13.4 | 20 / -14 | 0.3 (right_wrist_yaw_joint) |
| backward-left 120° az | 56 | foot slipping (friction 0.6) | nan | **13** | tipping (CoP at the foot edge) | 13 / 13 / 13 / 13 | 9.5 / 13.4 | 20 / -14 | 0.3 (left_wrist_yaw_joint) |

- double: weakest direction az 0°, el 0° → 43 N/hand; median over the sphere 73 N/hand; 100 % of directions ≥ 20 N, 100 % ≥ 40 N

- walk: weakest direction az 90°, el 0° → 11 N/hand; median over the sphere 33 N/hand; 74 % of directions ≥ 20 N, 42 % ≥ 40 N

## Posture `reach` (hand target [0.35, 0.15, 0.3] m, pelvis frame)

| force on the hands | stand: limit | limited by | stand, staggered feet | walk: limit | limited by | walk: tip / slip / legs / +waist | CoM shift (walk, cm fwd / left) | pelvis pitch / roll (walk, deg) | arm torque needed (× rating, walk) |
|---|---|---|---|---|---|---|---|---|---|
| down (box weight) | 105 | waist torque (waist_pitch_joint) | nan | **103** | waist torque (waist_pitch_joint) | 1500 / 1500 / 239 / 103 | -1.0 / 10.1 | -20 / 8 | 1.6 (right_shoulder_pitch_joint) |
| up (lift / push up) | 78 | tipping (CoP at the foot edge) | nan | **68** | tipping (CoP at the foot edge) | 67 / 68 / 76 / 68 | 12.1 / 12.3 | -20 / -1 | 0.7 (left_wrist_pitch_joint) |
| forward (pulled toward a trolley / door) | 30 | tipping (CoP at the foot edge) | nan | **30** | tipping (CoP at the foot edge) | 30 / 30 / 30 / 30 | -5.0 / 11.9 | 10 / 0 | 0.6 (right_wrist_pitch_joint) |
| backward (pushing a trolley) | 49 | tipping (CoP at the foot edge) | nan | **46** | foot slipping (friction 0.6) | 49 / 47 / 47 / 46 | 18.2 / 10.7 | 20 / 0 | 0.6 (left_wrist_pitch_joint) |
| left | 38 | leg torque (left_hip_pitch_joint) | nan | **8** | tipping (CoP at the foot edge) | 8 / 8 / 9 / 8 | 7.0 / 13.5 | 20 / -14 | 0.2 (left_wrist_yaw_joint) |
| right | 39 | foot slipping (friction 0.6) | nan | **8** | tipping (CoP at the foot edge) | 8 / 8 / 9 / 8 | 7.0 / 13.5 | 20 / -14 | 0.2 (left_wrist_yaw_joint) |
| forward-down 45 | 43 | tipping (CoP at the foot edge) | nan | **44** | tipping (CoP at the foot edge) | 43 / 44 / 44 / 44 | -8.8 / 11.2 | -20 / 0 | 1.3 (right_wrist_pitch_joint) |
| backward-down 45 | 152 | waist torque (waist_pitch_joint) | nan | **149** | waist torque (waist_pitch_joint) | 291 / 268 / 240 / 149 | 17.3 / 10.1 | 7 / 0 | 1.8 (right_shoulder_pitch_joint) |
| forward-up 45 | 53 | tipping (CoP at the foot edge) | nan | **52** | tipping (CoP at the foot edge) | 53 / 52 / 52 / 52 | -3.9 / 12.0 | 20 / 2 | 0.5 (right_shoulder_pitch_joint) |
| backward-up 45 | 40 | tipping (CoP at the foot edge) | nan | **37** | foot slipping (friction 0.6) | 39 / 37 / 37 / 37 | 18.4 / 11.1 | 20 / 0 | 1.0 (right_wrist_pitch_joint) |
| forward-left 60° az | 42 | foot slipping (friction 0.6) | nan | **9** | tipping (CoP at the foot edge) | 9 / 9 / 10 / 9 | 4.3 / 13.6 | 20 / -14 | 0.2 (right_wrist_pitch_joint) |
| backward-left 120° az | 44 | foot slipping (friction 0.6) | nan | **10** | leg torque (left_ankle_pitch_joint) | 9 / 9 / 10 / 10 | 9.5 / 13.5 | 20 / -14 | 0.2 (left_wrist_yaw_joint) |

- double: weakest direction az 0°, el 0° → 30 N/hand; median over the sphere 59 N/hand; 100 % of directions ≥ 20 N, 85 % ≥ 40 N

- walk: weakest direction az 90°, el 0° → 8 N/hand; median over the sphere 24 N/hand; 58 % of directions ≥ 20 N, 34 % ≥ 40 N

## One hand only (right), posture `carry`, whole robot

| force on the right hand | stand | walk (worse foot) |
|---|---|---|
| down (box weight) | 259 | 259 |
| up (lift / push up) | 162 | 60 |
| forward (pulled toward a trolley / door) | 69 | 55 |
| backward (pushing a trolley) | 101 | 71 |
| left | 93 | 20 |
| right | 89 | 18 |
| forward-down 45 | 109 | 83 |
| backward-down 45 | 308 | 197 |
| forward-up 45 | 103 | 67 |
| backward-up 45 | 86 | 63 |
| forward-left 60° az | 90 | 23 |
| backward-left 120° az | 114 | 23 |
