# Task simulations with real objects

32 runs per task and mode (4 load levels × 4 paths × 2 repeats). Success = upright, object not dropped and ≥ 95 % of the path done. aware = force observation + feedforward (as trained); blind = both off.

| task | mode | success | fell | dropped | sim invalid | path done | speed (m/s) | path error (cm) | palm err (cm) | left−right err (cm) | mean force/hand (N) | peak (N) | squeeze (N) | object tilt (°) | unmodelled wrist torque (N m) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box | aware | 22 % | 75 % | 0 % | 0 % | 98 % | 0.15 | 5 | 1.0 | 1.0 | 4 | 5 | 1 | 1.0 | 0.02 |
| box | blind | 0 % | 100 % | 0 % | 0 % | 99 % | 0.05 | 9 | 2.6 | 1.0 | 3 | 18 | 1 | 1.7 | 0.02 |
| bucket | aware | 0 % | 100 % | 0 % | 81 % | 19 % | nan | nan | nan | nan | 0 | 0 | 0 | 0.0 | nan |
| bucket | blind | 0 % | 100 % | 0 % | 53 % | 47 % | nan | nan | nan | nan | 0 | 0 | 0 | 0.0 | nan |
| collab | aware | 0 % | 84 % | 0 % | 0 % | 25 % | -0.02 | 37 | 2.9 | 2.3 | 13 | 27 | 2 | 4.1 | 0.00 |
| collab | blind | 0 % | 100 % | 0 % | 0 % | 35 % | -0.06 | 27 | 6.2 | 1.9 | 9 | 38 | 3 | 4.9 | 0.00 |
| drop | aware | 22 % | 59 % | 0 % | 0 % | 93 % | 0.19 | 23 | 4.4 | 2.6 | 17 | 98 | 2 | 4.8 | 1.19 |
| drop | blind | 9 % | 75 % | 0 % | 0 % | 89 % | -0.14 | 240 | 7.4 | 3.0 | 10 | 43 | 4 | 4.6 | 0.21 |
| pole | aware | 56 % | 25 % | 0 % | 0 % | 89 % | 0.12 | 41 | 9.7 | 12.5 | 33 | 142 | 9 | 56.9 | 19.37 |
| pole | blind | 19 % | 78 % | 0 % | 0 % | 98 % | 0.41 | 43 | 17.9 | 20.3 | 22 | 76 | 5 | 67.5 | 20.00 |
| sled | aware | 9 % | 31 % | 0 % | 0 % | 34 % | 0.03 | 16 | 3.6 | 2.6 | 34 | 88 | 2 | 5.3 | 0.00 |
| sled | blind | 0 % | 0 % | 0 % | 0 % | 1 % | 0.00 | 3 | 2.0 | 1.8 | 6 | 27 | 1 | 0.0 | 0.00 |
| tray | aware | 72 % | 16 % | 0 % | 0 % | 95 % | 0.19 | 18 | 2.1 | 2.0 | 23 | 41 | 6 | 19.5 | 18.73 |
| tray | blind | 6 % | 88 % | 0 % | 0 % | 98 % | 0.57 | 21 | 5.7 | 4.7 | 14 | 27 | 4 | 13.5 | 10.56 |
| trolley | aware | 0 % | 38 % | 19 % | 9 % | 30 % | nan | nan | nan | nan | 54 | 216 | 10 | 1.2 | 0.00 |
| trolley | blind | 0 % | 0 % | 0 % | 0 % | 1 % | 0.00 | 4 | 4.0 | 2.1 | 8 | 29 | 1 | 0.0 | 0.00 |
| trolley_swivel | aware | 0 % | 38 % | 19 % | 0 % | 33 % | 0.01 | 21 | 9.3 | 6.8 | 52 | 175 | 8 | 1.1 | 0.00 |
| trolley_swivel | blind | 0 % | 0 % | 0 % | 0 % | 1 % | 0.00 | 4 | 4.0 | 2.1 | 8 | 29 | 1 | 0.0 | 0.00 |
| water | aware | 25 % | 72 % | 0 % | 0 % | 98 % | 0.19 | 6 | 1.3 | 1.2 | 6 | 9 | 1 | 1.5 | 0.08 |
| water | blind | 0 % | 100 % | 0 % | 0 % | 100 % | 0.21 | 5 | 3.3 | 1.2 | 4 | 6 | 2 | 3.2 | 0.09 |
| wheelbarrow | aware | 0 % | 100 % | 0 % | 0 % | 100 % | 0.05 | 0 | 0.6 | 0.7 | 2 | 3 | 0 | 3.3 | 0.00 |
| wheelbarrow | blind | 0 % | 100 % | 0 % | 0 % | 100 % | 0.00 | 0 | 0.0 | 0.0 | 0 | 0 | 0 | 0.0 | 0.00 |

- **box / aware** — by level (mean force per hand): 2: 88 % (10 N), 5: 0 % (6 N), 8: 0 % (0 N), 12: 0 % (0 N); by path: back: 12 %, left90: 25 %, omni: 25 %, straight: 25 %.
- **box / blind** — by level (mean force per hand): 2: 0 % (13 N), 5: 0 % (0 N), 8: 0 % (0 N), 12: 0 % (0 N); by path: back: 0 %, left90: 0 %, omni: 0 %, straight: 0 %.
- **bucket / aware** — by level (mean force per hand): 2: 0 % (0 N), 4: 0 % (0 N), 6: 0 % (0 N), 8: 0 % (0 N); by path: left90: 0 %, omni: 0 %, scurve: 0 %, straight_stop: 0 %.
- **bucket / blind** — by level (mean force per hand): 2: 0 % (0 N), 4: 0 % (0 N), 6: 0 % (0 N), 8: 0 % (0 N); by path: left90: 0 %, omni: 0 %, scurve: 0 %, straight_stop: 0 %.
- **collab / aware** — by level (mean force per hand): 6: 0 % (26 N), 10: 0 % (25 N), 14: 0 % (0 N), 18: 0 % (0 N); by path: left90: 0 %, right90: 0 %, scurve: 0 %, straight: 0 %.
- **collab / blind** — by level (mean force per hand): 6: 0 % (37 N), 10: 0 % (0 N), 14: 0 % (0 N), 18: 0 % (0 N); by path: left90: 0 %, right90: 0 %, scurve: 0 %, straight: 0 %.
- **drop / aware** — by level (mean force per hand): 2: 75 % (16 N), 3: 12 % (17 N), 4: 0 % (16 N), 6: 0 % (18 N); by path: back: 25 %, left90: 25 %, omni: 12 %, straight: 25 %.
- **drop / blind** — by level (mean force per hand): 2: 12 % (9 N), 3: 0 % (10 N), 4: 0 % (10 N), 6: 25 % (10 N); by path: back: 0 %, left90: 0 %, omni: 0 %, straight: 38 %.
- **pole / aware** — by level (mean force per hand): 1: 38 % (30 N), 2: 62 % (24 N), 3: 62 % (35 N), 4: 62 % (41 N); by path: left90: 50 %, omni: 12 %, scurve: 88 %, straight: 75 %.
- **pole / blind** — by level (mean force per hand): 1: 75 % (12 N), 2: 0 % (21 N), 3: 0 % (25 N), 4: 0 % (30 N); by path: left90: 25 %, omni: 0 %, scurve: 25 %, straight: 25 %.
- **sled / aware** — by level (mean force per hand): 5: 38 % (30 N), 10: 0 % (33 N), 15: 0 % (36 N), 20: 0 % (38 N); by path: back: 0 %, back_left: 12 %, back_right: 25 %. Object off the path: mean 32 cm, max 40 cm.
- **sled / blind** — by level (mean force per hand): 5: 0 % (6 N), 10: 0 % (6 N), 15: 0 % (6 N), 20: 0 % (6 N); by path: back: 0 %, back_left: 0 %, back_right: 0 %. Object off the path: mean 30 cm, max 31 cm.
- **tray / aware** — by level (mean force per hand): 2: 75 % (24 N), 3: 88 % (24 N), 4: 75 % (21 N), 6: 50 % (22 N); by path: left90: 75 %, omni: 50 %, right90: 75 %, scurve: 88 %.
- **tray / blind** — by level (mean force per hand): 2: 25 % (25 N), 3: 0 % (13 N), 4: 0 % (13 N), 6: 0 % (3 N); by path: left90: 0 %, omni: 0 %, right90: 12 %, scurve: 12 %.
- **trolley / aware** — by level (mean force per hand): 10: 0 % (35 N), 30: 0 % (40 N), 50: 0 % (73 N), 80: 0 % (69 N); by path: left90: 0 %, right90: 0 %, scurve: 0 %, straight: 0 %. Object off the path: mean nan cm, max 14 cm.
- **trolley / blind** — by level (mean force per hand): 10: 0 % (8 N), 30: 0 % (8 N), 50: 0 % (8 N), 80: 0 % (8 N); by path: left90: 0 %, right90: 0 %, scurve: 0 %, straight: 0 %. Object off the path: mean 3 cm, max 3 cm.
- **trolley_swivel / aware** — by level (mean force per hand): 10: 0 % (40 N), 30: 0 % (37 N), 50: 0 % (67 N), 80: 0 % (64 N); by path: left90: 0 %, right90: 0 %, scurve: 0 %, straight: 0 %.
- **trolley_swivel / blind** — by level (mean force per hand): 10: 0 % (8 N), 30: 0 % (8 N), 50: 0 % (8 N), 80: 0 % (8 N); by path: left90: 0 %, right90: 0 %, scurve: 0 %, straight: 0 %.
- **water / aware** — by level (mean force per hand): 2: 88 % (15 N), 4: 12 % (11 N), 6: 0 % (0 N), 8: 0 % (0 N); by path: left90: 38 %, omni: 12 %, scurve: 25 %, straight_stop: 25 %. Slosh (water centre offset in the box): mean 0.4 cm, max 0.6 cm.
- **water / blind** — by level (mean force per hand): 2: 0 % (16 N), 4: 0 % (0 N), 6: 0 % (0 N), 8: 0 % (0 N); by path: left90: 0 %, omni: 0 %, scurve: 0 %, straight_stop: 0 %. Slosh (water centre offset in the box): mean 0.4 cm, max 0.7 cm.
- **wheelbarrow / aware** — by level (mean force per hand): 15: 0 % (8 N), 25: 0 % (0 N), 35: 0 % (0 N), 45: 0 % (0 N); by path: arc_left: 0 %, arc_right: 0 %, scurve: 0 %, straight: 0 %. Object off the path: mean 2 cm, max 2 cm.
- **wheelbarrow / blind** — by level (mean force per hand): 15: 0 % (0 N), 25: 0 % (0 N), 35: 0 % (0 N), 45: 0 % (0 N); by path: arc_left: 0 %, arc_right: 0 %, scurve: 0 %, straight: 0 %. Object off the path: mean 0 cm, max 0 cm.

Tasks:
- box: closed box held at its sides; mass (kg); paths straight, left90, omni, back
- bucket: bar held in both hands, a bucket swinging 0.44 m below it on a ball joint; level = bucket mass (kg); paths straight_stop, left90, scurve, omni
- collab: 1.2 m stretcher; the far end is held by a partner (spring) who walks the path at 0.3 m/s; the robot follows the pull it feels (admittance 80 N s/m); level = stretcher mass (kg); paths straight, left90, scurve, right90
- drop: open box (1.5 kg); a ball is released 0.45 m above it at path start + 3 s; level = ball mass (kg); paths straight, left90, omni, back
- pole: 1.7 m pole with a 2 kg block 0.45 m left of centre (left hand lifts, right hand pushes down); level = pole mass (kg); paths straight, left90, scurve, omni
- sled: sled with friction 0.3 dragged while walking backward; level = sled mass (kg); paths back, back_left, back_right, back
- tray: 0.7 m tray across the hands with a ball rolling sideways (shifting, one-sided load); level = ball mass (kg); paths scurve, left90, right90, omni
- trolley: hand trolley, fixed rear wheels at the handle end (lateral damping 400 N s/m at that axle), rolling resistance 0.03 m g; load = chassis + cargo mass (kg); paths straight, left90, scurve, right90
- trolley_swivel: the same trolley on four swivel casters (no sideways resistance; rolling resistance 0.03 m g); paths straight, left90, scurve, right90
- water: closed box (1 kg) with 40 frictionless spheres sloshing inside; level = total sphere mass (kg); paths straight_stop, left90, scurve, omni
- wheelbarrow: wheelbarrow, one wheel 1 m ahead, the hands lift the rear; level = frame + load mass (kg); paths straight, arc_left, scurve, arc_right
