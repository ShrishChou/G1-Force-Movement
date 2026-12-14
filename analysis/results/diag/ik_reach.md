# Kinematic reachability of the commanded palm poses

Pelvis fixed at the standing pose, waist 0; 9 hand positions per grip (x 0.20/0.275/0.35 m, z 0.05/0.20/0.35 m above the pelvis, y +-0.15 m); worse hand per position. Self-collision ignored (upper bound). Reachable = palm within 2 cm and palm normal within 10 deg.

| arm range | grip | position error median / max cm | normal error median / max deg | full pose reachable % | position alone reachable % |
|---|---|---|---|---|---|
| original (+-0.44 rad) | inward | 20.9 / 40.6 | 24 / 29 | 11 | 33 |
| original (+-0.44 rad) | up | 19.5 / 43.3 | 67 / 99 | 0 | 33 |
| original (+-0.44 rad) | down | 21.9 / 44.2 | 67 / 89 | 0 | 33 |
| original (+-0.44 rad) | forward | 29.0 / 37.7 | 81 / 89 | 0 | 33 |
| widened R6 (+-1.75 rad) | inward | 0.0 / 1.7 | 0 / 6 | 100 | 100 |
| widened R6 (+-1.75 rad) | up | 0.0 / 3.3 | 0 / 1 | 89 | 100 |
| widened R6 (+-1.75 rad) | down | 0.0 / 1.0 | 0 / 11 | 89 | 100 |
| widened R6 (+-1.75 rad) | forward | 0.0 / 4.1 | 3 / 27 | 56 | 100 |
| joint limits | inward | 0.0 / 1.0 | 0 / 2 | 100 | 100 |
| joint limits | up | 0.0 / 0.9 | 0 / 3 | 100 | 100 |
| joint limits | down | 0.0 / 0.0 | 0 / 0 | 100 | 100 |
| joint limits | forward | 0.0 / 1.6 | 3 / 36 | 56 | 100 |
