# Full-sphere force capacity (ramp to failure)

Both palms get the same force (heading frame, force ON the hand), ramped from 0 at 2 N/s per hand while the robot stands or walks at 0.3 m/s in one of 8 directions; hand targets fixed (carry). Capacity = per-hand force when the failure first happens; never = censored at the ramp maximum. Static limit = whole-body static limit (analysis/wholebody_force_limits.py, carry posture; stand = double support, walk = single support).

## s2w (3 files, 6 replicates per cell, 184 force directions x 9 walking conditions)

### 1. Capacity per walking condition (N per hand, median over force directions)

| walking | fall | palm err > 2 cm | palm err > 5 cm | separation > 1 cm | midpoint > 5 cm | stall | static limit | fall / static (median) | directions with fall ≥ 20 / 30 / 40 N |
|---|---|---|---|---|---|---|---|---|---|
| stand | 36 | 23 | 34 | 24 | 35 | – | 52 | 0.63 | 100 / 80 / 30 % |
| fwd | 40 | 26 | 36 | 26 | 39 | 20 | 19 | 2.10 | 100 / 91 / 52 % |
| fwd-left | 39 | 25 | 36 | 25 | 38 | 21 | 19 | 1.91 | 99 / 88 / 45 % |
| left | 39 | 24 | 36 | 24 | 38 | 22 | 19 | 1.98 | 100 / 87 / 47 % |
| back-left | 38 | 23 | 36 | 24 | 37 | 24 | 19 | 1.93 | 100 / 86 / 43 % |
| back | 37 | 23 | 35 | 24 | 36 | 27 | 19 | 1.95 | 99 / 84 / 37 % |
| back-right | 39 | 24 | 36 | 24 | 38 | 24 | 19 | 1.95 | 99 / 89 / 43 % |
| right | 40 | 24 | 37 | 26 | 39 | 18 | 19 | 2.06 | 100 / 88 / 51 % |
| fwd-right | 41 | 26 | 38 | 26 | 40 | 17 | 19 | 2.02 | 100 / 89 / 52 % |

### 2. Where it fails: weak = mean fall capacity < 30 N

| walking | weak cells | regions (largest first) | singletons | isolated dips | Moran's I | neighbour contrast / noise | weak in ≥ 75 % of replicates |
|---|---|---|---|---|---|---|---|
| stand | 36 (20 %) | 18 cells (10 % of the sphere), centred az 96°, el +10°; 16 cells (9 % of the sphere), centred az 255°, el +23°; 1 cells (1 % of the sphere), centred az 51°, el -30°; +1 more | 2 | 2 (az 189°, el -30°, az 330°, el +60°) | 0.68 | 5.1 | 72 % |
| fwd | 16 (9 %) | 7 cells (4 % of the sphere), centred az 281°, el +11°; 5 cells (3 % of the sphere), centred az 111°, el +16°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +3 more | 4 | 11 (az 212°, el -45°, az 137°, el -30°, az 206°, el -30°, az 235°, el -15°) | 0.59 | 10.6 | 81 % |
| fwd-left | 22 (12 %) | 10 cells (5 % of the sphere), centred az 95°, el +19°; 8 cells (4 % of the sphere), centred az 269°, el +0°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +3 more | 4 | 7 (az 137°, el -30°, az 223°, el -30°, az 274°, el -30°, az 219°, el -15°) | 0.63 | 12.3 | 73 % |
| left | 24 (13 %) | 10 cells (5 % of the sphere), centred az 89°, el +0°; 7 cells (4 % of the sphere), centred az 247°, el +15°; 5 cells (3 % of the sphere), centred az 297°, el -3°; +2 more | 2 | 4 (az 212°, el -45°, az 137°, el -30°, az 291°, el -30°, az 255°, el +0°) | 0.64 | 9.1 | 67 % |
| back-left | 25 (14 %) | 11 cells (6 % of the sphere), centred az 263°, el +4°; 9 cells (5 % of the sphere), centred az 89°, el +10°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +4 more | 5 | 11 (az 275°, el -45°, az 86°, el -30°, az 137°, el -30°, az 274°, el -30°) | 0.63 | 9.7 | 64 % |
| back | 29 (16 %) | 14 cells (8 % of the sphere), centred az 91°, el +17°; 12 cells (7 % of the sphere), centred az 265°, el +23°; 1 cells (1 % of the sphere), centred az 120°, el -30°; +2 more | 3 | 6 (az 141°, el -15°, az 219°, el -15°, az 282°, el -15°, az 188°, el +15°) | 0.62 | 11.3 | 55 % |
| back-right | 21 (11 %) | 10 cells (5 % of the sphere), centred az 102°, el +14°; 5 cells (3 % of the sphere), centred az 281°, el +0°; 4 cells (2 % of the sphere), centred az 235°, el +34°; +2 more | 2 | 7 (az 154°, el -30°, az 94°, el -15°, az 235°, el -15°, az 75°, el +0°) | 0.64 | 10.8 | 71 % |
| right | 23 (12 %) | 10 cells (5 % of the sphere), centred az 284°, el +19°; 5 cells (3 % of the sphere), centred az 101°, el +3°; 1 cells (1 % of the sphere), centred az 85°, el -45°; +7 more | 8 | 11 (az 85°, el -45°, az 233°, el -45°, az 275°, el -45°, az 189°, el -30°) | 0.60 | 14.9 | 57 % |
| fwd-right | 20 (11 %) | 10 cells (5 % of the sphere), centred az 100°, el +19°; 7 cells (4 % of the sphere), centred az 271°, el +15°; 3 cells (2 % of the sphere), centred az 226°, el +0° | 0 | 7 (az 223°, el -30°, az 188°, el -15°, az 235°, el -15°, az 225°, el +0°) | 0.60 | 10.4 | 80 % |

Moran's I near 1 = a smooth field (weakness comes in regions); near 0 = unrelated neighbours. Neighbour contrast / noise ≈ 1 means cell-to-cell differences are what replicate noise alone would give; ≫ 1 means real sharp features.

### 3. Walking direction

| walking | mean fall capacity over all force directions | vs average |
|---|---|---|
| fwd | 42.2 | +1.4 |
| fwd-left | 41.3 | +0.4 |
| left | 40.7 | -0.2 |
| back-left | 39.9 | -1.0 |
| back | 39.3 | -1.6 |
| back-right | 40.2 | -0.7 |
| right | 41.6 | +0.7 |
| fwd-right | 41.9 | +1.1 |

- Variance of the fall capacity over (force direction x walking direction): force direction (body frame) 81 %, walking direction 1 %, interaction 18 %, of which 3 % is explained by the force direction relative to the walking direction (45° x 30° bins).
- Near-horizontal forces (|el| ≤ 30°), mean fall capacity by force direction relative to the walking direction (0° = force pulls the hands along the walking direction, 180° = against it): 0°: 37.4, 45°: 37.9, 90°: 38.4, 135°: 37.5, 180°: 38.0, 225°: 37.7, 270°: 38.1, 315°: 37.7.
- Lowest cells: walk back + force az 282°, el -15° → 19 N; walk back-right + force az 75°, el +0° → 19 N; walk fwd-left + force az 86°, el +30° → 20 N; walk back-left + force az 285°, el +0° → 20 N; walk left + force az 255°, el +0° → 20 N.

### 4. Hand constraint: absolute vs relative errors (cells still upright, all walking conditions)

| force | upright | palm error (worse hand) | midpoint (common mode) | left−right vector | separation change | common-mode share of the error |
|---|---|---|---|---|---|---|
| 0 N | 100 % | 1.1 cm (p90 1.4) | 0.8 cm | 1.0 cm (p90 1.4) | 0.4 cm (p90 0.6) | 69 % |
| 10 N | 100 % | 1.2 cm (p90 1.5) | 0.7 cm | 1.2 cm (p90 1.6) | 0.5 cm (p90 0.8) | 64 % |
| 20 N | 100 % | 1.6 cm (p90 2.3) | 1.0 cm | 1.7 cm (p90 2.7) | 0.7 cm (p90 1.2) | 63 % |
| 30 N | 85 % | 2.4 cm (p90 5.1) | 1.5 cm | 2.6 cm (p90 5.3) | 1.0 cm (p90 2.6) | 63 % |
| 40 N | 44 % | 3.2 cm (p90 6.8) | 2.1 cm | 3.3 cm (p90 6.8) | 1.4 cm (p90 3.4) | 65 % |
| 50 N | 18 % | 3.7 cm (p90 6.4) | 2.5 cm | 3.7 cm (p90 6.8) | 1.5 cm (p90 3.6) | 66 % |

- First failure, median over all cells: palm error > 2 cm at 24 N, > 5 cm at 36 N; separation change > 1 cm at 25 N, > 2 cm at 34 N; left−right vector > 2 cm at 23 N; midpoint > 5 cm at 38 N; fall at 39 N.
- Cells where the absolute 2 cm limit fails first but the separation stays within 1 cm until later: 34 % (median extra force 1 N). Cells where the fall comes before the palm error passes 2 cm: 0 %.

## control (3 files, 6 replicates per cell, 184 force directions x 9 walking conditions)

### 1. Capacity per walking condition (N per hand, median over force directions)

| walking | fall | palm err > 2 cm | palm err > 5 cm | separation > 1 cm | midpoint > 5 cm | stall | static limit | fall / static (median) | directions with fall ≥ 20 / 30 / 40 N |
|---|---|---|---|---|---|---|---|---|---|
| stand | 38 | 19 | 35 | 22 | 37 | – | 52 | 0.69 | 100 / 89 / 41 % |
| fwd | 41 | 23 | 37 | 22 | 40 | 26 | 19 | 2.14 | 100 / 91 / 56 % |
| fwd-left | 41 | 23 | 36 | 22 | 39 | 21 | 19 | 2.00 | 100 / 90 / 53 % |
| left | 41 | 23 | 37 | 21 | 39 | 19 | 19 | 2.05 | 100 / 90 / 53 % |
| back-left | 40 | 22 | 36 | 23 | 38 | 26 | 19 | 2.03 | 100 / 91 / 47 % |
| back | 39 | 22 | 35 | 20 | 37 | 28 | 19 | 2.02 | 100 / 91 / 46 % |
| back-right | 40 | 22 | 36 | 21 | 39 | 21 | 19 | 1.95 | 99 / 88 / 49 % |
| right | 41 | 22 | 36 | 19 | 39 | 16 | 19 | 2.13 | 100 / 92 / 54 % |
| fwd-right | 42 | 22 | 38 | 21 | 41 | 19 | 19 | 2.05 | 100 / 90 / 58 % |

### 2. Where it fails: weak = mean fall capacity < 30 N

| walking | weak cells | regions (largest first) | singletons | isolated dips | Moran's I | neighbour contrast / noise | weak in ≥ 75 % of replicates |
|---|---|---|---|---|---|---|---|
| stand | 21 (11 %) | 8 cells (4 % of the sphere), centred az 110°, el -2°; 6 cells (3 % of the sphere), centred az 263°, el +13°; 2 cells (1 % of the sphere), centred az 95°, el +38°; +5 more | 5 | 2 (az 154°, el -30°, az 330°, el +60°) | 0.65 | 4.0 | 33 % |
| fwd | 17 (9 %) | 7 cells (4 % of the sphere), centred az 289°, el +2°; 6 cells (3 % of the sphere), centred az 108°, el +16°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +3 more | 4 | 15 (az 180°, el -60°, az 212°, el -45°, az 137°, el -30°, az 206°, el -30°) | 0.61 | 9.1 | 76 % |
| fwd-left | 18 (10 %) | 8 cells (4 % of the sphere), centred az 269°, el +0°; 7 cells (4 % of the sphere), centred az 91°, el +23°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +2 more | 3 | 9 (az 137°, el -30°, az 223°, el -30°, az 274°, el -30°, az 219°, el -15°) | 0.63 | 7.2 | 78 % |
| left | 19 (10 %) | 10 cells (5 % of the sphere), centred az 85°, el -1°; 5 cells (3 % of the sphere), centred az 297°, el -3°; 2 cells (1 % of the sphere), centred az 248°, el +0°; +2 more | 2 | 5 (az 137°, el -30°, az 291°, el -30°, az 235°, el -15°, az 255°, el +0°) | 0.66 | 6.4 | 58 % |
| back-left | 16 (9 %) | 7 cells (4 % of the sphere), centred az 268°, el +20°; 5 cells (3 % of the sphere), centred az 71°, el -0°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +3 more | 4 | 11 (az 86°, el -30°, az 137°, el -30°, az 235°, el -15°, az 150°, el +0°) | 0.64 | 5.8 | 62 % |
| back | 16 (9 %) | 6 cells (3 % of the sphere), centred az 291°, el +0°; 5 cells (3 % of the sphere), centred az 101°, el +6°; 3 cells (2 % of the sphere), centred az 61°, el +35°; +2 more | 2 | 8 (az 154°, el -30°, az 141°, el -15°, az 219°, el -15°, az 120°, el +0°) | 0.64 | 6.9 | 62 % |
| back-right | 23 (12 %) | 11 cells (6 % of the sphere), centred az 296°, el -0°; 3 cells (2 % of the sphere), centred az 86°, el -5°; 3 cells (2 % of the sphere), centred az 125°, el +15°; +5 more | 4 | 12 (az 42°, el -45°, az 154°, el -30°, az 94°, el -15°, az 235°, el -15°) | 0.64 | 7.8 | 78 % |
| right | 15 (8 %) | 6 cells (3 % of the sphere), centred az 293°, el +10°; 2 cells (1 % of the sphere), centred az 86°, el -15°; 2 cells (1 % of the sphere), centred az 243°, el -15°; +5 more | 5 | 12 (az 85°, el -45°, az 233°, el -45°, az 189°, el -30°, az 235°, el -15°) | 0.61 | 9.9 | 67 % |
| fwd-right | 19 (10 %) | 9 cells (5 % of the sphere), centred az 280°, el +10°; 5 cells (3 % of the sphere), centred az 91°, el +12°; 3 cells (2 % of the sphere), centred az 226°, el +0°; +1 more | 0 | 8 (az 223°, el -30°, az 188°, el -15°, az 225°, el +0°, az 219°, el +15°) | 0.59 | 9.4 | 74 % |

Moran's I near 1 = a smooth field (weakness comes in regions); near 0 = unrelated neighbours. Neighbour contrast / noise ≈ 1 means cell-to-cell differences are what replicate noise alone would give; ≫ 1 means real sharp features.

### 3. Walking direction

| walking | mean fall capacity over all force directions | vs average |
|---|---|---|
| fwd | 43.4 | +1.0 |
| fwd-left | 42.7 | +0.3 |
| left | 42.2 | -0.1 |
| back-left | 41.8 | -0.5 |
| back | 41.4 | -0.9 |
| back-right | 41.6 | -0.7 |
| right | 43.0 | +0.6 |
| fwd-right | 42.7 | +0.4 |

- Variance of the fall capacity over (force direction x walking direction): force direction (body frame) 82 %, walking direction 0 %, interaction 17 %, of which 3 % is explained by the force direction relative to the walking direction (45° x 30° bins).
- Near-horizontal forces (|el| ≤ 30°), mean fall capacity by force direction relative to the walking direction (0° = force pulls the hands along the walking direction, 180° = against it): 0°: 37.5, 45°: 38.7, 90°: 38.5, 135°: 37.8, 180°: 38.8, 225°: 38.5, 270°: 38.3, 315°: 38.2.
- Lowest cells: walk back-right + force az 75°, el +0° → 19 N; walk back-right + force az 235°, el +15° → 19 N; walk back-left + force az 285°, el +0° → 20 N; walk back-right + force az 235°, el -15° → 21 N; walk right + force az 274°, el +30° → 21 N.

### 4. Hand constraint: absolute vs relative errors (cells still upright, all walking conditions)

| force | upright | palm error (worse hand) | midpoint (common mode) | left−right vector | separation change | common-mode share of the error |
|---|---|---|---|---|---|---|
| 0 N | 100 % | 1.2 cm (p90 1.6) | 0.8 cm | 1.2 cm (p90 1.7) | 0.5 cm (p90 0.8) | 65 % |
| 10 N | 100 % | 1.3 cm (p90 1.8) | 0.8 cm | 1.5 cm (p90 2.0) | 0.6 cm (p90 1.1) | 61 % |
| 20 N | 100 % | 1.7 cm (p90 2.5) | 1.1 cm | 1.8 cm (p90 2.8) | 0.7 cm (p90 1.3) | 64 % |
| 30 N | 86 % | 2.5 cm (p90 5.4) | 1.6 cm | 2.6 cm (p90 5.4) | 1.1 cm (p90 2.6) | 63 % |
| 40 N | 50 % | 3.3 cm (p90 7.2) | 2.1 cm | 3.3 cm (p90 7.1) | 1.4 cm (p90 3.5) | 65 % |
| 50 N | 23 % | 3.6 cm (p90 7.6) | 2.3 cm | 3.6 cm (p90 7.3) | 1.5 cm (p90 3.9) | 66 % |

- First failure, median over all cells: palm error > 2 cm at 22 N, > 5 cm at 36 N; separation change > 1 cm at 21 N, > 2 cm at 35 N; left−right vector > 2 cm at 19 N; midpoint > 5 cm at 39 N; fall at 40 N.
- Cells where the absolute 2 cm limit fails first but the separation stays within 1 cm until later: 33 % (median extra force -1 N). Cells where the fall comes before the palm error passes 2 cm: 0 %.

## balance (3 files, 6 replicates per cell, 184 force directions x 9 walking conditions)

### 1. Capacity per walking condition (N per hand, median over force directions)

| walking | fall | palm err > 2 cm | palm err > 5 cm | separation > 1 cm | midpoint > 5 cm | stall | static limit | fall / static (median) | directions with fall ≥ 20 / 30 / 40 N |
|---|---|---|---|---|---|---|---|---|---|
| stand | 40 | 21 | 36 | 23 | 38 | – | 52 | 0.72 | 100 / 91 / 47 % |
| fwd | 43 | 22 | 38 | 23 | 41 | 18 | 19 | 2.26 | 100 / 93 / 67 % |
| fwd-left | 43 | 21 | 38 | 23 | 41 | 17 | 19 | 2.09 | 100 / 95 / 65 % |
| left | 43 | 21 | 39 | 22 | 41 | 13 | 19 | 2.21 | 100 / 94 / 65 % |
| back-left | 42 | 19 | 37 | 21 | 40 | 16 | 19 | 2.14 | 100 / 92 / 58 % |
| back | 40 | 18 | 35 | 22 | 37 | 19 | 19 | 2.04 | 100 / 94 / 48 % |
| back-right | 42 | 18 | 37 | 23 | 39 | 14 | 19 | 2.09 | 99 / 93 / 58 % |
| right | 43 | 20 | 38 | 24 | 41 | 9 | 19 | 2.21 | 100 / 95 / 60 % |
| fwd-right | 43 | 22 | 39 | 25 | 41 | 11 | 19 | 2.16 | 100 / 92 / 65 % |

### 2. Where it fails: weak = mean fall capacity < 30 N

| walking | weak cells | regions (largest first) | singletons | isolated dips | Moran's I | neighbour contrast / noise | weak in ≥ 75 % of replicates |
|---|---|---|---|---|---|---|---|
| stand | 16 (9 %) | 7 cells (4 % of the sphere), centred az 107°, el -2°; 5 cells (3 % of the sphere), centred az 254°, el +12°; 1 cells (1 % of the sphere), centred az 235°, el -15°; +3 more | 4 | 5 (az 154°, el -30°, az 45°, el +0°, az 195°, el +0°, az 296°, el +45°) | 0.65 | 4.4 | 25 % |
| fwd | 12 (7 %) | 5 cells (3 % of the sphere), centred az 111°, el +16°; 3 cells (2 % of the sphere), centred az 288°, el +10°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +3 more | 4 | 14 (az 212°, el -45°, az 137°, el -30°, az 206°, el -30°, az 235°, el -15°) | 0.57 | 9.8 | 75 % |
| fwd-left | 10 (5 %) | 4 cells (2 % of the sphere), centred az 259°, el +12°; 3 cells (2 % of the sphere), centred az 85°, el +36°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +2 more | 3 | 15 (az 169°, el -45°, az 137°, el -30°, az 223°, el -30°, az 274°, el -30°) | 0.56 | 11.3 | 90 % |
| left | 11 (6 %) | 7 cells (4 % of the sphere), centred az 90°, el +0°; 1 cells (1 % of the sphere), centred az 291°, el -30°; 1 cells (1 % of the sphere), centred az 255°, el +0°; +2 more | 4 | 10 (az 137°, el -30°, az 291°, el -30°, az 235°, el -15°, az 255°, el +0°) | 0.63 | 6.7 | 45 % |
| back-left | 14 (8 %) | 5 cells (3 % of the sphere), centred az 261°, el +15°; 3 cells (2 % of the sphere), centred az 86°, el -20°; 1 cells (1 % of the sphere), centred az 275°, el -45°; +5 more | 6 | 11 (az 86°, el -30°, az 137°, el -30°, az 235°, el -15°, az 150°, el +0°) | 0.63 | 6.3 | 64 % |
| back | 11 (6 %) | 3 cells (2 % of the sphere), centred az 288°, el -10°; 3 cells (2 % of the sphere), centred az 61°, el +35°; 1 cells (1 % of the sphere), centred az 120°, el -30°; +4 more | 5 | 9 (az 154°, el -30°, az 141°, el -15°, az 219°, el -15°, az 282°, el -15°) | 0.62 | 6.7 | 64 % |
| back-right | 13 (7 %) | 3 cells (2 % of the sphere), centred az 86°, el -5°; 3 cells (2 % of the sphere), centred az 278°, el +0°; 2 cells (1 % of the sphere), centred az 229°, el +23°; +5 more | 5 | 12 (az 154°, el -30°, az 94°, el -15°, az 141°, el -15°, az 235°, el -15°) | 0.61 | 6.7 | 62 % |
| right | 9 (5 %) | 1 cells (1 % of the sphere), centred az 94°, el -15°; 1 cells (1 % of the sphere), centred az 250°, el -15°; 1 cells (1 % of the sphere), centred az 45°, el +0°; +6 more | 9 | 11 (az 189°, el -30°, az 235°, el -15°, az 45°, el +0°, az 210°, el +0°) | 0.61 | 8.1 | 56 % |
| fwd-right | 14 (8 %) | 4 cells (2 % of the sphere), centred az 90°, el +11°; 4 cells (2 % of the sphere), centred az 261°, el +26°; 3 cells (2 % of the sphere), centred az 226°, el +0°; +2 more | 1 | 10 (az 223°, el -30°, az 188°, el -15°, az 235°, el -15°, az 282°, el -15°) | 0.53 | 9.3 | 79 % |

Moran's I near 1 = a smooth field (weakness comes in regions); near 0 = unrelated neighbours. Neighbour contrast / noise ≈ 1 means cell-to-cell differences are what replicate noise alone would give; ≫ 1 means real sharp features.

### 3. Walking direction

| walking | mean fall capacity over all force directions | vs average |
|---|---|---|
| fwd | 45.4 | +1.2 |
| fwd-left | 44.7 | +0.5 |
| left | 44.5 | +0.3 |
| back-left | 43.4 | -0.8 |
| back | 42.5 | -1.7 |
| back-right | 43.3 | -0.9 |
| right | 45.0 | +0.8 |
| fwd-right | 44.7 | +0.5 |

- Variance of the fall capacity over (force direction x walking direction): force direction (body frame) 78 %, walking direction 1 %, interaction 21 %, of which 4 % is explained by the force direction relative to the walking direction (45° x 30° bins).
- Near-horizontal forces (|el| ≤ 30°), mean fall capacity by force direction relative to the walking direction (0° = force pulls the hands along the walking direction, 180° = against it): 0°: 40.9, 45°: 41.2, 90°: 41.2, 135°: 39.8, 180°: 41.1, 225°: 40.6, 270°: 41.4, 315°: 41.1.
- Lowest cells: walk back-right + force az 75°, el +0° → 19 N; walk back-left + force az 285°, el +0° → 20 N; walk back-right + force az 235°, el +15° → 21 N; walk fwd + force az 297°, el +15° → 21 N; walk left + force az 255°, el +0° → 21 N.

### 4. Hand constraint: absolute vs relative errors (cells still upright, all walking conditions)

| force | upright | palm error (worse hand) | midpoint (common mode) | left−right vector | separation change | common-mode share of the error |
|---|---|---|---|---|---|---|
| 0 N | 100 % | 1.2 cm (p90 1.6) | 0.8 cm | 1.2 cm (p90 1.7) | 0.5 cm (p90 0.8) | 65 % |
| 10 N | 100 % | 1.3 cm (p90 1.9) | 0.8 cm | 1.3 cm (p90 2.1) | 0.5 cm (p90 0.8) | 62 % |
| 20 N | 100 % | 1.8 cm (p90 2.8) | 1.1 cm | 1.9 cm (p90 3.0) | 0.7 cm (p90 1.5) | 61 % |
| 30 N | 90 % | 2.6 cm (p90 5.7) | 1.6 cm | 2.7 cm (p90 5.9) | 1.2 cm (p90 2.9) | 62 % |
| 40 N | 58 % | 3.4 cm (p90 8.3) | 2.1 cm | 3.5 cm (p90 7.7) | 1.7 cm (p90 3.9) | 64 % |
| 50 N | 26 % | 3.8 cm (p90 8.0) | 2.4 cm | 3.8 cm (p90 7.7) | 1.9 cm (p90 4.3) | 65 % |

- First failure, median over all cells: palm error > 2 cm at 20 N, > 5 cm at 37 N; separation change > 1 cm at 23 N, > 2 cm at 34 N; left−right vector > 2 cm at 18 N; midpoint > 5 cm at 40 N; fall at 42 N.
- Cells where the absolute 2 cm limit fails first but the separation stays within 1 cm until later: 44 % (median extra force 1 N). Cells where the fall comes before the palm error passes 2 cm: 0 %.

## lrk (2 files, 4 replicates per cell, 184 force directions x 9 walking conditions)

### 1. Capacity per walking condition (N per hand, median over force directions)

| walking | fall | palm err > 2 cm | palm err > 5 cm | separation > 1 cm | midpoint > 5 cm | stall | static limit | fall / static (median) | directions with fall ≥ 20 / 30 / 40 N |
|---|---|---|---|---|---|---|---|---|---|
| stand | 41 | 17 | 37 | 18 | 39 | – | 52 | 0.75 | 100 / 93 / 53 % |
| fwd | 43 | 19 | 38 | 19 | 41 | 33 | 19 | 2.16 | 100 / 92 / 64 % |
| fwd-left | 43 | 17 | 38 | 20 | 40 | 26 | 19 | 2.10 | 100 / 91 / 59 % |
| left | 44 | 15 | 38 | 18 | 42 | 7 | 19 | 2.23 | 100 / 95 / 65 % |
| back-left | 41 | 14 | 36 | 15 | 38 | 13 | 19 | 2.17 | 100 / 91 / 52 % |
| back | 40 | 14 | 36 | 14 | 38 | 16 | 19 | 2.10 | 100 / 95 / 51 % |
| back-right | 43 | 14 | 37 | 15 | 41 | 4 | 19 | 2.11 | 99 / 93 / 59 % |
| right | 44 | 16 | 39 | 16 | 42 | 4 | 19 | 2.18 | 100 / 95 / 62 % |
| fwd-right | 44 | 18 | 39 | 19 | 42 | 18 | 19 | 2.12 | 100 / 91 / 66 % |

### 2. Where it fails: weak = mean fall capacity < 30 N

| walking | weak cells | regions (largest first) | singletons | isolated dips | Moran's I | neighbour contrast / noise | weak in ≥ 75 % of replicates |
|---|---|---|---|---|---|---|---|
| stand | 13 (7 %) | 5 cells (3 % of the sphere), centred az 105°, el +3°; 2 cells (1 % of the sphere), centred az 262°, el +0°; 1 cells (1 % of the sphere), centred az 51°, el -30°; +5 more | 6 | 4 (az 45°, el +0°, az 0°, el +45°, az 296°, el +45°, az 330°, el +60°) | 0.57 | 3.3 | 62 % |
| fwd | 15 (8 %) | 5 cells (3 % of the sphere), centred az 111°, el +16°; 3 cells (2 % of the sphere), centred az 288°, el +10°; 2 cells (1 % of the sphere), centred az 205°, el +23°; +5 more | 5 | 16 (az 180°, el -60°, az 212°, el -45°, az 137°, el -30°, az 206°, el -30°) | 0.50 | 4.7 | 87 % |
| fwd-left | 17 (9 %) | 5 cells (3 % of the sphere), centred az 258°, el +9°; 5 cells (3 % of the sphere), centred az 94°, el +34°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +6 more | 7 | 12 (az 137°, el -30°, az 274°, el -30°, az 78°, el -15°, az 141°, el +15°) | 0.53 | 3.6 | 94 % |
| left | 10 (5 %) | 4 cells (2 % of the sphere), centred az 81°, el +0°; 2 cells (1 % of the sphere), centred az 248°, el +0°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +3 more | 4 | 9 (az 212°, el -45°, az 137°, el -30°, az 0°, el -15°, az 60°, el +0°) | 0.61 | 3.1 | 50 % |
| back-left | 16 (9 %) | 7 cells (4 % of the sphere), centred az 262°, el +22°; 2 cells (1 % of the sphere), centred az 82°, el -23°; 2 cells (1 % of the sphere), centred az 319°, el -23°; +5 more | 5 | 10 (az 0°, el -45°, az 86°, el -30°, az 137°, el -30°, az 329°, el -15°) | 0.60 | 4.7 | 62 % |
| back | 9 (5 %) | 3 cells (2 % of the sphere), centred az 61°, el +35°; 2 cells (1 % of the sphere), centred az 290°, el -15°; 1 cells (1 % of the sphere), centred az 141°, el -15°; +3 more | 4 | 10 (up, az 141°, el -15°, az 219°, el -15°, az 120°, el +0°) | 0.60 | 4.3 | 89 % |
| back-right | 13 (7 %) | 3 cells (2 % of the sphere), centred az 86°, el -5°; 3 cells (2 % of the sphere), centred az 278°, el +0°; 2 cells (1 % of the sphere), centred az 229°, el +23°; +5 more | 5 | 11 (az 94°, el -15°, az 235°, el -15°, az 75°, el +0°, az 47°, el +15°) | 0.60 | 5.1 | 69 % |
| right | 10 (5 %) | 2 cells (1 % of the sphere), centred az 283°, el +30°; 1 cells (1 % of the sphere), centred az 94°, el -15°; 1 cells (1 % of the sphere), centred az 250°, el -15°; +6 more | 8 | 13 (az 180°, el -60°, az 233°, el -45°, az 189°, el -30°, az 235°, el -15°) | 0.60 | 5.6 | 80 % |
| fwd-right | 16 (9 %) | 7 cells (4 % of the sphere), centred az 271°, el +11°; 4 cells (2 % of the sphere), centred az 90°, el +11°; 3 cells (2 % of the sphere), centred az 226°, el +0°; +1 more | 0 | 8 (az 223°, el -30°, az 235°, el -15°, az 225°, el +0°, az 219°, el +15°) | 0.53 | 5.4 | 69 % |

Moran's I near 1 = a smooth field (weakness comes in regions); near 0 = unrelated neighbours. Neighbour contrast / noise ≈ 1 means cell-to-cell differences are what replicate noise alone would give; ≫ 1 means real sharp features.

### 3. Walking direction

| walking | mean fall capacity over all force directions | vs average |
|---|---|---|
| fwd | 44.3 | +0.3 |
| fwd-left | 43.5 | -0.5 |
| left | 44.3 | +0.3 |
| back-left | 43.2 | -0.8 |
| back | 43.1 | -0.9 |
| back-right | 44.1 | +0.1 |
| right | 44.9 | +0.9 |
| fwd-right | 44.5 | +0.5 |

- Variance of the fall capacity over (force direction x walking direction): force direction (body frame) 75 %, walking direction 0 %, interaction 25 %, of which 8 % is explained by the force direction relative to the walking direction (45° x 30° bins).
- Near-horizontal forces (|el| ≤ 30°), mean fall capacity by force direction relative to the walking direction (0° = force pulls the hands along the walking direction, 180° = against it): 0°: 40.4, 45°: 40.9, 90°: 40.7, 135°: 38.1, 180°: 38.8, 225°: 39.4, 270°: 40.6, 315°: 40.9.
- Lowest cells: walk back-right + force az 75°, el +0° → 19 N; walk back-left + force az 285°, el +0° → 21 N; walk fwd + force az 235°, el +15° → 21 N; walk fwd-left + force az 235°, el +15° → 22 N; walk left + force az 255°, el +0° → 22 N.

### 4. Hand constraint: absolute vs relative errors (cells still upright, all walking conditions)

| force | upright | palm error (worse hand) | midpoint (common mode) | left−right vector | separation change | common-mode share of the error |
|---|---|---|---|---|---|---|
| 0 N | 100 % | 1.5 cm (p90 1.9) | 1.0 cm | 1.5 cm (p90 2.2) | 0.5 cm (p90 0.7) | 66 % |
| 10 N | 100 % | 1.6 cm (p90 2.1) | 0.9 cm | 1.7 cm (p90 2.5) | 0.6 cm (p90 1.1) | 62 % |
| 20 N | 99 % | 2.1 cm (p90 3.0) | 1.2 cm | 2.4 cm (p90 3.2) | 1.0 cm (p90 2.0) | 61 % |
| 30 N | 89 % | 2.9 cm (p90 5.0) | 1.8 cm | 3.0 cm (p90 4.9) | 1.4 cm (p90 3.1) | 64 % |
| 40 N | 60 % | 3.8 cm (p90 7.9) | 2.4 cm | 3.9 cm (p90 7.3) | 2.0 cm (p90 4.6) | 65 % |
| 50 N | 27 % | 4.3 cm (p90 7.9) | 2.7 cm | 4.1 cm (p90 8.1) | 2.2 cm (p90 5.3) | 66 % |

- First failure, median over all cells: palm error > 2 cm at 16 N, > 5 cm at 37 N; separation change > 1 cm at 17 N, > 2 cm at 31 N; left−right vector > 2 cm at 11 N; midpoint > 5 cm at 40 N; fall at 43 N.
- Cells where the absolute 2 cm limit fails first but the separation stays within 1 cm until later: 42 % (median extra force 1 N). Cells where the fall comes before the palm error passes 2 cm: 0 %.

## lrf (2 files, 4 replicates per cell, 184 force directions x 9 walking conditions)

### 1. Capacity per walking condition (N per hand, median over force directions)

| walking | fall | palm err > 2 cm | palm err > 5 cm | separation > 1 cm | midpoint > 5 cm | stall | static limit | fall / static (median) | directions with fall ≥ 20 / 30 / 40 N |
|---|---|---|---|---|---|---|---|---|---|
| stand | 42 | 20 | 37 | 22 | 39 | – | 52 | 0.75 | 100 / 92 / 58 % |
| fwd | 44 | 22 | 39 | 18 | 42 | 30 | 19 | 2.24 | 100 / 95 / 65 % |
| fwd-left | 43 | 22 | 38 | 17 | 40 | 11 | 19 | 2.16 | 100 / 94 / 59 % |
| left | 43 | 20 | 38 | 18 | 41 | 4 | 19 | 2.19 | 100 / 94 / 59 % |
| back-left | 41 | 19 | 37 | 18 | 39 | 5 | 19 | 2.15 | 100 / 93 / 59 % |
| back | 41 | 18 | 36 | 18 | 39 | 17 | 19 | 2.10 | 100 / 93 / 54 % |
| back-right | 41 | 18 | 38 | 21 | 40 | 15 | 19 | 2.08 | 100 / 92 / 59 % |
| right | 43 | 20 | 38 | 21 | 41 | 11 | 19 | 2.26 | 100 / 93 / 62 % |
| fwd-right | 44 | 21 | 39 | 21 | 42 | 21 | 19 | 2.21 | 100 / 93 / 69 % |

### 2. Where it fails: weak = mean fall capacity < 30 N

| walking | weak cells | regions (largest first) | singletons | isolated dips | Moran's I | neighbour contrast / noise | weak in ≥ 75 % of replicates |
|---|---|---|---|---|---|---|---|
| stand | 14 (8 %) | 5 cells (3 % of the sphere), centred az 281°, el +0°; 4 cells (2 % of the sphere), centred az 96°, el +0°; 1 cells (1 % of the sphere), centred az 69°, el -30°; +4 more | 5 | 8 (az 51°, el -30°, az 154°, el -30°, az 235°, el -15°, az 45°, el +0°) | 0.62 | 5.2 | 50 % |
| fwd | 10 (5 %) | 3 cells (2 % of the sphere), centred az 101°, el +5°; 3 cells (2 % of the sphere), centred az 284°, el +5°; 1 cells (1 % of the sphere), centred az 235°, el -15°; +3 more | 4 | 15 (az 212°, el -45°, az 137°, el -30°, az 206°, el -30°, az 235°, el -15°) | 0.61 | 7.5 | 80 % |
| fwd-left | 11 (6 %) | 7 cells (4 % of the sphere), centred az 264°, el +0°; 2 cells (1 % of the sphere), centred az 95°, el +38°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +1 more | 2 | 8 (az 137°, el -30°, az 78°, el -15°, az 157°, el -15°, az 47°, el +15°) | 0.61 | 6.3 | 73 % |
| left | 11 (6 %) | 5 cells (3 % of the sphere), centred az 271°, el +0°; 4 cells (2 % of the sphere), centred az 85°, el +12°; 1 cells (1 % of the sphere), centred az 94°, el -15°; +1 more | 2 | 7 (az 137°, el -30°, az 165°, el +0°, az 47°, el +15°, az 313°, el +15°) | 0.67 | 4.7 | 64 % |
| back-left | 12 (7 %) | 6 cells (3 % of the sphere), centred az 271°, el +13°; 2 cells (1 % of the sphere), centred az 82°, el -23°; 1 cells (1 % of the sphere), centred az 329°, el -15°; +3 more | 4 | 10 (az 86°, el -30°, az 137°, el -30°, az 150°, el +0°, az 195°, el +0°) | 0.62 | 6.0 | 67 % |
| back | 13 (7 %) | 4 cells (2 % of the sphere), centred az 273°, el -4°; 3 cells (2 % of the sphere), centred az 108°, el +10°; 3 cells (2 % of the sphere), centred az 61°, el +35°; +2 more | 1 | 5 (az 154°, el -30°, az 141°, el -15°, az 51°, el +30°, az 339°, el +45°) | 0.64 | 6.4 | 62 % |
| back-right | 14 (8 %) | 4 cells (2 % of the sphere), centred az 276°, el +0°; 3 cells (2 % of the sphere), centred az 86°, el -5°; 2 cells (1 % of the sphere), centred az 106°, el +23°; +4 more | 3 | 10 (az 154°, el -30°, az 235°, el -15°, az 75°, el +0°, az 210°, el +0°) | 0.62 | 5.7 | 86 % |
| right | 13 (7 %) | 4 cells (2 % of the sphere), centred az 97°, el -4°; 2 cells (1 % of the sphere), centred az 278°, el +0°; 1 cells (1 % of the sphere), centred az 250°, el -15°; +6 more | 7 | 16 (az 21°, el -45°, az 189°, el -30°, az 78°, el -15°, az 235°, el -15°) | 0.59 | 8.0 | 62 % |
| fwd-right | 13 (7 %) | 5 cells (3 % of the sphere), centred az 111°, el +28°; 3 cells (2 % of the sphere), centred az 226°, el +0°; 3 cells (2 % of the sphere), centred az 258°, el +20°; +2 more | 2 | 6 (az 188°, el -15°, az 225°, el +0°, az 219°, el +15°, az 275°, el +45°) | 0.59 | 6.5 | 69 % |

Moran's I near 1 = a smooth field (weakness comes in regions); near 0 = unrelated neighbours. Neighbour contrast / noise ≈ 1 means cell-to-cell differences are what replicate noise alone would give; ≫ 1 means real sharp features.

### 3. Walking direction

| walking | mean fall capacity over all force directions | vs average |
|---|---|---|
| fwd | 46.3 | +1.5 |
| fwd-left | 45.1 | +0.3 |
| left | 44.7 | -0.1 |
| back-left | 44.1 | -0.7 |
| back | 43.5 | -1.3 |
| back-right | 44.1 | -0.8 |
| right | 45.6 | +0.7 |
| fwd-right | 45.4 | +0.5 |

- Variance of the fall capacity over (force direction x walking direction): force direction (body frame) 81 %, walking direction 0 %, interaction 19 %, of which 6 % is explained by the force direction relative to the walking direction (45° x 30° bins).
- Near-horizontal forces (|el| ≤ 30°), mean fall capacity by force direction relative to the walking direction (0° = force pulls the hands along the walking direction, 180° = against it): 0°: 40.9, 45°: 41.0, 90°: 41.0, 135°: 39.7, 180°: 40.9, 225°: 40.5, 270°: 41.8, 315°: 41.4.
- Lowest cells: walk back-right + force az 75°, el +0° → 20 N; walk back-left + force az 285°, el +0° → 21 N; walk left + force az 255°, el +0° → 21 N; walk back-right + force az 235°, el +15° → 22 N; walk fwd + force az 235°, el +15° → 22 N.

### 4. Hand constraint: absolute vs relative errors (cells still upright, all walking conditions)

| force | upright | palm error (worse hand) | midpoint (common mode) | left−right vector | separation change | common-mode share of the error |
|---|---|---|---|---|---|---|
| 0 N | 100 % | 1.2 cm (p90 1.4) | 0.9 cm | 1.2 cm (p90 1.4) | 0.6 cm (p90 0.9) | 69 % |
| 10 N | 100 % | 1.4 cm (p90 1.8) | 0.9 cm | 1.3 cm (p90 2.0) | 0.5 cm (p90 0.9) | 65 % |
| 20 N | 100 % | 1.9 cm (p90 3.0) | 1.2 cm | 1.9 cm (p90 3.5) | 0.8 cm (p90 1.5) | 64 % |
| 30 N | 90 % | 2.7 cm (p90 5.7) | 1.7 cm | 2.8 cm (p90 5.2) | 1.3 cm (p90 2.9) | 65 % |
| 40 N | 60 % | 3.5 cm (p90 7.5) | 2.2 cm | 3.4 cm (p90 6.7) | 1.7 cm (p90 3.6) | 66 % |
| 50 N | 29 % | 3.9 cm (p90 8.0) | 2.5 cm | 3.8 cm (p90 7.5) | 1.8 cm (p90 4.2) | 66 % |

- First failure, median over all cells: palm error > 2 cm at 20 N, > 5 cm at 38 N; separation change > 1 cm at 19 N, > 2 cm at 34 N; left−right vector > 2 cm at 20 N; midpoint > 5 cm at 40 N; fall at 43 N.
- Cells where the absolute 2 cm limit fails first but the separation stays within 1 cm until later: 37 % (median extra force -0 N). Cells where the fall comes before the palm error passes 2 cm: 0 %.

## relative_hands (1 files, 2 replicates per cell, 184 force directions x 9 walking conditions)

### 1. Capacity per walking condition (N per hand, median over force directions)

| walking | fall | palm err > 2 cm | palm err > 5 cm | separation > 1 cm | midpoint > 5 cm | stall | static limit | fall / static (median) | directions with fall ≥ 20 / 30 / 40 N |
|---|---|---|---|---|---|---|---|---|---|
| stand | 36 | 10 | 32 | 25 | 35 | – | 52 | 0.63 | 99 / 71 / 40 % |
| fwd | 45 | 11 | 37 | 21 | 41 | 28 | 19 | 2.18 | 100 / 89 / 67 % |
| fwd-left | 43 | 11 | 37 | 19 | 40 | 5 | 19 | 2.12 | 100 / 91 / 62 % |
| left | 44 | 10 | 38 | 20 | 40 | 4 | 19 | 2.16 | 99 / 91 / 65 % |
| back-left | 43 | 10 | 37 | 19 | 39 | 5 | 19 | 2.12 | 99 / 88 / 58 % |
| back | 40 | 11 | 36 | 21 | 38 | 27 | 19 | 2.18 | 99 / 89 / 52 % |
| back-right | 43 | 10 | 38 | 21 | 40 | 23 | 19 | 2.13 | 99 / 89 / 60 % |
| right | 44 | 13 | 38 | 21 | 41 | 14 | 19 | 2.14 | 99 / 89 / 61 % |
| fwd-right | 44 | 13 | 38 | 23 | 41 | 29 | 19 | 2.16 | 100 / 89 / 62 % |

### 2. Where it fails: weak = mean fall capacity < 30 N

| walking | weak cells | regions (largest first) | singletons | isolated dips | Moran's I | neighbour contrast / noise | weak in ≥ 75 % of replicates |
|---|---|---|---|---|---|---|---|
| stand | 54 (29 %) | 37 cells (20 % of the sphere), centred az 282°, el +0°; 16 cells (9 % of the sphere), centred az 113°, el +8°; 1 cells (1 % of the sphere), centred az 45°, el +0° | 1 | 5 (az 64°, el -45°, az 0°, el -30°, az 51°, el -30°, az 189°, el -30°) | 0.64 | 16.6 | 91 % |
| fwd | 20 (11 %) | 11 cells (6 % of the sphere), centred az 283°, el +6°; 2 cells (1 % of the sphere), centred az 98°, el +0°; 2 cells (1 % of the sphere), centred az 129°, el +30°; +5 more | 5 | 18 (up, az 90°, el -60°, az 212°, el -45°, az 137°, el -30°) | 0.56 | 22.9 | 95 % |
| fwd-left | 16 (9 %) | 10 cells (5 % of the sphere), centred az 268°, el +2°; 3 cells (2 % of the sphere), centred az 85°, el +36°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +2 more | 3 | 13 (az 137°, el -30°, az 274°, el -30°, az 0°, el +0°, az 47°, el +15°) | 0.57 | 49.0 | 94 % |
| left | 17 (9 %) | 8 cells (4 % of the sphere), centred az 258°, el +6°; 7 cells (4 % of the sphere), centred az 90°, el +0°; 1 cells (1 % of the sphere), centred az 291°, el -30°; +1 more | 2 | 13 (az 90°, el -60°, az 191°, el -45°, az 137°, el -30°, az 60°, el +0°) | 0.61 | 28.0 | 100 % |
| back-left | 23 (12 %) | 15 cells (8 % of the sphere), centred az 263°, el +4°; 2 cells (1 % of the sphere), centred az 82°, el -23°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +5 more | 6 | 18 (az 180°, el -75°, az 275°, el -45°, az 86°, el -30°, az 137°, el -30°) | 0.62 | 22.1 | 96 % |
| back | 20 (11 %) | 13 cells (7 % of the sphere), centred az 269°, el -2°; 3 cells (2 % of the sphere), centred az 61°, el +35°; 2 cells (1 % of the sphere), centred az 115°, el -8°; +2 more | 2 | 12 (az 106°, el -45°, az 141°, el -15°, az 219°, el -15°, az 282°, el -15°) | 0.59 | 20.0 | 90 % |
| back-right | 21 (11 %) | 8 cells (4 % of the sphere), centred az 274°, el -8°; 6 cells (3 % of the sphere), centred az 99°, el +0°; 3 cells (2 % of the sphere), centred az 262°, el +40°; +3 more | 2 | 15 (az 154°, el -30°, az 235°, el -15°, az 75°, el +0°, az 47°, el +15°) | 0.60 | 28.1 | 90 % |
| right | 20 (11 %) | 10 cells (5 % of the sphere), centred az 280°, el +13°; 3 cells (2 % of the sphere), centred az 103°, el +0°; 2 cells (1 % of the sphere), centred az 243°, el -15°; +5 more | 5 | 13 (az 180°, el -60°, az 148°, el -45°, az 188°, el -15°, az 235°, el -15°) | 0.58 | 36.3 | 90 % |
| fwd-right | 21 (11 %) | 13 cells (7 % of the sphere), centred az 282°, el +12°; 3 cells (2 % of the sphere), centred az 226°, el +0°; 2 cells (1 % of the sphere), centred az 98°, el +0°; +2 more | 1 | 9 (az 223°, el -30°, az 90°, el +0°, az 225°, el +0°, az 219°, el +15°) | 0.60 | 38.3 | 100 % |

Moran's I near 1 = a smooth field (weakness comes in regions); near 0 = unrelated neighbours. Neighbour contrast / noise ≈ 1 means cell-to-cell differences are what replicate noise alone would give; ≫ 1 means real sharp features.

### 3. Walking direction

| walking | mean fall capacity over all force directions | vs average |
|---|---|---|
| fwd | 45.4 | +1.0 |
| fwd-left | 44.5 | +0.2 |
| left | 44.9 | +0.6 |
| back-left | 44.2 | -0.1 |
| back | 43.5 | -0.8 |
| back-right | 43.9 | -0.4 |
| right | 44.0 | -0.3 |
| fwd-right | 44.2 | -0.2 |

- Variance of the fall capacity over (force direction x walking direction): force direction (body frame) 78 %, walking direction 0 %, interaction 21 %, of which 3 % is explained by the force direction relative to the walking direction (45° x 30° bins).
- Near-horizontal forces (|el| ≤ 30°), mean fall capacity by force direction relative to the walking direction (0° = force pulls the hands along the walking direction, 180° = against it): 0°: 39.7, 45°: 40.9, 90°: 40.9, 135°: 38.9, 180°: 39.8, 225°: 40.0, 270°: 40.5, 315°: 39.8.
- Lowest cells: walk left + force az 255°, el +0° → 18 N; walk back-left + force az 285°, el +0° → 19 N; walk back + force az 282°, el -15° → 19 N; walk back-right + force az 235°, el +15° → 19 N; walk right + force az 274°, el +30° → 19 N.

### 4. Hand constraint: absolute vs relative errors (cells still upright, all walking conditions)

| force | upright | palm error (worse hand) | midpoint (common mode) | left−right vector | separation change | common-mode share of the error |
|---|---|---|---|---|---|---|
| 0 N | 100 % | 1.7 cm (p90 1.9) | 1.4 cm | 1.2 cm (p90 1.4) | 0.3 cm (p90 0.6) | 80 % |
| 10 N | 100 % | 1.8 cm (p90 2.3) | 1.5 cm | 1.2 cm (p90 1.5) | 0.5 cm (p90 0.8) | 80 % |
| 20 N | 99 % | 2.4 cm (p90 3.3) | 2.0 cm | 1.5 cm (p90 2.4) | 0.9 cm (p90 1.4) | 80 % |
| 30 N | 87 % | 3.0 cm (p90 5.9) | 2.4 cm | 2.1 cm (p90 5.1) | 1.0 cm (p90 3.1) | 77 % |
| 40 N | 58 % | 3.9 cm (p90 7.9) | 3.0 cm | 2.6 cm (p90 6.4) | 1.2 cm (p90 3.5) | 78 % |
| 50 N | 29 % | 5.0 cm (p90 9.1) | 3.8 cm | 3.7 cm (p90 6.6) | 1.5 cm (p90 3.4) | 77 % |

- First failure, median over all cells: palm error > 2 cm at 11 N, > 5 cm at 37 N; separation change > 1 cm at 21 N, > 2 cm at 36 N; left−right vector > 2 cm at 27 N; midpoint > 5 cm at 40 N; fall at 43 N.
- Cells where the absolute 2 cm limit fails first but the separation stays within 1 cm until later: 80 % (median extra force 8 N). Cells where the fall comes before the palm error passes 2 cm: 0 %.

## posture_x3 (1 files, 2 replicates per cell, 184 force directions x 9 walking conditions)

### 1. Capacity per walking condition (N per hand, median over force directions)

| walking | fall | palm err > 2 cm | palm err > 5 cm | separation > 1 cm | midpoint > 5 cm | stall | static limit | fall / static (median) | directions with fall ≥ 20 / 30 / 40 N |
|---|---|---|---|---|---|---|---|---|---|
| stand | 39 | 19 | 35 | 18 | 38 | – | 52 | 0.69 | 100 / 90 / 43 % |
| fwd | 44 | 22 | 37 | 22 | 42 | 36 | 19 | 2.27 | 100 / 93 / 63 % |
| fwd-left | 43 | 21 | 37 | 19 | 41 | 5 | 19 | 2.16 | 100 / 90 / 61 % |
| left | 44 | 21 | 38 | 17 | 42 | 4 | 19 | 2.27 | 100 / 92 / 61 % |
| back-left | 43 | 19 | 37 | 15 | 41 | 4 | 19 | 2.23 | 100 / 90 / 60 % |
| back | 40 | 19 | 36 | 17 | 38 | 26 | 19 | 2.21 | 100 / 90 / 51 % |
| back-right | 43 | 18 | 37 | 19 | 41 | 28 | 19 | 2.15 | 99 / 91 / 59 % |
| right | 43 | 18 | 36 | 20 | 41 | 21 | 19 | 2.28 | 100 / 92 / 60 % |
| fwd-right | 44 | 20 | 37 | 21 | 42 | 32 | 19 | 2.25 | 100 / 91 / 66 % |

### 2. Where it fails: weak = mean fall capacity < 30 N

| walking | weak cells | regions (largest first) | singletons | isolated dips | Moran's I | neighbour contrast / noise | weak in ≥ 75 % of replicates |
|---|---|---|---|---|---|---|---|
| stand | 19 (10 %) | 9 cells (5 % of the sphere), centred az 243°, el +10°; 4 cells (2 % of the sphere), centred az 97°, el -23°; 1 cells (1 % of the sphere), centred az 296°, el -45°; +5 more | 6 | 9 (az 106°, el -45°, az 127°, el -45°, az 339°, el -45°, az 51°, el -30°) | 0.57 | 33.1 | 68 % |
| fwd | 13 (7 %) | 7 cells (4 % of the sphere), centred az 99°, el +14°; 1 cells (1 % of the sphere), centred az 137°, el -30°; 1 cells (1 % of the sphere), centred az 235°, el -15°; +4 more | 6 | 18 (az 86°, el -30°, az 137°, el -30°, az 206°, el -30°, az 110°, el -15°) | 0.53 | 59.9 | 92 % |
| fwd-left | 19 (10 %) | 9 cells (5 % of the sphere), centred az 89°, el +17°; 6 cells (3 % of the sphere), centred az 255°, el +8°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +3 more | 4 | 18 (az 85°, el -45°, az 137°, el -30°, az 223°, el -30°, az 274°, el -30°) | 0.52 | 51.3 | 95 % |
| left | 15 (8 %) | 11 cells (6 % of the sphere), centred az 91°, el -4°; 2 cells (1 % of the sphere), centred az 248°, el +0°; 1 cells (1 % of the sphere), centred az 141°, el +15°; +1 more | 2 | 11 (az 90°, el -60°, az 85°, el -45°, az 137°, el -30°, az 203°, el -15°) | 0.60 | 32.9 | 100 % |
| back-left | 18 (10 %) | 9 cells (5 % of the sphere), centred az 89°, el +3°; 6 cells (3 % of the sphere), centred az 264°, el +26°; 1 cells (1 % of the sphere), centred az 137°, el -30°; +2 more | 3 | 14 (az 275°, el -45°, az 86°, el -30°, az 137°, el -30°, az 223°, el -30°) | 0.56 | 47.5 | 89 % |
| back | 18 (10 %) | 9 cells (5 % of the sphere), centred az 79°, el +22°; 3 cells (2 % of the sphere), centred az 279°, el -5°; 3 cells (2 % of the sphere), centred az 260°, el +25°; +3 more | 3 | 8 (up, az 141°, el -15°, az 219°, el -15°, az 120°, el +0°) | 0.59 | 58.2 | 94 % |
| back-right | 17 (9 %) | 6 cells (3 % of the sphere), centred az 90°, el +5°; 5 cells (3 % of the sphere), centred az 279°, el +6°; 2 cells (1 % of the sphere), centred az 229°, el +23°; +4 more | 4 | 15 (az 154°, el -30°, az 47°, el -15°, az 94°, el -15°, az 141°, el -15°) | 0.58 | 43.6 | 100 % |
| right | 15 (8 %) | 5 cells (3 % of the sphere), centred az 276°, el +18°; 2 cells (1 % of the sphere), centred az 86°, el -15°; 2 cells (1 % of the sphere), centred az 243°, el -15°; +6 more | 6 | 14 (az 85°, el -45°, az 120°, el -30°, az 189°, el -30°, az 94°, el -15°) | 0.55 | 17.5 | 93 % |
| fwd-right | 17 (9 %) | 7 cells (4 % of the sphere), centred az 269°, el +15°; 5 cells (3 % of the sphere), centred az 91°, el +12°; 3 cells (2 % of the sphere), centred az 226°, el +0°; +1 more | 0 | 12 (az 223°, el -30°, az 188°, el -15°, az 282°, el -15°, az 219°, el +15°) | 0.50 | 36.7 | 100 % |

Moran's I near 1 = a smooth field (weakness comes in regions); near 0 = unrelated neighbours. Neighbour contrast / noise ≈ 1 means cell-to-cell differences are what replicate noise alone would give; ≫ 1 means real sharp features.

### 3. Walking direction

| walking | mean fall capacity over all force directions | vs average |
|---|---|---|
| fwd | 45.7 | +0.8 |
| fwd-left | 45.2 | +0.3 |
| left | 45.4 | +0.5 |
| back-left | 44.8 | -0.1 |
| back | 43.6 | -1.3 |
| back-right | 44.2 | -0.8 |
| right | 45.3 | +0.4 |
| fwd-right | 45.0 | +0.1 |

- Variance of the fall capacity over (force direction x walking direction): force direction (body frame) 77 %, walking direction 0 %, interaction 23 %, of which 3 % is explained by the force direction relative to the walking direction (45° x 30° bins).
- Near-horizontal forces (|el| ≤ 30°), mean fall capacity by force direction relative to the walking direction (0° = force pulls the hands along the walking direction, 180° = against it): 0°: 41.0, 45°: 42.0, 90°: 41.4, 135°: 40.4, 180°: 41.4, 225°: 41.0, 270°: 41.9, 315°: 41.5.
- Lowest cells: walk back-right + force az 75°, el +0° → 19 N; walk fwd-left + force az 86°, el +30° → 21 N; walk back-right + force az 235°, el +15° → 21 N; walk left + force az 255°, el +0° → 21 N; walk fwd + force az 90°, el +0° → 22 N.

### 4. Hand constraint: absolute vs relative errors (cells still upright, all walking conditions)

| force | upright | palm error (worse hand) | midpoint (common mode) | left−right vector | separation change | common-mode share of the error |
|---|---|---|---|---|---|---|
| 0 N | 100 % | 1.3 cm (p90 1.5) | 0.8 cm | 1.3 cm (p90 1.6) | 0.6 cm (p90 0.9) | 64 % |
| 10 N | 100 % | 1.4 cm (p90 1.7) | 0.8 cm | 1.5 cm (p90 1.9) | 0.7 cm (p90 1.0) | 61 % |
| 20 N | 100 % | 1.9 cm (p90 2.9) | 1.2 cm | 1.9 cm (p90 3.1) | 0.8 cm (p90 1.4) | 63 % |
| 30 N | 91 % | 2.8 cm (p90 5.8) | 1.8 cm | 3.0 cm (p90 6.2) | 1.2 cm (p90 3.5) | 62 % |
| 40 N | 59 % | 3.7 cm (p90 7.4) | 2.3 cm | 3.8 cm (p90 8.0) | 1.9 cm (p90 4.9) | 62 % |
| 50 N | 29 % | 4.1 cm (p90 8.9) | 2.6 cm | 4.3 cm (p90 9.2) | 2.4 cm (p90 5.6) | 62 % |

- First failure, median over all cells: palm error > 2 cm at 20 N, > 5 cm at 37 N; separation change > 1 cm at 19 N, > 2 cm at 34 N; left−right vector > 2 cm at 17 N; midpoint > 5 cm at 41 N; fall at 43 N.
- Cells where the absolute 2 cm limit fails first but the separation stays within 1 cm until later: 30 % (median extra force -2 N). Cells where the fall comes before the palm error passes 2 cm: 0 %.
