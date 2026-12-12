# Palm-force sweep: what the walker holds, by direction

Force per hand, both hands the same vector (heading frame, force ON the hand), ramped in over 1 s and held 9 s. 'held' = ≥ 90 % upright, mean palm error ≤ 2 cm and ≥ 0.2 m/s forward (walk); 'upright' = ≥ 90 % upright. Static = the whole-robot static limit for the same direction (analysis/wholebody_force_limits.py; walk = single support).

## final walk (walk, 3 seed files)

| direction | held (N/hand) | upright (N/hand) | static limit | palm err / osc std / vx / pitch / ΔCoM x at 30 N | at 60 N |
|---|---|---|---|---|---|
| down | 0 | 45 | 128 | 100% up, 1.5 cm / 1.1 cm / -0.08 / -3° / -5.6 cm | 11% up, 4.5 cm / 3.3 cm / -0.40 / -14° / -10.6 cm |
| up | 30 | 30 | 70 | 100% up, 1.0 cm / 0.7 cm / +0.26 / +23° / +6.9 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| forward | 0 | 20 | 35 | 22% up, 2.0 cm / 1.8 cm / +0.50 / -16° / -14.3 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| backward | 20 | 20 | 48 | 56% up, 1.9 cm / 1.0 cm / +0.20 / +37° / +14.7 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| left | 0 | 10 | 10 | 11% up, 2.9 cm / 2.8 cm / +0.34 / +6° / -4.1 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| right | 10 | 20 | 10 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-down 30 | 0 | 20 | 42 | 67% up, 1.7 cm / 1.6 cm / -0.04 / -19° / -16.7 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-down 30 | 30 | 30 | 91 | 100% up, 1.6 cm / 0.8 cm / +0.31 / +28° / +9.5 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-up 30 | 20 | 30 | 40 | 100% up, 1.6 cm / 0.9 cm / +0.08 / +40° / +14.8 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-up 30 | 20 | 30 | 42 | 100% up, 2.3 cm / 1.8 cm / +0.84 / -10° / -8.4 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-left | 0 | 20 | 20 | 33% up, 2.7 cm / 2.2 cm / +0.65 / -1° / -8.1 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-left | 10 | 20 | 11 | 11% up, 2.2 cm / 2.1 cm / -0.21 / +32° / +6.3 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |

- over all 42 directions: held median 10 N (min 0), upright median 20 N (min 10)

## final stand (stand, 3 seed files)

| direction | held (N/hand) | upright (N/hand) | static limit | palm err / osc std / vx / pitch / ΔCoM x at 30 N | at 60 N |
|---|---|---|---|---|---|
| down | 30 | 30 | 130 | 100% up, 1.5 cm / 1.2 cm / -0.28 / -2° / -5.8 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| up | 30 | 30 | 80 | 100% up, 1.1 cm / 0.6 cm / +0.06 / +23° / +7.6 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| forward | 20 | 20 | 35 | 22% up, 1.4 cm / 1.2 cm / -0.02 / -18° / -17.1 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| backward | 20 | 20 | 51 | 56% up, 2.1 cm / 0.9 cm / +0.07 / +38° / +14.9 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| left | 10 | 10 | 45 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| right | 10 | 10 | 45 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-down 30 | 20 | 20 | 42 | 33% up, 1.9 cm / 1.6 cm / -0.30 / -20° / -18.3 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-down 30 | 30 | 30 | 96 | 100% up, 1.6 cm / 0.7 cm / +0.13 / +29° / +10.2 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-up 30 | 20 | 20 | 42 | 56% up, 2.1 cm / 1.1 cm / +0.03 / +41° / +16.5 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-up 30 | 20 | 20 | 42 | 67% up, 2.3 cm / 2.1 cm / +0.80 / -11° / -6.3 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-left | 10 | 10 | 40 | 33% up, 2.8 cm / 2.6 cm / +0.63 / -4° / -5.5 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-left | 20 | 20 | 49 | 33% up, 3.1 cm / 3.0 cm / -0.24 / +24° / +4.3 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |

- over all 42 directions: held median 20 N (min 10), upright median 20 N (min 10)

## final walk, 1-step obs delay (walk, 3 seed files)

| direction | held (N/hand) | upright (N/hand) | static limit | palm err / osc std / vx / pitch / ΔCoM x at 30 N | at 60 N |
|---|---|---|---|---|---|
| down | 0 | 30 | 128 | 100% up, 1.6 cm / 1.3 cm / -0.09 / -3° / -5.8 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| up | 30 | 30 | 70 | 100% up, 1.1 cm / 0.9 cm / +0.22 / +23° / +6.6 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| forward | 0 | 20 | 35 | 22% up, 2.5 cm / 2.3 cm / +0.64 / -15° / -13.1 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| backward | 20 | 20 | 48 | 44% up, 2.0 cm / 1.4 cm / +0.31 / +36° / +16.0 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| left | 0 | 10 | 10 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| right | 0 | 10 | 10 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-down 30 | 0 | 30 | 42 | 100% up, 2.1 cm / 1.9 cm / +0.09 / -21° / -16.0 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-down 30 | 30 | 30 | 91 | 100% up, 1.5 cm / 0.9 cm / +0.32 / +28° / +9.7 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-up 30 | 20 | 20 | 40 | 89% up, 1.7 cm / 1.1 cm / +0.07 / +40° / +14.5 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-up 30 | 20 | 20 | 42 | 89% up, 2.5 cm / 2.2 cm / +0.76 / -11° / -9.1 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-left | 0 | 10 | 20 | 11% up, 3.3 cm / 3.2 cm / +0.75 / +2° / -7.0 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-left | 10 | 20 | 11 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |

- over all 42 directions: held median 0 N (min 0), upright median 20 N (min 10)

## it7500 walk (walk, 3 seed files)

| direction | held (N/hand) | upright (N/hand) | static limit | palm err / osc std / vx / pitch / ΔCoM x at 30 N | at 60 N |
|---|---|---|---|---|---|
| down | 0 | 30 | 128 | 100% up, 1.2 cm / 1.0 cm / -0.24 / +4° / -7.0 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| up | 30 | 30 | 70 | 100% up, 1.0 cm / 0.6 cm / +0.28 / +21° / +6.9 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| forward | 0 | 20 | 35 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| backward | 20 | 20 | 48 | 56% up, 2.0 cm / 1.2 cm / +0.17 / +36° / +15.0 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| left | 0 | 10 | 10 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| right | 10 | 20 | 10 | 11% up, 3.0 cm / 2.8 cm / +0.56 / +8° / +0.5 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-down 30 | 0 | 20 | 42 | 56% up, 1.7 cm / 1.3 cm / +0.03 / -15° / -16.3 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-down 30 | 10 | 30 | 91 | 100% up, 1.6 cm / 0.8 cm / +0.17 / +30° / +9.0 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-up 30 | 0 | 20 | 40 | 67% up, 1.7 cm / 1.4 cm / -0.16 / +36° / +12.4 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-up 30 | 20 | 30 | 42 | 100% up, 2.4 cm / 2.1 cm / +0.98 / -7° / -6.5 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-left | 0 | 20 | 20 | 44% up, 2.6 cm / 2.2 cm / +0.58 / -5° / -9.4 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-left | 0 | 20 | 11 | 33% up, 3.1 cm / 3.1 cm / -0.06 / +24° / +6.8 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |

- over all 42 directions: held median 0 N (min 0), upright median 20 N (min 10)
