# Palm-force sweep: what the walker holds, by direction

Force per hand, both hands the same vector (heading frame, force ON the hand), ramped in over 1 s and held 9 s. 'held' = ≥ 90 % upright, mean palm error ≤ 2 cm and ≥ 0.2 m/s forward (walk); 'upright' = ≥ 90 % upright. Static = the whole-robot static limit for the same direction (analysis/wholebody_force_limits.py; walk = single support).

## BEFORE: current walker (feedforward only) (walk, 3 seed files)

| direction | held (N/hand) | upright (N/hand) | static limit | palm err / osc std / vx / pitch / ΔCoM x at 30 N | at 60 N |
|---|---|---|---|---|---|
| down | 10 | 10 | 128 | 22% up, 2.2 cm / 1.2 cm / +0.25 / +8° / -0.8 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| up | 10 | 20 | 70 | 56% up, 1.8 cm / 1.4 cm / -0.25 / -5° / -1.4 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| forward | 10 | 10 | 35 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| backward | 0 | 0 | 48 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| left | 0 | 0 | 10 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| right | 0 | 0 | 10 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-down 30 | 0 | 0 | 42 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-down 30 | 0 | 10 | 91 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-up 30 | 0 | 0 | 40 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-up 30 | 10 | 10 | 42 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-left | 0 | 10 | 20 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-left | 0 | 0 | 11 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |

- over all 42 directions: held median 0 N (min 0), upright median 10 N (min 0)

## NOW: full-info walker, it 7500 (walk, 3 seed files)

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
