# Palm-force sweep: what the walker holds, by direction

Force per hand, both hands the same vector (heading frame, force ON the hand), ramped in over 1 s and held 9 s. 'held' = ≥ 90 % upright, mean palm error ≤ 2 cm and ≥ 0.2 m/s forward (walk); 'upright' = ≥ 90 % upright. Static = the whole-robot static limit for the same direction (analysis/wholebody_force_limits.py; walk = single support).

## uncapped walker, walk, feedforward on (walk, 3 seed files)

| direction | held (N/hand) | upright (N/hand) | static limit | palm err / osc std / vx / pitch / ΔCoM x at 30 N | at 60 N |
|---|---|---|---|---|---|
| down | 10 | 10 | – | 22% up, 2.2 cm / 1.2 cm / +0.25 / +8° / -0.8 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| up | 10 | 20 | – | 56% up, 1.8 cm / 1.4 cm / -0.25 / -5° / -1.4 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| forward | 10 | 10 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| backward | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| left | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| right | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-down 30 | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-down 30 | 0 | 10 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-up 30 | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-up 30 | 10 | 10 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-left | 0 | 10 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-left | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |

- over all 42 directions: held median 0 N (min 0), upright median 10 N (min 0)

## uncapped walker, walk, feedforward OFF (walk, 3 seed files)

| direction | held (N/hand) | upright (N/hand) | static limit | palm err / osc std / vx / pitch / ΔCoM x at 30 N | at 60 N |
|---|---|---|---|---|---|
| down | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| up | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| forward | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| backward | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| left | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| right | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-down 30 | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-down 30 | 0 | 10 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-up 30 | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-up 30 | 0 | 10 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-left | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-left | 0 | 0 | – | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |

- over all 42 directions: held median 0 N (min 0), upright median 0 N (min 0)

## uncapped walker, stand, feedforward on (stand, 3 seed files)

| direction | held (N/hand) | upright (N/hand) | static limit | palm err / osc std / vx / pitch / ΔCoM x at 30 N | at 60 N |
|---|---|---|---|---|---|
| down | 10 | 10 | 40 | 44% up, 2.3 cm / 1.4 cm / -0.12 / +7° / -3.2 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| up | 10 | 10 | 40 | 11% up, 3.0 cm / 2.5 cm / -0.60 / -8° / -1.6 cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| forward | 0 | 0 | 40 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| backward | 0 | 0 | 40 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| left | 0 | 0 | 40 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| right | 0 | 0 | 40 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-down 30 | 0 | 0 | 40 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-down 30 | 0 | 0 | 40 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-up 30 | 0 | 0 | 40 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-up 30 | 0 | 0 | 40 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| fwd-left | 0 | 0 | 40 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |
| back-left | 0 | 0 | 40 | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm | 0% up, nan cm / nan cm / +nan / +nan° / +nan cm |

- over all 42 directions: held median 0 N (min 0), upright median 0 N (min 0)
