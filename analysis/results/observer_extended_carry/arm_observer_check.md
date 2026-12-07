# Hand-force observability from joint data (plain MuJoCo, fixed base)

Errors are |F_hat - F| in N per hand (mean over both hands and 10 bias/noise draws). 'clean' = perfect encoders and torques; 'noisy' = encoder bias U(+-0.015) rad + 5% torque noise. Static = quasi-static LS; dynamic = adds M*qdd from finite-differenced velocity.

## static observer

| posture | dir | F (N) | sensors | steady | 20 ms | 50 ms | 100 ms | 200 ms | impulse mean | impulse max | 100 ms after impulse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| extended_carry | vertical | 10 | clean | 0.18 | 9.9 | 11.5 | 3.7 | 8.2 | 8.7 | 12.2 | 10.4 |
| extended_carry | vertical | 10 | noisy | 3.37 | 10.6 | 12.1 | 4.5 | 9.4 | 8.9 | 16.4 | 10.8 |
| extended_carry | vertical | 20 | clean | 0.48 | 20.6 | 25.1 | 6.6 | 21.5 | 18.4 | 26.4 | 20.2 |
| extended_carry | vertical | 20 | noisy | 5.16 | 20.8 | 25.5 | 8.6 | 19.8 | 17.0 | 30.1 | 20.9 |
| extended_carry | vertical | 30 | clean | 0.95 | 32.1 | 40.8 | 7.3 | 39.2 | 28.6 | 42.7 | 29.9 |
| extended_carry | vertical | 30 | noisy | 5.15 | 31.4 | 42.0 | 8.7 | 38.9 | 29.2 | 50.1 | 29.3 |
| extended_carry | vertical | 40 | clean | 1.03 | 44.3 | 58.9 | 5.3 | 58.0 | 39.3 | 61.5 | 39.2 |
| extended_carry | vertical | 40 | noisy | 6.65 | 44.9 | 58.9 | 11.2 | 56.8 | 40.6 | 72.6 | 39.8 |
| extended_carry | lateral | 10 | clean | 0.08 | 10.5 | 8.1 | 2.8 | 5.9 | 7.5 | 10.6 | 9.1 |
| extended_carry | lateral | 10 | noisy | 2.59 | 10.3 | 7.5 | 3.2 | 6.3 | 8.1 | 13.0 | 8.7 |
| extended_carry | lateral | 20 | clean | 0.13 | 20.8 | 15.9 | 6.5 | 13.5 | 14.9 | 21.1 | 18.5 |
| extended_carry | lateral | 20 | noisy | 3.57 | 20.1 | 15.4 | 6.4 | 13.9 | 15.3 | 22.9 | 18.1 |
| extended_carry | lateral | 30 | clean | 0.19 | 30.7 | 23.1 | 11.1 | 24.6 | 22.2 | 31.4 | 27.2 |
| extended_carry | lateral | 30 | noisy | 5.48 | 31.3 | 24.8 | 12.4 | 22.6 | 21.9 | 32.6 | 28.0 |
| extended_carry | lateral | 40 | clean | 0.18 | 40.2 | 29.6 | 18.0 | 39.0 | 29.3 | 41.5 | 33.9 |
| extended_carry | lateral | 40 | noisy | 5.76 | 40.3 | 29.3 | 18.7 | 42.8 | 29.2 | 43.0 | 34.3 |
| extended_carry | mixed | 10 | clean | 0.05 | 5.0 | 3.6 | 0.9 | 3.1 | 3.4 | 6.7 | 3.8 |
| extended_carry | mixed | 10 | noisy | 2.64 | 5.8 | 5.0 | 2.9 | 3.7 | 4.5 | 8.0 | 4.7 |
| extended_carry | mixed | 20 | clean | 0.12 | 9.9 | 6.8 | 0.8 | 6.6 | 6.4 | 13.2 | 7.1 |
| extended_carry | mixed | 20 | noisy | 3.08 | 10.4 | 7.9 | 3.0 | 7.3 | 7.2 | 14.0 | 7.2 |
| extended_carry | mixed | 30 | clean | 0.18 | 14.7 | 9.6 | 0.4 | 10.4 | 9.1 | 19.9 | 10.2 |
| extended_carry | mixed | 30 | noisy | 3.33 | 14.9 | 10.0 | 3.7 | 11.3 | 10.1 | 21.8 | 10.7 |
| extended_carry | mixed | 40 | clean | 0.25 | 19.4 | 12.0 | 1.7 | 14.3 | 11.5 | 26.5 | 13.0 |
| extended_carry | mixed | 40 | noisy | 3.50 | 19.8 | 12.8 | 3.8 | 14.6 | 12.2 | 27.3 | 13.0 |

## dynamic observer

| posture | dir | F (N) | sensors | steady | 20 ms | 50 ms | 100 ms | 200 ms | impulse mean | impulse max | 100 ms after impulse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| extended_carry | vertical | 10 | clean | 0.01 | 2.2 | 0.5 | 0.8 | 0.3 | 1.5 | 7.5 | 0.3 |
| extended_carry | vertical | 10 | noisy | 3.38 | 3.3 | 3.2 | 3.8 | 3.9 | 3.7 | 10.1 | 2.1 |
| extended_carry | vertical | 20 | clean | 0.04 | 4.9 | 1.1 | 2.0 | 0.6 | 3.2 | 15.0 | 0.7 |
| extended_carry | vertical | 20 | noisy | 5.13 | 5.2 | 5.2 | 4.6 | 7.9 | 5.2 | 16.7 | 2.7 |
| extended_carry | vertical | 30 | clean | 0.05 | 8.0 | 1.9 | 3.6 | 0.7 | 5.3 | 22.6 | 1.0 |
| extended_carry | vertical | 30 | noisy | 5.11 | 7.2 | 3.6 | 8.7 | 7.0 | 7.8 | 25.4 | 3.3 |
| extended_carry | vertical | 40 | clean | 0.09 | 11.6 | 2.8 | 5.7 | 0.5 | 7.8 | 30.3 | 1.3 |
| extended_carry | vertical | 40 | noisy | 6.56 | 12.1 | 5.6 | 10.9 | 6.8 | 10.8 | 33.1 | 5.0 |
| extended_carry | lateral | 10 | clean | 0.00 | 0.5 | 0.5 | 0.6 | 0.4 | 0.8 | 4.7 | 0.3 |
| extended_carry | lateral | 10 | noisy | 2.61 | 1.8 | 2.3 | 2.6 | 2.2 | 2.5 | 7.2 | 2.5 |
| extended_carry | lateral | 20 | clean | 0.01 | 1.3 | 0.9 | 1.2 | 1.3 | 1.5 | 9.2 | 0.8 |
| extended_carry | lateral | 20 | noisy | 3.56 | 2.9 | 3.1 | 3.3 | 3.7 | 3.8 | 11.5 | 3.3 |
| extended_carry | lateral | 30 | clean | 0.02 | 2.4 | 1.3 | 2.0 | 2.7 | 2.4 | 13.5 | 1.5 |
| extended_carry | lateral | 30 | noisy | 5.44 | 3.4 | 4.0 | 4.6 | 6.6 | 4.4 | 14.1 | 3.4 |
| extended_carry | lateral | 40 | clean | 0.01 | 3.8 | 2.0 | 2.9 | 3.8 | 3.5 | 17.6 | 2.9 |
| extended_carry | lateral | 40 | noisy | 5.78 | 4.1 | 3.7 | 5.2 | 12.0 | 5.1 | 19.6 | 4.1 |
| extended_carry | mixed | 10 | clean | 0.00 | 0.9 | 0.3 | 0.3 | 0.1 | 0.7 | 4.6 | 0.2 |
| extended_carry | mixed | 10 | noisy | 2.64 | 2.9 | 3.0 | 2.7 | 2.3 | 2.7 | 6.8 | 2.5 |
| extended_carry | mixed | 20 | clean | 0.01 | 2.0 | 0.7 | 0.8 | 0.2 | 1.5 | 9.1 | 0.3 |
| extended_carry | mixed | 20 | noisy | 3.05 | 3.6 | 3.3 | 3.0 | 3.1 | 2.8 | 10.4 | 2.1 |
| extended_carry | mixed | 30 | clean | 0.01 | 3.4 | 1.2 | 1.3 | 0.2 | 2.5 | 13.7 | 0.5 |
| extended_carry | mixed | 30 | noisy | 3.34 | 4.2 | 3.0 | 4.0 | 3.3 | 3.8 | 13.8 | 2.3 |
| extended_carry | mixed | 40 | clean | 0.02 | 5.1 | 1.8 | 1.9 | 0.2 | 3.6 | 18.1 | 0.6 |
| extended_carry | mixed | 40 | noisy | 3.48 | 5.2 | 3.8 | 3.9 | 3.3 | 4.9 | 20.5 | 1.9 |
