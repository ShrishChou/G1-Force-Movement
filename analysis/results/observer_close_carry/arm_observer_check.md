# Hand-force observability from joint data (plain MuJoCo, fixed base)

Errors are |F_hat - F| in N per hand (mean over both hands and 10 bias/noise draws). 'clean' = perfect encoders and torques; 'noisy' = encoder bias U(+-0.015) rad + 5% torque noise. Static = quasi-static LS; dynamic = adds M*qdd from finite-differenced velocity.

## static observer

| posture | dir | F (N) | sensors | steady | 20 ms | 50 ms | 100 ms | 200 ms | impulse mean | impulse max | 100 ms after impulse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| close_carry | vertical | 10 | clean | 0.05 | 4.2 | 5.2 | 2.4 | 3.4 | 4.5 | 6.8 | 5.2 |
| close_carry | vertical | 10 | noisy | 1.33 | 4.5 | 5.5 | 2.6 | 3.5 | 4.5 | 7.4 | 5.4 |
| close_carry | vertical | 20 | clean | 0.09 | 8.1 | 10.1 | 4.2 | 7.8 | 8.7 | 13.6 | 9.7 |
| close_carry | vertical | 20 | noisy | 1.88 | 8.2 | 10.2 | 4.7 | 7.7 | 8.4 | 14.3 | 9.9 |
| close_carry | vertical | 30 | clean | 0.16 | 11.6 | 15.1 | 5.4 | 12.5 | 12.6 | 20.4 | 13.5 |
| close_carry | vertical | 30 | noisy | 1.89 | 11.6 | 15.8 | 5.0 | 12.5 | 12.8 | 20.7 | 13.4 |
| close_carry | vertical | 40 | clean | 0.19 | 14.7 | 15.6 | 15.3 | 17.2 | 16.4 | 27.2 | 17.6 |
| close_carry | vertical | 40 | noisy | 2.37 | 15.0 | 15.7 | 16.1 | 16.6 | 17.0 | 27.7 | 17.5 |
| close_carry | lateral | 10 | clean | 0.01 | 7.0 | 4.3 | 1.1 | 3.8 | 4.4 | 8.9 | 4.7 |
| close_carry | lateral | 10 | noisy | 1.11 | 7.0 | 4.4 | 1.4 | 4.1 | 4.6 | 9.3 | 4.6 |
| close_carry | lateral | 20 | clean | 0.03 | 13.9 | 8.3 | 2.4 | 8.0 | 8.6 | 17.9 | 9.4 |
| close_carry | lateral | 20 | noisy | 1.44 | 13.8 | 8.1 | 2.5 | 8.1 | 8.7 | 18.2 | 9.4 |
| close_carry | lateral | 30 | clean | 0.04 | 20.6 | 12.1 | 4.2 | 12.7 | 12.7 | 26.8 | 13.7 |
| close_carry | lateral | 30 | noisy | 1.79 | 20.8 | 12.4 | 4.8 | 12.3 | 12.8 | 27.2 | 13.8 |
| close_carry | lateral | 40 | clean | 0.03 | 27.3 | 15.9 | 7.0 | 17.5 | 16.7 | 35.8 | 17.3 |
| close_carry | lateral | 40 | noisy | 1.80 | 27.2 | 15.9 | 7.2 | 17.9 | 16.9 | 36.1 | 17.3 |
| close_carry | mixed | 10 | clean | 0.01 | 4.5 | 2.3 | 0.9 | 2.3 | 2.8 | 7.5 | 2.5 |
| close_carry | mixed | 10 | noisy | 1.29 | 4.6 | 2.8 | 1.7 | 2.5 | 3.2 | 8.1 | 2.7 |
| close_carry | mixed | 20 | clean | 0.02 | 9.1 | 4.4 | 1.7 | 4.7 | 5.5 | 15.0 | 4.7 |
| close_carry | mixed | 20 | noisy | 1.53 | 9.1 | 4.8 | 2.6 | 5.0 | 5.7 | 15.4 | 4.7 |
| close_carry | mixed | 30 | clean | 0.03 | 13.9 | 6.4 | 2.6 | 7.3 | 8.1 | 22.5 | 6.8 |
| close_carry | mixed | 30 | noisy | 1.85 | 13.9 | 6.4 | 3.1 | 7.8 | 8.2 | 23.5 | 7.0 |
| close_carry | mixed | 40 | clean | 0.04 | 19.0 | 8.2 | 3.7 | 10.1 | 10.7 | 30.1 | 8.8 |
| close_carry | mixed | 40 | noisy | 1.93 | 19.0 | 8.6 | 4.0 | 10.2 | 10.8 | 30.4 | 8.8 |

## dynamic observer

| posture | dir | F (N) | sensors | steady | 20 ms | 50 ms | 100 ms | 200 ms | impulse mean | impulse max | 100 ms after impulse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| close_carry | vertical | 10 | clean | 0.00 | 1.5 | 0.4 | 0.4 | 0.1 | 0.9 | 3.9 | 0.2 |
| close_carry | vertical | 10 | noisy | 1.34 | 1.9 | 1.5 | 1.5 | 1.3 | 1.7 | 4.6 | 1.0 |
| close_carry | vertical | 20 | clean | 0.01 | 2.9 | 0.9 | 1.0 | 0.2 | 1.8 | 7.8 | 0.4 |
| close_carry | vertical | 20 | noisy | 1.88 | 3.2 | 2.1 | 1.8 | 2.2 | 2.5 | 8.4 | 1.0 |
| close_carry | vertical | 30 | clean | 0.01 | 4.4 | 1.6 | 1.7 | 0.1 | 2.9 | 11.6 | 0.6 |
| close_carry | vertical | 30 | noisy | 1.89 | 4.2 | 2.9 | 3.1 | 2.0 | 3.8 | 12.6 | 1.2 |
| close_carry | vertical | 40 | clean | 0.02 | 6.0 | 2.5 | 1.6 | 0.4 | 3.8 | 15.3 | 0.8 |
| close_carry | vertical | 40 | noisy | 2.39 | 6.3 | 2.9 | 3.3 | 2.6 | 4.8 | 16.1 | 1.6 |
| close_carry | lateral | 10 | clean | 0.00 | 0.6 | 0.4 | 0.4 | 0.1 | 0.5 | 1.5 | 0.3 |
| close_carry | lateral | 10 | noisy | 1.11 | 1.2 | 1.1 | 1.2 | 1.1 | 1.1 | 2.3 | 1.1 |
| close_carry | lateral | 20 | clean | 0.00 | 1.2 | 0.9 | 0.8 | 0.4 | 1.1 | 2.9 | 0.7 |
| close_carry | lateral | 20 | noisy | 1.44 | 1.8 | 1.6 | 1.6 | 1.4 | 1.8 | 3.7 | 1.4 |
| close_carry | lateral | 30 | clean | 0.00 | 1.8 | 1.5 | 1.5 | 0.7 | 1.7 | 4.2 | 1.2 |
| close_carry | lateral | 30 | noisy | 1.80 | 2.2 | 2.1 | 2.2 | 2.0 | 2.2 | 4.6 | 1.6 |
| close_carry | lateral | 40 | clean | 0.00 | 2.5 | 2.5 | 2.3 | 0.9 | 2.6 | 5.4 | 2.0 |
| close_carry | lateral | 40 | noisy | 1.80 | 2.9 | 2.8 | 2.8 | 2.8 | 2.9 | 5.9 | 2.2 |
| close_carry | mixed | 10 | clean | 0.00 | 1.0 | 0.4 | 0.2 | 0.0 | 0.6 | 2.8 | 0.2 |
| close_carry | mixed | 10 | noisy | 1.29 | 1.7 | 1.4 | 1.4 | 1.3 | 1.4 | 3.3 | 1.2 |
| close_carry | mixed | 20 | clean | 0.00 | 2.0 | 1.0 | 0.5 | 0.1 | 1.4 | 5.6 | 0.3 |
| close_carry | mixed | 20 | noisy | 1.53 | 2.5 | 1.8 | 1.6 | 1.5 | 2.0 | 6.2 | 1.1 |
| close_carry | mixed | 30 | clean | 0.00 | 3.1 | 1.8 | 0.9 | 0.1 | 2.2 | 8.3 | 0.5 |
| close_carry | mixed | 30 | noisy | 1.85 | 3.4 | 2.4 | 2.4 | 1.9 | 2.5 | 8.4 | 1.2 |
| close_carry | mixed | 40 | clean | 0.00 | 4.2 | 2.7 | 1.3 | 0.2 | 3.1 | 10.9 | 0.6 |
| close_carry | mixed | 40 | noisy | 1.93 | 4.4 | 3.3 | 2.1 | 1.7 | 3.9 | 11.8 | 1.2 |
