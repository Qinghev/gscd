# Nonseparable Solver-Control Comparison

| System | Solver | max iters | tol | max rho_F | median iters | max epsilon_omega | max epsilon_fb | rollout MSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| double_pendulum | fixed | 5 | 1.000e-06 | 7.047e-05 | 5.0 | 8.909e-04 | 1.370e-03 | 6.075e-02 |
| double_pendulum | fixed | 8 | 1.000e-08 | 2.785e-07 | 8.0 | 9.880e-06 | 3.101e-06 | 6.073e-02 |
| double_pendulum | fixed | 12 | 1.000e-10 | 6.035e-10 | 10.0 | 4.534e-08 | 6.719e-09 | 6.074e-02 |
| double_pendulum | fixed | 20 | 1.000e-12 | 4.479e-14 | 12.0 | 1.489e-08 | 7.377e-13 | 6.074e-02 |
| double_pendulum | newton | 8 | 1.000e-10 | 7.507e-11 | 2.0 | 1.956e-08 | 5.828e-10 | 6.074e-02 |
| spherical_pendulum | fixed | 5 | 1.000e-06 | 5.942e-06 | 4.0 | 3.553e-05 | 4.378e-05 | 1.148e-03 |
| spherical_pendulum | fixed | 8 | 1.000e-08 | 3.116e-08 | 5.0 | 2.531e-07 | 2.686e-08 | 1.158e-03 |
| spherical_pendulum | fixed | 12 | 1.000e-10 | 1.685e-11 | 7.0 | 1.129e-07 | 1.452e-11 | 1.158e-03 |
| spherical_pendulum | fixed | 20 | 1.000e-12 | 9.083e-15 | 8.0 | 1.129e-07 | 2.216e-13 | 1.158e-03 |
| spherical_pendulum | newton | 8 | 1.000e-10 | 7.336e-11 | 1.0 | 1.129e-07 | 2.832e-10 | 1.158e-03 |
