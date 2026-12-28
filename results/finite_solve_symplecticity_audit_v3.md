# Finite-Solve Symplecticity Audit

The table audits the deployed finite fixed-point realization of the non-separable GSC-HNN branch.

| System | Checkpoint | Samples | max rho_F | median iters | max epsilon_omega | max epsilon_fb |
|---|---:|---:|---:|---:|---:|---:|
| Double pendulum | `checkpoints/double_pendulum/gscd/multiseed/seed_0/best.pt` | 128 | 1.228e-04 | 5.0 | 3.770e-03 | 2.432e-03 |
| Spherical pendulum | `checkpoints/spherical_pendulum/gscd/multiseed/seed_0/best.pt` | 128 | 5.942e-06 | 4.0 | 3.650e-05 | 4.378e-05 |

Definitions: rho_F is the normalized implicit-midpoint residual of the residual substep; epsilon_omega is the randomized symplectic-form residual of the full terminated one-step map; epsilon_fb is the forward-backward residual of the full terminated one-step map. Both map defects are unnormalized, matching the manuscript definitions.

## Residual Jacobian identity check

The stage input is the Cayley half-step image of each sampled full-step input. The observed active count is then replayed as a smooth fixed-count map. All displayed matrix norms are Frobenius norms. The identity check does not establish exact symplecticity or adaptive-branch stability. The JSON reports value agreement with the deployed full step and batch-to-single agreement.

| System | Samples | max identity gap | max symplectic defect | max residual Jacobian norm |
|---|---:|---:|---:|---:|
| Double pendulum | 16 | 1.473e-15 | 9.537e-03 | 6.081e-03 |
| Spherical pendulum | 16 | 1.143e-15 | 1.477e-04 | 5.235e-04 |

Identity: P^T J P - J = Z^T J R + R^T J Z with P = D M_h, R = D r_h, Z = (I+P)/2. The identity gap is the max over states of ||LHS - RHS||_F. Agreement at the floating-point scale checks this algebraic identity; it does not imply that either side vanishes. A scale-aware gap is also stored in the JSON.
