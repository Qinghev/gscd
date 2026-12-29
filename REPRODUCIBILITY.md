# Reproducibility protocol

## Environment

Create the Python environment from `requirements.txt` or `environment.yml`.
The artifact host Python, package, CUDA, cuDNN, and GPU versions are recorded
in `results/sisc_current/artifact_manifest.json`. This legacy directory name is
retained for artifact identity; it does not identify the target journal.

All reported models use float64, hidden width 128, rollout windows of length
10, stride 10, batch size 32, Adam, and five seeds numbered 0 through 4.
Per-checkpoint saved arguments in the artifact manifest are authoritative when
a model-specific setting differs from these shared values. GSC-HNN, HNN, and
NODE use tanh activations. The archived HNN-Implicit checkpoints use GELU.
The implementation in `src/model.py` retains GELU to match the architecture
of these checkpoints.

## Active benchmarks

| System | Residual branch | Epoch cap | Test ICs | Rollout steps |
| --- | --- | ---: | ---: | ---: |
| FPUT-beta | position dependent | 200 | 12 | 20,000 |
| Toda lattice | position dependent | 200 | 16 | 2,000 |
| phi4 lattice | position dependent | 200 | 16 | 2,000 |
| Double pendulum | full state | 500 | 10 | 1,000 |
| Spherical pendulum | full state | 500 | 20 | 1,000 |

Benchmark-specific commands and result filenames are listed in
`experiments/<system>/README.md`.

## Solver controls

The full-state residual branch starts from an explicit-Euler predictor and
then applies a fixed-point realization of implicit midpoint. In batched
execution, convergence is tracked independently for each state, so a state's
returned iterate does not depend on the other states in its batch.

In `src/model.py`, `implicit_max_iters` counts midpoint corrections.
The total number of updates includes one Euler predictor. The first
stopping test compares the first correction with the predictor using the
absolute Euclidean norm of the increment.

| Setting | Maximum corrections | Maximum total updates | Tolerance |
| --- | ---: | ---: | ---: |
| Current training default | 5 | 6 | `1e-6` |
| Spherical pendulum (Table 2, Figure 4) and Table 3 baseline | 4 | 5 | `1e-6` |
| Table 3 tighter solve | 11 | 12 | `1e-10` |

For Table 3, use the `total_5` and `total_12` rows of
`results/finite_iteration/M1_audit.csv`. To repeat the audit on 256 states
per system with the seed-0 checkpoints and eight tangent pairs, run

```bash
mkdir -p tmp/check
python scripts/M1_audit.py --repo . --compare-counts --fd-pairs 8 \
  --out tmp/check/M1_audit.csv --states-out tmp/check/M1_states.csv
```

The V3 fixed-point controls count total updates. Their archived JSON
files use other sample sizes. The residual-stage Frobenius norm in the
V3 audit differs from the full-step spectral norm in Table 3.

## Seed statistics

Average over initial conditions within each seed first. For MSE and
energy drift, `evaluate_multi_ic.py` uses the population standard deviation
across seeds for Toda and phi4 (Table 1, `ddof=0`) and the sample standard
deviation for the pendula (`ddof=1`).

## Periodic coordinate error

All manuscript-facing endpoint evaluators use the same shortest-arc state
difference. Both double pendulum angles are wrapped to `[-pi, pi)`. For the
spherical pendulum, only the azimuth `phi` is periodic; the polar coordinate
`theta` is not wrapped. Use `results/multi_ic_pendula_wrapped_5seed.json` for
the double pendulum endpoints and `results/spherical_pendulum/rollouts.csv`
for the revised spherical pendulum results.

## Training

The multiseed driver reads model settings from the released checkpoints.
It saves new weights and logs under
`checkpoints/<system>/<model>/multiseed_rerun/seed_<n>/`.
Add `--use_existing` to evaluate the archived weights in `multiseed/`
without retraining. For FPUT, both training and benchmark evaluation
prefer `data/fput/test_recurrence.pt` when available.

```bash
python scripts/run_multiseed_study.py \
  --systems fput toda phi4 \
  --models gscd hnn node gsympnet \
  --seeds 0 1 2 3 4 --device cuda:0

python scripts/run_multiseed_study.py \
  --systems double_pendulum spherical_pendulum \
  --models gscd hnn hnn_implicit node gsympnet \
  --seeds 0 1 2 3 4 --device cuda:0
```

Retraining validates the statistical protocol but is not expected to recreate
bit-identical weights.

## Exact reproduction boundary

The released GSC-HNN and HNN-Implicit pendulum checkpoints predate
per-state stopping and omit the original iteration limit. Long double
pendulum reruns can differ from the archived trajectories.

Exact numerical reproduction of the archived results requires the released
tensors and checkpoints. The legacy FPUT and double pendulum generators did not
record the random seed used for the primary tensors, so regenerating those
datasets is not bit-equivalent. The current generators use explicit seeds; the
FPUT generator also replaces the legacy duplicated validation trajectory with
independent validation initial conditions. Those corrections define a new
training protocol and do not retroactively reproduce the archived checkpoints.
All archived data files and 125 checkpoints have byte size and SHA-256 recorded
in the artifact manifest.

Run the package-integrity gate before evaluation:

```bash
python scripts/verify_release.py --require-artifacts
```

A `PASS` verifies the released code, data, checkpoints, solver controls,
experiment indexes, and absence of host specific absolute workspace paths.
