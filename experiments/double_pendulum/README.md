# Double pendulum

- Branch: residual depending on the full state with finite fixed-point midpoint solve.
- Current training default: Euler predictor and up to 5 corrections at `1e-6`.
- Training budget: 500 epochs, seeds 0--4.
- Primary evaluation: 10 held-out initial conditions and 1,000 saved steps.
- Generator: `src/generate_double_pendulum.py`.
- Common endpoint evaluator: `scripts/evaluate_multi_ic.py`; both angular
  differences are wrapped to `[-pi, pi)`.
- Shadowing evaluator: `scripts/evaluate_double_pendulum_shadowing.py`.
- Time-curve evaluator: `scripts/evaluate_double_pendulum_time_curves.py`.
- Strict fixed-checkpoint audit: predictor and up to 11 corrections at `1e-10`.
- Primary archives: `results/multi_ic_pendula_wrapped_5seed.json`,
  `results/gsympnet_double_pendulum_shadowing_5seed.json`, and
  `results/double_pendulum_time_curves_5seed.json`.

Figure 3(c) uses the fraction below the threshold at each time. The archived
time curves store this under `shadow_survival_tau050_mean`. New runs use
`instantaneous_below_tau050_mean` for this fraction and reserve the survival
field for trajectories that have stayed below the threshold throughout.

```bash
python scripts/evaluate_multi_ic.py \
  --systems double_pendulum \
  --models gscd hnn hnn_implicit node gsympnet \
  --seeds 0 1 2 3 4 --device cuda:0 \
  --output_stem double_pendulum_endpoints_rerun
python scripts/evaluate_double_pendulum_shadowing.py \
  --models gscd hnn hnn_implicit node gsympnet \
  --seeds 0 1 2 3 4 --device cuda:0 \
  --output_stem double_pendulum_shadowing_5seed
python scripts/evaluate_double_pendulum_time_curves.py --device cuda:0 \
  --output_stem double_pendulum_time_curves_revised
```

The released tensors are authoritative because the legacy generator did not
record the random seed used for the primary data.
