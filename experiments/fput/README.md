
- Branch: position dependent residual.
- Training budget: 200 epochs, seeds 0--4.
- Primary evaluation: 12 recurrence-aware held-out initial conditions and
  20,000 saved steps.
- Generator: `src/generate_fput.py`.
- Recurrence test generator: `scripts/generate_fput_recurrence_test.py`.
- Evaluator: `scripts/evaluate_fput_recurrence.py`.
- Figure 1: `results/figures/fput/fput_reference_window.pdf`.
- Table 4: `results/gsympnet_fput_recurrence_5seed.json`. For each seed,
  average the raw metrics over indices 0–5 (pure mode 1) or 0–11 (all).
  Report the five-seed mean for each group and the sample standard
  deviation for the pure group.

Figure 1 uses the reference tensor alone. The first command pools all
12 trajectories in windows of 10 time units. The other two commands
evaluate and plot separate event diagnostics. No reference trajectory
reaches the departure threshold. The legacy archive does not specify a
versioned peak definition.

```bash
python scripts/plot_fput_reference_window.py --out tmp/check/figures
python scripts/evaluate_fput_recurrence.py --models gscd hnn node gsympnet \
  --seeds 0 1 2 3 4 --device cuda:0 \
  --output_stem fput_event_diagnostics
python scripts/plot_fput_recurrence_profile.py --input results/fput_event_diagnostics.json
```

The released tensors are authoritative because the legacy training generator
did not record the random seed used for the primary data.
