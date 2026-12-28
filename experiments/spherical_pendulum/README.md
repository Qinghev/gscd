- Branch: residual depending on the full state with finite fixed-point midpoint solve.
- Current training default: Euler predictor and up to 5 corrections at `1e-6`.
- Training budget: 500 epochs, seeds 0--4.
- Primary evaluation: 20 held-out initial conditions and 1,000 saved steps.
- Generator: `src/generate_spherical_pendulum.py`.
- Evaluator: `scripts/evaluate_spherical_pendulum_meridian.py`.
- Evaluated quantities: rollout MSE, conserved momentum, meridian section,
  return map, and crossing count.
- Periodic state error wraps only the azimuth `phi`; the polar angle `theta`
  is not treated as a `2*pi`-periodic coordinate.
- Section crossings use each trajectory's initial meridian,
  `phi - phi_initial = 0 mod 2*pi`, with positive orientation and the initial
  crossing excluded.
- Manuscript dot-plot renderer:
  `scripts/plot_spherical_pendulum_metric_dotplot.py`.
- Strict fixed-checkpoint audit: predictor and up to 11 corrections at `1e-10`.
- Table 2 and Figure 4 use `results/spherical_pendulum/rollouts.csv`.
  The two `*spherical_pendulum_meridian_5seed.json` files are older runs.
  Use 4 corrections after the predictor (5 total updates) at `1e-6`.
- The five-seed GSC-no-split and HNN-Symp checkpoints used in the reported
  comparison are included in the release manifest.
- Pre-rendered manuscript figure:
  `results/figures/spherical_pendulum/spherical_pendulum_metric_dotplot_with_gsympnet_5seed.pdf`.

In a clean checkout, run `python scripts/plot_spherical_pendulum_metric_dotplot.py`
to redraw the three manuscript panels from the CSV. To reproduce the
same figure and the accompanying `figure4_values.csv` in a separate directory, run

```bash
python scripts/plot_spherical_pendulum_metric_dotplot.py \
  --rollouts results/spherical_pendulum/rollouts.csv --output-dir tmp/check/figure4
```

To evaluate the checkpoints and plot the new results, run both commands below.

```bash
python scripts/evaluate_spherical_pendulum_meridian.py \
  --models gscd gscd_nosplit hnn hnn_implicit hnn_symp node gsympnet \
  --seeds 0 1 2 3 4 --device cuda:0 \
  --corrections 4 --output_stem spherical_pendulum_revised
python scripts/plot_spherical_pendulum_metric_dotplot.py \
  --inputs results/spherical_pendulum_revised.json
```
