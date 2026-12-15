# Full sensor-count and noise study

## Preregistered question

How do sparse sensor count and additive measurement noise affect full-field reconstruction, hotspot error, optimization cost, and single-parameter recovery in the synthetic 2D conduction benchmark? The primary hypotheses were that denser sensors would reduce field error, higher observation noise would degrade data-driven fits, and residual adaptation might improve difficult-region accuracy at added cost. These hypotheses were not treated as results before running the matrix.

## Protocol

The complete configured design contains 560 runs:

- Five seeds: 7, 21, 42, 84, 123.
- Four sensor counts: 4, 8, 12, 20.
- Four observation noise standard deviations: 0, 0.1, 0.5, 1.0 K.
- Seven methods: data-only, fixed-weight Adam PINN, Adam plus 50 L-BFGS steps, residual-adaptive PINN, bounded EMA loss weighting, inverse source strength, and inverse conductivity.
- Each run used the same config, trajectory split, test source multiplier, and evaluation grid within its seed/sensor/noise cell. Methods within a cell shared the same generated observations and sensor positions.
- Each forward model used 500 Adam epochs. L-BFGS steps add compute and are disclosed; inverse fits used 100 L-BFGS steps.
- The test trajectory uses the held-out source multiplier 1.35. This tests uniform source-strength conditioning in one idealized PDE only.
- All 560 runs completed; failures: 0. The recorded matrix ran with PyTorch 2.15.0+cpu on CPU.

The complete per-run CSV, grouped means/stds/95% t intervals, failure log, and run manifest are in this directory. Figure scripts are reproducible with:

    .venv\Scripts\python.exe experiments/plot_sensitivity.py --matrix results/full_sensor_noise_matrix --output reports/sensor_noise_study/figures

## Descriptive averages over the full 80-cell grid

Each method has 80 runs in this table (5 seeds × 4 sensor counts × 4 noise levels). These are marginal means over different experimental conditions; they are descriptive and are not a substitute for the paired seed analysis below.

| Method | RMSE (K) | Relative L2 in temperature rise | Hotspot error (K) | Training time (s) |
|---|---:|---:|---:|---:|
| Data-only | 0.317 | 3.284 | 0.766 | 0.728 |
| Adam PINN | 3.172 | 32.824 | 4.353 | 3.161 |
| Adam + L-BFGS | 2.232 | 23.089 | 2.482 | 3.399 |
| Residual-adaptive PINN | 3.169 | 32.791 | 4.427 | 4.242 |
| EMA adaptive loss | 2.423 | 25.069 | 2.806 | 3.143 |
| Inverse source | 0.496 | 5.130 | 0.609 | 3.744 |
| Inverse conductivity | 2.114 | 21.873 | 2.455 | 3.754 |

Absolute-field RMSE is small for the data-only fit partly because the short transient has a small temperature rise. Its rise-normalized error remains large. The PINN methods also have large rise-normalized error. This is a weak reconstruction regime, not evidence that physics constraints are generally harmful.

## Paired seed-level method contrasts

For each seed, the metric was first averaged across the 16 fixed sensor/noise cells. The table reports the paired mean difference over five seed-level summaries and a two-sided 95% Student-t interval. Negative error differences favor the method named first; time differences are seconds. The intervals are based on five independent seeds and remain imprecise.

| Contrast (first minus second) | RMSE difference (K), 95% CI | Rise-relative L2 difference, 95% CI | Time difference (s), 95% CI |
|---|---:|---:|---:|
| Adam PINN − data-only | +2.855 [0.151, 5.559] | +29.540 [1.558, 57.522] | +2.433 [2.344, 2.521] |
| Adam+L-BFGS − Adam | −0.941 [−2.471, 0.589] | −9.735 [−25.564, 6.094] | +0.238 [0.217, 0.260] |
| Residual-adaptive − Adam | −0.003 [−0.102, 0.096] | −0.034 [−1.057, 0.989] | +1.081 [1.036, 1.126] |
| EMA adaptive loss − Adam | −0.750 [−1.147, −0.352] | −7.755 [−11.871, −3.640] | −0.018 [−0.056, 0.020] |

Within this tested factorial, EMA magnitude weighting lowered mean errors relative to fixed-weight Adam at comparable measured wall time. This result is specific to the chosen synthetic problem, 500-epoch budget, noise/sensor levels, and five seeds. L-BFGS showed a directionally lower error but the interval includes zero and it used extra optimization steps. Residual-adaptive sampling did not show a measurable accuracy gain here and cost about 1.08 s more per seed-averaged run.

## Sensor and noise findings

At zero added noise, the data-only RMSE averaged 0.283 K with four sensors and 0.147 K with twenty sensors. At 1.0 K noise, those means were 0.599 K and 0.333 K respectively. More sensors helped this baseline in the tested cells, while added noise worsened error. The result is empirical for this random sensor layout and the held-out source trajectory.

For the fixed-weight PINN, RMSE remained high: with eight sensors it averaged 3.436 K at zero noise and 3.421 K at 1.0 K noise. The nearly unchanged error does not establish noise robustness; the large error suggests this training configuration was already dominated by other optimization or model errors. The heatmaps show all four noise levels and all sensor counts per method.

## Inverse parameter findings

Averaging each seed over its 16 sensor/noise cells gave:

| Estimated parameter | Mean absolute relative error | SD across five seeds | 95% t interval |
|---|---:|---:|---:|
| Source strength | 29.86% | 0.41% | 29.36%–30.37% |
| Conductivity | 46.51% | 5.05% | 40.25%–52.78% |

Estimates varied little across noise and sensor conditions in this 10 s transient and were systematically biased low. This is evidence that these inverse hooks do not recover the parameters reliably in the short transient. It is not a noise-robustness result. The separate 300 s noiseless pilot recovered source strength more accurately but still did not demonstrate conductivity recovery; see reports/inverse_study/.

## Interpretation and limits

- The data-only baseline had the lowest marginal field error in this short-transient matrix, but all methods had substantial error relative to the small temperature rise.
- EMA loss weighting improved error relative to fixed-weight Adam within this particular five-seed design. It is a bounded loss-magnitude heuristic, not gradient balancing.
- L-BFGS incurred extra optimization steps; its modest observed error reduction was uncertain.
- Residual sampling added compute without a demonstrated field-accuracy improvement in this design.
- The inverse source and conductivity results are weak; the short transient is not sufficiently informative for reliable recovery here.
- Symmetric t intervals are not constrained to the nonnegative metric range. A negative lower bound for a positive error metric reflects uncertainty from five seeds and should not be read as a physically possible negative error.
- Matrix wall times are CPU-only and machine-specific. CUDA utilization and GPU memory were unavailable in these runs; the separate efficiency study reports accelerator measurements only when the CUDA build is available.
- All data are synthetic and solver-generated. The matrix does not establish performance on real cells, electrochemical heat generation, different geometries, or cooling systems.

## Artifact map

- per_run.csv: all 560 run-level rows.
- aggregate_mean_std_ci95.csv: 112 sensor/noise/method cells with seed-based means, SDs, counts, and 95% t intervals.
- failures.csv: empty failure table with schema retained.
- experiment_manifest.json: seeds, methods, config, run counts, and limits.
- figures/: RMSE, rise-relative error, hotspot error, training-time, and parameter-error heatmaps.
- The other full-study figures are in reports/full_study/figures/.

