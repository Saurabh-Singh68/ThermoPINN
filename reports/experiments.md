# Experiment plan and controls

All benchmarks must use immutable configs, declared seeds, fixed train/validation/test trajectory IDs, and record wall-clock time and peak CUDA allocation. The generator accepts explicit heat-source multipliers and saves them with each whole-trajectory split. Laptop/Colab configs use source strength as a fourth dimensionless conditioning input; held-out source multipliers are excluded from training. This only probes generalization with respect to uniform source strength in the assumed homogeneous PDE.

| Study | Hypothesis | Controlled factors | Outcomes |
|---|---|---|---|
| Data-only vs PINN | Physics losses may improve unsensed-field reconstruction | Same observations, network, split, optimizer budget | Relative L2, RMSE K, max error K, hotspot error K, runtime |
| Adam vs Adam plus L-BFGS | Quasi-Newton refinement may reduce loss at additional cost | Same model, data, seed and total-budget disclosure | Test error, objective terms, wall time |
| Uniform vs residual sampling | Residual samples may concentrate PDE points in difficult regions | Same candidate pool and number of residual evaluations | Hotspot/field error and sampling overhead |
| Fixed vs EMA magnitude-balanced losses | Bounded adaptive weights may keep normalized term magnitudes comparable | Same loss definitions, seed, network and budget | Per-term losses, effective weights, test error |
| Sensor/noise sensitivity | Reconstruction error will depend on sensor density and observation noise | Fixed locations or declared layout seeds, same operating condition | Unsensed-region and hotspot error |
| Inverse k or source | A single unknown parameter may be estimated under informative transients | Hold other properties fixed; vary initial guesses and sensor times | Parameter bias, sensitivity, reconstruction error |
| Efficiency scaling | More collocation points may trade cost for field accuracy | Device, batch size, model, seed, dtype | Accuracy, wall time, peak memory, inference latency |

Repeat with multiple seeds and report means, standard deviations, and confidence intervals when justified. Include failed runs. Do not claim a method is better without those results. Reference solver discretization error requires grid and timestep refinement and a manufactured-solution check before interpreting PINN-reference error as physical error.

The executable matrix runner is `experiments/run_matrix.py`. It writes per-run checkpoints and metadata, `per_run.csv`, `failures.csv`, and grouped mean/std/95% t-interval summaries. Validation relative L2 is computed only on the validation split during training; the test split is used by the final evaluator. `experiments/plot_results.py` consumes the matrix output and creates loss, validation-error, field/error, error-distribution, time/accuracy, and GPU-memory figures. Use `--limit` only for software plumbing checks and label such output as smoke data. The configured sweep is computationally expensive; run restricted slices on a laptop and reserve the full factorial for a separately budgeted run.

Initial three-seed slices are recorded in `reports/optimization_study/` and `reports/inverse_study/`. They show substantial field-reconstruction errors for all compared approaches in the 10 s extrapolation study, and poor conductivity recovery in the inverse study. These are preliminary, CPU-only, noiseless results for a synthetic domain. The full sensor/noise/efficiency matrix has not been completed.
