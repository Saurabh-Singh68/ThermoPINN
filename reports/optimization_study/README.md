# Three-seed optimization slice

## Protocol

This is a controlled slice of the larger experiment plan, not the full factorial. It uses `configs/laptop.yaml`, 8 sensors, zero added observation noise, source multipliers 0.8/1.0/1.2 for training, 0.9 for validation, and 1.35 for testing. The test trajectory therefore tests source-strength extrapolation beyond the training interval. Seeds are 7, 21, and 42; sensor locations are sampled from each seed. All runs use the same 32-wide, 2-hidden-layer network and 500 Adam epochs. Adam+L-BFGS adds 50 L-BFGS iterations. The reference is the configured finite-volume solver.

The runs executed on CPU with PyTorch 2.15.0+cpu. CUDA memory is unavailable for these runs. There were no failed runs. Training time includes the configured training method; the L-BFGS run therefore has extra optimizer work. One held-out source trajectory is evaluated per seed.

## Results

Values are mean ± sample standard deviation across three seeds. `Relative L2 rise` normalizes error by the reference temperature rise above ambient; the ordinary relative L2 on absolute kelvin is retained in the CSV but is misleading when the 298 K offset is much larger than the rise.

| Method | Test RMSE (K) | Relative L2 rise | Hotspot error (K) | Training time (s) |
|---|---:|---:|---:|---:|
| Data-only | 0.279 ± 0.084 | 2.89 ± 0.87 | 0.832 | 1.20 |
| Standard PINN, Adam | 4.727 ± 2.558 | 48.92 ± 26.46 | 7.075 | 2.64 |
| Adam + L-BFGS | 3.085 ± 1.562 | 31.92 ± 16.16 | 3.556 | 2.91 |
| Residual-adaptive collocation | 4.666 ± 2.472 | 48.28 ± 25.58 | 7.077 | 3.52 |
| EMA loss-magnitude weighting | 3.685 ± 2.221 | 38.13 ± 22.98 | 4.572 | 2.69 |

The 95% t intervals for relative L2 rise are wide at n=3: data-only [0.73, 5.04], Adam [-16.82, 114.66], Adam+L-BFGS [-8.22, 72.07], residual-adaptive [-15.26, 111.82], and EMA weighting [-18.97, 95.23]. These conventional symmetric intervals are not constrained to nonnegative values; their width reflects the small, variable sample. Per-run data and all metrics/intervals are in `per_run.csv` and `aggregate_mean_std_ci95.csv`.

For this exact extrapolation case, the data-only baseline has the lowest mean RMSE, while its error is still about 2.9 times the norm of the small thermal rise. All tested PINN variants perform poorly, and variability does not support a general optimizer ranking. Adam+L-BFGS and EMA weighting have lower mean errors than fixed-weight Adam here, but their intervals overlap broadly. Residual-adaptive sampling costs more wall time and shows no accuracy gain in this slice. This is evidence of a PINN optimization/generalization failure on this setup, not a claim about PINNs generally.

## Figures

- ![Training loss curves](figures/loss_vs_epoch.png)
- ![Validation relative error in temperature rise](figures/relative_l2_vs_epoch.png)
- ![FDM reference, prediction, and absolute error](figures/field_reference_prediction_error.png)
- ![Field error distribution](figures/error_distribution.png)
- ![Training time versus test RMSE](figures/training_time_vs_accuracy.png)
- ![GPU memory versus collocation batch](figures/gpu_memory_vs_batch.png) (CPU runs; CUDA values unavailable)

## Reproduction

```powershell
python experiments/run_matrix.py --config configs/laptop.yaml --plan configs/experiments.yaml --output results/optimization_3seed --seeds 7 21 42 --methods data_only pinn_adam pinn_adam_lbfgs residual_adaptive adaptive_loss --sensor-counts 8 --noise-levels 0
python experiments/plot_results.py --matrix results/optimization_3seed --output reports/figures/optimization_3seed
```
