# Three-seed inverse parameter study

## Long-transient setup

The informative-transient configuration is `configs/inverse.yaml`: a 0.04 m square synthetic domain, 15×15 finite-volume grid, 300 s duration, 2 s steps, 12 sparse sensors, nine observation times, and zero added noise. The three training source multipliers are 0.8, 1.0, and 1.2; validation uses 0.9 and held-out testing uses 1.35. Only one parameter is estimated at a time while the others are treated as known. All estimates start at 70% of the configured ground truth and use 500 Adam epochs followed by 100 L-BFGS steps. Seeds are 7, 21, and 42.

| Unknown parameter | Estimates by seed | Relative error mean ± SD | 95% t interval |
|---|---|---:|---:|
| Source strength, true 20,000 W m⁻³ | 19,104.7; 19,401.4; 18,887.3 W m⁻³ | 4.34% ± 1.29% | 1.14%–7.55% |
| Conductivity, true 1.5 W m⁻¹ K⁻¹ | 0.9843; 1.0266; 0.9900 W m⁻¹ K⁻¹ | 33.32% ± 1.53% | 29.51%–37.12% |

The source estimate recovered the synthetic value reasonably in this noiseless, longer-transient configuration. Conductivity recovery failed: all three estimates remained far below the truth. This result shows identifiability depends on observation design and parameter sensitivity; it does not establish robust estimation under noise or multiple unknown properties. Full per-run metrics, including failures and intervals, are in `per_run.csv` and `aggregate_mean_std_ci95.csv`.

## Short-transient pilot retained for context

The laptop setup has a 10 s duration, 8 sensors, and the same source/material assumptions. With 500 Adam epochs and no L-BFGS, the source estimate had 29.74% ± 0.35% mean relative error; conductivity had 44.80% ± 3.00%. The source estimate stayed near its 70% initial guess. These runs are retained in `short_transient_per_run.csv` and `short_transient_aggregate_mean_std_ci95.csv`. Increasing transient duration and adding L-BFGS improved the source estimate in the later setup; conductivity remained poorly recovered.

## Figures

- ![Parameter recovery by seed](figures/parameter_recovery.png)
- ![Validation relative error in temperature rise](figures/relative_l2_vs_epoch.png)
- ![FDM reference, prediction, and absolute error](figures/field_reference_prediction_error.png)
- ![Test error distribution](figures/error_distribution.png)

## Reproduction

```powershell
python experiments/run_matrix.py --config configs/inverse.yaml --plan configs/experiments.yaml --output results/inverse_long_3seed --seeds 7 21 42 --methods inverse_source inverse_k --sensor-counts 12 --noise-levels 0
python experiments/plot_results.py --matrix results/inverse_long_3seed --output reports/figures/inverse_long_3seed
```
