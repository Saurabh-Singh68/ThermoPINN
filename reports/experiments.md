# Experiment plan and completed results

Every reported benchmark uses declared seeds, fixed whole-trajectory train/validation/test splits, explicit training budgets, and the finite-volume solution as a discretized reference. Synthetic operating trajectories, not individual points from the same trajectory, are held out. Runs record run metadata, per-term losses, wall time, device, and peak PyTorch CUDA allocation when available. The reference solver is approximate; its grid/time refinement and analytical checks are reported in `solver_refinement.csv`.

## Planned questions and controls

| Study | Hypothesis | Controlled factors | Outcomes |
|---|---|---|---|
| Data-only vs PINN | Physics losses may improve unsensed-field reconstruction | Same observations, network, split, optimizer budget | Relative L2, RMSE K, max error K, hotspot error K, runtime |
| Adam vs Adam plus L-BFGS | Quasi-Newton refinement may reduce loss at additional cost | Same model, data, seed; report extra-step budget | Test error, objective terms, wall time |
| Uniform vs residual sampling | Residual samples may concentrate PDE points in difficult regions | Same candidate pool and number of residual evaluations | Hotspot/field error and sampling overhead |
| Fixed vs EMA loss weighting | Bounded EMA magnitude weighting may balance normalized term magnitudes | Same losses, seed, network, and budget | Per-term losses, weights, test error |
| Sensor/noise sensitivity | Reconstruction depends on sensor density and measurement noise | Same operating case, sensor-count/noise factorial, repeated seeds | Unsensed-region, RMSE, hotspot, and parameter error |
| Inverse conductivity or source | One unknown may be estimable under informative transients | Other properties known; vary seed and sensor/noise design | Parameter bias, sensitivity, reconstruction error |
| Efficiency scaling | Architecture and collocation batch change cost and accuracy | Fixed epochs, same seed-specific data, CPU/CUDA paired cases | Accuracy, wall time, peak allocated CUDA memory, inference latency |

## Completed 560-run sensor/noise matrix

The configured 5-seed × 4-sensor-count × 4-noise-level × 7-method matrix completed all 560 runs with zero failures. It used seeds 7, 21, 42, 84, and 123; sensor counts 4, 8, 12, and 20; observation-noise standard deviations 0, 0.1, 0.5, and 1.0 K; and seven methods. All method comparisons share the synthetic observations and test trajectories within a condition. Runs used CPU and PyTorch 2.15.0+cpu.

EMA loss-magnitude weighting had lower mean error than fixed-weight Adam across this particular five-seed design; residual-adaptive sampling had similar error with higher runtime; and Adam+L-BFGS had an uncertain accuracy change despite 50 additional optimization steps. Data-only had the lowest average field RMSE in the tested short transient. Mean relative errors across the factorial cells were approximately 29.9% for source strength and 46.5% for conductivity. These results are specific to the synthetic configuration and do not demonstrate performance on measured cells. See `sensor_noise_study/README.md`, run-level CSV, grouped confidence intervals, manifest, and figures.

## Completed CPU/GPU efficiency study

The 96-run sweep varied four MLP layouts (16×2, 32×2, 32×3, 48×3), four collocation batches (64, 128, 256, 512), and three seeds (7, 21, 42), paired across CPU and NVIDIA RTX 3050 CUDA. It used 100 epochs per run and PyTorch 2.11.0+cu128. All runs succeeded. Mean training time was 0.698 s on CPU and 1.362 s on CUDA; paired CUDA-minus-CPU difference was +0.663 s (95% CI +0.608 to +0.719 s). Mean RMSE was 3.671 K vs 3.710 K, with paired difference +0.039 K (95% CI −0.019 to +0.097 K). The GPU was slower for this small workload, while paired error intervals overlap zero. These fixed-epoch, hardware-specific results do not imply that CPUs generally outperform GPUs. GPU utilization and peak CPU memory were not measured. Details and plots are in `efficiency_study/README.md`.

## Earlier optimization and inverse slices

Three-seed optimization and inverse studies are recorded in `optimization_study/` and `inverse_study/`. They show substantial field-reconstruction error in the 10 s extrapolation benchmark and weak conductivity recovery. In a separate noiseless 300 s inverse experiment, source strength initialized at 70% of truth had 4.34% mean relative error (95% t interval 1.14%–7.55%); conductivity error was 33.32% (95% interval 29.51%–37.12%). Do not combine these pilot values with the factorial averages: they use different conditions and budgets.

## Reproduction

From Windows PowerShell at the project root, run `.\scripts\run_full_study.ps1`. The runner executes tests and solver refinement, resumes completed sensor/noise and efficiency runs, refreshes report copies and plots, and stops on failure. Use `--limit` in `experiments/run_matrix.py` only for plumbing checks; smoke runs are not scientific evidence. The efficiency runner can be called directly:

```powershell
.\.venv\Scripts\python.exe experiments/efficiency_study.py --config configs/laptop.yaml --output results/efficiency_study --seeds 7 21 42 --epochs 100 --device both --resume
```

Do not claim one method is better beyond the reported setup and intervals. All data are synthetic. No external cell measurements, electrochemical heat-generation model, or validated engineering deployment is included.
