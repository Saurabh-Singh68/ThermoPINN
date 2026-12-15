# ThermoPINN research study report

## Scope and summary

ThermoPINN is a reproducible research prototype for reconstructing a synthetic 2D temperature field from sparse sensors while fitting a simplified transient heat equation. It is not a full electrochemical battery model or an engineering-validated estimator.

The finite-volume reference, data-only baseline, coordinate PINN, Adam and Adam/L-BFGS optimizers, residual-adaptive collocation, bounded EMA loss-magnitude weighting, sparse sensor/noise experiments, inverse source/conductivity hooks, API, and dashboard are implemented. The configured 560-run sensor/noise factorial and 96-run CPU/RTX 3050 architecture/collocation sweep both completed without failed runs. Eighteen automated tests pass. The numerical solver shows the expected second-order refinement for the tested smooth Fourier mode.

The evidence does not show the PINN outperforming the data-only model in the tested short transient. The data-only baseline had the lowest mean RMSE in the factorial, but its temperature-rise-normalized field error remained high. EMA magnitude weighting improved average error over fixed Adam in that specific design; residual-based sampling did not show a measurable accuracy benefit, and L-BFGS improvement remained uncertain with extra optimizer steps. In the laptop efficiency sweep, CUDA was slower than CPU for this small automatic-differentiation workload, with overlapping paired accuracy intervals. These are condition-specific synthetic results.

## Completed 560-run sensor/noise matrix

The design used seeds 7, 21, 42, 84, and 123; sensor counts 4, 8, 12, and 20; noise standard deviations 0, 0.1, 0.5, and 1.0 K; and seven methods. Each cell shares data and held-out trajectories across methods. The matrix ran on CPU using PyTorch 2.15.0+cpu. All 560 jobs completed without failures.

Paired method contrasts first average each seed across the 16 sensor/noise cells, then form differences across the five seeds. Negative error differences favor the first method:

| Contrast (first minus second) | RMSE difference (K), 95% CI | Rise-relative L2 difference, 95% CI | Runtime difference (s), 95% CI |
|---|---:|---:|---:|
| Adam PINN − data-only | +2.855 [0.151, 5.559] | +29.540 [1.558, 57.522] | +2.433 [2.344, 2.521] |
| Adam+L-BFGS − Adam | −0.941 [−2.471, 0.589] | −9.735 [−25.564, 6.094] | +0.238 [0.217, 0.260] |
| Residual-adaptive − Adam | −0.003 [−0.102, 0.096] | −0.034 [−1.057, 0.989] | +1.081 [1.036, 1.126] |
| EMA adaptive loss − Adam | −0.750 [−1.147, −0.352] | −7.755 [−11.871, −3.640] | −0.018 [−0.056, 0.020] |

The intervals use five independent seeds and apply only to this fixed design. They are not a general claim about PINNs. The inverse hooks estimated one positive parameter at a time; factorial mean absolute relative errors were about 29.9% for source strength and 46.5% for conductivity in this short 10 s transient. The full protocol, per-run results, aggregate intervals, manifest, and heatmaps are in `../sensor_noise_study/`.

## Completed CPU/GPU architecture and collocation sweep

The sweep crossed four MLP layouts (width/depth 16×2, 32×2, 32×3, 48×3), four collocation batch sizes (64, 128, 256, 512), three seeds (7, 21, 42), and CPU/CUDA. It used 100 epochs per run on seed-matched data and PyTorch 2.11.0+cu128. All 96 runs succeeded. The GPU was an NVIDIA RTX 3050 Laptop GPU with 6 GB reported memory.

| Device | Runs | RMSE (K), mean | Rise-relative L2, mean | Hotspot error (K), mean | Training time (s), mean | Inference (ms/trajectory), mean |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 48 | 3.671 | 37.983 | 6.211 | 0.698 | 4.20 |
| RTX 3050 CUDA | 48 | 3.710 | 38.390 | 6.248 | 1.362 | 4.80 |

Across 48 matched architecture/batch/seed comparisons, CUDA-minus-CPU mean training time was +0.663 s (95% CI +0.608 to +0.719 s). The paired RMSE difference was +0.039 K (95% CI −0.019 to +0.097 K), which includes zero. Thus, the GPU was slower for this small workload, while the benchmark does not resolve a device accuracy difference. It uses fixed epochs rather than equal time or energy. PyTorch peak allocated memory averaged 18.9 MB on CUDA (17.6–22.9 MB); this is not total GPU board memory. GPU utilization and peak CPU memory were not measured. See `../efficiency_study/` for the complete protocol, CSV tables, manifest, and plots.

## Earlier optimization and inverse studies

The separate three-seed, zero-noise optimization slice used eight sensors, 500 Adam epochs, and 50 extra L-BFGS steps for the hybrid method. Mean RMSEs were 0.279 K for data-only, 4.727 K for Adam PINN, 3.085 K for Adam+L-BFGS, 4.666 K for residual-adaptive sampling, and 3.685 K for EMA weighting. The data-only temperature-rise-normalized error was still large; those initial figures do not supersede the full factorial.

A 300 s noiseless inverse experiment with 12 sensors and three seeds estimated one unknown at a time. Source strength initialized at 70% of truth had 4.34% mean relative error (95% t interval 1.14%–7.55%). Conductivity error was 33.32% (95% interval 29.51%–37.12%). These results show a more informative long transient can help source recovery under this idealized setup, but do not establish robust parameter identification. See `../optimization_study/` and `../inverse_study/`.

## Solver verification

The cell-centered finite-volume reference uses Crank–Nicolson time integration. An insulated Fourier-mode test gives spatial RMSE values 0.002328, 0.0005835, and 0.0001459 K at 8, 16, and 32 cells per dimension, respectively, consistent with approximately second-order spatial convergence. Time-refinement errors against a semi-discrete mode are 7.84e−6, 1.96e−6, 4.90e−7, and 1.22e−7 K for steps 2, 1, 0.5, and 0.25 s. A discrete Robin-boundary energy check and cooling test are also covered by automated tests. These checks support the tested cases, not every possible boundary configuration.

## Figures

![Reference, data-only prediction, and absolute error](figures/field_reference_prediction_error.png)

![Full matrix training time versus test RMSE](figures/training_time_vs_accuracy.png)

![Full matrix error distributions](figures/error_distribution.png)

![Full matrix loss histories](figures/loss_vs_epoch.png)

![Full matrix validation rise-relative error histories](figures/relative_l2_vs_epoch.png)

![Sensor/noise RMSE heatmaps](../sensor_noise_study/figures/heatmap_rmse.png)

![Sensor/noise hotspot-error heatmaps](../sensor_noise_study/figures/heatmap_hotspoterror.png)

![CPU/GPU accuracy against cost](../efficiency_study/figures/accuracy_vs_training_time.png)

## Scientific and deployment limits

- All fields and observations are synthetic and generated from a discretized solver. No experimental battery dataset is included.
- The domain is homogeneous and isotropic with constant properties and a uniform source; the held-out operating condition varies only the uniform source multiplier.
- The model omits electrochemical heat generation, layered anisotropy, tabs, interfaces, aging, and detailed cooling hardware.
- Material settings are explicitly listed assumptions for a software benchmark, not claimed properties of a commercial battery.
- FDM output is a discretized reference, not exact physical truth.
- Inverse studies estimate only one parameter at a time while other properties are known. Conductivity identifiability remains weak.
- The short-transient reconstruction errors are large, and no PINN accuracy advantage was demonstrated.
- Timing is from one laptop/software stack; Colab and other devices were not benchmarked.
- API and dashboard are research prototypes, not validated engineering tools.

The reports preserve individual run results and failed-run logs; the 560-run and 96-run studies each had zero failures. For reproduction, run `.\scripts\run_full_study.ps1` from the project root. A two-run limit is only a smoke test.
