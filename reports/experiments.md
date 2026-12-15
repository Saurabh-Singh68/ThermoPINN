# Experiment plan and controls

All benchmarks must use immutable configs, declared seeds, fixed train/validation/test trajectory IDs, and record wall-clock time and peak CUDA allocation. The current generator repeats one operating condition; condition generalization is not yet represented.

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
