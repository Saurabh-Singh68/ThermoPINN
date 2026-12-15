# ThermoPINN project architecture and delivery plan

## Project goal

Build and evaluate a reproducible research prototype that reconstructs synthetic transient temperature fields from sparse measurements while regularizing predictions with a heat-transfer PDE. The intended use is a research demonstration of scientific ML and software engineering. No experimental battery-cell data or electrochemical model is included.

The detailed governing-equation derivation, units, solver assumptions, parameter registry, literature context, and measured solver checks are in [the technical report](technical_report.md). The source and workflow diagrams are in [architecture.mmd](architecture.mmd) and [workflow.mmd](workflow.mmd).

## Architecture

The reference generator solves a two-dimensional finite-volume heat equation on a rectangular homogeneous domain. It saves reference fields, grid/time coordinates, sensor positions, noisy sensor values, operating-condition labels, and ground-truth synthetic parameters. Splits are by complete source-condition trajectory to prevent points from the same field entering both training and evaluation.

The training path loads only training sensor observations, draws PDE, initial, and Robin-boundary samples, computes automatic-differentiation residuals, optimizes a Tanh coordinate MLP, and checkpoints weights plus configuration and metadata. Validation trajectories monitor field error during fitting; test trajectories are reserved for final evaluation. The API and dashboard load explicit checkpoints and label all output as prototype results.

Core modules are separated by responsibility:

- physics/: finite-volume reference solver, PDE and Robin residuals, units and parameter constraints.
- data/: synthetic trajectories, observation noise, condition splits, and stored metadata.
- models/: coordinate MLP with optional dimensionless source-strength conditioning.
- losses/: normalized observation/PDE/initial/boundary terms and bounded EMA magnitude weighting.
- sampling/: uniform and residual-weighted collocation.
- optimization/: Adam, optional fixed-objective L-BFGS stage, and positive one-parameter inverse hooks.
- evaluation/: field, hotspot, parameter, latency, and resource metrics.
- api/, dashboard/: research prototype interfaces, not engineering deployment.
- tests/: solver, data, model, loss, inverse, and integration checks.

## Implementation alternatives considered

| Choice | Selected baseline | Alternatives | Reason and limitation |
|---|---|---|---|
| Reference discretization | Cell-centered finite volume with Crank–Nicolson time stepping | Finite differences, finite elements | Conservative face-flux accounting is useful for the Robin boundary and energy-balance checks. The code still uses a simplified uniform grid and must be grid-refined. |
| Material model | Constant, isotropic conductivity | Temperature-dependent or layered anisotropic properties | Keeps the first inverse problem interpretable. It does not represent composite cell construction. |
| Domain | 2D cross-section with uniform volumetric source | 3D, layered cell, tab-aware source, electrochemical coupling | Fits local CPU memory and makes controlled synthetic studies possible. Excludes important real-cell geometry and heat-generation effects. |
| PINN coordinates | Dimensionless space/time and source-condition coordinate | Raw SI inputs, separate network per condition | Scaling improves numerical conditioning; conditioning allows one network to query source strengths. Holdout conclusions remain limited to this input variable. |
| Optimizer | Adam baseline; optional L-BFGS refinement | Natural gradient, curriculum/causal loss, gradient balancing | These are known optimizer families; the project compares selected methods rather than proposing a new algorithm. L-BFGS runs have extra budget and this is disclosed. |
| Adaptive loss | Bounded EMA of loss magnitudes | Gradient-norm balancing, uncertainty weighting | Simple to inspect and stable to bound; it is not a gradient-balancing method and may not equalize training gradients. |
| Deployment | FastAPI and Streamlit | Production model service | Small local interfaces make research results inspectable. No safety validation, monitoring, or production controls are claimed. |

## Hardware plan

The execution environment used for the recorded work is a Windows CPU-only PyTorch build; torch.cuda.is_available() returned False. Therefore the completed CPU measurements do not establish performance on the RTX 3050 or Colab.

For the laptop, use configs/laptop.yaml with width 32, depth 2, modest batches, and device auto. Use the CPU PyTorch wheel when the installed CUDA wheel is incompatible with the driver. For a local RTX 3050 or Colab GPU, use the official PyTorch install selector, verify CUDA availability, and then use the lower-memory batch sizes in configs/colab.yaml. The efficiency script records CUDA peak allocation when available and leaves GPU memory blank on CPU. GPU utilization is not measured by this repository.

## Eight-week delivery plan

| Week | Work | Exit evidence |
|---|---|---|
| 1 | Freeze assumptions, units, parameter ranges, splits, and solver formulation | Parameter registry, config validation, derivation, risk register |
| 2 | Implement finite-volume reference and analytical checks | Boundary/energy checks and second-order grid/time refinement |
| 3 | Add deterministic synthetic dataset and sensor/noise pipeline | Repeated-seed determinism and whole-trajectory split checks |
| 4 | Implement baseline data-only model and standard PINN | Unit-tested residual and loss components; saved checkpoints |
| 5 | Compare Adam/L-BFGS, residual sampling, and adaptive loss | Multi-seed optimization slice with wall-time and error tables |
| 6 | Run sensor-count/noise and one-parameter inverse studies | Factorial results, failure counts, parameter recovery and identifiability analysis |
| 7 | Run efficiency sweep; finish API/dashboard/container and CI checks | Cost-accuracy plots, service checks, tests, Docker build if Docker is available |
| 8 | Consolidate technical report, five-minute demo, diagrams, interview answers, and CV wording | Reproducible commands and honest summary of findings and limitations |

This is a delivery plan rather than evidence that every row has been completed. The experiment report states exactly which runs and checks have finished.

## Experiment protocol

The full sensor/noise comparison uses five seeds [7, 21, 42, 84, 123], sensor counts [4, 8, 12, 20], noise standard deviations [0, 0.1, 0.5, 1.0] K, and seven methods: data-only, Adam PINN, Adam+L-BFGS, residual-adaptive PINN, EMA adaptive loss, inverse source, and inverse conductivity. All methods in a cell share the generated trajectory split, sensor locations, and noisy observations. The base network and Adam epoch budget are fixed; L-BFGS step counts are reported separately because they increase optimization budget.

The efficiency experiment holds observations and train/validation/test source conditions fixed per seed and varies width/depth and collocation batch. It reports full-train wall time, test RMSE and temperature-rise-relative L2, hotspot error, parameter count, inference latency, and CUDA allocation if available. It compares fixed epoch budgets, so it is not a fixed-time comparison.

The intended primary conclusions are uncertainty-aware comparisons across all seeds, not the best run. Failures remain in failures.csv; smoke runs and short pilot studies are not pooled with the full matrix.

## Scientific and engineering risks

| Risk | Consequence | Control or interpretation |
|---|---|---|
| FDM discretization error | PINN-to-reference error could be mistaken for model error | Grid/time refinement and an analytical Fourier-mode check; reference remains approximate |
| Unidentifiable conductivity/source combinations | Parameter estimates may be arbitrary or biased | Estimate one parameter at a time, vary transient duration/noise/sensor count, and report failures |
| Sparse sensors miss hot regions | Low sensor error may hide large field error | Evaluate the complete grid, hotspot error, and unsensed regions |
| High measurement noise | Data loss can overwhelm physical structure | Controlled noise levels, multi-seed variability, and explicit failure accounting |
| Composite-loss imbalance | PINN may optimize one term while violating another | Log terms and effective weights; inspect field metrics, not objective alone |
| Adaptive sampling overhead | More residual evaluation may cost time without accuracy gain | Measure wall time and compare matched epoch/batch budgets |
| Short source-only holdout | Can be over-interpreted as battery operating-condition generalization | State the exact held-out variable; no claim across geometry, cooling, or chemistry |
| Hardware differences | CPU timings do not transfer to CUDA | Record device and memory; rerun on available GPU before making accelerator claims |
| Research prototype interfaces | Users could mistake them for validated engineering tools | Label dashboard/API and reports as synthetic research demonstrations |

## Repository map

The root README provides installation and quick-start commands. Configurations live in configs/; reusable code is under src/thermopinn/; solver and experiment runners are under experiments/; APIs, dashboard, and automated tests have dedicated directories. results/ and generated datasets/checkpoints are ignored by Git. Small summary CSVs and figures are copied into reports/ after full experiments; machine-specific raw datasets are not committed.

