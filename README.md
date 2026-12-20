# ThermoPINN

## Compact Robin spectral PINN

The laptop configuration now defaults to a physics-informed spectral model for
the existing synthetic rectangle. The coordinate MLP remains available as
`--architecture coordinate` and is used by the original experiment suites.
The spectral model assumes constant isotropic properties, uniform constant
heating, identical convection on all four sides, and initial temperature equal
to ambient. It does not model arbitrary heat sources or real battery chemistry.

### Method

Write `u = T - T_ambient`. Expand u in separable, even Robin eigenfunctions
on each axis. For a dimensionless axis coordinate r in [0,1], use
`e_n(r) = cos(mu_n (r-1/2))/N_n`, with
`mu_n sin(mu_n/2) = Bi cos(mu_n/2)` and `Bi = h L/k`.
These functions satisfy the homogeneous convective boundary condition.
The uniform source excites only the even modes. Each modal coefficient obeys
`c' + rate c = source_coefficient`, with c(0)=0 and
`rate = alpha (mu_x^2/Lx^2 + mu_y^2/Ly^2)`.

The shared response is represented as `c = source_coefficient * t * g(z)`,
where `z = rate*t`. Its physics residual is
`g + z*g' + z*g - 1`. Set `s=z/(1+z)`, `v=1/(1+z)`, and
`g=v+s*v^2*f(s)`. The trainable f is a Chebyshev feature layer with a
linear readout. The scaled residual is
`(2-4s+3s^2)*f + s*(1-s)^2*f' - 1`.
A float64 least-squares solve fits its 49 coefficients at 1,025 points.
Initial and Robin conditions hold for each retained mode. Truncation and
numerical error remain. Source scaling follows linear superposition.

The forward model uses known physics and needs no training dataset. The inverse
option fits one parameter using only training sensor observations. Source strength
is fitted by nonnegative least squares for a single amplitude. Conductivity uses
bounded scalar minimization and requires `inverse.bounds: [low, high]` with
positive bounds. All other parameters and source multipliers are assumed known.
This is a specialized spectral physics-informed approximation. The analytical
modal response `-expm1(-z)/z` is available for this linear problem and is a
stronger, simpler baseline if a learned readout is unnecessary.

### Run and verify

From the repository root after installation

    thermopinn train --config configs/laptop.yaml --output results/spectral
    thermopinn generate --config configs/laptop.yaml --output data/generated/demo.npz
    thermopinn evaluate --data data/generated/demo.npz --checkpoint results/spectral/model.pt
    python experiments/compare_spectral.py
    python experiments/compare_spectral.py --inverse
    python -m pytest -q

Use `--architecture coordinate` for the original sensor-trained PINN.
`--data-only` also selects the coordinate baseline. The spectral training
history records its dimensionless modal residual, which cannot be compared
directly to the old composite loss. The dashboard's sensor/noise controls do
not affect a known-parameter spectral forward prediction.

### Visual comparison

![Reference, spectral and coordinate predictions, errors and centre-cell time series](reports/figures/spectral_comparison.png)

The figure shows the held-out 300 s trajectory (source multiplier 1.35,
seed 7, 8 sensors, zero added noise). The reference and spectral maps share
a temperature-rise colour scale. The original PINN map has its own scale,
and the spectral error is shown in microkelvin. The curves overlap because
the spectral prediction is close to the finite-volume reference.

Across all cells and times in this run, RMSE was 0.52446 K for the coordinate
PINN and 0.00036218 K for the spectral model. The latter was approximately
1.04e-7 K against the 96-mode analytical series in the three-seed study.
The coarse finite-volume solution itself differs from the series by
approximately 0.00036220 K. This is a synthetic, known-physics example.
The spectral model uses stronger structural assumptions and no temperature
labels for forward prediction, so the comparison does not isolate an
optimizer-only improvement.

Recreate the figure from the repository root

    python experiments/plot_spectral.py

### Recorded comparison

See `reports/spectral_study.csv` and `reports/spectral_inverse.csv` for all
runs. The forward comparison uses three seeds, held-out source multiplier
1.35, 15x15 reference cells, and 10 s / 300 s transients. The coordinate PINN
uses 500 Adam epochs and sensor data. The spectral model uses known PDE
coefficients and a structural prior, without sensor temperatures. This is a
comparison of different formulations and information use, not an equal-budget
optimizer-only ablation. The analytical series uses 96 modes per axis, checked
against 48; finite-volume error limits comparison with the coarse grid.

The inverse comparison uses 300 s, 12 sensors, nine observation times, three
seeds, and noise 0 or 0.1 K. Each parameter is fitted separately. These are
synthetic experiments with known model structure. No real-cell accuracy or
novel-method claim is made.

### Method references

- Sukumar and Srivastava, exact boundary imposition in physics-informed networks, https://doi.org/10.1016/j.cma.2021.114333
- Wang, Teng and Perdikaris, gradient pathologies in PINNs, https://arxiv.org/abs/2001.04536
- Convective slab eigenfunctions, https://uwa-math3022.github.io/slab/


Research prototype for reconstructing synthetic transient thermal fields from sparse observations with physics-informed neural networks.

## Scientific scope

The starter benchmark is 2D homogeneous conduction in a rectangle with constant isotropic conductivity, a uniform volumetric heat source, and convective Robin boundaries. Properties in the YAML files are **synthetic assumptions**, not sourced battery-cell properties. The model omits electrochemistry, reversible heat, layered anisotropy, tabs, interfaces, radiation, aging, and detailed cooling hardware. It is not a validated engineering or safety tool.

## Install on Windows

Python 3.11â€“3.13 is the recommended setup for the current PyTorch release (the project metadata permits Python 3.10+). Create an environment in PowerShell:

    cd "C:\Users\Saurabh Singh\Desktop\new project"
    py -3.13 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip

For CPU-only PyTorch, install the pinned current stable wheel from the official CPU index, then install the project:

    pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[app,dev]"

For the RTX 3050 laptop with the currently installed driver (reported CUDA 13.0), use the official PyTorch 2.11 CUDA 12.8 wheel; the newer CUDA 13.2 wheel is not selected because the installed driver reports CUDA 13.0. Re-check the official selector if you update the driver or Python:

    pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    pip install -e ".[app,dev]"

These pinned commands match the official PyTorch selector as of this documentation update. If your driver does not support that wheel, choose the matching Windows/Pip/CUDA command from [PyTorch's official install selector](https://pytorch.org/get-started/locally/). Check device availability:

    python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

## Google Colab

Clone the public repository from a Colab notebook with a GPU runtime if available:

    !git clone https://github.com/Saurabh-Singh68/ThermoPINN.git
    %cd ThermoPINN
    !pip install -e ".[app,dev]"
    import torch
    print(torch.__version__, torch.cuda.is_available())

Colab's installed PyTorch is generally sufficient; do not install a second CUDA build without a specific compatibility reason. Confirm `torch.cuda.is_available()` and reduce batch sizes in `configs/colab.yaml` if the selected runtime is memory constrained.

## Quick start

    thermopinn generate --config configs/laptop.yaml --output data/generated/demo.npz
    thermopinn train --config configs/laptop.yaml --data data/generated/demo.npz --output results/demo
    thermopinn evaluate --data data/generated/demo.npz --checkpoint results/demo/model.pt
    pytest

The laptop and Colab configs condition the coordinate network on a dimensionless heat-source multiplier. Train, validation, and test trajectories use explicitly listed multipliers; the test range includes held-out source levels. This is a narrow source-strength generalization experiment, not generalization across cell geometry, cooling, materials, state of charge, or electrochemical operating conditions. Custom multiplier lists must have `train_conditions + validation_conditions + test_conditions` positive values in [0.5, 1.5]. With `model.conditioning` omitted, training rejects varying source levels so a 3-input coordinate-only model cannot silently fit contradictory fields.

## What is implemented

- Cell-centered finite-volume reference solver with Crankâ€“Nicolson stepping and convective Robin faces.
- Deterministic synthetic fields, sensor coordinates, noisy observations, trajectory split labels, and source/material metadata.
- Tanh coordinate MLP, AD heat residual, observation, PDE, initial, and Robin-boundary losses.
- Adam optimization, optional L-BFGS refinement, residual-weighted collocation, and bounded EMA loss-magnitude weighting (not gradient-norm balancing).
- Single-parameter positive estimation hooks for conductivity or source strength, evaluation metrics, CPU/CUDA selection, API, and interactive dashboard.
- Source-multiplier conditioning, held-out source-strength trajectories, validation-field metrics, a multi-seed experiment runner, and report-figure generation.
- Automated tests for solver analytics, grid/time refinement, dataset splits, model autodiff, adaptive weights, inverse hooks, and conditioned training.

The inverse hook estimates one parameter at a time. Source recovery was demonstrated only in a noiseless synthetic long-transient case; conductivity recovery remains poor. Source-conditioned holdout tests only uniform heat-source strength in this idealized PDE. The complete 560-run sensor/noise matrix is reported in reports/sensor_noise_study/. The separate CPU/GPU efficiency study is documented in reports/efficiency_study/. Parameter assumptions and software exploration ranges are listed in `configs/parameter_registry.yaml`; they are not battery-property claims. No battery-performance claims are made. Run `python experiments/solver_refinement.py` for analytical grid/time checks, `python experiments/run_matrix.py --config configs/laptop.yaml --limit 2` for a software smoke check, and `python experiments/plot_results.py --matrix results/experiment_matrix` after a matrix run. A limited run is not research evidence.

Initial controlled optimization and inverse studies are included in `reports/optimization_study/` and `reports/inverse_study/`. The complete 560-run sensor/noise matrix and 96-run CPU/RTX 3050 efficiency study are reported in `reports/sensor_noise_study/` and `reports/efficiency_study/`. Short-transient reconstruction errors remain large; the laptop GPU was slower than CPU for this small workload, and conductivity estimation remains poor. These are synthetic results, not evidence of battery performance.

## Reproducibility and limitations

Datasets and checkpoints are ignored by Git. Each run writes loss components, validation metrics, effective adaptive weights when enabled, optional parameter estimates, device, seed, wall time, and peak CUDA allocation when available. Data splits are at whole-trajectory level. FDM output is discretized reference data, not exact truth. Run the dashboard with `streamlit run dashboard/app.py`. For the API set `THERMOPINN_CHECKPOINT` to a trained checkpoint (default `results/demo/model.pt`) and run `uvicorn api.main:app --reload`; for conditioned checkpoints, include `source_multiplier` in prediction requests. Docker serves the API and expects a checkpoint mounted at the configured path, for example `docker run -p 8000:8000 -e THERMOPINN_CHECKPOINT=/app/results/demo/model.pt -v "${PWD}/results/demo:/app/results/demo:ro" thermopinn`. The dashboard/API must only be used for research demonstration.

## Full research suite and demonstration

The complete study command runs the unit tests, solver refinement, configured sensor/noise/method matrix, CPU and available CUDA efficiency sweep, and report plots:

    .\scripts\run_full_study.ps1

The configured sensor/noise matrix contains 560 training runs. It is compute-intensive on CPU. Raw generated datasets and checkpoints stay under the Git-ignored results/ directory; summary CSVs, manifests, and plots are copied into reports/.

Run the guided five-minute demo with:

    .\scripts\demo.ps1 -Config configs/laptop.yaml

The presentation timeline and expected artifacts are in reports/demo_script.md. Architecture choices, the eight-week delivery plan, hardware assumptions, and risks are in reports/project_plan.md. Interview questions and model answers are in reports/interview_questions.md; the concise CV wording is in reports/cv_project.md.

## References

- Raissi, Perdikaris & Karniadakis (2019), https://doi.org/10.1016/j.jcp.2018.10.045
- Wang, Teng & Perdikaris (2021), https://doi.org/10.1137/20M1318043
- Wu et al. (2023), https://doi.org/10.1016/j.cma.2022.115671
- Rathore et al. (2024), https://proceedings.mlr.press/v235/rathore24a.html
- Krishnapriyan et al. (2021), https://papers.nips.cc/paper_files/paper/2021/hash/df438e5206f31600e6ae4af72f2725f1-Abstract.html







