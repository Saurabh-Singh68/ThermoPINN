# ThermoPINN

Research prototype for reconstructing synthetic transient thermal fields from sparse observations with physics-informed neural networks.

## Scientific scope

The starter benchmark is 2D homogeneous conduction in a rectangle with constant isotropic conductivity, a uniform volumetric heat source, and convective Robin boundaries. Properties in the YAML files are **synthetic assumptions**, not sourced battery-cell properties. The model omits electrochemistry, reversible heat, layered anisotropy, tabs, interfaces, radiation, aging, and detailed cooling hardware. It is not a validated engineering or safety tool.

## Install on Windows

Python 3.11–3.13 is the recommended setup for the current PyTorch release (the project metadata permits Python 3.10+). Create an environment in PowerShell:

    cd "C:\Users\Saurabh Singh\Desktop\new project"
    py -3.13 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip

For CPU-only PyTorch, install the pinned current stable wheel from the official CPU index, then install the project:

    pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[app,dev]"

For the NVIDIA RTX laptop, use the current Windows CUDA 13.2 wheel (requires a sufficiently recent NVIDIA driver), then install the project:

    pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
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

- Cell-centered finite-volume reference solver with Crank–Nicolson stepping and convective Robin faces.
- Deterministic synthetic fields, sensor coordinates, noisy observations, trajectory split labels, and source/material metadata.
- Tanh coordinate MLP, AD heat residual, observation, PDE, initial, and Robin-boundary losses.
- Adam optimization, optional L-BFGS refinement, residual-weighted collocation, and bounded EMA loss-magnitude weighting (not gradient-norm balancing).
- Single-parameter positive estimation hooks for conductivity or source strength, evaluation metrics, CPU/CUDA selection, API, and interactive dashboard.
- Source-multiplier conditioning, held-out source-strength trajectories, validation-field metrics, a multi-seed experiment runner, and report-figure generation.
- Automated tests for solver analytics, grid/time refinement, dataset splits, model autodiff, adaptive weights, inverse hooks, and conditioned training.

The inverse hook estimates one parameter at a time. Source recovery was demonstrated only in a noiseless synthetic long-transient case; conductivity recovery remains poor. Source-conditioned holdout tests only uniform heat-source strength in this idealized PDE. The full sensor/noise/efficiency factorial remains to be run before generalizing the three-seed method comparison. Parameter assumptions and software exploration ranges are listed in `configs/parameter_registry.yaml`; they are not battery-property claims. No battery-performance claims are made. Run `python experiments/solver_refinement.py` for analytical grid/time checks, `python experiments/run_matrix.py --config configs/laptop.yaml --limit 2` for a software smoke check, and `python experiments/plot_results.py --matrix results/experiment_matrix` after a matrix run. A limited run is not research evidence.

Initial three-seed CPU study slices and plots are included in `reports/optimization_study/` and `reports/inverse_study/`. They show that reconstruction and conductivity estimation remain difficult in this prototype; source strength was recoverable in the longer noiseless synthetic transient. The broader sensor-count, noise, and efficiency factorial has not been completed.

## Reproducibility and limitations

Datasets and checkpoints are ignored by Git. Each run writes loss components, validation metrics, effective adaptive weights when enabled, optional parameter estimates, device, seed, wall time, and peak CUDA allocation when available. Data splits are at whole-trajectory level. FDM output is discretized reference data, not exact truth. Run the dashboard with `streamlit run dashboard/app.py`. For the API set `THERMOPINN_CHECKPOINT` to a trained checkpoint (default `results/demo/model.pt`) and run `uvicorn api.main:app --reload`; for conditioned checkpoints, include `source_multiplier` in prediction requests. Docker serves the API and expects a checkpoint mounted at the configured path, for example `docker run -p 8000:8000 -e THERMOPINN_CHECKPOINT=/app/results/demo/model.pt -v "${PWD}/results/demo:/app/results/demo:ro" thermopinn`. The dashboard/API must only be used for research demonstration.

## References

- Raissi, Perdikaris & Karniadakis (2019), https://doi.org/10.1016/j.jcp.2018.10.045
- Wang, Teng & Perdikaris (2021), https://doi.org/10.1137/20M1318043
- Wu et al. (2023), https://doi.org/10.1016/j.cma.2022.115671
- Rathore et al. (2024), https://proceedings.mlr.press/v235/rathore24a.html
- Krishnapriyan et al. (2021), https://papers.nips.cc/paper_files/paper/2021/hash/df438e5206f31600e6ae4af72f2725f1-Abstract.html



