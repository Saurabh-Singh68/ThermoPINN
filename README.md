# ThermoPINN

Research prototype for reconstructing synthetic transient thermal fields from sparse observations with physics-informed neural networks.

## Scientific scope

The starter benchmark is 2D homogeneous conduction in a rectangle with constant isotropic conductivity, a uniform volumetric heat source, and convective Robin boundaries. Properties in the YAML files are **synthetic assumptions**, not sourced battery-cell properties. The model omits electrochemistry, reversible heat, layered anisotropy, tabs, interfaces, radiation, aging, and detailed cooling hardware. It is not a validated engineering or safety tool.

## Install on Windows

Python 3.10–3.13 is supported by the package metadata. Create an environment in PowerShell:

    cd "C:\Users\Saurabh Singh\Desktop\new project"
    py -3.13 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip

For CPU-only PyTorch, install from the official CPU wheel index, then install the project:

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[app,dev]"

For the NVIDIA RTX laptop, choose the current Windows/Pip/Python/CUDA combination at https://pytorch.org/get-started/locally/ and use its command in place of the CPU-only command. Check device availability:

    python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

## Google Colab

This repository is private. Authenticate to GitHub through your approved Colab credential workflow before cloning; do not put a personal access token in notebook source. If you do not want to configure Colab credentials, transfer the project from the Desktop folder through Drive. Then create a notebook with a GPU runtime if available:

    !git clone https://github.com/Saurabh-Singh68/ThermoPINN.git
    %cd ThermoPINN
    !pip install -e ".[app,dev]"
    import torch
    print(torch.__version__, torch.cuda.is_available())

Colab's installed PyTorch is generally sufficient; do not install a second CUDA build without a specific compatibility reason.

## Quick start

    thermopinn generate --config configs/laptop.yaml --output data/generated/demo.npz
    thermopinn train --config configs/laptop.yaml --data data/generated/demo.npz --output results/demo
    thermopinn evaluate --data data/generated/demo.npz --checkpoint results/demo/model.pt
    pytest

The laptop config is intentionally small. The initial generator uses repeated trajectories at one source condition so that the coordinate-only model and PDE loss agree. It does **not** yet establish generalization to unseen operating conditions.

## What is implemented

- Cell-centered finite-volume reference solver with Crank–Nicolson stepping and convective Robin faces.
- Deterministic synthetic fields, sensor coordinates, noisy observations, trajectory split labels, and source/material metadata.
- Tanh coordinate MLP, AD heat residual, observation, PDE, initial, and Robin-boundary losses.
- Adam optimization, optional L-BFGS refinement, residual-weighted collocation, and bounded EMA loss-magnitude weighting (not gradient-norm balancing).
- Single-parameter positive estimation hooks for conductivity or source strength, evaluation metrics, CPU/CUDA selection, API, and interactive dashboard.
- Tests for an insulated uniform-source analytic energy balance, dataset splits, model autodiff, adaptive loss weights, inverse-parameter plumbing, and tiny CPU training.

Parameter estimation is a configurable single-parameter optimization hook; recovery accuracy has not been established. Comprehensive controlled comparisons, multi-seed reports, condition-aware generalization, spatial grid-refinement, and end-to-end API/dashboard deployment still need study. The parameter assumptions and benchmark ranges are listed in configs/parameter_registry.yaml. No experimental performance claims are made.

## Reproducibility and limitations

Datasets and checkpoints are ignored by Git. Each run writes loss components, effective adaptive weights when enabled, optional parameter estimates, device, seed, wall time, and peak CUDA allocation when available. Data splits are at whole-trajectory level, but repeated same-condition trajectories are not a substitute for held-out operating-condition evaluation. FDM output is discretized reference data, not exact truth. Run the dashboard with streamlit run dashboard/app.py. For the API set THERMOPINN_CHECKPOINT to a trained checkpoint (default results/demo/model.pt) and run uvicorn api.main:app --reload. The dashboard/API must only be used for research demonstration.

## References

- Raissi, Perdikaris & Karniadakis (2019), https://doi.org/10.1016/j.jcp.2018.10.045
- Wang, Teng & Perdikaris (2021), https://doi.org/10.1137/20M1318043
- Wu et al. (2023), https://doi.org/10.1016/j.cma.2022.115671
- Rathore et al. (2024), https://proceedings.mlr.press/v235/rathore24a.html




