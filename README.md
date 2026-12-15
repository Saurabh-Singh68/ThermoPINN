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

Create a notebook with a GPU runtime if available, then:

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
- Adam optimization, optional L-BFGS refinement, and residual-weighted collocation selection.
- Evaluation metrics, CPU/CUDA selection, API and dashboard research-prototype entry points.
- Smoke tests for solver equilibrium/heating, dataset shape/splits, and model autodiff.

Adaptive sampling and optimizer variants exist as components, but comprehensive controlled comparisons, multi-seed reports, inverse parameter estimation, condition-aware generalization, solver grid-refinement study, and a fully exercised API/dashboard are not complete. No experimental performance claims are made.

## Reproducibility and limitations

Datasets and checkpoints are ignored by Git. Each run writes its config-derived metadata, loss history, device, seed, and wall time. Data splits are at whole-trajectory level, but repeated same-condition trajectories are not a substitute for held-out operating-condition evaluation. FDM output is discretized reference data, not exact truth. The dashboard/API must only be used for research demonstration.

## References

- Raissi, Perdikaris & Karniadakis (2019), https://doi.org/10.1016/j.jcp.2018.10.045
- Wang, Teng & Perdikaris (2021), https://doi.org/10.1137/20M1318043
- Wu et al. (2023), https://doi.org/10.1016/j.cma.2022.115671
- Rathore et al. (2024), https://proceedings.mlr.press/v235/rathore24a.html
