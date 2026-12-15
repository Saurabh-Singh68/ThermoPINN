# ThermoPINN
Research prototype for sparse-sensor reconstruction of a synthetic transient thermal field using PINNs.

## Scope
The starter problem is 2D homogeneous conduction with constant isotropic conductivity, volumetric heat generation, and convective Robin boundaries. Parameters are synthetic assumptions, not claimed battery-cell properties. This is not a complete electrochemical battery model or a validated engineering tool. No performance claim is made before controlled multi-seed experiments.

## Windows setup
Use Python 3.10-3.12 (Python 3.13 is not supported by this package metadata). In PowerShell, create and activate a venv, install PyTorch from the official selector at pytorch.org/get-started/locally/, then run pip install -e .[app,dev]. The selector provides current CPU/CUDA wheels. Check with python -c "import torch; print(torch.__version__,torch.cuda.is_available())".

## Colab
Clone https://github.com/Saurabh-Singh68/ThermoPINN, install with pip install -e .[app,dev], then check torch.cuda.is_available(). Colab's preinstalled torch is used.

## Quick run
Run thermopinn generate --config configs/laptop.yaml --output data/generated/demo.npz then thermopinn train --config configs/laptop.yaml --data data/generated/demo.npz --output results/demo. Run pytest for smoke checks.

## Limitations
Data are synthetic. Train/validation/test splits are by whole trajectory, but the starter condition generator currently uses a single source condition; operating-condition generalization and full held-out evaluation remain planned extensions. Parameter inversion, adaptive loss weighting, full method comparisons, confidence intervals, and trained dashboard workflow are not yet complete. See reports/experiments.md.

## References
Raissi et al. 2019 https://doi.org/10.1016/j.jcp.2018.10.045; Wang et al. 2021 https://doi.org/10.1137/20M1318043; Wu et al. 2023 https://doi.org/10.1016/j.cma.2022.115671; Rathore et al. 2024 https://proceedings.mlr.press/v235/rathore24a.html.
