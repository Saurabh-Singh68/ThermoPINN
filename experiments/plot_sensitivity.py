"""Plot sensor-count and measurement-noise sensitivity from a completed matrix."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_sensitivity(matrix_dir: Path, output_dir: Path):
    matrix_dir, output_dir = Path(matrix_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_run = pd.read_csv(matrix_dir / "per_run.csv")
    failures_path = matrix_dir / "failures.csv"
    failures = pd.read_csv(failures_path) if failures_path.exists() else pd.DataFrame()
    if per_run.empty:
        raise ValueError("No completed runs in per_run.csv")
    metrics = [
        ("rmse_k", "Test RMSE (K)", "RMSE"),
        ("relative_l2_rise", "Relative L2 error in temperature rise", "RelativeL2Rise"),
        ("hotspot_abs_k", "Hotspot absolute error (K)", "HotspotError"),
        ("train_wall_seconds", "Training wall time (s)", "TrainingTime"),
    ]
    methods = sorted(per_run["method"].unique())
    for column, label, slug in metrics:
        values = per_run[column].dropna()
        if values.empty:
            continue
        lo, hi = float(values.min()), float(values.max())
        if np.isclose(lo, hi):
            hi = lo + 1e-8
        ncols = 2
        nrows = int(np.ceil(len(methods) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(10, 3.8 * nrows), squeeze=False, constrained_layout=True)
        image = None
        for ax, method in zip(axes.flat, methods):
            selected = per_run[per_run["method"] == method]
            mean = selected.pivot_table(
                index="noise_std_k", columns="sensor_count", values=column, aggfunc="mean")
            mean = mean.sort_index().sort_index(axis=1)
            image = ax.imshow(mean.to_numpy(), origin="lower", aspect="auto",
                              vmin=lo, vmax=hi, cmap="viridis")
            ax.set_xticks(range(len(mean.columns)), [str(int(x)) for x in mean.columns])
            ax.set_yticks(range(len(mean.index)), [f"{x:g}" for x in mean.index])
            ax.set(xlabel="Sensor count", ylabel="Observation noise std (K)",
                   title=method.replace("_", " "))
            for row in range(mean.shape[0]):
                for col in range(mean.shape[1]):
                    value = mean.iloc[row, col]
                    if pd.notna(value):
                        color = "white" if value > (lo + hi) / 2 else "black"
                        ax.text(col, row, f"{value:.3g}", ha="center", va="center",
                                color=color, fontsize=8)
        for ax in axes.flat[len(methods):]:
            ax.axis("off")
        fig.suptitle(f"{label} by sensor count and observation noise (mean over seeds)", y=1.01)
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.85, label=label)

        fig.savefig(output_dir / f"heatmap_{slug.lower()}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    inverse_metrics = [
        ("source_w_m3_relative_error", "Source relative parameter error", "Source"),
        ("k_w_m_k_relative_error", "Conductivity relative parameter error", "Conductivity"),
    ]
    for column, label, slug in inverse_metrics:
        if column not in per_run or not per_run[column].notna().any():
            continue
        subset = per_run[per_run[column].notna()]
        methods_available = sorted(subset["method"].unique())
        values = subset[column]
        lo, hi = 0.0, max(float(values.max()), 1e-8)
        ncols = 2
        nrows = int(np.ceil(len(methods_available) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(10, 3.8 * nrows), squeeze=False, constrained_layout=True)
        image = None
        for ax, method in zip(axes.flat, methods_available):
            selected = subset[subset["method"] == method]
            mean = selected.pivot_table(
                index="noise_std_k", columns="sensor_count", values=column, aggfunc="mean")
            mean = mean.sort_index().sort_index(axis=1)
            image = ax.imshow(mean.to_numpy(), origin="lower", aspect="auto",
                              vmin=lo, vmax=hi, cmap="magma")
            ax.set_xticks(range(len(mean.columns)), [str(int(x)) for x in mean.columns])
            ax.set_yticks(range(len(mean.index)), [f"{x:g}" for x in mean.index])
            ax.set(xlabel="Sensor count", ylabel="Observation noise std (K)",
                   title=method.replace("_", " "))
            for row in range(mean.shape[0]):
                for col in range(mean.shape[1]):
                    value = mean.iloc[row, col]
                    if pd.notna(value):
                        ax.text(col, row, f"{value:.3g}", ha="center", va="center",
                                color="white" if value > hi / 2 else "black", fontsize=8)
        for ax in axes.flat[len(methods_available):]:
            ax.axis("off")
        fig.suptitle(f"{label} by sensor count and observation noise", y=1.01)
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.85, label="Absolute relative error")

        fig.savefig(output_dir / f"heatmap_{slug.lower()}_parameter_error.png",
                    dpi=160, bbox_inches="tight")
        plt.close(fig)

    return {
        "successful_runs": int(len(per_run)),
        "failed_runs": int(len(failures)),
        "methods": methods,
        "figures": sorted(path.name for path in output_dir.glob("heatmap_*.png")),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", default="results/full_sensor_noise_matrix")
    parser.add_argument("--output", default="reports/sensor_noise_study/figures")
    args = parser.parse_args()
    result = plot_sensitivity(Path(args.matrix), Path(args.output))
    print(result)


if __name__ == "__main__":
    main()



