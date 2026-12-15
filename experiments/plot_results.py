"""Create report figures from run_matrix.py outputs without altering the data."""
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
import torch

from thermopinn.training import load_model


def _field_for_run(row):
    dataset_path = Path(row["dataset_path"])
    checkpoint_path = Path(row["run_dir"]) / "model.pt"
    model, ck = load_model(checkpoint_path, device="cpu")
    with np.load(dataset_path, allow_pickle=False) as z:
        test_ids = np.flatnonzero(z["condition_split"].astype(str) == "test")
        idx = int(test_ids[0])
        ti = len(z["time_s"]) // 2
        X, Y = np.meshgrid(z["x_m"], z["y_m"])
        coords = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, z["time_s"][ti])))
        if int(ck["model"].get("input_dim", 3)) == 4:
            multiplier = float(z["source_multiplier"][idx]) if "source_multiplier" in z else 1.0
            coords = np.column_stack((coords, np.full(len(coords), 2 * (multiplier - 1))))
        p = ck["config"]["physics"]
        c = torch.tensor(coords, dtype=torch.float32)
        norm = 2 * (c[:, :3] - c.new_tensor([0., 0., 0.])) / (
            c.new_tensor([p["lx_m"], p["ly_m"], p["duration_s"]])) - 1
        if c.shape[1] == 4:
            norm = torch.cat((norm, c[:, 3:4]), dim=1)
        with torch.inference_mode():
            pred = (ck["ambient_k"] + ck["output_scale"] * model(norm)).numpy().reshape(Y.shape)
        ref = z["temperature_k"][idx, ti]
        sensor_xy = z["sensor_xy_m"].copy()
        x, y = z["x_m"].copy(), z["y_m"].copy()
    return x, y, pred, ref, sensor_xy


def make_plots(matrix_dir, output_dir):
    matrix_dir, output_dir = Path(matrix_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(matrix_dir / "per_run.csv")
    if runs.empty:
        raise ValueError("per_run.csv contains no successful runs")

    fig, ax = plt.subplots(figsize=(8, 5))
    for _, row in runs.head(12).iterrows():
        history_path = Path(row["run_dir"]) / "history.json"
        history = pd.read_json(history_path)
        ax.plot(history["epoch"], history["loss"], label=f"{row['method']} / seed {row['seed']}")
    ax.set(xlabel="Epoch", ylabel="Training objective", yscale="log", title="Training loss")
    ax.grid(True, alpha=.25); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(output_dir / "loss_vs_epoch.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    found_validation = False
    for _, row in runs.head(12).iterrows():
        history = pd.read_json(Path(row["run_dir"]) / "history.json")
        validation_metric = "val_relative_l2_rise" if "val_relative_l2_rise" in history else "val_relative_l2"
        if validation_metric in history:
            values = history.dropna(subset=[validation_metric])
            if len(values):
                found_validation = True
                ax.plot(values["epoch"], values[validation_metric], marker=".",
                        label=f"{row['method']} / seed {row['seed']}")
    if found_validation:
        ax.set_yscale("log"); ax.legend(fontsize=7)
    else:
        ax.text(.5, .5, "No validation field metrics recorded", ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel="Epoch", ylabel="Relative error in temperature rise", title="Validation field error vs epoch")
    ax.grid(True, alpha=.25); fig.tight_layout()
    fig.savefig(output_dir / "relative_l2_vs_epoch.png", dpi=160); plt.close(fig)

    x, y, pred, ref, sensors = _field_for_run(runs.iloc[0])
    error = np.abs(pred - ref)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, field, title, cmap in zip(axes, (ref, pred, error),
                                     ("FDM reference", "PINN prediction", "Absolute error (K)"),
                                     ("inferno", "inferno", "viridis")):
        mesh = ax.pcolormesh(x, y, field, shading="auto", cmap=cmap)
        fig.colorbar(mesh, ax=ax)
        ax.set(title=title, xlabel="x (m)", ylabel="y (m)", aspect="equal")
    axes[1].scatter(sensors[:, 0], sensors[:, 1], facecolors="none", edgecolors="cyan", label="Sensors")
    axes[1].legend(loc="best")
    fig.savefig(output_dir / "field_reference_prediction_error.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist((pred - ref).ravel(), bins=30, color="steelblue", edgecolor="white")
    ax.set(xlabel="Prediction error (K)", ylabel="Grid-cell count", title="Field error distribution")
    fig.tight_layout(); fig.savefig(output_dir / "error_distribution.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for method, group in runs.groupby("method"):
        ax.scatter(group["train_wall_seconds"], group["rmse_k"], label=method, alpha=.8)
    ax.set(xlabel="Training wall time (s)", ylabel="Test RMSE (K)", title="Training time vs test accuracy")
    ax.grid(True, alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(output_dir / "training_time_vs_accuracy.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    measured = runs.dropna(subset=["peak_cuda_memory_mb"])
    if measured.empty:
        ax.text(.5, .5, "CUDA peak memory unavailable: runs used CPU", ha="center", va="center", transform=ax.transAxes)
    else:
        for method, group in measured.groupby("method"):
            ax.scatter(group["collocation_batch"], group["peak_cuda_memory_mb"], label=method)
        ax.legend()
    ax.set(xlabel="Collocation batch size", ylabel="Peak allocated CUDA memory (MiB)", title="GPU memory vs collocation batch")
    ax.grid(True, alpha=.25); fig.tight_layout()
    fig.savefig(output_dir / "gpu_memory_vs_batch.png", dpi=160); plt.close(fig)

    parameters = [("source_w_m3_relative_error", "Source-strength relative error"),
                  ("k_w_m_k_relative_error", "Conductivity relative error")]
    available = [(column, title) for column, title in parameters if column in runs and runs[column].notna().any()]
    if available:
        fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4), squeeze=False)
        for ax, (column, title) in zip(axes[0], available):
            for method, group in runs.dropna(subset=[column]).groupby("method"):
                ax.scatter(group["seed"], group[column], label=method)
            ax.axhline(0, color="black", linewidth=.8)
            ax.set(xlabel="Random seed", ylabel="Absolute relative error", title=title)
            ax.grid(True, alpha=.25); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(output_dir / "parameter_recovery.png", dpi=160); plt.close(fig)
    return sorted(p.name for p in output_dir.glob("*.png"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", default="results/experiment_matrix")
    parser.add_argument("--output", default="reports/figures")
    args = parser.parse_args()
    for name in make_plots(args.matrix, args.output):
        print(args.output, name)


if __name__ == "__main__":
    main()

