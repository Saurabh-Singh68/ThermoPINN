"""End-to-end efficiency sweep for network size and collocation batch.

The experiment reuses one synthetic dataset per seed across all configurations.
It reports CPU/CUDA wall time, test accuracy, inference latency, trainable
parameters, and CUDA peak allocation when CUDA is available.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from thermopinn.config import load_config
from thermopinn.data import generate_dataset
from thermopinn.evaluation import regression_metrics
from thermopinn.training import load_model, train


ARCHITECTURES = [(16, 2), (32, 2), (32, 3), (48, 3)]
COLLOCATION_BATCHES = [64, 128, 256, 512]


def evaluate(data_path: Path, checkpoint_path: Path, device: str):
    model, checkpoint = load_model(checkpoint_path, device=device)
    physics = checkpoint["config"]["physics"]
    ambient = float(checkpoint["ambient_k"])
    output_scale = float(checkpoint["output_scale"])
    with np.load(data_path, allow_pickle=False) as dataset:
        test_ids = np.flatnonzero(dataset["condition_split"].astype(str) == "test")
        if test_ids.size == 0:
            raise ValueError("test split is empty")
        tg, yg, xg = np.meshgrid(dataset["time_s"], dataset["y_m"],
                                 dataset["x_m"], indexing="ij")
        coords = np.column_stack((xg.ravel(), yg.ravel(), tg.ravel()))
        lower = torch.tensor([0., 0., 0.], dtype=torch.float32, device=device)
        upper = torch.tensor([physics["lx_m"], physics["ly_m"],
                              physics["duration_s"]], dtype=torch.float32,
                             device=device)
        records = []
        started = time.perf_counter()
        for index in test_ids:
            current = coords
            if int(checkpoint["model"].get("input_dim", 3)) == 4:
                multiplier = float(dataset["source_multiplier"][index])
                current = np.column_stack((coords, np.full(
                    len(coords), 2.0 * (multiplier - 1.0))))
            predicted = []
            with torch.inference_mode():
                for first in range(0, len(current), 2048):
                    points = torch.tensor(current[first:first + 2048],
                                          dtype=torch.float32, device=device)
                    normalized = 2 * (points[:, :3] - lower) / (upper - lower) - 1
                    if points.shape[1] == 4:
                        normalized = torch.cat((normalized, points[:, 3:4]), dim=1)
                    predicted.extend((ambient + output_scale * model(normalized))
                                     .cpu().numpy().ravel())
            field = np.asarray(predicted).reshape(
                len(dataset["time_s"]), len(dataset["y_m"]), len(dataset["x_m"]))
            records.append(regression_metrics(
                field, dataset["temperature_k"][index], offset=ambient))
        latency = (time.perf_counter() - started) / len(test_ids)
    return records, latency


def summarize(rows: list[dict], out_dir: Path):
    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "per_run.csv", index=False)
    if raw.empty:
        return
    metrics = ["rmse_k", "relative_l2_rise", "hotspot_abs_k",
               "train_wall_seconds", "inference_seconds_per_trajectory",
               "peak_cuda_memory_mb", "parameter_count", "epochs_per_second"]
    keys = ["device", "width", "depth", "collocation_batch"]
    summary = raw.groupby(keys, dropna=False)[metrics].agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(out_dir / "aggregate.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    for (width, depth), group in raw.groupby(["width", "depth"]):
        grouped = group.groupby("collocation_batch")["train_wall_seconds"]
        means, stds = grouped.mean(), grouped.std().fillna(0)
        ax.errorbar(means.index, means.values, yerr=stds.values, marker="o",
                    capsize=3, label=f"{width} × {depth}")
    ax.set(xlabel="Collocation batch size", ylabel="Training wall time (s)",
           title="End-to-end training cost vs collocation batch")
    ax.grid(True, alpha=.25)
    ax.legend(title="Width × depth")
    fig.tight_layout()
    fig.savefig(out_dir / "training_time_vs_collocation.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for device, group in raw.groupby("device"):
        ax.scatter(group["train_wall_seconds"], group["rmse_k"],
                   label=device, alpha=.75)
    ax.set(xlabel="Training wall time (s)", ylabel="Test RMSE (K)",
           title="Accuracy vs training cost")
    ax.grid(True, alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_vs_training_time.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    measured = raw.dropna(subset=["peak_cuda_memory_mb"])
    if measured.empty:
        ax.text(.5, .5, "CUDA unavailable: peak GPU memory not measured",
                ha="center", va="center", transform=ax.transAxes)
    else:
        for device, group in measured.groupby("device"):
            means = group.groupby("collocation_batch")["peak_cuda_memory_mb"].mean()
            ax.plot(means.index, means.values, marker="o", label=device)
        ax.legend()
    ax.set(xlabel="Collocation batch size", ylabel="Peak CUDA allocation (MiB)",
           title="GPU memory vs collocation batch")
    ax.grid(True, alpha=.25)
    fig.tight_layout()
    fig.savefig(out_dir / "cuda_memory_vs_batch.png", dpi=160)
    plt.close(fig)


def run_study(base_config: dict, out_dir: Path, seeds: list[int],
              epochs: int, devices: list[str], resume: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = out_dir / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    raw_path = out_dir / "per_run.csv"
    if resume and raw_path.exists():
        rows = pd.read_csv(raw_path).to_dict("records")
    done = {(int(r["seed"]), str(r["device"]), int(r["width"]),
             int(r["depth"]), int(r["collocation_batch"])) for r in rows}
    for seed in seeds:
        dataset_config = json.loads(json.dumps(base_config))
        dataset_config["seed"] = int(seed)
        dataset_config["device"] = "cpu"
        dataset_config["data"]["sensor_count"] = 8
        dataset_config["data"]["noise_std_k"] = 0.0
        dataset_path = dataset_dir / f"seed_{seed}.npz"
        if not dataset_path.exists():
            generate_dataset(dataset_config, dataset_path, seed=seed)
        for device in devices:
            for width, depth in ARCHITECTURES:
                for collocation_batch in COLLOCATION_BATCHES:
                    key = (int(seed), device, width, depth, collocation_batch)
                    if key in done:
                        continue
                    config = json.loads(json.dumps(base_config))
                    config["seed"] = int(seed)
                    config["device"] = device
                    config["model"]["architecture"] = "coordinate"
                    config["model"]["width"] = width
                    config["model"]["depth"] = depth
                    config["training"]["epochs"] = int(epochs)
                    config["training"]["collocation_batch"] = collocation_batch
                    config["training"]["lbfgs_steps"] = 0
                    config["training"]["adaptive_sampling"] = False
                    config["training"]["adaptive_loss_weighting"] = False
                    run_dir = out_dir / "runs" / (
                        f"seed_{seed}_{device}_w{width}_d{depth}_c{collocation_batch}")
                    try:
                        started = time.perf_counter()
                        train(config, dataset_path, run_dir, physics_informed=True)
                        wall = time.perf_counter() - started
                        records, inference = evaluate(
                            dataset_path, run_dir / "model.pt", device)
                        metadata = json.loads((run_dir / "metadata.json").read_text())
                        row = {
                            "seed": seed, "device": device, "width": width,
                            "depth": depth, "collocation_batch": collocation_batch,
                            "epochs": epochs, "train_wall_seconds": wall,
                            "epochs_per_second": epochs / max(wall, 1e-12),
                            "inference_seconds_per_trajectory": inference,
                            "peak_cuda_memory_mb": metadata["peak_cuda_memory_mb"],
                            "parameter_count": metadata["parameter_count"],
                            "rmse_k": float(np.mean([r["rmse_k"] for r in records])),
                            "relative_l2_rise": float(np.mean(
                                [r["relative_l2_rise"] for r in records])),
                            "hotspot_abs_k": float(np.mean(
                                [r["hotspot_abs_k"] for r in records])),
                            "run_dir": str(run_dir),
                            "dataset_path": str(dataset_path),
                        }
                        rows.append(row)
                        done.add(key)
                    except Exception as exc:
                        failures.append({
                            "seed": seed, "device": device, "width": width,
                            "depth": depth,
                            "collocation_batch": collocation_batch,
                            "error": f"{type(exc).__name__}: {exc}"})
                    summarize(rows, out_dir)
                    pd.DataFrame(failures).to_csv(
                        out_dir / "failures.csv", index=False)
    manifest = {
        "seeds": seeds, "epochs": epochs, "devices": devices,
        "architectures": [{"width": w, "depth": d} for w, d in ARCHITECTURES],
        "collocation_batches": COLLOCATION_BATCHES,
        "cuda_available": torch.cuda.is_available(),
        "measurement_scope": "end-to-end synthetic training and test inference",
        "gpu_utilization": "not instrumented",
        "cpu_memory_peak": "not measured",
        "resume": resume,
        "completed_runs": len(rows),
        "failed_runs": failures,
        "warning": "CPU/GPU results are hardware-specific and compare fixed epochs, not equal wall-clock budgets.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    pd.DataFrame(failures, columns=[
        "seed", "device", "width", "depth", "collocation_batch", "error"
    ]).to_csv(out_dir / "failures.csv", index=False)
    return rows, failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/laptop.yaml")
    parser.add_argument("--output", default="results/efficiency_study")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 21, 42])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", choices=["cpu", "cuda", "both"], default="both")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    devices = (["cpu", "cuda"] if args.device == "both" and torch.cuda.is_available()
               else ["cpu"] if args.device == "both" else [args.device])
    rows, failures = run_study(config, Path(args.output), args.seeds,
                               args.epochs, devices, args.resume)
    print(f"Completed {len(rows)} runs; failed {len(failures)}. Results: {args.output}")


if __name__ == "__main__":
    main()


