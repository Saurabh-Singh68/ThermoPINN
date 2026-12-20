"""Run reproducible multi-seed method comparisons and aggregate metrics.

The default experiment plan is intentionally explicit; use --limit for a short
software check. Smoke runs verify plumbing and are not scientific evidence.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import t as student_t

from thermopinn.config import load_config
from thermopinn.data import generate_dataset
from thermopinn.evaluation import regression_metrics
from thermopinn.training import load_model, train


def evaluate(data_path, checkpoint_path):
    model, checkpoint = load_model(checkpoint_path, device="cpu")
    config = checkpoint["config"]
    p = config["physics"]
    with np.load(data_path, allow_pickle=False) as z:
        ids = np.flatnonzero(z["condition_split"].astype(str) == "test")
        if not len(ids):
            raise ValueError("test split is empty")
        tt, yy, xx = np.meshgrid(z["time_s"], z["y_m"], z["x_m"], indexing="ij")
        base = np.column_stack((xx.ravel(), yy.ravel(), tt.ravel()))
        lo = torch.tensor([0., 0., 0.], dtype=torch.float32)
        hi = torch.tensor([p["lx_m"], p["ly_m"], p["duration_s"]], dtype=torch.float32)
        records = []
        latency_start = time.perf_counter()
        for idx in ids:
            coords = base
            if int(checkpoint["model"].get("input_dim", 3)) == 4:
                multiplier = float(z["source_multiplier"][idx]) if "source_multiplier" in z else 1.0
                coords = np.column_stack((base, np.full(len(base), 2 * (multiplier - 1))))
            predictions = []
            with torch.inference_mode():
                for start in range(0, len(coords), 2048):
                    c = torch.tensor(coords[start:start + 2048], dtype=torch.float32)
                    norm = 2 * (c[:, :3] - lo) / (hi - lo) - 1
                    if c.shape[1] == 4:
                        norm = torch.cat((norm, c[:, 3:4]), dim=1)
                    predictions.extend((checkpoint["ambient_k"] + checkpoint["output_scale"] * model(norm)).numpy().ravel())
            pred = np.asarray(predictions).reshape(len(z["time_s"]), len(z["y_m"]), len(z["x_m"]))
            records.append(regression_metrics(pred, z["temperature_k"][idx], offset=checkpoint["ambient_k"]))
        latency = (time.perf_counter() - latency_start) / len(ids)
        return records, latency


def run_matrix(base_config, plan, out_dir, seeds=None, methods=None, limit=None,
               sensor_counts=None, noise_levels=None, resume=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(seeds if seeds is not None else plan["seeds"])
    methods = list(methods if methods is not None else plan["methods"])
    sensors = list(sensor_counts if sensor_counts is not None else plan.get("sensor_counts", [base_config["data"]["sensor_count"]]))
    noise_levels = list(noise_levels if noise_levels is not None else plan.get("noise_std_k", [base_config["data"].get("noise_std_k", 0.0)]))
    per_run_path = out_dir / "per_run.csv"
    failures_path = out_dir / "failures.csv"
    rows, failed = [], []
    if resume and per_run_path.exists():
        try:
            rows = pd.read_csv(per_run_path).to_dict("records")
        except pd.errors.EmptyDataError:
            rows = []
    if resume and failures_path.exists():
        failed = pd.read_csv(failures_path).to_dict("records")

    def run_key(seed, sensor_count, noise, method):
        return int(seed), int(sensor_count), round(float(noise), 8), str(method)

    completed = {run_key(row["seed"], row["sensor_count"],
                         row["noise_std_k"], row["method"]) for row in rows}
    expected_runs = len(seeds) * len(sensors) * len(noise_levels) * len(methods)
    attempted = 0

    def save_progress(status):
        pd.DataFrame(rows).to_csv(per_run_path, index=False)
        pd.DataFrame(failed, columns=["seed", "sensor_count", "noise_std_k",
                                      "method", "error"]).to_csv(failures_path, index=False)
        (out_dir / "experiment_manifest.json").write_text(json.dumps(
            {"seeds": seeds, "methods": methods, "sensor_counts": sensors,
             "noise_std_k": noise_levels, "base_config": base_config,
             "plan": plan, "expected_runs": expected_runs,
             "completed_runs": len(rows), "failed_runs": failed,
             "attempted_this_invocation": attempted, "status": status,
             "warning": "Results from smoke or reduced run limits are software checks, not evidence of method superiority."},
            indent=2), encoding="utf-8")

    save_progress("in_progress" if len(completed) < expected_runs else "complete")
    for seed in seeds:
        for sensor_count in sensors:
            for noise in noise_levels:
                cfg = copy.deepcopy(base_config)
                cfg["seed"] = int(seed)
                cfg["data"]["sensor_count"] = int(sensor_count)
                cfg["data"]["noise_std_k"] = float(noise)
                data_path = out_dir / "datasets" / f"seed_{seed}_sensors_{sensor_count}_noise_{noise:g}.npz"
                generate_dataset(cfg, data_path, seed=seed)
                for method in methods:
                    if limit is not None and attempted >= limit:
                        break
                    run_id = run_key(seed, sensor_count, noise, method)
                    if run_id in completed:
                        continue
                    attempted += 1
                    run_name = f"seed_{seed}_sensors_{sensor_count}_noise_{noise:g}_{method}"
                    run_dir = out_dir / "runs" / run_name
                    run_cfg = copy.deepcopy(cfg)
                    # Existing methods compare coordinate PINNs and data-only networks.
                    run_cfg["model"]["architecture"] = "coordinate"
                    training_cfg = run_cfg["training"]
                    if method == "data_only":
                        run_cfg.pop("inverse", None)
                    elif method in ("inverse_source", "inverse_k"):
                        parameter = "source_w_m3" if method == "inverse_source" else "k_w_m_k"
                        truth = float(run_cfg["physics"][parameter])
                        run_cfg["inverse"] = {"parameter": parameter,
                                               "initial_guess": truth * float(plan.get("inverse_initial_fraction", 0.7))}
                    else:
                        run_cfg.pop("inverse", None)
                    training_cfg["adaptive_sampling"] = method == "residual_adaptive"
                    training_cfg["adaptive_loss_weighting"] = method == "adaptive_loss"
                    if method == "pinn_adam_lbfgs":
                        training_cfg["lbfgs_steps"] = int(plan.get("lbfgs_steps", 50))
                    elif method in ("inverse_source", "inverse_k"):
                        training_cfg["lbfgs_steps"] = int(plan.get("inverse_lbfgs_steps", 0))
                    else:
                        training_cfg["lbfgs_steps"] = 0
                    if method not in ("data_only", "pinn_adam", "pinn_adam_lbfgs",
                                      "residual_adaptive", "adaptive_loss", "inverse_source", "inverse_k"):
                        raise ValueError(f"unknown method: {method}")
                    try:
                        start = time.perf_counter()
                        train(run_cfg, data_path, run_dir, physics_informed=method != "data_only")
                        wall = time.perf_counter() - start
                        records, inference = evaluate(data_path, run_dir / "model.pt")
                        metric_names = ("relative_l2", "relative_l2_rise", "rmse_k", "max_abs_k", "hotspot_abs_k")
                        row = {"seed": seed, "sensor_count": sensor_count, "noise_std_k": noise,
                               "method": method, "test_trajectories": len(records),
                               "run_dir": str(run_dir), "dataset_path": str(data_path),
                               "train_wall_seconds": wall, "inference_seconds_per_trajectory": inference,
                               "adam_epochs": int(training_cfg["epochs"]),
                               "lbfgs_steps": int(training_cfg["lbfgs_steps"]),
                               "data_batch": int(training_cfg.get("data_batch", 512)),
                               "collocation_batch": int(training_cfg.get("collocation_batch", 256)),
                               "width": int(run_cfg.get("model", {}).get("width", 48)),
                               "depth": int(run_cfg.get("model", {}).get("depth", 3))}
                        for metric_key in metric_names:
                            row[metric_key] = float(np.mean([r[metric_key] for r in records]))
                            row[f"{metric_key}_std_trajectory"] = float(np.std([r[metric_key] for r in records], ddof=1)) if len(records) > 1 else 0.0
                        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
                        row["peak_cuda_memory_mb"] = meta["peak_cuda_memory_mb"]
                        row["parameter_count"] = meta["parameter_count"]
                        ck = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
                        row["estimated_parameters"] = json.dumps(ck.get("estimated_parameters", {}), sort_keys=True)
                        for parameter in ("source_w_m3", "k_w_m_k"):
                            estimate = ck.get("estimated_parameters", {}).get(parameter)
                            truth = float(run_cfg["physics"][parameter])
                            row[f"estimated_{parameter}"] = float(estimate) if estimate is not None else np.nan
                            row[f"{parameter}_relative_error"] = abs(float(estimate) - truth) / abs(truth) if estimate is not None else np.nan
                        rows.append(row)
                        completed.add(run_id)
                        failed = [item for item in failed if run_key(
                            item["seed"], item["sensor_count"],
                            item["noise_std_k"], item["method"]) != run_id]
                        save_progress("in_progress")
                        print(f"[{len(completed)}/{expected_runs}] {run_name}: complete", flush=True)
                    except Exception as exc:
                        failed = [item for item in failed if run_key(
                            item["seed"], item["sensor_count"],
                            item["noise_std_k"], item["method"]) != run_id]
                        failed.append({"seed": seed, "sensor_count": sensor_count,
                                       "noise_std_k": noise, "method": method,
                                       "error": f"{type(exc).__name__}: {exc}"})
                        save_progress("in_progress")
                        print(f"[{len(completed)}/{expected_runs}] {run_name}: failed: {type(exc).__name__}", flush=True)
                if limit is not None and attempted >= limit:
                    break
            if limit is not None and attempted >= limit:
                break
        if limit is not None and attempted >= limit:
            break
    failed_keys = {run_key(item["seed"], item["sensor_count"],
                           item["noise_std_k"], item["method"]) for item in failed}
    finished = len(completed | failed_keys) >= expected_runs
    final_status = "complete" if len(completed) >= expected_runs else (
        "completed_with_failures" if finished else "partial")
    save_progress(final_status)
    if rows:
        frame = pd.DataFrame(rows)
        keys = ["sensor_count", "noise_std_k", "method"]
        metrics = ["relative_l2", "relative_l2_rise", "rmse_k", "max_abs_k", "hotspot_abs_k", "train_wall_seconds",
                   "inference_seconds_per_trajectory", "peak_cuda_memory_mb",
                   "source_w_m3_relative_error", "k_w_m_k_relative_error"]
        summary = []
        for group_key, group in frame.groupby(keys, dropna=False):
            row = dict(zip(keys, group_key if isinstance(group_key, tuple) else (group_key,)))
            for metric in metrics:
                vals = group[metric].dropna().to_numpy(dtype=float)
                n = len(vals)
                sd = float(np.std(vals, ddof=1)) if n > 1 else (0.0 if n == 1 else np.nan)
                half = float(student_t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
                row[f"{metric}_mean"] = float(np.mean(vals)) if n else np.nan
                row[f"{metric}_std"] = sd
                row[f"{metric}_count"] = n
                row[f"{metric}_ci95_low"] = row[f"{metric}_mean"] - half if n > 1 else np.nan
                row[f"{metric}_ci95_high"] = row[f"{metric}_mean"] + half if n > 1 else np.nan
            summary.append(row)
        pd.DataFrame(summary).to_csv(out_dir / "aggregate_mean_std_ci95.csv", index=False)

    return rows, failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/laptop.yaml")
    parser.add_argument("--plan", default="configs/experiments.yaml")
    parser.add_argument("--output", default="results/experiment_matrix")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--sensor-counts", nargs="+", type=int)
    parser.add_argument("--noise-levels", nargs="+", type=float)
    parser.add_argument("--limit", type=int, help="maximum number of runs (useful for smoke verification)")
    parser.add_argument("--resume", action="store_true", help="resume from successful rows in the output directory")
    args = parser.parse_args()
    config = load_config(args.config)
    with Path(args.plan).open(encoding="utf-8") as f:
        plan = yaml.safe_load(f)
    rows, failed = run_matrix(config, plan, args.output, args.seeds, args.methods,
                              args.limit, args.sensor_counts, args.noise_levels, args.resume)
    print(f"Completed {len(rows)} runs; failed {len(failed)}. Results: {args.output}")


if __name__ == "__main__":
    main()


