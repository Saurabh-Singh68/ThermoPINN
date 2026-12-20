"""Small reproducible comparison on the same synthetic held-out trajectories."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from thermopinn.config import load_config
from thermopinn.data import generate_dataset
from thermopinn.models.mlp import _robin_modes
from thermopinn.training import train, load_model
from thermopinn.evaluation import regression_metrics


def series(p, x, y, t, multiplier, modes):
    """Independent analytical time factors in a truncated Robin expansion."""
    mx, nx, bx = _robin_modes(modes, p["h_w_m2_k"] * p["lx_m"] / p["k_w_m_k"])
    my, ny, by = _robin_modes(modes, p["h_w_m2_k"] * p["ly_m"] / p["k_w_m_k"])
    ex = np.cos((x[:, None] / p["lx_m"] - .5) * mx) / nx
    ey = np.cos((y[:, None] / p["ly_m"] - .5) * my) / ny
    alpha = p["k_w_m_k"] / (p["rho_kg_m3"] * p["cp_j_kg_k"])
    rate = alpha * ((mx / p["lx_m"])[:, None]**2 + (my / p["ly_m"])[None, :]**2)
    z = t[:, None, None] * rate
    response = np.broadcast_to(t[:, None, None], z.shape).copy()
    np.divide(-np.expm1(-z), rate, out=response, where=rate != 0)
    field = np.einsum("xi,yj,tij,ij->tyx", ex, ey, response, bx[:, None]*by[None, :], optimize=True)
    return p["ambient_k"] + multiplier * p["source_w_m3"] / (p["rho_kg_m3"] * p["cp_j_kg_k"]) * field


def predict(model, ck, x, y, t, multiplier):
    tt, yy, xx = np.meshgrid(t, y, x, indexing="ij")
    p = ck["config"]["physics"]
    coords = np.column_stack((xx.ravel(), yy.ravel(), tt.ravel()))
    norm = 2 * coords / np.array([p["lx_m"], p["ly_m"], p["duration_s"]]) - 1
    if ck["model"].get("input_dim", 3) == 4:
        norm = np.column_stack((norm, np.full(len(norm), 2*(multiplier-1))))
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(norm), 128):
            dtype = torch.float64 if ck["model"].get("architecture") == "robin_spectral" else torch.float32
            c = torch.tensor(norm[i:i+128], dtype=dtype)
            chunks.append(model(c).numpy().ravel())
    return (ck["ambient_k"] + ck["output_scale"] * np.concatenate(chunks).astype(float)).reshape(tt.shape)


def inverse_study(args):
    """Compare single-parameter recovery with held-out sensor trajectories."""
    torch.set_num_threads(1)
    rows = []
    with tempfile.TemporaryDirectory(prefix="thermopinn-inverse-") as tmp:
        root = Path(tmp)
        for seed in args.seeds:
            for noise in (0.0, 0.1):
                cfg = load_config(args.config)
                cfg["seed"], cfg["device"] = seed, "cpu"
                cfg["physics"].update(duration_s=300.0, dt_s=2.0)
                cfg["data"].update(sensor_count=12, observation_times=9, noise_std_k=noise)
                data = root / "data.npz"
                generate_dataset(cfg, data)
                for parameter in ("source_w_m3", "k_w_m_k"):
                    truth = float(cfg["physics"][parameter])
                    for method in ("coordinate", "robin_spectral"):
                        run = copy.deepcopy(cfg)
                        run["model"]["architecture"] = method
                        run["inverse"] = {"parameter": parameter, "initial_guess": .7*truth}
                        if parameter == "k_w_m_k":
                            run["inverse"]["bounds"] = [.1, 50.]
                        run["training"]["lbfgs_steps"] = 100
                        out = root / method
                        start = time.perf_counter()
                        train(run, data, out)
                        elapsed = time.perf_counter() - start
                        model, ck = load_model(out / "model.pt")
                        estimate = ck["estimated_parameters"][parameter]
                        with np.load(data) as z:
                            idx = int(np.flatnonzero(z["condition_split"] == "test")[0])
                            pred = predict(model, ck, z["x_m"], z["y_m"], z["time_s"],
                                           float(z["source_multiplier"][idx]))
                            field_error = regression_metrics(pred, z["temperature_k"][idx])["rmse_k"]
                        row = dict(seed=seed, noise_k=noise, parameter=parameter, method=method,
                                   truth=truth, estimate=estimate, relative_error=abs(estimate-truth)/truth,
                                   test_rmse_k=field_error, train_wall_s=elapsed)
                        rows.append(row)
                        print(json.dumps(row), flush=True)
    out = Path("reports/spectral_inverse.csv" if args.output == "reports/spectral_study.csv" else args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/laptop.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 21, 42])
    ap.add_argument("--output", default="reports/spectral_study.csv")
    ap.add_argument("--durations", type=float, nargs="+", default=[10, 300])
    ap.add_argument("--inverse", action="store_true", help="run the single-parameter inverse study")
    args = ap.parse_args()
    if args.inverse:
        inverse_study(args)
        return
    torch.set_num_threads(1)
    rows = []
    with tempfile.TemporaryDirectory(prefix="thermopinn-study-") as tmp:
        root = Path(tmp)
        for duration in args.durations:
            for seed in args.seeds:
                cfg = load_config(args.config)
                cfg["seed"], cfg["device"] = seed, "cpu"
                cfg["physics"]["duration_s"] = duration
                cfg["physics"]["dt_s"] = .25 if duration <= 10 else 2
                cfg["data"]["noise_std_k"] = 0.0
                data = root / "data.npz"
                generate_dataset(cfg, data)
                with np.load(data) as z:
                    idx = int(np.flatnonzero(z["condition_split"] == "test")[0])
                    x, y, t = z["x_m"], z["y_m"], z["time_s"]
                    m, ref = float(z["source_multiplier"][idx]), z["temperature_k"][idx]
                exact = series(cfg["physics"], x, y, t, m, 96)
                coarse_series = series(cfg["physics"], x, y, t, m, 48)
                floor = regression_metrics(ref, exact, offset=cfg["physics"]["ambient_k"])
                convergence = float(np.max(np.abs(exact - coarse_series)))
                for method in ("coordinate", "robin_spectral"):
                    run_cfg = copy.deepcopy(cfg)
                    run_cfg["model"]["architecture"] = method
                    out = root / method
                    start = time.perf_counter()
                    train(run_cfg, data, out)
                    elapsed = time.perf_counter() - start
                    model, ck = load_model(out / "model.pt")
                    pred = predict(model, ck, x, y, t, m)
                    metrics = regression_metrics(pred, ref, offset=cfg["physics"]["ambient_k"])
                    analytic = regression_metrics(pred, exact, offset=cfg["physics"]["ambient_k"])
                    meta = json.loads((out / "metadata.json").read_text())
                    row = {"duration_s": duration, "seed": seed, "method": method,
                           "rmse_fv_k": metrics["rmse_k"], "max_abs_fv_k": metrics["max_abs_k"],
                           "rise_relative_l2_fv": metrics["relative_l2_rise"],
                           "rmse_series_k": analytic["rmse_k"], "max_abs_series_k": analytic["max_abs_k"],
                           "fv_vs_series_rmse_k": floor["rmse_k"],
                           "series_48_vs_96_max_k": convergence,
                           "train_wall_s": elapsed, "parameters": meta["parameter_count"],
                           "modal_residual_loss": meta.get("modal_residual_loss")}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
