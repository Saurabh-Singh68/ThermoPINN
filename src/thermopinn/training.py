"""Small-batch coordinate PINN training with data, PDE, IC, Robin BC, and optional L-BFGS."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from thermopinn.models import CoordinateMLP
from thermopinn.losses import adaptive_loss_weights
from thermopinn.physics.residual import heat_residual, robin_residual
from thermopinn.sampling import residual_resample
from thermopinn.utils.runtime import select_device, seed_everything, peak_cuda_memory_mb


def _boundary_points(n, hi, device):
    u = torch.rand((n, 3), device=device)
    edge = torch.randint(0, 4, (n,), device=device)
    normals = torch.zeros((n, 2), device=device)
    # Edge order: x=0, x=Lx, y=0, y=Ly. All normals point outwards.
    u[:, 0] *= hi[0]
    u[:, 1] *= hi[1]
    normals[edge == 0, 0] = -1
    u[edge == 0, 0] = 0
    normals[edge == 1, 0] = 1
    u[edge == 1, 0] = hi[0]
    normals[edge == 2, 1] = -1
    u[edge == 2, 1] = 0
    normals[edge == 3, 1] = 1
    u[edge == 3, 1] = hi[1]
    u[:, 2] *= hi[2]
    return u, normals


def train(config, data_path, out_dir, physics_informed=True):
    seed = int(config.get("seed", 7))
    seed_everything(seed)
    dev = select_device(config.get("device", "auto"))
    with np.load(data_path, allow_pickle=False) as z:
        xx, yy, tt = z["x_m"], z["y_m"], z["time_s"]
        obs, xy, ti = z["sensor_observations_k"], z["sensor_xy_m"], z["observation_time_indices"]
        split = z["condition_split"].astype(str)
    ids = np.where(split == "train")[0]
    if not len(ids):
        raise ValueError("dataset has no training trajectories")
    p, tr, mc = config["physics"], config["training"], config.get("model", {})
    model = CoordinateMLP(mc.get("width", 48), mc.get("depth", 3)).to(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    ambient = float(p["ambient_k"])
    scale = max(float(p["source_w_m3"]) * p["lx_m"] ** 2 / p["k_w_m_k"], 1.0)
    lo = torch.tensor([0., 0., 0.], device=dev)
    hi = torch.tensor([p["lx_m"], p["ly_m"], p["duration_s"]], device=dev)

    def norm(c):
        return 2 * (c - lo) / (hi - lo) - 1

    def pred(c):
        return ambient + scale * model(norm(c))

    coords, values = [], []
    for ci in ids:
        for j, tidx in enumerate(ti):
            for si, (sx, sy) in enumerate(xy):
                coords.append([sx, sy, tt[tidx]])
                values.append(obs[ci, j, si])
    X = torch.tensor(coords, dtype=torch.float32, device=dev)
    Y = torch.tensor(values, dtype=torch.float32, device=dev).reshape(-1, 1)
    history, start = [], time.perf_counter()
    rho_cp = float(p["rho_kg_m3"]) * float(p["cp_j_kg_k"])
    k, q = float(p["k_w_m_k"]), float(p["source_w_m3"])
    inverse_cfg = config.get("inverse", {})
    estimate_name = inverse_cfg.get("parameter")
    log_parameter = None
    if estimate_name is not None:
        if estimate_name not in ("k_w_m_k", "source_w_m3"):
            raise ValueError("inverse.parameter must be k_w_m_k or source_w_m3")
        initial = k if estimate_name == "k_w_m_k" else q
        if initial <= 0:
            raise ValueError("log-parameter estimation requires a positive initial value")
        log_parameter = torch.nn.Parameter(torch.tensor(np.log(initial), dtype=torch.float32, device=dev))

    def coefficients():
        if log_parameter is None:
            return k, q
        value = torch.exp(log_parameter)
        return (value, q) if estimate_name == "k_w_m_k" else (k, value)

    params = list(model.parameters()) + ([log_parameter] if log_parameter is not None else [])
    opt = torch.optim.Adam(params, lr=float(tr.get("learning_rate", 1e-3)))
    qscale = max(abs(q), k * scale / min(p["lx_m"], p["ly_m"]) ** 2, 1.0)
    epochs, batch = int(tr.get("epochs", 200)), int(tr.get("data_batch", 512))
    nc = int(tr.get("collocation_batch", 256))
    base_weights = {"data": 1.0, "pde": 1.0, "boundary": 1.0, "initial": 1.0}
    base_weights.update(tr.get("loss_weights", {}))
    ema_losses = {}
    for ep in range(epochs):
        order = torch.randperm(len(X), device=dev)
        totals, components = [], {"data": [], "pde": [], "boundary": [], "initial": []}
        for ix in order.split(batch):
            xb, yb = X[ix], Y[ix]
            ld = ((pred(xb) - yb) / scale).square().mean()
            lp = lb = li = torch.zeros((), device=dev)
            k_use, q_use = coefficients()
            if physics_informed:
                candidates = torch.rand((max(nc * 4, nc), 3), device=dev) * (hi - lo) + lo
                if tr.get("adaptive_sampling", False):
                    C = residual_resample(model=pred, candidates=candidates, count=nc,
                                          rho_cp=rho_cp, k=k, source=q)
                else:
                    C = candidates[:nc]
                lp = (heat_residual(pred, C, rho_cp, k_use, q_use) / qscale).square().mean()
                B, normals = _boundary_points(nc, hi, dev)
                bc_scale = max(float(p["h_w_m2_k"]) * scale, 1.0)
                lb = (robin_residual(pred, B, normals, float(p["h_w_m2_k"]), k_use, ambient) /
                      bc_scale).square().mean()
                I = torch.rand((nc, 3), device=dev) * (hi - lo)
                I[:, 2] = 0
                li = ((pred(I) - float(p["initial_k"])) / scale).square().mean()
            loss_values = {"data": ld}
            if physics_informed:
                loss_values.update({"pde": lp, "boundary": lb, "initial": li})
            if tr.get("adaptive_loss_weighting", False):
                effective_weights, ema_losses = adaptive_loss_weights(
                    {name: float(value.detach()) for name, value in loss_values.items()},
                    ema_losses, base_weights)
            else:
                effective_weights = {name: base_weights[name] for name in loss_values}
            loss = sum(float(effective_weights[name]) * value for name, value in loss_values.items())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            totals.append(float(loss.detach()))
            for key, val in zip(components, (ld, lp, lb, li)):
                components[key].append(float(val.detach()))
        row = {"epoch": ep + 1, "loss": float(np.mean(totals))}
        row.update({f"{key}_loss": float(np.mean(vals)) for key, vals in components.items()})
        for name, value in effective_weights.items():
            row[f"weight_{name}"] = float(value)
        if log_parameter is not None:
            row[f"estimated_{estimate_name}"] = float(torch.exp(log_parameter.detach()).cpu())
        history.append(row)

    steps = int(tr.get("lbfgs_steps", 0))
    if physics_informed and steps:
        C = torch.rand((nc, 3), device=dev) * (hi - lo) + lo
        B, normals = _boundary_points(nc, hi, dev)
        I = torch.rand((nc, 3), device=dev) * (hi - lo)
        I[:, 2] = 0
        opt2 = torch.optim.LBFGS(params, max_iter=steps, line_search_fn="strong_wolfe")

        def closure():
            opt2.zero_grad()
            k_use, q_use = coefficients()
            ld = ((pred(X) - Y) / scale).square().mean()
            lp = (heat_residual(pred, C, rho_cp, k_use, q_use) / qscale).square().mean()
            lb = (robin_residual(pred, B, normals, float(p["h_w_m2_k"]), k_use, ambient) /
                  max(float(p["h_w_m2_k"]) * scale, 1.0)).square().mean()
            li = ((pred(I) - float(p["initial_k"])) / scale).square().mean()
            loss = (float(base_weights.get("data", 1.0)) * ld
                    + float(base_weights.get("pde", 1.0)) * lp
                    + float(base_weights.get("boundary", 1.0)) * lb
                    + float(base_weights.get("initial", 1.0)) * li)
            loss.backward()
            return loss

        opt2.step(closure)

    duration = time.perf_counter() - start
    peak_memory = peak_cuda_memory_mb(dev)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    estimates = {}
    if log_parameter is not None:
        estimates[estimate_name] = float(torch.exp(log_parameter.detach()).cpu())
    torch.save({"state_dict": model.cpu().state_dict(),
                "model": {"width": mc.get("width", 48), "depth": mc.get("depth", 3)},
                "config": config, "ambient_k": ambient, "output_scale": scale,
                "estimated_parameters": estimates},
               out / "model.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(
        {"seed": seed, "device": str(dev), "train_seconds": duration,
         "physics_informed": physics_informed, "epochs": epochs,
         "peak_cuda_memory_mb": peak_memory,
         "estimated_parameters": estimates}, indent=2), encoding="utf-8")
    return model, history


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = CoordinateMLP(**ck["model"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck

