"""Small-batch coordinate PINN training for homogeneous transient conduction."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from thermopinn.models import CoordinateMLP
from thermopinn.models.mlp import build_model
from thermopinn.losses import adaptive_loss_weights
from thermopinn.physics.residual import heat_residual, robin_residual
from thermopinn.sampling import residual_resample
from thermopinn.utils.runtime import select_device, seed_everything, peak_cuda_memory_mb


def _boundary_points(n, hi, device):
    """Uniform points on the four faces with outward unit normals."""
    u = torch.rand((n, 3), device=device)
    edge = torch.randint(0, 4, (n,), device=device)
    normals = torch.zeros((n, 2), device=device)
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
    """Train a data-only model or PINN and persist weights, history, and metadata.

    Optional ``model.conditioning: source_multiplier`` appends a dimensionless
    source-condition coordinate, enabling held-out heat-source experiments.
    ``inverse.parameter`` may estimate one positive base conductivity or source.
    """
    architecture = config.get("model", {}).get("architecture", "coordinate")
    if architecture == "robin_spectral":
        if not physics_informed:
            raise ValueError("robin_spectral is physics-only; use coordinate for data-only")
        return train_spectral(config, data_path, out_dir)
    if architecture != "coordinate":
        raise ValueError(f"unknown architecture: {architecture}")
    if data_path is None:
        raise ValueError("coordinate training requires a dataset")
    seed = int(config.get("seed", 7))
    seed_everything(seed)
    dev = select_device(config.get("device", "auto"))
    with np.load(data_path, allow_pickle=False) as z:
        xx, yy, tt = z["x_m"], z["y_m"], z["time_s"]
        obs, xy, ti = z["sensor_observations_k"], z["sensor_xy_m"], z["observation_time_indices"]
        split = z["condition_split"].astype(str)
        multipliers = z["source_multiplier"].astype(float) if "source_multiplier" in z else np.ones(len(split))
        reference_fields = z["temperature_k"]
    ids = np.where(split == "train")[0]
    validation_ids = np.where(split == "validation")[0]
    if not len(ids):
        raise ValueError("dataset has no training trajectories")
    p, tr, mc = config["physics"], config["training"], config.get("model", {})
    conditioned = mc.get("conditioning") == "source_multiplier"
    if mc.get("conditioning") not in (None, "source_multiplier"):
        raise ValueError("model.conditioning must be null or source_multiplier")
    if not conditioned and not np.allclose(multipliers, multipliers[0]):
        raise ValueError("varying source conditions require model.conditioning: source_multiplier")
    if conditioned and (np.any(multipliers < 0.5) or np.any(multipliers > 1.5)):
        raise ValueError("conditioned source multipliers must be within [0.5, 1.5]")
    model = CoordinateMLP(mc.get("width", 48), mc.get("depth", 3), 4 if conditioned else 3).to(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    ambient = float(p["ambient_k"])
    inverse_cfg = config.get("inverse", {})
    estimate_name = inverse_cfg.get("parameter")
    q = float(p["source_w_m3"])
    k = float(p["k_w_m_k"])
    q_reference = float(inverse_cfg.get("initial_guess", q)) if estimate_name == "source_w_m3" else q
    k_reference = float(inverse_cfg.get("initial_guess", k)) if estimate_name == "k_w_m_k" else k
    scale = max(q_reference * p["lx_m"] ** 2 / k_reference, 1.0)
    lo = torch.tensor([0., 0., 0.], device=dev)
    hi = torch.tensor([p["lx_m"], p["ly_m"], p["duration_s"]], device=dev)
    train_multipliers = torch.tensor(multipliers[ids], dtype=torch.float32, device=dev)

    def append_condition(points, values):
        if not conditioned:
            return points
        return torch.cat((points, (2.0 * (values.reshape(-1, 1) - 1.0))), dim=1)

    def normalized(c):
        xyz = 2 * (c[:, :3] - lo) / (hi - lo) - 1
        return torch.cat((xyz, c[:, 3:]), dim=1) if conditioned else xyz

    def pred(c):
        return ambient + scale * model(normalized(c))

    coords, values = [], []
    for ci in ids:
        for j, tidx in enumerate(ti):
            for si, (sx, sy) in enumerate(xy):
                coords.append([sx, sy, tt[tidx]])
                values.append(obs[ci, j, si])
    X0 = torch.tensor(coords, dtype=torch.float32, device=dev)
    X = append_condition(X0, torch.tensor([multipliers[i] for i in ids for _ in range(len(ti) * len(xy))],
                                          dtype=torch.float32, device=dev))
    Y = torch.tensor(values, dtype=torch.float32, device=dev).reshape(-1, 1)
    history, start = [], time.perf_counter()
    rho_cp = float(p["rho_kg_m3"]) * float(p["cp_j_kg_k"])
    log_parameter = None
    if estimate_name is not None:
        if estimate_name not in ("k_w_m_k", "source_w_m3"):
            raise ValueError("inverse.parameter must be k_w_m_k or source_w_m3")
        initial = float(inverse_cfg.get("initial_guess", k if estimate_name == "k_w_m_k" else q))
        if initial <= 0:
            raise ValueError("log-parameter estimation requires a positive initial value")
        log_parameter = torch.nn.Parameter(torch.tensor(np.log(initial), dtype=torch.float32, device=dev))

    def coefficients():
        if log_parameter is None:
            return k, q
        value = torch.exp(log_parameter)
        return (value, q) if estimate_name == "k_w_m_k" else (k, value)

    def sample_domain(n, t0=False):
        points = torch.rand((n, 3), device=dev) * (hi - lo)
        if t0:
            points[:, 2] = 0
        if conditioned:
            idx = torch.randint(len(train_multipliers), (n,), device=dev)
            mult = train_multipliers[idx]
            return append_condition(points, mult), mult
        return points, torch.ones(n, device=dev)

    def source_for(mult, qvalue):
        return torch.as_tensor(qvalue, dtype=torch.float32, device=dev) * mult.reshape(-1, 1)

    def evaluate_validation():
        if not len(validation_ids):
            return {}
        # Flatten in (t,y,x) order to match the stored solver array.
        tg, yg, xg = np.meshgrid(tt, yy, xx, indexing="ij")
        base_coords = np.column_stack((xg.ravel(), yg.ravel(), tg.ravel()))
        records = []
        with torch.inference_mode():
            for ci in validation_ids:
                mult = float(multipliers[ci])
                coords_np = base_coords
                if conditioned:
                    coords_np = np.column_stack((base_coords, np.full(len(base_coords), 2 * (mult - 1))))
                predictions = []
                for start_idx in range(0, len(coords_np), 2048):
                    c = torch.tensor(coords_np[start_idx:start_idx + 2048], dtype=torch.float32, device=dev)
                    predictions.append(pred(c).cpu().numpy().ravel())
                pred_field = np.concatenate(predictions).reshape(len(tt), len(yy), len(xx))
                error = pred_field - reference_fields[ci]
                records.append((float(np.linalg.norm(error.ravel()) / max(np.linalg.norm(reference_fields[ci].ravel()), 1e-12)),
                                float(np.linalg.norm(error.ravel()) / max(np.linalg.norm((reference_fields[ci] - ambient).ravel()), 1e-12)),
                                float(np.sqrt(np.mean(error ** 2))),
                                float(abs(np.max(pred_field) - np.max(reference_fields[ci])))))
        return {"val_relative_l2": float(np.mean([r[0] for r in records])),
                "val_relative_l2_rise": float(np.mean([r[1] for r in records])),
                "val_rmse_k": float(np.mean([r[2] for r in records])),
                "val_hotspot_abs_k": float(np.mean([r[3] for r in records]))}

    params = list(model.parameters()) + ([log_parameter] if log_parameter is not None else [])
    opt = torch.optim.Adam(params, lr=float(tr.get("learning_rate", 1e-3)))
    qscale = max(abs(q_reference), k_reference * scale / min(p["lx_m"], p["ly_m"]) ** 2, 1.0)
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
                candidates, candidate_mult = sample_domain(max(nc * 4, nc))
                candidate_source = source_for(candidate_mult, q_use)
                if tr.get("adaptive_sampling", False):
                    C = residual_resample(model=pred, candidates=candidates, count=nc,
                                          rho_cp=rho_cp, k=k_use, source=candidate_source)
                    multiplier_for_c = (C[:, 3:4] / 2 + 1) if conditioned else torch.ones((nc, 1), device=dev)
                    candidate_source = source_for(multiplier_for_c, q_use)
                else:
                    C, candidate_source = candidates[:nc], candidate_source[:nc]
                lp = (heat_residual(pred, C, rho_cp, k_use, candidate_source) / qscale).square().mean()
                B0, normals = _boundary_points(nc, hi, dev)
                if conditioned:
                    boundary_mult = train_multipliers[torch.randint(len(train_multipliers), (nc,), device=dev)]
                    B = append_condition(B0, boundary_mult)
                else:
                    B = B0
                bc_scale = max(float(p["h_w_m2_k"]) * scale, 1.0)
                lb = (robin_residual(pred, B, normals, float(p["h_w_m2_k"]), k_use, ambient) / bc_scale).square().mean()
                I, _ = sample_domain(nc, t0=True)
                li = ((pred(I) - float(p["initial_k"])) / scale).square().mean()
            loss_values = {"data": ld}
            if physics_informed:
                loss_values.update({"pde": lp, "boundary": lb, "initial": li})
            if tr.get("adaptive_loss_weighting", False):
                effective_weights, ema_losses = adaptive_loss_weights(
                    {name: float(value.detach()) for name, value in loss_values.items()}, ema_losses, base_weights)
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
        val_interval = max(int(tr.get("validation_interval", 10)), 1)
        if (ep + 1) % val_interval == 0 or ep + 1 == epochs:
            row.update(evaluate_validation())
        if log_parameter is not None:
            row[f"estimated_{estimate_name}"] = float(torch.exp(log_parameter.detach()).cpu())
        history.append(row)

    steps = int(tr.get("lbfgs_steps", 0))
    if physics_informed and steps:
        C, cmult = sample_domain(nc)
        B0, normals = _boundary_points(nc, hi, dev)
        if conditioned:
            bc_mult = train_multipliers[torch.randint(len(train_multipliers), (nc,), device=dev)]
            B = append_condition(B0, bc_mult)
        else:
            B = B0
        I, _ = sample_domain(nc, t0=True)
        opt2 = torch.optim.LBFGS(params, max_iter=steps, line_search_fn="strong_wolfe")

        def closure():
            opt2.zero_grad()
            k_use, q_use = coefficients()
            ld = ((pred(X) - Y) / scale).square().mean()
            lp = (heat_residual(pred, C, rho_cp, k_use, source_for(cmult, q_use)) / qscale).square().mean()
            lb = (robin_residual(pred, B, normals, float(p["h_w_m2_k"]), k_use, ambient) /
                  max(float(p["h_w_m2_k"]) * scale, 1.0)).square().mean()
            li = ((pred(I) - float(p["initial_k"])) / scale).square().mean()
            loss = (float(base_weights.get("data", 1.0)) * ld + float(base_weights.get("pde", 1.0)) * lp
                    + float(base_weights.get("boundary", 1.0)) * lb + float(base_weights.get("initial", 1.0)) * li)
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
                "model": {"width": mc.get("width", 48), "depth": mc.get("depth", 3), "input_dim": 4 if conditioned else 3},
                "config": config, "ambient_k": ambient, "output_scale": scale,
                "estimated_parameters": estimates}, out / "model.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(
        {"seed": seed, "device": str(dev), "train_seconds": duration,
         "physics_informed": physics_informed, "epochs": epochs,
         "peak_cuda_memory_mb": peak_memory, "parameter_count": sum(x.numel() for x in model.parameters()),
         "estimated_parameters": estimates}, indent=2), encoding="utf-8")
    return model, history


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["model"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


def train_spectral(config, data_path, out_dir):
    """Train a shared modal response with a dimensionless ODE residual.

    The kernel uses physics only. Optional single-parameter inversion uses
    training sensor observations after kernel training.
    """
    seed = int(config.get("seed", 7))
    seed_everything(seed)
    p = config["physics"]
    mc, tr = config.get("model", {}), config.get("training", {})
    conditioned = mc.get("conditioning") == "source_multiplier"
    if mc.get("conditioning") not in (None, "source_multiplier"):
        raise ValueError("unsupported spectral conditioning")
    if data_path is None and config.get("inverse", {}).get("parameter") is not None:
        raise ValueError("spectral inverse estimation requires a dataset")
    if data_path is not None:
        with np.load(data_path, allow_pickle=False) as z:
            multipliers = z["source_multiplier"] if "source_multiplier" in z else np.ones(1)
            if not conditioned and not np.allclose(multipliers, 1.0):
                raise ValueError("varying sources require source_multiplier conditioning")
            if "ground_truth_json" in z and json.loads(str(z["ground_truth_json"])) != p:
                raise ValueError("dataset physics does not match configuration")
    scale = max(float(p["source_w_m3"]) * p["lx_m"]**2 / p["k_w_m_k"], 1.0)
    if config.get("inverse", {}).get("parameter") is not None:
        scale = 1.0  # Avoid using the unknown parameter for output scaling.
    spec = {"architecture": "robin_spectral", "physics": p, "output_scale": scale,
            "modes": int(mc.get("modes", 12)), "degree": int(mc.get("kernel_degree", 48)),
            "input_dim": 4 if conditioned else 3}
    # Small float64 scalar problem runs efficiently on CPU.
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    start = time.perf_counter()
    try:
        model = build_model(spec).cpu()
        kernel = model.kernel
        s = torch.linspace(0, 1, 1025, dtype=torch.float64).reshape(-1, 1)
        kernel.fit(s)
        final_loss = float(kernel.residual(s).square().mean().detach())
        history = [{"stage": "least_squares", "loss": final_loss,
                    "modal_residual_loss": final_loss}]
        estimates = {}
        inverse = config.get("inverse", {})
        parameter = inverse.get("parameter")
        if parameter is not None:
            estimates = _fit_spectral_parameter(model, spec, data_path, inverse, conditioned)
            spec["physics"] = {**p, **estimates}
            fitted = build_model(spec)
            fitted.kernel.load_state_dict(model.kernel.state_dict())
            model = fitted
        elapsed = time.perf_counter() - start
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "model": spec, "config": config,
                    "ambient_k": float(p["ambient_k"]), "output_scale": scale,
                    "estimated_parameters": estimates}, out / "model.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        (out / "metadata.json").write_text(json.dumps({
            "seed": seed, "device": "cpu", "train_seconds": elapsed,
            "architecture": "robin_spectral", "physics_informed": True,
            "parameter_count": sum(v.numel() for v in model.parameters()),
            "solver": "float64 Chebyshev least squares", "collocation_points": 1025,
            "modal_residual_loss": final_loss, "training_data": "physics only",
            "peak_cuda_memory_mb": None, "estimated_parameters": estimates
        }, indent=2), encoding="utf-8")
        return model, history
    finally:
        torch.set_num_threads(previous_threads)


def _fit_spectral_parameter(model, spec, data_path, inverse, conditioned):
    """Fit one parameter using training observations only, in Kelvin."""
    from scipy.optimize import minimize_scalar

    parameter = inverse["parameter"]
    if parameter not in ("source_w_m3", "k_w_m_k"):
        raise ValueError("inverse parameter must be source_w_m3 or k_w_m_k")
    p = spec["physics"]
    with np.load(data_path, allow_pickle=False) as z:
        ids = np.flatnonzero(z["condition_split"].astype(str) == "train")
        if not len(ids):
            raise ValueError("inverse fit requires training trajectories")
        xy, times = z["sensor_xy_m"], z["time_s"][z["observation_time_indices"]]
        multipliers = z["source_multiplier"][ids] if "source_multiplier" in z else np.ones(len(ids))
        obs = z["sensor_observations_k"][ids].reshape(-1)
    coords = np.array([[x, y, t] for _ in ids for t in times for x, y in xy])
    norm = 2 * coords / np.array([p["lx_m"], p["ly_m"], p["duration_s"]]) - 1
    if conditioned:
        cond = np.repeat(2 * (multipliers - 1), len(times) * len(xy))
        norm = np.column_stack((norm, cond))
    inputs = torch.tensor(norm, dtype=torch.float64)
    target = torch.tensor(obs - p["ambient_k"], dtype=torch.float64)
    def response(physics):
        candidate = build_model({**spec, "physics": physics, "output_scale": 1.0})
        candidate.kernel.load_state_dict(model.kernel.state_dict())
        with torch.no_grad():
            return candidate(inputs).reshape(-1)
    if parameter == "source_w_m3":
        unit = response({**p, "source_w_m3": 1.0})
        denominator = float(unit @ unit)
        if denominator < 1e-30:
            raise ValueError("source is unidentifiable from these observations")
        estimate = max(float(unit @ target) / denominator, 0.0)
    else:
        bounds = inverse.get("bounds")
        if not bounds or len(bounds) != 2 or not 0 < bounds[0] < bounds[1]:
            raise ValueError("conductivity fitting requires positive inverse.bounds [low, high]")
        def objective(k):
            error = response({**p, "k_w_m_k": float(k)}) - target
            return float(error.square().mean())
        result = minimize_scalar(objective, bounds=tuple(bounds), method="bounded",
                                 options={"xatol": 1e-8})
        if not result.success:
            raise RuntimeError("conductivity fit failed")
        estimate = float(result.x)
    return {parameter: estimate}
