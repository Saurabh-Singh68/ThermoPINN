"""Analytical spatial and temporal refinement checks for the insulated Fourier mode."""
import argparse
import csv
from pathlib import Path

import numpy as np

from thermopinn.physics import HeatConfig, solve_heat


def run(output):
    rows = []
    rho, cp, conductivity, length = 1800.0, 900.0, 1.5, 0.04
    t0, amplitude, duration = 298.15, 2.0, 20.0
    alpha = conductivity / (rho * cp)

    for n in (8, 16, 32):
        dx = length / n
        x = (np.arange(n) + 0.5) * dx
        X, Y = np.meshgrid(x, x)
        mode = np.cos(np.pi * X / length) * np.cos(np.pi * Y / length)
        initial = t0 + amplitude * mode
        cfg = HeatConfig(lx_m=length, ly_m=length, nx=n, ny=n,
                         duration_s=duration, dt_s=0.2, rho_kg_m3=rho,
                         cp_j_kg_k=cp, k_w_m_k=conductivity, h_w_m2_k=0,
                         ambient_k=t0, initial_k=t0, source_w_m3=0)
        predicted = solve_heat(cfg, initial)["temperature_k"][-1]
        rate = alpha * np.pi**2 * 2.0 / length**2
        exact = t0 + amplitude * np.exp(-rate * duration) * mode
        rows.append({"study": "space", "n": n, "dt_s": cfg.dt_s,
                     "rmse_k": float(np.sqrt(np.mean((predicted - exact)**2))),
                     "reference": "continuum Neumann Fourier mode"})

    n = 16
    dx = length / n
    x = (np.arange(n) + 0.5) * dx
    X, Y = np.meshgrid(x, x)
    mode = np.cos(np.pi * X / length) * np.cos(np.pi * Y / length)
    initial = t0 + amplitude * mode
    discrete_rate = alpha * 2.0 * 4.0 * np.sin(np.pi / (2*n))**2 / dx**2
    exact = t0 + amplitude * np.exp(-discrete_rate * duration) * mode
    for dt in (2.0, 1.0, 0.5, 0.25):
        cfg = HeatConfig(lx_m=length, ly_m=length, nx=n, ny=n,
                         duration_s=duration, dt_s=dt, rho_kg_m3=rho,
                         cp_j_kg_k=cp, k_w_m_k=conductivity, h_w_m2_k=0,
                         ambient_k=t0, initial_k=t0, source_w_m3=0)
        predicted = solve_heat(cfg, initial)["temperature_k"][-1]
        rows.append({"study": "time", "n": n, "dt_s": dt,
                     "rmse_k": float(np.sqrt(np.mean((predicted - exact)**2))),
                     "reference": "semi-discrete Neumann mode"})

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/solver_refinement.csv")
    args = parser.parse_args()
    rows = run(args.output)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
