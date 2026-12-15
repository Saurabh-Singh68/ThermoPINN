import numpy as np
import pytest
from thermopinn.physics import HeatConfig, solve_heat

def test_equilibrium_is_preserved():
    c = HeatConfig(nx=8, ny=7, duration_s=1, dt_s=.2, initial_k=300,
                   ambient_k=300, source_w_m3=0)
    assert np.max(np.abs(solve_heat(c)["temperature_k"] - 300)) < 1e-5

def test_heat_source_increases_mean_temperature():
    c = HeatConfig(nx=8, ny=8, duration_s=2, dt_s=.2, initial_k=300,
                   ambient_k=300, source_w_m3=1e5)
    a = solve_heat(c)["temperature_k"]
    assert np.isfinite(a).all() and a[-1].mean() > 300

def test_heat_solver_rejects_nonfinite_configuration():
    with pytest.raises(ValueError, match="finite"):
        solve_heat(HeatConfig(dt_s=float("nan")))

def test_insulated_uniform_source_matches_analytic_energy_balance():
    q, rho, cp, t0, duration = 2.0e4, 1800.0, 900.0, 300.0, 3.0
    reference = t0 + q * duration / (rho * cp)
    for nx, ny, dt in ((5, 7, 0.5), (11, 9, 0.2)):
        c = HeatConfig(nx=nx, ny=ny, duration_s=duration, dt_s=dt,
                       rho_kg_m3=rho, cp_j_kg_k=cp, h_w_m2_k=0,
                       initial_k=t0, ambient_k=t0, source_w_m3=q)
        field = solve_heat(c)["temperature_k"]
        assert np.max(np.abs(field[-1] - reference)) < 2e-5

def test_convective_solver_satisfies_discrete_energy_balance():
    c = HeatConfig(lx_m=.04, ly_m=.03, nx=8, ny=6, duration_s=2.0, dt_s=.2,
                   rho_kg_m3=1800, cp_j_kg_k=900, k_w_m_k=1.5, h_w_m2_k=8,
                   ambient_k=298.15, initial_k=310.0, source_w_m3=2e4)
    result = solve_heat(c)
    fields = result["temperature_k"]
    t0, t1 = fields[0], fields[-1]
    dx, dy = result["dx_m"], result["dy_m"]
    face_x = c.h_w_m2_k / (1 + c.h_w_m2_k * dx / (2 * c.k_w_m_k))
    face_y = c.h_w_m2_k / (1 + c.h_w_m2_k * dy / (2 * c.k_w_m_k))
    mean_t = .5 * (fields[:-1] + fields[1:])
    boundary_power = (face_x * dy * (2 * c.ny * c.ambient_k - mean_t[:, :, 0].sum(axis=1) - mean_t[:, :, -1].sum(axis=1))
                      + face_y * dx * (2 * c.nx * c.ambient_k - mean_t[:, 0, :].sum(axis=1) - mean_t[:, -1, :].sum(axis=1)))
    stored_energy_change = (c.rho_kg_m3 * c.cp_j_kg_k * dx * dy * (t1 - t0).sum())
    generated_energy = c.source_w_m3 * c.lx_m * c.ly_m * c.duration_s
    lost_energy = -boundary_power @ np.diff(result["time_s"])
    assert abs(stored_energy_change - (generated_energy - lost_energy)) < 1e-8

def test_robin_boundary_cools_hot_field():
    c = HeatConfig(nx=8, ny=8, duration_s=2, dt_s=.1, initial_k=310,
                   ambient_k=298.15, h_w_m2_k=10, source_w_m3=0)
    field = solve_heat(c)["temperature_k"]
    assert field[-1].mean() < field[0].mean()
    assert field[-1].mean() > c.ambient_k

def _insulated_fourier_case(n, dt):
    rho, cp, conductivity, length = 1800.0, 900.0, 1.5, 0.04
    t0, amplitude, duration = 298.15, 2.0, 20.0
    dx = length / n
    x = (np.arange(n) + 0.5) * dx
    X, Y = np.meshgrid(x, x)
    mode = np.cos(np.pi * X / length) * np.cos(np.pi * Y / length)
    initial = t0 + amplitude * mode
    config = HeatConfig(lx_m=length, ly_m=length, nx=n, ny=n,
                        duration_s=duration, dt_s=dt, rho_kg_m3=rho,
                        cp_j_kg_k=cp, k_w_m_k=conductivity, h_w_m2_k=0,
                        ambient_k=t0, initial_k=t0, source_w_m3=0)
    result = solve_heat(config, initial_field=initial)
    alpha = conductivity / (rho * cp)
    continuum_rate = alpha * np.pi**2 * (2 / length**2)
    continuum_exact = t0 + amplitude * np.exp(-continuum_rate * duration) * mode
    discrete_rate = alpha * 2 * 4 * np.sin(np.pi / (2*n))**2 / dx**2
    discrete_exact = t0 + amplitude * np.exp(-discrete_rate * duration) * mode
    return result["temperature_k"][-1], continuum_exact, discrete_exact

def test_grid_refinement_converges_to_neumann_fourier_solution():
    errors = []
    for n in (8, 16, 32):
        field, exact, _ = _insulated_fourier_case(n, 0.2)
        errors.append(np.sqrt(np.mean((field - exact)**2)))
    assert errors[2] < errors[1] < errors[0]
    assert errors[0] / errors[1] > 3.5

def test_crank_nicolson_time_refinement_is_second_order():
    errors = []
    for dt in (2.0, 1.0, 0.5):
        field, _, discrete_exact = _insulated_fourier_case(16, dt)
        errors.append(np.sqrt(np.mean((field - discrete_exact)**2)))
    assert errors[2] < errors[1] < errors[0]
    assert errors[0] / errors[1] > 3.5
