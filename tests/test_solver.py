import numpy as np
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

def test_insulated_uniform_source_matches_analytic_energy_balance():
    q, rho, cp, t0, duration = 2.0e4, 1800.0, 900.0, 300.0, 3.0
    reference = t0 + q * duration / (rho * cp)
    for nx, ny, dt in ((5, 7, 0.5), (11, 9, 0.2)):
        c = HeatConfig(nx=nx, ny=ny, duration_s=duration, dt_s=dt,
                       rho_kg_m3=rho, cp_j_kg_k=cp, h_w_m2_k=0,
                       initial_k=t0, ambient_k=t0, source_w_m3=q)
        field = solve_heat(c)["temperature_k"]
        assert np.max(np.abs(field[-1] - reference)) < 2e-5
