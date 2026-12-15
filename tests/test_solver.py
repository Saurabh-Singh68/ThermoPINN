import numpy as np
from thermopinn.physics import HeatConfig,solve_heat

def test_equilibrium_is_preserved():
    c=HeatConfig(nx=8,ny=7,duration_s=1,dt_s=.2,initial_k=300,ambient_k=300,source_w_m3=0)
    assert np.max(np.abs(solve_heat(c)["temperature_k"]-300))<1e-5

def test_heat_source_increases_mean_temperature():
    c=HeatConfig(nx=8,ny=8,duration_s=2,dt_s=.2,initial_k=300,ambient_k=300,source_w_m3=1e5)
    a=solve_heat(c)["temperature_k"]
    assert np.isfinite(a).all() and a[-1].mean()>300
