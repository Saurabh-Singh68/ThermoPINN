"""Create synthetic trajectories and sensor observations."""
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from thermopinn.physics import HeatConfig,solve_heat

def generate_dataset(config,output,seed=None):
    p=config["physics"]; d=config.get("data",{}); seed=int(config.get("seed",7) if seed is None else seed)
    rng=np.random.default_rng(seed); ntrain=int(d.get("train_conditions",5)); nval=int(d.get("validation_conditions",1)); ntest=int(d.get("test_conditions",2))
    if ntrain < 1 or nval < 1 or ntest < 1:
        raise ValueError("at least one train, validation, and test condition is required")
    if int(d.get("sensor_count", 12)) < 1 or int(d.get("observation_times", 9)) < 1:
        raise ValueError("sensor_count and observation_times must be positive")
    noise_std = float(d.get("noise_std_k", 0.0))
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std_k must be finite and nonnegative")
    count=ntrain+nval+ntest
    multipliers=np.asarray(d.get("source_multipliers", np.ones(count)), dtype=float)
    if multipliers.shape != (count,) or not np.isfinite(multipliers).all() or np.any(multipliers <= 0):
        raise ValueError(f"data.source_multipliers must contain {count} finite positive values")
    first=solve_heat(HeatConfig(**p)); nx=len(first["x_m"]); ny=len(first["y_m"])
    ns=min(int(d.get("sensor_count",12)),nx*ny); ij=np.array(np.unravel_index(rng.choice(nx*ny,ns,replace=False),(ny,nx)))
    xy=np.c_[first["x_m"][ij[1]],first["y_m"][ij[0]]]
    tids=np.unique(np.linspace(0,len(first["time_s"])-1,int(d.get("observation_times",9))).round().astype(int))
    allfields=[]; obs=[]; source=[]; splits=[]
    for ci,m in enumerate(multipliers):
        cc=HeatConfig(**{**p,"source_w_m3":float(p["source_w_m3"])*m}); s=solve_heat(cc); allfields.append(s["temperature_k"])
        f=RegularGridInterpolator((s["time_s"],s["y_m"],s["x_m"]),s["temperature_k"])
        pts=np.array([[s["time_s"][ti],y,x] for ti in tids for x,y in xy])
        v=f(pts).reshape(len(tids),ns); v+=rng.normal(0,noise_std,v.shape); obs.append(v)
        source.append(cc.source_w_m3); splits.append("train" if ci<ntrain else "validation" if ci<ntrain+nval else "test")
    out=Path(output); out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,x_m=s["x_m"],y_m=s["y_m"],time_s=s["time_s"],temperature_k=np.stack(allfields),
        sensor_xy_m=xy,observation_time_indices=tids,sensor_observations_k=np.stack(obs),
        source_multiplier=multipliers,
        condition_split=np.array(splits),source_w_m3=np.array(source),ground_truth_json=np.array(json.dumps(p)),seed=np.array(seed))
    return out

