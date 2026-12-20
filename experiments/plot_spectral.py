from pathlib import Path
import copy
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import torch

project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project / "src"))
sys.path.insert(0, str(project / "experiments"))
from thermopinn.config import load_config
from thermopinn.data import generate_dataset
from thermopinn.training import train, load_model
from compare_spectral import predict

torch.set_num_threads(1)
cfg = load_config(project / "configs/laptop.yaml")
cfg["seed"], cfg["device"] = 7, "cpu"
cfg["physics"].update(duration_s=300.0, dt_s=2.0)
cfg["data"].update(sensor_count=8, noise_std_k=0.0)
with tempfile.TemporaryDirectory(prefix="thermopinn-plot-") as tmp:
    root = Path(tmp)
    data = root / "data.npz"
    generate_dataset(cfg, data)
    with np.load(data) as z:
        idx = int(np.flatnonzero(z["condition_split"] == "test")[0])
        x, y, t = z["x_m"].copy(), z["y_m"].copy(), z["time_s"].copy()
        ref = z["temperature_k"][idx].copy()
        multiplier = float(z["source_multiplier"][idx])
    predictions = {}
    for method in ("coordinate", "robin_spectral"):
        run = copy.deepcopy(cfg)
        run["model"]["architecture"] = method
        out = root / method
        train(run, data, out)
        model, checkpoint = load_model(out / "model.pt")
        predictions[method] = predict(model, checkpoint, x, y, t, multiplier)

old, new = predictions["coordinate"], predictions["robin_spectral"]
ambient = cfg["physics"]["ambient_k"]
rmse = lambda p: float(np.sqrt(np.mean((p-ref)**2)))
print(f"All-time RMSE: coordinate={rmse(old):.9g} K, spectral={rmse(new):.9g} K")
print(f"Final-time RMSE: coordinate={np.sqrt(np.mean((old[-1]-ref[-1])**2)):.9g} K, spectral={np.sqrt(np.mean((new[-1]-ref[-1])**2)):.9g} K")
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 9})
fig, axs = plt.subplots(2, 3, figsize=(14, 8.5), layout="constrained")
fig.suptitle("ThermoPINN | Held-out synthetic thermal field", fontsize=17, fontweight="bold")
extent = [0, cfg["physics"]["lx_m"]*100, 0, cfg["physics"]["ly_m"]*100]
def heat(ax, values, title, cmap, norm=None, unit="K"):
    im = ax.imshow(values, origin="lower", extent=extent, cmap=cmap, norm=norm,
                   interpolation="nearest", aspect="equal")
    ax.set(title=title, xlabel="x (cm)", ylabel="y (cm)")
    fig.colorbar(im, ax=ax, shrink=.78, label=unit)
    return im

ref_rise = ref[-1]-ambient
new_rise = new[-1]-ambient
lo = min(ref_rise.min(), new_rise.min())
hi = max(ref_rise.max(), new_rise.max())
shared = Normalize(lo, hi)
heat(axs[0, 0], ref_rise, "Reference · temperature rise", "inferno", shared)
heat(axs[0, 1], new_rise, "Spectral PINN · temperature rise", "inferno", shared)
heat(axs[0, 2], np.abs(new[-1]-ref[-1])*1e6,
     "Spectral PINN · absolute error", "viridis", unit="µK")
heat(axs[1, 0], old[-1]-ambient, "Original PINN · own scale", "inferno")
heat(axs[1, 1], np.abs(old[-1]-ref[-1]), "Original PINN · absolute error", "viridis")
cy, cx = len(y)//2, len(x)//2
ax = axs[1, 2]
ax.plot(t, ref[:, cy, cx]-ambient, color="#1d4ed8", lw=3, label="Reference")
ax.plot(t, new[:, cy, cx]-ambient, color="#e87919", lw=1.8, ls="--", label="Spectral PINN")
ax.set(title="Centre cell · temperature rise", xlabel="Time (s)", ylabel="Rise (K)")
ax.grid(alpha=.25)
ax.legend(loc="best")
ax.text(.03, .03, f"Original PINN all-field RMSE: {rmse(old):.3g} K\n"
        f"Spectral PINN all-field RMSE: {rmse(new):.3g} K",
        transform=ax.transAxes, fontsize=8, va="bottom",
        bbox={"facecolor":"white", "alpha":.85, "edgecolor":"none"})
fig.supxlabel("15 × 15 cells · 300 s · source multiplier 1.35 · seed 7 · noiseless synthetic reference",
              fontsize=9, color="#444444")
output = project / "reports" / "figures" / "spectral_comparison.png"
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
print(output)
