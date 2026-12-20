"""Streamlit research prototype; all data shown here are synthetic."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

from thermopinn.config import load_config
from thermopinn.data import generate_dataset
from thermopinn.evaluation import regression_metrics
from thermopinn.training import load_model, train

st.set_page_config(page_title="ThermoPINN research prototype", layout="wide")
st.title("ThermoPINN · synthetic thermal field")
st.warning("Research prototype using synthetic conduction data. Not validated for battery engineering or safety.")
st.info("The laptop spectral model uses known physics only; sensor/noise settings do not change its forward prediction. Select the coordinate architecture in the YAML for sensor-trained PINNs.")
config_name = st.selectbox("Configuration", ["configs/laptop.yaml", "configs/colab.yaml"])
sensor_count = st.slider("Sparse sensor count", min_value=4, max_value=20, value=8)
noise_std = st.select_slider("Observation noise standard deviation (K)", options=[0.0, 0.1, 0.5, 1.0], value=0.0)
mode = st.radio("Run mode", ["Train a configured model", "Use an existing checkpoint"], horizontal=True)
checkpoint_path = st.text_input("Checkpoint path", "results/demo/model.pt")
if st.button("Generate data and run"):
    try:
        if mode == "Train a configured model":
            cfg = load_config(config_name)
        else:
            model, ck = load_model(checkpoint_path, device="cpu")
            cfg = ck["config"]
        cfg["data"]["sensor_count"] = sensor_count
        cfg["data"]["noise_std_k"] = noise_std
        data_path = "data/generated/dashboard_demo.npz"
        generate_dataset(cfg, data_path)
        if mode == "Train a configured model":
            checkpoint_path = "results/dashboard/model.pt"
            train(cfg, data_path, "results/dashboard", physics_informed=True)
            model, ck = load_model(checkpoint_path, device="cpu")
        with np.load(data_path, allow_pickle=False) as z:
            ids = np.where(z["condition_split"].astype(str) == "test")[0]
            if not len(ids):
                raise ValueError("No held-out trajectory exists in this dataset.")
            idx = int(ids[0])
            ti = len(z["time_s"]) // 2
            X, Y = np.meshgrid(z["x_m"], z["y_m"])
            coords = np.c_[X.ravel(), Y.ravel(), np.full(X.size, z["time_s"][ti])]
            conditioned = int(ck["model"].get("input_dim", 3)) == 4
            if conditioned:
                multiplier = float(z["source_multiplier"][idx]) if "source_multiplier" in z else 1.0
                coords = np.column_stack((coords, np.full(len(coords), 2 * (multiplier - 1))))
            p = ck["config"]["physics"]
            c = torch.tensor(coords, dtype=torch.float32)
            lo = c.new_tensor([0., 0., 0.])
            hi = c.new_tensor([p["lx_m"], p["ly_m"], p["duration_s"]])
            norm = 2 * (c[:, :3] - lo) / (hi - lo) - 1
            if conditioned:
                norm = torch.cat((norm, c[:, 3:4]), dim=1)
            with torch.no_grad():
                pred = (ck["ambient_k"] + ck["output_scale"] * model(norm)).numpy().reshape(Y.shape)
            ref = z["temperature_k"][idx, ti]
            st.subheader("Held-out field comparison")
            m = regression_metrics(pred, ref, offset=ck["ambient_k"])
            c1, c2, c3 = st.columns(3)
            c1.metric("RMSE (K)", f"{m['rmse_k']:.5g}")
            c2.metric("Relative L2 rise", f"{m['relative_l2_rise']:.5g}")
            c3.metric("Hotspot error (K)", f"{m['hotspot_abs_k']:.5g}")
            fig = go.Figure()
            fig.add_trace(go.Heatmap(x=z["x_m"], y=z["y_m"], z=pred, colorbar={"title": "K"}, name="Prediction"))
            sensor = z["sensor_xy_m"]
            fig.add_trace(go.Scatter(x=sensor[:, 0], y=sensor[:, 1], mode="markers",
                                     marker={"color": "white", "symbol": "circle-open", "size": 10},
                                     name="Sensor locations"))
            fig.update_layout(title="Predicted temperature and sensor locations", xaxis_title="x (m)", yaxis_title="y (m)")
            st.plotly_chart(fig, use_container_width=True)
            errfig = go.Figure(go.Heatmap(x=z["x_m"], y=z["y_m"], z=np.abs(pred-ref), colorbar={"title": "K"}))
            errfig.update_layout(title="Absolute error (K)", xaxis_title="x (m)", yaxis_title="y (m)")
            st.plotly_chart(errfig, use_container_width=True)
    except Exception as exc:
        st.exception(exc)

