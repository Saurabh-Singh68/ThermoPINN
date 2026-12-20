import numpy as np
from thermopinn.data import generate_dataset
from thermopinn.training import load_model, train
import torch

def _config():
    return {
        "seed": 3, "device": "cpu",
        "physics": {"lx_m": 0.04, "ly_m": 0.04, "nx": 5, "ny": 5,
                    "duration_s": 1.0, "dt_s": 0.5, "rho_kg_m3": 1800.0,
                    "cp_j_kg_k": 900.0, "k_w_m_k": 1.5, "h_w_m2_k": 8.0,
                    "source_w_m3": 100.0, "ambient_k": 298.15, "initial_k": 298.15},
        "data": {"sensor_count": 3, "observation_times": 2,
                 "train_conditions": 2, "validation_conditions": 1, "test_conditions": 1},
        "model": {"width": 8, "depth": 1},
        "training": {"epochs": 2, "data_batch": 8, "collocation_batch": 4,
                     "learning_rate": 0.001, "lbfgs_steps": 0, "adaptive_loss_weighting": True,
                     "loss_weights": {"data": 1, "pde": 1, "boundary": 1, "initial": 1}}
    }

def test_tiny_cpu_training_writes_checkpoint(tmp_path):
    config = _config()
    data = generate_dataset(config, tmp_path / "tiny.npz")
    _, history = train(config, data, tmp_path / "run", physics_informed=True)
    assert len(history) == 2
    assert (tmp_path / "run" / "model.pt").exists()
    assert all(k in history[-1] for k in ("data_loss", "pde_loss", "boundary_loss", "initial_loss", "weight_data", "weight_pde"))

def test_inverse_source_parameter_remains_positive(tmp_path):
    config = _config()
    data = generate_dataset(config, tmp_path / "tiny.npz")
    config["inverse"] = {"parameter": "source_w_m3", "initial_guess": 70.0}
    _, history = train(config, data, tmp_path / "inverse", physics_informed=True)
    assert abs(history[0]["estimated_source_w_m3"] - 70.0) < 2.0
    assert history[-1]["estimated_source_w_m3"] > 0
    assert (tmp_path / "inverse" / "model.pt").exists()

def test_source_conditioning_trains_four_input_model_and_saves_multipliers(tmp_path):
    config = _config()
    config["data"]["source_multipliers"] = [0.8, 1.2, 0.9, 1.4]
    config["model"]["conditioning"] = "source_multiplier"
    config["training"]["adaptive_sampling"] = True
    config["training"]["lbfgs_steps"] = 1
    data = generate_dataset(config, tmp_path / "conditioned.npz")
    with np.load(data, allow_pickle=False) as z:
        assert z["source_multiplier"].tolist() == [0.8, 1.2, 0.9, 1.4]
        assert z["condition_split"].astype(str).tolist() == ["train", "train", "validation", "test"]
    _, history = train(config, data, tmp_path / "conditioned", physics_informed=True)
    model, checkpoint = load_model(tmp_path / "conditioned" / "model.pt")
    assert checkpoint["model"]["input_dim"] == 4
    assert model(torch.zeros((3, 4))).shape == (3, 1)
    assert "val_relative_l2" in history[-1]


def test_spectral_checkpoint_and_inverse_source(tmp_path):
    config = _config()
    config["model"].update(architecture="robin_spectral", modes=4, kernel_degree=8)
    config["training"].update(epochs=2, spectral_lbfgs_steps=0)
    data = generate_dataset(config, tmp_path / "spectral.npz")
    _, history = train(config, data, tmp_path / "spectral")
    model, ck = load_model(tmp_path / "spectral" / "model.pt")
    assert ck["model"]["architecture"] == "robin_spectral"
    assert history[-1]["modal_residual_loss"] >= 0
    config["inverse"] = {"parameter": "source_w_m3"}
    _, _ = train(config, data, tmp_path / "inverse_spectral")
    _, inverse = load_model(tmp_path / "inverse_spectral" / "model.pt")
    assert inverse["estimated_parameters"]["source_w_m3"] > 0
    assert inverse["model"]["physics"]["source_w_m3"] == inverse["estimated_parameters"]["source_w_m3"]
