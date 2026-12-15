from thermopinn.data import generate_dataset
from thermopinn.training import train

def test_tiny_cpu_training_writes_checkpoint(tmp_path):
    config = {
        "seed": 3, "device": "cpu",
        "physics": {"lx_m": 0.04, "ly_m": 0.04, "nx": 5, "ny": 5, "duration_s": 1.0, "dt_s": 0.5,
                    "rho_kg_m3": 1800.0, "cp_j_kg_k": 900.0, "k_w_m_k": 1.5, "h_w_m2_k": 8.0, "source_w_m3": 100.0, "ambient_k": 298.15, "initial_k": 298.15},
        "data": {"sensor_count": 3, "observation_times": 2,
                 "train_conditions": 2, "validation_conditions": 1, "test_conditions": 1},
        "model": {"width": 8, "depth": 1},
        "training": {"epochs": 2, "data_batch": 8, "collocation_batch": 4,
                     "learning_rate": 0.001, "lbfgs_steps": 0,
                     "loss_weights": {"data": 1, "pde": 1, "boundary": 1, "initial": 1}}
    }
    data = generate_dataset(config, tmp_path / "tiny.npz")
    _, history = train(config, data, tmp_path / "run", physics_informed=True)
    assert len(history) == 2
    assert (tmp_path / "run" / "model.pt").exists()
    assert all(k in history[-1] for k in ("data_loss", "pde_loss", "boundary_loss", "initial_loss"))

