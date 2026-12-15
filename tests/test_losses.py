from thermopinn.losses import adaptive_loss_weights

def test_adaptive_weights_are_bounded_and_preserve_sum():
    weights, _ = adaptive_loss_weights({"data": 100.0, "pde": 1.0}, {},
                                       {"data": 1.0, "pde": 1.0})
    assert all(0.1 < value < 1.9 for value in weights.values())
    assert abs(sum(weights.values()) - 2.0) < 1e-9
    assert weights["pde"] > weights["data"]
