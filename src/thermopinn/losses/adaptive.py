"""Bounded exponential moving-average loss-magnitude balancing."""
import math

def adaptive_loss_weights(loss_values, ema_state, base_weights, beta=0.9, min_factor=0.25, max_factor=4.0):
    """Balance normalized scalar losses; this is not gradient-norm/GradNorm weighting."""
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must lie in [0, 1)")
    active = {k: max(float(v), 1e-12) for k, v in loss_values.items() if base_weights.get(k, 1.0) > 0}
    if not active:
        return {}, ema_state
    for key, value in active.items():
        ema_state[key] = beta * ema_state.get(key, value) + (1.0 - beta) * value
    mean_ema = sum(ema_state[k] for k in active) / len(active)
    factors = {k: min(max((mean_ema / max(ema_state[k], 1e-12)) ** 0.5, min_factor), max_factor)
               for k in active}
    weights = {k: float(base_weights.get(k, 1.0)) * factors[k] for k in active}
    target = sum(float(base_weights.get(k, 1.0)) for k in active)
    total = sum(weights.values())
    return {k: v * target / max(total, 1e-12) for k, v in weights.items()}, ema_state
