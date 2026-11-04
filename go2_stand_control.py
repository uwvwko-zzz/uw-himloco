"""Position-target shaping shared by Torch training, NumPy sim and deployment."""
import math


def shape_target(raw, previous, dt, tau_s=0., max_velocity=0.):
    """One update on the configured clock; supports NumPy and Torch arrays."""
    if not all(math.isfinite(v) for v in (dt, tau_s, max_velocity)) or dt <= 0 or min(tau_s, max_velocity) < 0:
        raise ValueError('Invalid target shaping timing or bounds')
    if tau_s == 0 and max_velocity == 0:
        return raw
    alpha = 1. if tau_s == 0 else -math.expm1(-dt / tau_s)
    delta = alpha * (raw - previous)
    if max_velocity > 0:
        bound = max_velocity * dt
        delta = delta.clip(-bound, bound)
    return previous + delta
