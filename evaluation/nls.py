"""Normalized label shift for a valid conflicting E-T-V observation."""
import math

def normalized_label_shift(prediction, text, visual):
    """Return (prediction - visual)/(text - visual); undefined inputs return None."""
    try:
        p, t, v = map(float, (prediction, text, visual))
    except (TypeError, ValueError):
        return None
    if not all(map(math.isfinite, (p, t, v))) or t == v:
        return None
    return (p - v) / (t - v)
