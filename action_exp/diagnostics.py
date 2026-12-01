"""Physical-time diagnostics for action reconstruction and interventions."""
import numpy as np


def overlap_disagreement(samples, weights):
    """Score disagreement on a common grid, with zero weight for absent samples.

    Samples and weights have shape [windows, time, channels]. The score is a
    weighted sum of squared differences from the shared trace on each coordinate.
    A coordinate with fewer than two contributing windows has no overlap test.
    """
    samples = np.asarray(samples, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if samples.shape != weights.shape or samples.ndim != 3 or min(samples.shape) == 0:
        raise ValueError("expected matching nonempty [windows, time, channels] arrays")
    if not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError("weights must be finite and nonnegative")
    active = weights > 0
    if not np.all(np.isfinite(samples[active])):
        raise ValueError("observed samples must be finite")
    samples = np.where(active, samples, 0)
    total_weight = weights.sum(axis=0)
    shared = np.divide((samples * weights).sum(axis=0), total_weight,
                       out=np.zeros_like(total_weight), where=total_weight > 0)
    overlap = active.sum(axis=0) >= 2
    residual = (weights * (samples - shared)**2).sum(axis=0)
    return float(residual[overlap].sum()), int(overlap.sum())


def signed_response(positive, negative, reference, support, weights):
    """Summarize paired equal-dose output edits in shared physical coordinates."""
    positive, negative, reference = (np.asarray(v, dtype=float) for v in (positive, negative, reference))
    support = np.asarray(support)
    weights = np.asarray(weights, dtype=float)
    if positive.ndim != 2 or min(positive.shape) == 0:
        raise ValueError("responses must have shape [time, channels]")
    if negative.shape != positive.shape or reference.shape != positive.shape:
        raise ValueError("responses must have matching shapes")
    if support.dtype != bool or support.shape != positive.shape or weights.shape != positive.shape:
        raise ValueError("expected a boolean support and weight per output coordinate")
    if not all(np.all(np.isfinite(v)) for v in (positive, negative, reference, weights)):
        raise ValueError("responses and weights must be finite")
    if np.any(weights < 0):
        raise ValueError("weights must be nonnegative")
    odd = (positive - negative) / 2
    even = (positive + negative) / 2 - reference
    odd_energy = weights * odd**2
    return dict(odd_inside=float(odd_energy[support].sum()),
                odd_outside=float(odd_energy[~support].sum()),
                even_total=float(np.sum(weights * even**2)))
