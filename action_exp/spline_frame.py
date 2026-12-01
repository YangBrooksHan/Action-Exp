"""Coordinate maps from an orthonormal spline chart to fixed attention rows."""
import numpy as np

from .tracking_replay import track
from .basis import clamped_bspline


def attention_frame(chart, kind, reference=None):
    h, k = chart.shape
    phase = np.linspace(0, 1, h)
    if kind == "grid":
        return chart, chart.T, phase
    if kind == "coefficient":
        return np.eye(k), np.eye(k), np.linspace(0, 1, k)
    if kind == "canonical":
        change = reference.T @ chart
        return change, change.T, np.linspace(0, 1, k)
    sites = np.rint(np.linspace(0, h-1, k)).astype(int)
    sample = chart[sites]
    if np.linalg.matrix_rank(sample) != k:
        raise ValueError("Selected sites cannot identify the spline")
    if kind in ("paired-sites", "servo-sites"):
        response = sample
        if kind == "servo-sites":
            time = np.arange(h)/30.
            response = track(time, chart, np.zeros(k), 5., 2.)[sites]
        lift = np.vstack((sample, response))
        return lift, np.linalg.pinv(lift), np.tile(phase[sites], 2)
    if kind == "polar":
        left, _, right = np.linalg.svd(sample, full_matrices=False)
        unitary = left @ right
        return unitary, unitary.T, phase[sites]
    if kind == "sites":
        return sample, np.linalg.solve(sample, np.eye(k)), phase[sites]
    raise ValueError(f"Unknown frame {kind}")

def overlap_bias(h, k, variant):
    """A prior on physical sites from the support of the raw, clamped basis."""
    sites = np.rint(np.linspace(0, h-1, k)).astype(int)
    values = clamped_bspline(np.linspace(0, 1, h), k)[sites]
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    cosine = np.clip(values @ values.T, 0., 1.)
    if variant == "shuffled":
        permutation = np.random.default_rng(392).permutation(k)
        cosine = cosine[np.ix_(permutation, permutation)]
    mask = np.full_like(cosine, -np.inf)
    allowed = cosine > 0.
    if variant == "support":
        mask[allowed] = 0.
    elif variant in ("weighted", "shuffled"):
        mask[allowed] = np.log(cosine[allowed])
    else:
        raise ValueError(f"Unknown overlap bias {variant}")
    return mask
