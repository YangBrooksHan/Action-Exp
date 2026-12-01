"""Finite-horizon label and noise operators for the action-head comparison."""
import json

import numpy as np

from .basis import clamped_bspline
from .servo_projection import fit


def diagnostic(times, basis, bandwidth=5., multiplier=2.):
    """All norms refer to one axis, on the head's unweighted Euclidean coordinates."""
    identity = np.eye(len(times))
    axes, _ = np.linalg.qr(basis, mode="reduced")
    # Apply the same linear label fit to each impulse, fixing the measured initial
    # position at zero even when the first row of an impulse target is nonzero.
    command = fit(times, identity, basis, bandwidth, multiplier, initial=np.zeros(len(times)))
    encoded = axes.T @ command
    singular = np.linalg.svd(encoded, compute_uv=False)
    return {
        "rank": len(singular),
        "singular_values": singular.tolist(),
        "discarded_to_retained_gain": float(np.linalg.norm(encoded @ (identity - axes @ axes.T), 2)),
        "gaussian_w2_per_sqrt_rank": float(np.sqrt(np.mean((singular - 1.)**2))),
    }


if __name__ == "__main__":
    grid = np.arange(21)/30
    print(json.dumps({k: diagnostic(grid, basis) for k, basis in (
        ("dense", np.eye(21)), ("spline", clamped_bspline(grid/grid[-1], 8)))}, indent=2))
