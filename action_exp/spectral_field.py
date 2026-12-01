"""Recording-weighted Gaussian action field in orthonormal spline coordinates."""
import numpy as np


def fit_field(history, clean, record, floor=1e-4):
    """Fit mean and pooled residual spectrum on normalized training examples."""
    past = history.reshape(len(history), -1)
    design = np.column_stack((np.ones(len(past)), past))
    coordinates = clean.reshape(len(clean), -1)
    _, groups, counts = np.unique(record, return_inverse=True, return_counts=True)
    weights = 1 / (len(counts) * counts[groups])
    root = np.sqrt(weights[:, None])
    coef = np.linalg.lstsq(root * design, root * coordinates, rcond=None)[0]
    residual = coordinates - design @ coef
    eigenvalues, axes = np.linalg.eigh(residual.T @ (weights[:, None] * residual))
    return coef, np.maximum(eigenvalues, floor), axes


def gaussian_path(t, eigenvalues, family, diffusivity=1.):
    """Variance and its derivative in noise-to-data time, in each eigenmode."""
    if family == "independent":
        coupling_term = 0.
    elif family == "bridge":
        if diffusivity <= 0:
            raise ValueError("The Brownian variance rate must be positive")
        coupling_term = np.sqrt(diffusivity**2 + 4 * eigenvalues)
    elif family == "transport":
        coupling_term = 2 * np.sqrt(eigenvalues)
    else:
        raise ValueError(f"Unknown path {family}")
    variance = (1-t)**2 + t*t*eigenvalues + t*(1-t)*coupling_term
    derivative = -2*(1-t) + 2*t*eigenvalues + (1-2*t)*coupling_term
    return variance, derivative


def euler_amplitude(eigenvalues, family, steps=4, diffusivity=1.):
    multiplier = np.ones_like(eigenvalues)
    for j in range(steps):
        variance, derivative = gaussian_path(j/steps, eigenvalues, family, diffusivity)
        multiplier *= 1 + derivative / (2*steps*variance)
    return multiplier


def mean_field_control(members, trials=40000, kappa=.5, duration=1., seed=1729):
    """Exact finite-ensemble transition for the standardized linear interaction."""
    rng = np.random.default_rng(seed)
    start = rng.normal(size=(trials, members))
    center = start.mean(axis=1, keepdims=True)
    noise = rng.normal(size=start.shape)
    fade = np.exp(-kappa*duration)
    deviations = fade*(start-center) + np.sqrt(1-fade**2)*(noise-noise.mean(axis=1, keepdims=True))
    center += np.sqrt(2*kappa*duration/members)*rng.normal(size=(trials, 1))
    sample = center + deviations
    second = np.mean(sample**2)
    covariance = np.mean((sample.sum(axis=1)**2-(sample**2).sum(axis=1))/(members*(members-1)))
    expected = 2*kappa*duration/members
    return dict(members=members, trials=trials, variance=float(second),
                pair_covariance=float(covariance), expected_variance=1+expected,
                expected_pair_covariance=expected)
