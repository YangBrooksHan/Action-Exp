"""Unbiased paired-draw scores conditional on a single observed future."""
import numpy as np

from .recorded_oracle import quadrature
from .tracking_replay import track


def fair_trajectory_scores(first, second, target, time, tick):
    weights = quadrature(time)
    def norm(values):
        return np.sqrt(weights @ np.sum(values**2, axis=-1))
    distances = np.abs(first-target) + np.abs(second-target) - np.abs(first-second)
    marginal = weights @ np.mean(distances, axis=-1) / 2
    energy = (norm(first-target) + norm(second-target) - norm(first-second)) / 2
    grid = np.arange(len(time))*tick
    delivered = [track(grid, command, np.zeros(3), 5., 2.) for command in (first, second)]
    tracking = sum(norm(x-target) for x in delivered)/2
    return 1000 * np.array([marginal, energy, tracking])
