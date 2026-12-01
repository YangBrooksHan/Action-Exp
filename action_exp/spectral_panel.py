"""Compare fixed-endpoint Gaussian paths and residual covariance rank by recording."""
import argparse
import json
from math import erf

import numpy as np


from .basis import clamped_bspline
from .recorded_oracle import quadrature
from .spectral_field import euler_amplitude, fit_field
from .tracking_replay import track


def normal_crps(error, deviation):
    """Marginal CRPS in the units of the observation, with its point-mass limit."""
    z = np.divide(error, deviation, out=np.zeros_like(error), where=deviation > 0)
    normal = np.exp(-z*z/2) / np.sqrt(2*np.pi)
    score = error*(np.vectorize(erf, otypes=[float])(z/np.sqrt(2))) + deviation*(2*normal-1/np.sqrt(np.pi))
    return np.where(deviation > 0, score, np.abs(error))


def fit_panel(data):
    chart, _ = np.linalg.qr(clamped_bspline(np.linspace(0, 1, 21), 8))
    scale = float(np.sqrt(np.mean(data["target0"]**2)))
    clean = chart.T @ data["target0"] / scale
    mean_map, spectrum, axes = fit_field(data["history0"]/scale, clean, data["record0"])
    modes = np.kron(chart, np.eye(3)) @ axes
    arms = {"exact": np.sqrt(spectrum), "mean": np.zeros(24)}
    for family in ("independent", "bridge", "transport"):
        arms[family] = euler_amplitude(spectrum, family)
    for rank in (0, 3, 8):
        clipped = spectrum.copy()
        clipped[:24-rank] = np.mean(clipped[:24-rank])
        arms[f"rank{rank}"] = np.sqrt(clipped)

    def score(split):
        past = data[f"history{split}"].reshape(-1, 15)/scale
        coeff = mean_map[0] + past @ mean_map[1:]
        mean = scale * (chart @ coeff.reshape(-1, 8, 3))
        truth = data[f"target{split}"]
        ids = data[f"record{split}"]
        variance_modes = (modes**2).reshape(21, 3, 24)
        records = {}
        for name, amplitude in arms.items():
            std = scale * np.sqrt(variance_modes @ (amplitude**2))
            errors = []
            for i, tick in enumerate(data[f"tick{split}"]):
                weights = quadrature(data[f"time{split}"][i])
                grid = np.arange(21)*tick
                response = track(grid, chart, np.zeros(8), 5., 2.)
                bias = scale * (response @ coeff[i].reshape(8, 3)) - truth[i]
                factors = scale*(np.kron(response, np.eye(3)) @ axes)*amplitude
                variance = np.sum(factors**2, axis=1).reshape(21, 3)
                crps = weights @ normal_crps(truth[i]-mean[i], std).mean(axis=1)
                rmse = np.sqrt(weights @ (bias**2+variance).sum(axis=1))
                coverage = weights @ (np.abs(truth[i]-mean[i]) <= 1.64485362695*std).mean(axis=1)
                errors.append([1000*crps, 1000*rmse, coverage])
            errors = np.asarray(errors)
            records[name] = {int(j): errors[ids == j].mean(axis=0).tolist() for j in np.unique(ids)}
        return records

    valid, test = score(1), score(2)
    ranks = ("rank0", "rank3", "rank8", "exact")
    selected = min(ranks, key=lambda name: np.mean(list(valid[name].values()),axis=0)[0])
    return dict(metrics=["command_marginal_crps_mm", "servo_root_expected_squared_mm",
                         "command_marginal_90_coverage"], spectrum=spectrum.tolist(),
                scale_m=scale, selected_rank_arm=selected, validation=valid, test=test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    args = parser.parse_args()
    with np.load(args.file) as panel:
        print(json.dumps(fit_panel(panel), allow_nan=False))
