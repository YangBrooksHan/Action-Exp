"""Held-out linear velocity prediction with exact Gaussian noise integration."""
import argparse
import json

import numpy as np

from .basis import clamped_bspline
from .spline_frame import attention_frame
from .tracking_replay import track
from .recorded_oracle import quadrature


def evaluate(data, clocks=(.2, .5, .8)):
    basis = clamped_bspline(np.linspace(0, 1, 21), 8)
    chart, _ = np.linalg.qr(basis)
    lift, restriction, _ = attention_frame(chart, "sites")
    synth = np.kron(lift, np.eye(3))
    noise_cov = synth @ synth.T
    scale = np.sqrt(np.mean(data["target0"] ** 2))

    def features(split):
        target = (lift @ chart.T @ data[f"target{split}"] / scale).reshape(-1, 24)
        past = data[f"history{split}"].reshape(len(target), -1) / scale
        return np.column_stack((np.ones(len(past)), past)), target, data[f"record{split}"]

    past, target, ids = features(0)
    _, ix, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weight = 1. / (len(counts) * counts[ix])
    root_weight = np.sqrt(weight[:, None])
    predictor = np.linalg.lstsq(root_weight * past, root_weight * target, rcond=None)[0]
    resid = target - past @ predictor
    cov = resid.T @ (weight[:, None] * resid)
    past_test, truth, record = features(2)
    resid_test = truth - past_test @ predictor
    def operators(sigma):
        mixed = (1 - sigma) ** 2 * cov + sigma ** 2 * noise_cov
        cross = sigma * noise_cov - (1 - sigma) * cov
        full = np.linalg.solve(mixed, cross.T).T
        local = np.zeros_like(full)
        for j in range(8):
            site = slice(3*j, 3*j+3)
            local[site, site] = np.linalg.solve(mixed[site, site], cross[site, site].T).T
        return {"full": full, "site": local}

    cases = []
    for sigma in clocks:
        loss = {}
        for name, op in operators(sigma).items():
            # The target velocity is noise minus clean. Integrate the noise exactly.
            error = resid_test @ (np.eye(24) + (1 - sigma) * op).T
            noise_error = sigma * op - np.eye(24)
            variance = np.trace(noise_error @ noise_cov @ noise_error.T)
            mse = (np.sum(error**2, axis=1) + variance) / 24
            loss[name] = {int(i): float(np.mean(mse[record == i])) for i in np.unique(record)}
        full_mean, site_mean = (np.mean(list(loss[name].values())) for name in ("full", "site"))
        cases.append(dict(sigma=sigma, full=full_mean, site=site_mean,
                          relative_reduction=1-full_mean/site_mean, recording_mse=loss))
    # For affine velocity, Euler transports the centered noise by matrix products.
    centered = {name: np.eye(24) for name in ("full", "site")}
    for sigma in (1., .75, .5, .25):
        for name, op in operators(sigma).items():
            centered[name] = (np.eye(24) - op / 4) @ centered[name]
    forecast = (past_test @ predictor).reshape(-1, 8, 3)
    decoded = chart @ restriction
    endpoint = {name: [] for name in centered}
    for i, tick in enumerate(data["tick2"]):
        phase = np.arange(21) * tick
        response = track(phase, decoded, np.zeros(8), 5., 2.)
        bias = scale * (response @ forecast[i]) - data["target2"][i]
        score_weights = quadrature(data["time2"][i])
        for name, transform in centered.items():
            output_noise = scale * np.kron(response, np.eye(3)) @ transform @ synth
            variance = (output_noise**2).sum(axis=1).reshape(21, 3)
            expected_square = score_weights @ (bias**2 + variance).sum(axis=1)
            endpoint[name].append(1000 * np.sqrt(expected_square))
    endpoint_by_record = {
        name: {int(j): float(np.mean(np.asarray(errors)[record == j])) for j in np.unique(record)}
        for name, errors in endpoint.items()
    }
    return dict(servo_root_expected_square_mm=endpoint_by_record, train_recordings=len(counts), test_recordings=len(np.unique(record)),
                train_rms_scale_m=scale, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel")
    args = parser.parse_args()
    with np.load(args.panel) as panel:
        print(json.dumps(evaluate(panel), allow_nan=False))
