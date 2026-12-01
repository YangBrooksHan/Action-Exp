"""Run the synthetic representation oracle with python -m action_exp.oracle."""
import json

import numpy as np

from .basis import MetricBasis, clamped_bspline, dct_basis


def run():
    frames = 40
    rank = 8
    times = np.linspace(0, 1, frames)
    weights = np.ones(frames) / frames
    motion = (3 * times**2 - 2 * times**3)[:, None]
    switch = 17
    gripper = (np.arange(frames) >= switch).astype(float)[:, None]
    dense = MetricBasis(np.eye(frames), weights)
    spline = MetricBasis(clamped_bspline(times, rank), weights)
    dct = MetricBasis(dct_basis(frames, rank), weights)

    def score(motion_basis, gripper_basis):
        motion_fit = motion_basis.decode(motion_basis.encode(motion))
        gripper_fit = gripper_basis.decode(gripper_basis.encode(gripper))
        crosses = np.flatnonzero(gripper_fit[:, 0] >= 0.5)
        return {
            "scalar_coordinates": motion_basis.basis.shape[1] + gripper_basis.basis.shape[1],
            "motion_rmse": float(np.sqrt(np.sum(weights[:, None] * (motion - motion_fit)**2))),
            "gripper_rmse": float(np.sqrt(np.sum(weights[:, None] * (gripper - gripper_fit)**2))),
            "gripper_onset_sample": int(crosses[0]) if crosses.size else None,
        }

    return {
        "dataset": "synthetic cubic motion and a step command",
        "frames": frames,
        "true_gripper_onset_sample": switch,
        "dense": score(dense, dense),
        "dct": score(dct, dct),
        "spline": score(spline, spline),
        "spline_protected_gripper": score(spline, dense),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
