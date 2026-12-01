"""Phase-aligned command tracking on timestamped demonstrations under a declared servo model."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .basis import MetricBasis, clamped_bspline
from .recorded_oracle import quadrature, run


def track(t, reference, initial, bandwidth, multiplier):
    """Exact first-order response to a piecewise linear reference on the retimed grid."""
    steps = 2*np.pi*bandwidth*np.diff(t)/multiplier
    if bandwidth <= 0 or multiplier <= 0 or np.any(steps <= 0):
        raise ValueError("positive servo bandwidth, speed multiplier and time gaps required")
    response = np.empty_like(reference, dtype=float)
    response[0] = initial
    for i, s in enumerate(steps):
        response[i+1] = (reference[i+1] + np.exp(-s)*(response[i]-reference[i])
                         + np.expm1(-s)/s*(reference[i+1]-reference[i]))
    return response


def panel(root, start, count):
    recordings = defaultdict(lambda: defaultdict(list))

    def score(ordinal, times, target):
        w = quadrature(times)
        grid = times / times[-1]
        bases = {"spline": clamped_bspline(grid,8),
                 "cosine": np.cos(np.pi*grid[:,None]*np.arange(8))}
        references = {"dense": target}
        for name, basis in bases.items():
            m = MetricBasis(basis,w)
            references[name] = basis @ m.coefficients(m.encode(target))
        for name, ref in references.items():
            for bw in (2,5):
                for a in (1,2):
                    response = track(times,ref,target[0],bw,a)
                    def rms(err):
                        return 1000*np.sqrt(w @ np.sum(err**2,axis=1))
                    recordings[ordinal][f"{name}-{bw}Hz-{a}x"].append(
                        [rms(response-target), rms(response-ref), rms(ref-target)])
    eligibility = run(root, start, count, 400, observe_motion=score)["counts"]
    return dict(start=start, count=count, eligibility=eligibility,
                metrics=["phase_target_rmse_mm","tracking_rmse_mm","fit_rmse_mm"],
                records={r:{k:np.mean(v,axis=0).tolist() for k,v in arms.items()}
                         for r,arms in recordings.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--start",default=24,type=int)
    p.add_argument("--count",default=48,type=int)
    args=p.parse_args()
    print(json.dumps(panel(args.root,args.start,args.count),allow_nan=False))
