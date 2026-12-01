"""Controller-aware oracle for a full known target and an explicitly modeled actuator."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .basis import clamped_bspline
from .recorded_oracle import quadrature, run
from .tracking_replay import track


def fit(times, target, design, bandwidth, multiplier, penalty=1., *, initial=None):
    """Fit coefficients to delivered position with a quadratic reference-fidelity penalty."""
    if penalty <= 0:
        raise ValueError("positive command penalty required")
    root_w = np.sqrt(quadrature(times))[:, None]
    response = track(times,design,np.zeros(design.shape[1]),bandwidth,multiplier)
    initial = target[0] if initial is None else initial
    carry = np.exp(-2*np.pi*bandwidth*(times-times[0])/multiplier)[:,None]*initial
    matrix = np.vstack((root_w*response,np.sqrt(penalty)*root_w*design))
    rhs = np.vstack((root_w*(target-carry),np.sqrt(penalty)*root_w*target))
    coefficients, _, rank, _ = np.linalg.lstsq(matrix,rhs,rcond=None)
    if rank != design.shape[1]:
        raise ValueError("rank-deficient controller-aware design")
    return design @ coefficients


def panel(root, start, count):
    recordings = defaultdict(lambda: defaultdict(list))

    def observe(ordinal, t, y):
        grid = t/t[-1]
        w = quadrature(t)
        norm = lambda e: np.sqrt(w @ np.sum(e**2,axis=1))
        speed = lambda z: np.max(np.linalg.norm(np.diff(z, axis=0)/np.diff(t)[:,None],axis=1))
        a = 2.
        for name, basis in (("spline",clamped_bspline(grid,8)),("dense",np.eye(len(t)))):
            plain = basis @ np.linalg.lstsq(np.sqrt(w)[:,None]*basis, np.sqrt(w)[:,None]*y,rcond=None)[0]
            refs = {"plain":plain, "aware":fit(t,y,basis,5.,a)}
            for arm, ref in refs.items():
                for bw in (2,5,10,20,40):
                    delivered = track(t,ref,y[0],bw,a)
                    recordings[ordinal][f"{name}-{arm}-{bw}Hz"].append(
                        [1e3*norm(delivered-y),1e3*norm(ref-y),a*speed(ref)])
    counts=run(root,start,count,400,observe_motion=observe)["counts"]
    return dict(counts=counts,design_bandwidth_hz=5,speed_multiplier=2,penalty=1,
                metrics=["phase_target_rmse_mm","reference_target_rmse_mm","peak_command_speed_m_s"],
                records={i:{k:np.mean(values,axis=0).tolist() for k,values in arms.items()}
                         for i,arms in recordings.items()})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--start",type=int,default=24)
    p.add_argument("--count",type=int,default=48)
    args=p.parse_args()
    print(json.dumps(panel(args.root,args.start,args.count),allow_nan=False))
