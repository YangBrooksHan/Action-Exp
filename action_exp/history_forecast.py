"""Recording-disjoint forecasting control for action-label and servo comparisons."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .basis import clamped_bspline
from .recorded_oracle import quadrature, run
from .servo_projection import fit
from .tracking_replay import track

LAGS = (1, 2, 4, 8, 16)


def features(prefix):
    """Translation-invariant past command offsets, arranged xyz by lag."""
    return np.column_stack([prefix[-1] - prefix[-1-lag] for lag in LAGS])


def readout(histories, futures, records, penalty):
    """One rotation-equivariant ridge map, giving each recording equal training weight."""
    count = {i: records.count(i) for i in set(records)}
    weight = np.repeat([1 / np.sqrt(3*len(count)*count[i]) for i in records], 3)[:,None]
    x = np.concatenate(histories) * weight
    y = np.concatenate([p.T for p in futures]) * weight
    scale = np.sqrt(np.sum(x*x, axis=0)).clip(1e-8)
    x = x / scale
    return np.linalg.solve(x.T@x + penalty*np.eye(len(scale)), x.T@y) / scale[:,None]


def risk_contrast(plain, aware, forecast, truth, weights):
    """Paired change in physical squared error, with the forecast-mismatch term (mm squared)."""
    def squared_risk(response, reference):
        return weights @ np.sum((response-reference)**2, axis=1)
    design = squared_risk(aware,forecast) - squared_risk(plain,forecast)
    mismatch = 2 * weights @ np.sum((aware-plain)*(forecast-truth),axis=1)
    observed = squared_risk(aware,truth) - squared_risk(plain,truth)
    np.testing.assert_allclose(observed, design+mismatch, atol=1e-13)
    return (1e6*np.array([design,mismatch,observed])).tolist()


def collect_windows(root, start, count):
    windows = []
    def observe(i, times, wrist):
        dt = np.diff(times)
        # Exclude windows whose future times could not be predicted by the prefix clock.
        tick = float(np.median(dt[:19]))
        if np.max(np.abs(dt/tick-1)) > .01:
            return
        past = wrist[:20]
        future = wrist[19:] - past[-1]
        windows.append((i, features(past), future, times[19:]-times[19], tick))

    coverage = run(root,start,count,400,observe_motion=observe)["counts"]
    return windows, coverage


def load_panels(root):
    windows, coverage = collect_windows(root, 0, 176)
    panels = [[], [], []]
    for window in windows:
        ordinal = window[0]
        fold = 0 if ordinal <= 96 else 1 if ordinal <= 128 else 2
        panels[fold].append(window)
    if any(not panel for panel in panels):
        raise ValueError("all three partitions need eligible windows")
    return panels, coverage


def study(root):
    panels, coverage = load_panels(root)
    train, valid, test = panels
    histories = [x[1] for x in train]
    futures = [x[2] for x in train]
    ids = [x[0] for x in train]
    candidates = {}
    for penalty in (.0001,.001,.01,.1,1):
        weights = readout(histories, futures, ids, penalty)
        per_record = defaultdict(list)
        for i,h,y,t,_ in valid:
            err = (h @ weights).T-y
            per_record[i].append(np.sqrt(quadrature(t) @ np.sum(err*err,axis=1)))
        candidates[penalty] = np.mean([np.mean(v) for v in per_record.values()])
    best = min(candidates,key=candidates.get)
    model = readout(histories,futures,ids,best)
    results = defaultdict(lambda: defaultdict(list))
    contrasts = defaultdict(lambda: defaultdict(list))
    basis = clamped_bspline(np.linspace(0,1,21),8)
    for i,h,y,t,tick in test:
        grid = np.arange(21)*tick
        w = quadrature(t)
        nominal = quadrature(grid)
        dense = (h @ model).T
        ref = basis @ np.linalg.lstsq(np.sqrt(nominal)[:,None]*basis,
                                       np.sqrt(nominal)[:,None]*dense,rcond=None)[0]
        aware = fit(grid,dense,basis,5.,2.)
        # First predicted row is zero because every training label has zero anchor offset.
        np.testing.assert_allclose(dense[0], np.zeros(3),atol=1e-12)
        refs = {"hold":np.zeros_like(y),"velocity":np.arange(21)[:,None]*h[:,2]/4,
                "dense":dense,"spline":ref,"spline_aware":aware,
                "dense_aware":fit(grid,dense,np.eye(21),5.,2.)}
        for arm, r in refs.items():
            # Replay the declared nominal grid; observed timing differences <=1% per sample.
            def rmse(z):
                return 1000*np.sqrt(w @ np.sum(z*z,axis=1))
            score = [rmse(r-y)]
            for bandwidth in (2,5,40):
                q = track(grid,r,np.zeros(3),bandwidth,2.)
                score.append(rmse(q-y))
            results[i][arm].append(score)
        for bw in (2,5,40):
            plain_q = track(grid, ref, np.zeros(3), bw, 2.)
            aware_q = track(grid, aware, np.zeros(3), bw, 2.)
            contrasts[i][bw].append(risk_contrast(plain_q, aware_q, dense, y, w))

    return dict(screen=coverage, partition=[
        dict(windows=len(p),recordings=len({x[0] for x in p}),median_hz=float(1/np.median([x[4] for x in p])))
        for p in panels],rank=8,alpha=float(best),validation_rmse_mm={a:1000*v for a,v in candidates.items()},
        metrics=["command_rmse_mm","delivered_2Hz_mm","delivered_5Hz_mm","delivered_40Hz_mm"],
        contrast_metrics=["forecast_cost_mm2","mismatch_mm2","total_mm2"],
        contrasts={i:{k:np.mean(v,axis=0).tolist() for k,v in arms.items()} for i,arms in contrasts.items()},
        records={i:{k:np.mean(v,axis=0).tolist() for k,v in arms.items()} for i,arms in results.items()})

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(study(parser.parse_args().root),allow_nan=False))
