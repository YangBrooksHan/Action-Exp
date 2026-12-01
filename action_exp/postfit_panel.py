"""Summarize paired delivered error with and without a frozen analytic decoder."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(directory, original, fresh):
    result = {
        "estimand": "Mean recording-level mean-window wrist RMSE in mm, 5 Hz, double speed, four Euler evaluations.",
        "arm_order": ["plain", "frozen_postfit", "trained_aware"],
        "contrast_order": ["postfit-plain", "trained-postfit", "trained-plain"],
        "interval": "Paired percentile bootstrap of recordings after averaging training seeds; 20000 resamples, seed 617.",
        "ordinal_range": [177, 240] if fresh else [129, 176],
        "groups": {},
    }
    for source in ("kai", "panda"):
        for basis in ("dense", "spline"):
            seeds = []
            records = {}
            squared = {}
            ordinals = None
            for seed in (41, 73, 107):
                pair = {}
                for label in ("plain", "aware"):
                    arm = f"{basis}-{label}"
                    prior = next(r for r in original[source][arm] if r["seed"] == seed)
                    path = directory / f"{source}-{arm}-{seed}.json"
                    run = prior if label == "aware" and not fresh else json.loads(path.read_text())
                    if (run["seed"], run["arm"], run["best_step"], run["validation"]) != (
                            seed, arm, prior["best_step"], prior["validation"]):
                        raise ValueError(f"Development replay mismatch for {path}")
                    if not fresh and label == "plain" and any(
                            v[:3] != prior["records"][k] for k, v in run["records"].items()):
                        raise ValueError(f"Original predictions changed for {path}")
                    pair[label] = run["records"]
                ids = sorted(pair["plain"], key=int)
                lo, hi = result["ordinal_range"]
                if not ids or any(not lo <= int(k) <= hi for k in ids):
                    raise ValueError("Invalid test panel")
                if set(ids) != set(pair["aware"]) or (ordinals is not None and ids != ordinals):
                    raise ValueError("Unpaired recording identifiers")
                ordinals = ids
                by_record = {k: [pair["plain"][k][1], pair["plain"][k][3], pair["aware"][k][1]] for k in ids}
                records[str(seed)] = by_record
                seeds.append(list(by_record.values()))
                if len(pair["plain"][ids[0]]) == 7:
                    terms = {k: pair["plain"][k][4:7] for k in ids}
                    matrix = np.asarray(list(terms.values()))
                    np.testing.assert_allclose(matrix[:, 0] + matrix[:, 1], matrix[:, 2], atol=1e-7)
                    squared[str(seed)] = terms
            values = np.mean(seeds, axis=0)
            contrasts = values[:, [1, 2, 2]] - values[:, [0, 1, 0]]
            n = len(values)
            resample = np.random.default_rng(617).integers(0, n, (20000, n))
            bounds = np.quantile(contrasts[resample].mean(axis=1), [.025, .975], axis=0)
            result["groups"][f"{source}-{basis}"] = {
                "n": n, "mean": values.mean(axis=0).tolist(), "contrast": contrasts.mean(axis=0).tolist(),
                "intervals": bounds.T.tolist(), "records_by_seed": records}
            if squared:
                if len(squared) != len(seeds):
                    raise ValueError("Incomplete squared-error decomposition")
                group = result["groups"][f"{source}-{basis}"]
                group["squared_decomposition_by_seed"] = squared
                terms = [list(record.values()) for record in squared.values()]
                group["squared_decomposition_mean"] = np.mean(terms, axis=(0, 1)).tolist()
                result["squared_decomposition"] = (
                    "Frozen minus plain, mm^2: design change, signed forecast-mismatch term, "
                    "observed change against the recorded future.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("original", type=Path, help="Original four-arm factorial JSON")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory, json.loads(args.original.read_text()), args.fresh), indent=2))
