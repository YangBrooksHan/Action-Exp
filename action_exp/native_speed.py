"""Paired native Praxis RP sampling and post-decoding projection on Kai recordings."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np

from .basis import clamped_bspline


def projection_scores(target, pred, mask, rank=8):
    """Equally weighted normalized coordinates observed throughout the chunk."""
    complete = mask.all(axis=0)
    if not complete.any():
        raise ValueError("projection requires one channel observed throughout")
    y, x = target[:, complete], pred[:, complete]
    grid = np.linspace(0, 1, len(y))
    basis = clamped_bspline(grid, rank)
    q, _ = np.linalg.qr(basis, mode="reduced")
    py, px = q @ (q.T @ y), q @ (q.T @ x)
    energy = lambda v: float(np.mean(np.square(v)))
    floor, signal, error = energy(y-py), energy(x-px), energy((x-px)-(y-py))
    cross = float(np.mean((x-px)*(y-py)))
    raw, projected = energy(x-y), energy(px-y)
    np.testing.assert_allclose(raw-projected, signal-2*cross, atol=1e-9)
    return dict(complete_channels=int(complete.sum()), dense_mse=raw, projected_mse=projected,
                target_floor=floor, prediction_tail=signal, tail_cross=cross, tail_error=error,
                velocity_difference_mse=energy(np.diff(x-y,axis=0)),
                projected_difference_mse=energy(np.diff(px-y,axis=0)))


def seed_error_terms(predictions, target):
    """Empirical squared error about one recorded target, separated over matched seeds."""
    stack = np.stack(predictions)
    mean = stack.mean(axis=0)
    center = float(np.mean((mean-target)**2))
    spread = float(np.mean((stack-mean)**2))
    total = float(np.mean((stack-target)**2))
    np.testing.assert_allclose(center+spread, total, atol=1e-11)
    return dict(center_mse=center, spread_mse=spread, total_mse=total)


def run(args):
    import torch
    from cosmos.engine.native_gr1_precision import native_gr1_autocast
    from cosmos.utils import misc
    from inference.three_branch_policy import sample_policy_actions
    from praxis_exp.joint_history_panel import restore_recipe
    from praxis_exp.kai import kai_decisions
    from praxis_exp.native import load_config, load_model

    pairs = json.loads(args.panel.read_text())["replacement_pairs"]
    windows = [record["earliest"]["fixed_windows"][-1] for record in pairs.values()
               if record["earliest"] is not None]
    if not windows or len(set(windows)) != len(windows):
        raise ValueError("panel must supply distinct eligible windows")
    config = load_config(args)
    restore_recipe(config, args.kai_yaml, Path(args.checkpoint).parents[1] / "config.yaml")
    model = load_model(config)
    entries = [{"windows": [w]} for w in windows]
    rows = []
    diversity = []
    repeat = getattr(args, "seed_decomposition", False)
    with torch.no_grad(), native_gr1_autocast(model):
        for recording, item in enumerate(kai_decisions(config, entries)):
            batch = misc.to(item["batch"], device="cuda")
            def sample(n, seed):
                inputs = copy.deepcopy(batch)
                torch.cuda.synchronize()
                start = time.perf_counter()
                output = sample_policy_actions(model, inputs, num_steps=n, seed=seed)
                torch.cuda.synchronize()
                return output, 1000*(time.perf_counter()-start)
            if recording == 0:
                sample(2, 710)
            repeated = {1: [], 8: []}
            target_check = None
            seeds = (711, 1301, 2017, 3001) if repeat else (711, 1301)
            for s, seed in enumerate(seeds):
                order = np.roll([1, 8] if repeat else [1, 2, 4, 8], recording+s).tolist()
                outputs = {}
                for n in order:
                    out, ms = sample(n, seed)
                    def array(key):
                        return out[key][0].detach().double().cpu().numpy()
                    outputs[n] = (array("model"), array("target"), array("mask").astype(bool), ms)
                ref, yref, mref, _ = outputs[8]
                for n in sorted(outputs):
                    pred, y, mask, ms = outputs[n]
                    np.testing.assert_array_equal(y, yref)
                    np.testing.assert_array_equal(mask, mref)
                    if repeat:
                        repeated[n].append(pred[mask])
                        if target_check is None:
                            target_check = y[mask].copy()
                        else:
                            np.testing.assert_array_equal(target_check, y[mask])
                    rows.append(dict(window=int(windows[recording]), seed=seed, n=n, ms=ms,
                                     nvalid=int(mask.sum()), shape=list(y.shape),
                                     target_rmse=float(np.sqrt(np.mean((pred[mask]-y[mask])**2))),
                                     reference_rmse=float(np.sqrt(np.mean((pred[mask]-ref[mask])**2))),
                                     **projection_scores(y, pred, mask)))
            if repeat:
                for n, predictions in repeated.items():
                    diversity.append(dict(window=int(windows[recording]), n=n,
                                          **seed_error_terms(predictions, target_check)))
            print("completed window", recording+1, flush=True)
    return dict(checkpoint=Path(args.checkpoint).name, panel=args.panel.stem,
                gpu=torch.cuda.get_device_name(), rows=rows, seed_decomposition=diversity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kai-yaml", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--toml", default="configs/pretrain/toml/pretrain_kai_canonical_v3.toml")
    parser.add_argument("--seed-decomposition", action="store_true")
    args = parser.parse_args()
    try:
        print("RESULT", json.dumps(run(args), allow_nan=False), flush=True)
    finally:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()
