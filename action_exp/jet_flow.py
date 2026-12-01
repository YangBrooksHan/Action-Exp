"""Matched ambient and constrained flow heads for five local cubic segments."""
import argparse
import json

import numpy as np
import torch
from torch import nn

from .forecast_flow import ActionHead
from .jet_spline import chart, jet_matrix
from .trajectory_scores import fair_trajectory_scores


def run(panel, training, graph, seed, pairs=8):
    decode, extraction, projection = chart()
    constraints = jet_matrix(np.linspace(0, 1, 6))
    scale = float(np.sqrt(np.mean(panel["target0"]**2)))
    def gpu(x):
        return torch.as_tensor(x, dtype=torch.float32, device="cuda")
    proj = gpu(projection)
    compact = gpu(np.linalg.qr(extraction)[0])
    terminal = {"terminal": proj}
    for order in (0, 1):
        d = jet_matrix(np.linspace(0, 1, 6), order)
        terminal[f"terminal-C{order}"] = gpu(np.eye(20)-np.linalg.pinv(d) @ d)
    clean = gpu(extraction @ np.linalg.pinv(decode @ extraction) @ panel["target0"]/scale)
    context = [gpu(panel[f"history{i}"]/scale) for i in range(3)]
    _, group, count = np.unique(panel["record0"], return_inverse=True, return_counts=True)
    weight = gpu(1/count[group])
    torch.manual_seed(seed)
    head = ActionHead().cuda()
    if graph == "segment":
        ids = torch.arange(20,device="cuda")//4
        for block in head.blocks:
            block.attention_bias = ids[:, None] != ids[None, :]
    optimizer = torch.optim.AdamW(head.parameters(), lr=8e-4, weight_decay=.01)
    generator = torch.Generator(device="cuda").manual_seed(seed+1100)

    @torch.no_grad()
    def generate(split, rng_seed, method):
        rng = torch.Generator(device="cuda").manual_seed(rng_seed)
        outputs = []
        for h in context[split].split(128):
            x = torch.randn((len(h),20,3), device="cuda",generator=rng)
            if method == "compact":
                x = compact.T @ x
            elif method == "tangent":
                x = proj @ x
            for j in range(4):
                sigma = 1-j/4
                v = head(x, x.new_full((len(h),1,1),sigma), h)
                if method == "exact-normal":
                    v = proj @ v + (x-proj @ x)/sigma
                elif method == "tangent":
                    v = proj @ v
                x = x-v/4
            if method == "compact":
                x = compact @ x
            if method in terminal:
                x = terminal[method] @ x
            outputs.append(x.cpu().numpy()*scale)
        return np.concatenate(outputs)

    def scores(split, first, second):
        a, b = decode @ first, decode @ second
        rows = []
        for i, target in enumerate(panel[f"target{split}"]):
            t, tick = panel[f"time{split}"][i], panel[f"tick{split}"][i]
            metrics = fair_trajectory_scores(a[i], b[i], target, t, tick)
            # Derivatives in physical seconds on the model's nominal grid.
            jets = (constraints @ np.stack((first[i], second[i]))).reshape(2,4,3,3)
            rms = np.sqrt((jets**2).sum(axis=-1).mean(axis=(0,1)))
            rows.append(np.r_[metrics, 1000*rms/(20*tick)**np.arange(3)])
        return np.array(rows)

    best = np.inf
    selection = "terminal" if training == "ambient" else "tangent"
    if training == "compact":
        selection = "compact"
    for step in range(1,601):
        idx = torch.multinomial(weight,32,replacement=True,generator=generator)
        noise = torch.randn((32,20,3),device="cuda",generator=generator)
        if training == "intrinsic":
            noise = proj @ noise
        sig = torch.rand((32,1,1),device="cuda",generator=generator)
        target = clean[idx]
        if training == "compact":
            noise = compact.T @ noise
            target = compact.T @ target
        v = head((1-sig)*target+sig*noise,sig,context[0][idx])
        if training == "intrinsic":
            v = proj @ v
        error = v-(noise-target)
        if training == "compact":
            error = compact @ error
        loss = error.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(),1.)
        optimizer.step()
        if step in (100,300,600):
            x = generate(1,6149,selection)
            metric = scores(1,x,x)[:,2]
            val_ids = panel["record1"]
            objective = np.mean([metric[val_ids==i].mean() for i in np.unique(val_ids)])
            if objective < best:
                best = objective
                best_step = step
                checkpoint = {k:v.detach().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(checkpoint)
    results = {}
    ids = panel["record2"]
    methods = ("raw","terminal-C0","terminal-C1","terminal","exact-normal","tangent") if training=="ambient" else ("tangent",)
    if training == "compact":
        methods = ("compact",)
    for method in methods:
        acc = 0.
        for j in range(pairs):
            x = generate(2,7149+j,method)
            y = generate(2,17149+j,method)
            acc += scores(2,x,y)/pairs
        results[method] = {int(i):acc[ids==i].mean(axis=0).tolist() for i in np.unique(ids)}
    return dict(training=training, graph=graph, seed=seed, selected_step=best_step,
                windows=len(ids), pairs=pairs, records=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel")
    parser.add_argument("--training", choices=("ambient","intrinsic","compact"), required=True)
    parser.add_argument("--graph", choices=("global","segment"),required=True)
    parser.add_argument("--seed",type=int,default=41)
    args=parser.parse_args()
    if args.training == "compact" and args.graph != "global":
        parser.error("Compact coordinates use the global graph")
    with np.load(args.panel) as panel:
        print(json.dumps(run(panel,args.training,args.graph,args.seed),allow_nan=False))
