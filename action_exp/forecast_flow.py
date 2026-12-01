"""Matched small action diffusion transformers on past-only command continuation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .action_block import Block
from .basis import clamped_bspline
from .history_forecast import collect_windows, load_panels, risk_contrast
from .servo_projection import fit
from .spectral_field import fit_field
from .spline_frame import attention_frame, overlap_bias
from .tracking_replay import track


def prepare(root, dest, development=None, start=176):
    arrays = {}
    if development is None:
        panels, _ = load_panels(root)
        first = 0
    else:
        if Path(dest).resolve() == Path(development).resolve():
            raise ValueError("extension output must differ from the original development panel")
        with np.load(development) as old:
            arrays.update((k, old[k]) for k in old if k.endswith(("0", "1")))
        panel, _ = collect_windows(root, start, 64)
        if not panel:
            raise ValueError("no eligible windows on extension panel")
        panels = [panel]
        first = 2
    for i, panel in enumerate(panels, start=first):
        for key, data in zip(("record","history","target","time","tick"), zip(*panel)):
            arrays[f"{key}{i}"] = np.stack(data)
    np.savez(dest, **arrays)


class ActionHead(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.input = nn.Linear(3,d)
        self.condition = nn.Sequential(nn.Linear(18,d),nn.SiLU(),nn.Linear(d,d))
        self.blocks = nn.ModuleList([Block(d),Block(d)])
        self.output = nn.Linear(d,3)

    def forward(self, x, sigma, history, positions=None, role=None):
        if positions is None:
            positions = torch.linspace(0,1,x.shape[1],device=x.device)
        pos = positions[:,None]
        freq = torch.arange(1,self.input.out_features//2+1,device=x.device)[None,:]*torch.pi
        phase = pos*freq
        h = self.input(x)+torch.cat((phase.sin(),phase.cos()),-1)
        if role is not None:
            h = h + role
        s = sigma.reshape(-1,1)
        c = self.condition(torch.cat((history.flatten(1),s,(torch.pi*s).cos(),(torch.pi*s).sin()),1))
        for layer in self.blocks:
            h = layer(h,c)
        return self.output(h)


def run(filename, arm, seed, compare_postfit=False, architecture=None, row_only=False, overlap=None, skip=None, ensemble=False):
    data = np.load(filename)
    plain = arm.endswith("plain")
    basis = np.eye(21) if arm.startswith("dense") else clamped_bspline(np.linspace(0,1,21),8)
    q,_ = np.linalg.qr(basis,mode="reduced")
    scale = float(np.sqrt(np.mean(data["target0"]**2)))
    def gpu(a):
        return torch.as_tensor(a,dtype=torch.float32,device="cuda")
    Q = gpu(q)
    histories = [gpu(data[f"history{i}"]/scale) for i in range(3)]
    labels = []
    for y,tick in zip(data["target0"],data["tick0"]):
        reference = y if plain else fit(np.arange(21)*tick,y,basis,5.,2.)
        labels.append(q.T@reference/scale)
    labels = gpu(np.stack(labels))
    torch.manual_seed(seed)
    model = ActionHead().cuda()
    for layer in model.blocks:
        layer.row_only = row_only
        if overlap:
            layer.attention_bias = gpu(overlap_bias(*q.shape, overlap))
    if skip:
        nn.init.zeros_(model.output.weight)
        nn.init.zeros_(model.output.bias)
    if skip in ("gaussian", "frozen"):
        fitted = fit_field(data["history0"]/scale, np.stack([
            q.T @ y/scale for y in data["target0"]
        ]), data["record0"])
        mean_map, spectrum, axes = map(gpu, fitted)

    def make_field(chart, kind):
        if kind is None or kind == "coefficient":
            return model
        lift, restrict, positions = map(gpu, attention_frame(chart, kind, q))
        if kind == "canonical":
            positions = None
        role = None
        if kind in ("paired-sites", "servo-sites"):
            role = lift.new_zeros((len(lift), model.input.out_features))
            role[len(lift)//2:, 0] = 1.
        change = gpu(q.T @ chart) if skip in ("gaussian", "frozen") else None
        def field(state, sigma, history):
            correction = restrict @ model(lift @ state, sigma, history, positions, role)
            if skip not in ("gaussian", "frozen"):
                return correction
            # Evaluate the frozen field in its fitted chart, then transform back.
            mean = mean_map[0] + history.flatten(1) @ mean_map[1:]
            clock = sigma.flatten(1)
            gain = (clock - (1-clock)*spectrum) / (clock.square() + (1-clock).square()*spectrum)
            centered = (change @ state).flatten(1) - (1-clock)*mean
            velocity = ((centered @ axes) * gain) @ axes.T - mean
            return correction + change.T @ velocity.reshape_as(state)
        return field

    field = make_field(q, architecture)
    opt = torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=.01)
    train_rng = torch.Generator(device="cuda").manual_seed(seed+1100)
    _, inv, counts = np.unique(data["record0"],return_inverse=True,return_counts=True)
    prob = gpu(1/counts[inv])
    @torch.no_grad()
    def score(split, steps=4, draws=1, postfit=False, rotated=False, audit=False, canonical=False, draw_seed=6149):
        chart = q
        velocity = field
        if rotated:
            rotation, _ = np.linalg.qr(np.random.default_rng(841).normal(size=(q.shape[1], q.shape[1])))
            chart = q @ rotation
            velocity = make_field(chart, "canonical" if canonical else architecture)
        chart_gpu = gpu(chart)
        generators = [torch.Generator(device="cuda").manual_seed(draw_seed+i) for i in range(draws)]
        results = []
        for chunk in histories[split].split(64):
            decoded = []
            for rng in generators:
                e = torch.randn((len(chunk),21,3),device="cuda",generator=rng)
                u = chart_gpu.T @ e
                for j in range(steps):
                    s = u.new_full((len(chunk),1,1),1-j/steps)
                    u = u-velocity(u,s,chunk)/steps
                decoded.append((chart_gpu@u)*scale)
            estimate = decoded[0] if draws == 1 else torch.stack(decoded).mean(dim=0)
            results.extend(estimate.cpu().numpy())
        if audit:
            return np.stack(results)
        by_record = {}
        for i, ref in enumerate(results):
            t = np.arange(21)*data[f"tick{split}"][i]
            y = data[f"target{split}"][i]
            dt = np.diff(data[f"time{split}"][i])
            w = np.r_[dt[0],dt[:-1]+dt[1:],dt[-1]]/(2*sum(dt))
            def error(x):
                return float(1000*np.sqrt(w @ np.sum((x-y)**2,axis=1)))
            ordinary = track(t,ref,np.zeros(3),5.,2.)
            row = [error(ref),error(ordinary),error(track(t,ref,np.zeros(3),40.,2.))]
            if postfit:
                corrected = fit(t, ref, basis, 5., 2., initial=np.zeros(3))
                delivered = track(t, corrected, np.zeros(3), 5., 2.)
                row.append(error(delivered))
                row.extend(risk_contrast(ordinary, delivered, ref, y, w))
            by_record.setdefault(int(data[f"record{split}"][i]),[]).append(row)
        return {k:np.mean(v,axis=0).tolist() for k,v in by_record.items()}
    best = np.inf
    best_step = 0
    weights = model.state_dict()
    curve = []
    for step in range(1, 1 if skip == "frozen" else 601):
        take = torch.multinomial(prob,32,replacement=True,generator=train_rng)
        s = torch.rand((32,1,1),generator=train_rng,device="cuda")
        e = Q.T @ torch.randn(32,21,3,device="cuda",generator=train_rng)
        clean = labels[take]
        v = field((1-s)*clean+s*e,s,histories[0][take])
        loss = (v-(e-clean)).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step in (100,300,600):
            err = np.mean([v[1] for v in score(1).values()])
            curve.append(float(err))
            if err < best:
                best = err
                weights = {k:t.detach().clone() for k,t in model.state_dict().items()}
                best_step = step
    model.load_state_dict(weights)
    if ensemble:
        from .trajectory_scores import fair_trajectory_scores
        by_record = {}
        # The two groups are independent draws; each pair is one unbiased score.
        for offset in range(16):
            draw_seed = 6149 + offset
            first = score(2, audit=True, draw_seed=draw_seed)
            second = score(2, audit=True, draw_seed=draw_seed + 10000)
            for i, key in enumerate(data["record2"]):
                value = fair_trajectory_scores(first[i], second[i], data["target2"][i],
                                               data["time2"][i], data["tick2"][i])
                by_record.setdefault(int(key), []).append(value)
        return dict(seed=seed, skip=skip, row_only=row_only, best_step=best_step,
                    paired_draws=16, records={k:np.mean(v, axis=0).tolist() for k,v in by_record.items()},
                    matched_single=score(2))
    if architecture:
        factual = score(2, audit=True)
        changed = score(2, rotated=True, audit=True)
        distance = 1000 * np.sqrt(((factual-changed)**2).sum(axis=2).mean(axis=1))
        canonical_defect = None
        if architecture == "coefficient":
            control = score(2, rotated=True, audit=True, canonical=True)
            canonical_defect = float(1000*np.sqrt(((control-factual)**2).sum(axis=2).mean(axis=1)).max())
        return dict(architecture=architecture, row_only=row_only, overlap=overlap, skip=skip, canonical_control_max_mm=canonical_defect, seed=seed, best_step=best_step, validation=curve,
                    recording_count=len(set(data["record2"])), windows=len(distance), records=score(2),
                    max_chart_defect_mm=float(distance.max()),
                    mean_chart_defect_mm=float(distance.mean()))
    if compare_postfit:
        return dict(arm=arm, seed=seed, best_step=best_step, validation=curve,
                    metrics=["command", "plain_5Hz", "plain_40Hz", "postfit_5Hz",
                             "design_change_mm2", "mismatch_mm2", "total_change_mm2"],
                    records=score(2, postfit=True))
    return dict(arm=arm,seed=seed,params=sum(p.numel() for p in model.parameters()),
                best_step=best_step,validation=curve,scale=scale,records=score(2),
                one_step=score(2,steps=1),eight_draw_mean=score(2,draws=8))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path)
    parser.add_argument("--prepare",type=Path)
    parser.add_argument("--development",type=Path,help="Reuse training/validation and prepare test ordinals 177-240")
    parser.add_argument("--test-start",type=int,default=176,help="Number of distinct recordings to skip for extension")
    parser.add_argument("--row-only",action="store_true",help="Train both blocks with diagonal-only attention")
    parser.add_argument("--ensemble", action="store_true", help="Score paired trajectory draws on test recordings")
    parser.add_argument("--skip", choices=("zero", "gaussian", "frozen"), help="Zero-initialized site head with optional frozen spectral field")
    parser.add_argument("--overlap",choices=("support","weighted","shuffled"),help="Cubic basis overlap prior for physical-site self-attention")
    parser.add_argument("--architecture",choices=("coefficient","canonical","grid","sites","polar","paired-sites","servo-sites"))
    parser.add_argument("--arm",choices=("dense-plain","dense-aware","spline-plain","spline-aware"))
    parser.add_argument("--seed",type=int,default=41)
    parser.add_argument("--compare-postfit", action="store_true",
                        help="Replay an ordinary head through the response-aware decoder")
    args=parser.parse_args()
    if args.ensemble and not args.skip:
        parser.error("--ensemble requires a skip comparison")
    if args.skip and args.architecture != "sites":
        parser.error("--skip requires physical site rows")
    if args.overlap and (args.architecture != "sites" or args.row_only):
        parser.error("overlap priors use physical sites and are incompatible with --row-only")
    if args.row_only and not args.architecture:
        parser.error("--row-only requires a frame comparison")
    if args.architecture and (args.arm != "spline-plain" or args.compare_postfit):
        parser.error("frame comparison requires an ordinary spline head")
    if args.compare_postfit and args.arm not in ("dense-plain", "spline-plain"):
        parser.error("--compare-postfit requires a plain-label arm")
    if args.prepare:
        prepare(args.prepare,args.file,args.development,args.test_start)
    else:
        print(json.dumps(run(args.file,args.arm,args.seed,args.compare_postfit,args.architecture,args.row_only,args.overlap,args.skip,args.ensemble),allow_nan=False))
