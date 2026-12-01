"""Audit issued wrist commands on two evolving posttraining base exports."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .jet_spline import bernstein, jet_matrix
from .rotation_jets import ordered_error, rotation6d_columns


def fit_join(t, xyz):
    """Fit two cubics to one window, sharing the midpoint sample weight equally."""
    m = len(t) // 2
    design = np.zeros((len(t)+1, 8))
    design[:m+1, :4] = bernstein((t[:m+1]-t[0])/(t[m]-t[0]))
    design[m+1:, 4:] = bernstein((t[m:]-t[m])/(t[-1]-t[m]))
    weight = np.ones(len(design))
    weight[m:m+2] = 1 / np.sqrt(2)
    design *= weight[:, None]
    y = np.concatenate((xyz[:m+1], xyz[m:])) * weight[:, None]
    boundary = jet_matrix(t[[0, m, -1]])
    free = np.linalg.lstsq(design, y, rcond=None)[0]

    def rmse(c):
        return 1000 * np.linalg.norm(design @ c-y) / np.sqrt(len(t))

    costs = []
    for order in (0, 1, 2):
        null = np.linalg.svd(boundary[:order+1], full_matrices=True)[2][order+1:].T
        glued = null @ np.linalg.lstsq(design @ null, y, rcond=None)[0]
        costs.append(rmse(glued))
    jumps = 1000 * np.linalg.norm(boundary @ free, axis=1)
    return dict(free_rmse_mm=rmse(free), c0_rmse_mm=costs[0], c1_rmse_mm=costs[1], glued_rmse_mm=costs[2],
                boundary_position_mm=jumps[0], boundary_speed_mm_s=jumps[1],
                boundary_acceleration_mm_s2=jumps[2])


def wrist_slots(root, side):
    obj = json.loads(next((root/'meta/schemas').glob('*.json')).read_text())
    slots = []
    for field, unit in [('xyz', 'm'), ('rot', 'rotation6d')]:
        f = obj['fields'][side+'_wrist_'+field]
        if (f['frame']['action'], f['target_kind'], f['association_id'], f['unit']['action']) != (
                'anchor', 'command', 'issued_at_tick', unit):
            raise ValueError(f'unexpected {field} action semantics')
        slots.append(f['action_slots'])
    return slots


def recording(ep, slots):
    import pyarrow.parquet as pq
    meta = json.loads((ep/'meta.json').read_text())
    hz = meta['ddp']['rate_hz']
    if hz not in (20, 25) or 'first two columns' not in meta['ddp']['rotation_convention']:
        raise ValueError('unrecognized clock or rotation convention')
    small = round(.2*hz)
    n = 4*small+1
    cols = ['source_row', 'source_frame_index', 'continuity_id', 'reference_time', 'target_valid',
            'action', 'action_mask', 'ddp.aux.current_anchor_pose',
            'ddp.aux.current_anchor_position_valid', 'ddp.aux.current_anchor_rotation_valid']
    tab = pq.read_table(ep/'rows.parquet', columns=cols, use_threads=False).sort_by('source_row')
    ids, frames, cont, ref, valid, act, mask, anchor, ap, ar = [np.asarray(tab[c].to_pylist()) for c in cols]
    targets = pq.read_table(ep/'target_rows.parquet', filters=[('association_id', '=', 'issued_at_tick')],
                            columns=['source_row', 'target_time', 'valid'], use_threads=False).sort_by('source_row')
    ti, t, tv = [np.asarray(targets[c].to_pylist()) for c in targets.column_names]
    if not np.array_equal(ti, ids) or len(set(ids)) != len(ids):
        raise ValueError('ambiguous target association')
    summary = {}
    for side, (pos, rot) in slots.items():
        counts, metrics = Counter(), defaultdict(list)
        worst = None
        for i in range(0, len(t)-n+1, n):
            s = slice(i, i+n)
            counts['candidate'] += 1
            if not (np.all(np.diff(ids[s]) == 1) and np.all(np.diff(frames[s]) == 1)
                    and np.all(cont[s] == cont[i]) and np.all(valid[s] & tv[s] & ap[s] & ar[s])
                    and np.isfinite(anchor[s]).all() and np.max(np.abs(anchor[s]-anchor[i])) < 1e-7
                    and np.max(np.abs(t[s]-ref[s])) < 1e-5
                    and np.max(np.abs(np.diff(t[s])-1/hz)) < 1e-5):
                counts['clock_or_anchor'] += 1
                continue
            if not mask[s][:, pos+rot].all() or not np.isfinite(act[s][:, pos+rot]).all():
                counts['mask_or_value'] += 1
                continue
            try:
                r = rotation6d_columns(act[s][:, rot])
                small_gap, _ = ordered_error(r[0], r[small], r[2*small])
                gap, bracket = ordered_error(r[0], r[2*small], r[-1])
            except ValueError:
                counts['rotation_rejected'] += 1
                continue
            counts['accepted'] += 1
            xyz = act[s][:, pos]
            v = fit_join(t[s], xyz)
            v.update(gap_400ms_deg=np.degrees(small_gap), gap_800ms_deg=np.degrees(gap),
                     bracket_abs_error_deg=np.degrees(abs(gap-bracket/2)),
                     path_mm=1000*np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum())
            for key, value in v.items():
                metrics[key].append(value)
            if worst is None or v['gap_800ms_deg'] > worst['gap_800ms_deg']:
                worst = dict(first_frame=int(frames[i]), gap_800ms_deg=v['gap_800ms_deg'])
        summary[side] = dict(counts=dict(counts), means={k:float(np.mean(v)) for k,v in metrics.items()}, worst=worst)
    return dict(uid=ep.name, episode=meta['ddp']['episode_id'], task=meta['ddp']['task'],
                shard=ep.parent.parent.name, hz=hz, wrists=summary)


def run(roots, limit, replay=None):
    candidates = {}
    for root in roots:
        for ep in (root/'sources').iterdir():
            if ep.name in candidates:
                raise ValueError(f'duplicate source UID: {ep.name}')
            candidates[ep.name] = ep
    picks = replay if replay is not None else sorted(candidates, key=lambda uid: hashlib.sha256(uid.encode()).digest())[:limit]
    slots = {r:{side:wrist_slots(r, side) for side in ('left','right')} for r in roots}
    rows, missing = [], []
    for uid in picks:
        ep = candidates[uid]
        if not all((ep/f).is_file() for f in ('meta.json','target_rows.parquet','rows.parquet')):
            missing.append(uid)
            continue
        rows.append(recording(ep, slots[ep.parent.parent]))
    aggregate = {}
    for side in ('left','right'):
        counts = Counter()
        metrics = defaultdict(list)
        for row in rows:
            wrist = row['wrists'][side]
            counts.update(wrist['counts'])
            for key, value in wrist['means'].items():
                metrics[key].append(value)
        aggregate[side] = dict(counts=dict(counts), supported=sum(bool(r['wrists'][side]['means']) for r in rows),
                               means={k:float(np.mean(v)) for k,v in metrics.items()})
    return dict(inventory_at_run=len(candidates), selected=picks, missing_files=missing,
                records=rows, aggregate=aggregate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--limit', type=int, default=40)
    parser.add_argument('--replay', type=Path, help='A previous single-source JSON containing selected UIDs')
    args = parser.parse_args()
    replay = json.loads(args.replay.read_text())['selected'] if args.replay else None
    print(json.dumps(run(args.roots, args.limit, replay), ensure_ascii=False, allow_nan=False))
