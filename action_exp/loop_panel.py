"""Past-command continuation windows for an offline wrist recurrence comparison."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .posttrain_wrist import wrist_slots
from .rotation_jets import rotation6d_columns, log_regular


def motion_steps(rotations, xyz):
    increments = rotations[:-1].transpose(0, 2, 1) @ rotations[1:]
    return np.column_stack((np.diff(xyz, axis=0), log_regular(increments)))


def load_episode(ep, slots):
    import pyarrow.parquet as pq
    meta = json.loads((ep/'meta.json').read_text())
    hz = meta['ddp']['rate_hz']
    if hz not in (20, 25) or 'first two columns' not in meta['ddp']['rotation_convention']:
        raise ValueError('unexpected wrist encoding or clock')
    hop = round(.2*hz)
    cols = ['source_row','source_frame_index','continuity_id','reference_time','target_valid',
            'action','action_mask','ddp.aux.current_anchor_pose','ddp.aux.current_anchor_position_valid',
            'ddp.aux.current_anchor_rotation_valid']
    tab = pq.read_table(ep/'rows.parquet', columns=cols, use_threads=False).sort_by('source_row')
    ids, frame, cont, t, valid, act, mask, anchor, ap, ar = [np.asarray(tab[k].to_pylist()) for k in cols]
    targets = pq.read_table(ep/'target_rows.parquet',columns=['source_row','target_time','valid'],
                            filters=[('association_id','=','issued_at_tick')],use_threads=False).sort_by('source_row')
    ti,tt,tv = [np.asarray(targets[k].to_pylist()) for k in targets.column_names]
    if not np.array_equal(ids, ti) or len(ids) != len(set(ids)):
        raise ValueError('ambiguous issue clock')
    windows, sides = [], []
    n = 6*hop+1
    for i in range(0,len(ids)-n+1,n):
        s = slice(i,i+n)
        if not (np.all(np.diff(ids[s])==1) and np.all(np.diff(frame[s])==1) and np.all(cont[s]==cont[i])
                and (ap[s]&ar[s]&valid[s]&tv[s]).all() and np.isfinite(anchor[s]).all()
                and np.max(abs(anchor[s]-anchor[i]))<1e-7 and np.max(abs(tt[s]-t[s]))<1e-5
                and np.max(abs(np.diff(t[s])-1/hz))<1e-5):
            continue
        for side,(pos,rot) in enumerate(slots):
            if not mask[s][:,pos+rot].all() or not np.isfinite(act[s][:,pos+rot]).all():
                continue
            try:
                r = rotation6d_columns(act[s][:,rot])
                x = motion_steps(r[::hop], act[s][::hop,pos])
            except ValueError:
                continue
            windows.append(x)
            sides.append(side)
    return windows,sides,meta['ddp']['episode_id']


def prepare(roots, prior, dest, limits=(96,24,32)):
    from pyarrow import ArrowInvalid
    paths = {}
    skipped = []
    for root in roots:
        for ep in (root/'sources').iterdir():
            if ep.name in paths:
                raise ValueError('duplicate UID across shards')
            paths[ep.name] = ep
    slots = {r:[wrist_slots(r,s) for s in ('left','right')] for r in roots}
    digest = lambda value: hashlib.sha256(value.encode()).hexdigest()
    excluded = set(prior['uids_sha256'])
    known = set(prior['episodes_sha256'])
    pool = sorted((uid for uid in paths if digest(uid) not in excluded),key=lambda u:hashlib.sha256(('loop-v1/'+u).encode()).digest())
    cursor = 0
    arrays = {}
    for split,count in enumerate(limits):
        windows,group,hand,uids,episodes = [],[],[],[],[]
        while len(uids) < count and cursor < len(pool):
            ep = paths[pool[cursor]]
            cursor += 1
            if not all((ep/f).is_file() for f in ('meta.json','target_rows.parquet','rows.parquet')):
                continue
            try:
                x,side,episode = load_episode(ep,slots[ep.parent.parent])
            except (json.JSONDecodeError, ArrowInvalid, FileNotFoundError) as exc:
                skipped.append((ep.name, type(exc).__name__))
                continue
            if not x or digest(episode) in known:
                continue
            windows.extend(x)
            hand.extend(side)
            group.extend([len(uids)]*len(x))
            known.add(digest(episode))
            uids.append(ep.name)
            episodes.append(episode)
        if len(uids) != count:
            raise ValueError('insufficient disjoint recordings')
        for key,val in [('motion',windows),('group',group),('hand',hand),('uid',uids),('episode',episodes)]:
            arrays[f'{key}{split}'] = np.asarray(val)
    arrays['unreadable'] = np.asarray(skipped)
    np.savez(dest,**arrays)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source');p.add_argument('prior',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('roots',nargs='+',type=Path)
    p.add_argument('--extension-of',type=Path,help='Exclude all three previous splits and collect a fresh test panel only')
    args=p.parse_args()
    prior=json.loads(args.prior.read_text())[args.source]
    limits=(96,24,32)
    if args.extension_of:
        with np.load(args.extension_of) as old:
            for key,name in [('uid','uids_sha256'),('episode','episodes_sha256')]:
                for i in range(3):
                    prior[name].extend(hashlib.sha256(str(v).encode()).hexdigest() for v in old[f'{key}{i}'])
        limits=(0,0,32)
    prepare(args.roots,prior,args.dest,limits)
