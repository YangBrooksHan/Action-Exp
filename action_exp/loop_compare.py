"""Recording-paired contrasts, averaging training seeds before resampling recordings."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(runs):
    table = {(r['trained'],r['seed']):r for r in runs}
    seeds = [41,43,47]
    if len(runs)!=6 or set(table)!={(m,s) for m in ('once','damped') for s in seeds}:
        raise ValueError('incomplete experiment family')
    reference = runs[0]['split_uid_hashes']
    if any(r['split_uid_hashes']!=reference for r in runs) or len(set(sum(reference,[])))!=sum(map(len,reference)):
        raise ValueError('split leakage or unpaired model runs')
    uid_count = len(reference[2])
    rng = np.random.default_rng(7201)
    resamples = rng.integers(uid_count,size=(10000,uid_count))
    def values(model,arm):
        return np.array([table[model,s]['records'][arm] for s in seeds])
    def contrast(left,right):
        delta = values(*left)-values(*right)
        record = delta.mean(axis=0)
        interval = np.quantile(record[resamples].mean(axis=1),[.025,.975],axis=0)
        return dict(delta=record.mean(axis=0).tolist(),ci95=interval.T.tolist(),
                    per_seed=delta.mean(axis=1).tolist(),records_improved=(record<0).sum(axis=0).tolist())
    a='once'
    comparisons = {
        'damped_minus_base':((a,'damped/4'),(a,'once/4')),
        'damped_minus_solver8':((a,'damped/4'),(a,'once/8')),
        'naive_minus_base':((a,'naive/4'),(a,'once/4')),
        'extra_local_minus_global':((a,'extra_local/4'),(a,'damped/4')),
        'trained_loop_minus_frozen_loop':(('damped','damped/4'),(a,'damped/4')),
        'trained_loop_minus_solver8':(('damped','damped/4'),(a,'once/8')),
        'trained_loop_minus_own_truncated':(('damped','damped/4'),('damped','once/4')),
        'base_minus_hold':((a,'once/4'),(a,'hold')),
        'add_minus_ordered':((a,'damped/4/add'),(a,'damped/4'))}
    comparisons['trained_loop_minus_base']=(('damped','damped/4'),(a,'once/4'))
    if 'midpoint2' in table[a,seeds[0]]['records']:
        for tag,right in [('frozen_loop',(a,'damped/4')),('trained_loop',('damped','damped/4')),
                          ('solver8',(a,'once/8')),('hold',(a,'hold')),('base',(a,'once/4'))]:
            comparisons['midpoint_minus_'+tag]=((a,'midpoint2'),right)
    means = {model:{arm:values(model,arm).mean(axis=(0,1)).tolist()
             for arm in table[model,seeds[0]]['records']} for model in (a,'damped')}
    delays = {model:{arm:float(np.median([table[model,s]['batch1_ms'][arm] for s in seeds]))
              for arm in table[model,seeds[0]]['batch1_ms']} for model in (a,'damped')}
    return dict(splits=runs[0]['splits'],seeds=seeds,parameters=runs[0]['parameters'],
                means=means,median_latency_ms=delays,contrasts={k:contrast(*v) for k,v in comparisons.items()},
                chord_energy_contrasts={k:contrast((m,x+'/chord_energy'),(n,y+'/chord_energy'))
                    for k,((m,x),(n,y)) in comparisons.items() if k!='add_minus_ordered' and x!='midpoint2'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    args=p.parse_args()
    out={}
    for src in ('gr1','dojo'):
        runs=[json.loads(p.read_text()) for p in sorted(args.directory.glob(src+'-*.json'))]
        out[src]=dict(summary=compare(runs),runs=runs)
    print(json.dumps(out,indent=2,allow_nan=False))
