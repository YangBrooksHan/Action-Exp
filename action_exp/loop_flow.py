"""A frozen-depth intervention and a tied-depth training control for wrist flow."""
import argparse
import hashlib
import json
import time
import numpy as np
import torch
from torch import nn

from .action_block import Block
from .rotation_jets import exp_so3, log_regular


class WristField(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.embed = nn.Linear(6,width)
        self.site = nn.Parameter(torch.randn(4,width)*.1)
        self.cond = nn.Sequential(nn.Linear(15,width),nn.SiLU(),nn.Linear(width,width))
        self.blocks = nn.ModuleList([Block(width),Block(width)])
        self.head = nn.Linear(width,6)

    def forward(self,x,sigma,history,mode):
        cond = self.cond(torch.cat((history,sigma,sigma.cos()),dim=1))
        h = self.embed(x)+self.site
        for block in self.blocks:
            if mode == 'once':
                h = block(h,cond)
            else:
                if mode not in ('damped','naive','extra_local'):
                    raise ValueError(mode)
                fraction = 1. if mode == 'naive' else .5
                for j in range(2):
                    proposal = block(h,cond,row_only=(mode=='extra_local' and j==1))
                    h = h + fraction*(proposal-h)
        return self.head(h)


def endpoint(x, additive=False):
    pos = x[:,:,:3].sum(axis=1)
    if additive:
        return pos,exp_so3(x[:,:,3:].sum(axis=1))
    inc = exp_so3(x[:,:,3:])
    return pos,inc[:,0] @ inc[:,1] @ inc[:,2] @ inc[:,3]


def errors(a,b):
    p,r = a
    pt,rt = b
    rel = r.transpose(0,2,1) @ rt
    skew = rel-rel.transpose(0,2,1)
    sine = .5*np.linalg.norm(skew[:,[2,0,1],[1,2,0]],axis=1)
    angle = np.arctan2(sine, .5*(np.trace(rel,axis1=1,axis2=2)-1))
    return np.column_stack((np.degrees(angle),1000*np.linalg.norm(p-pt,axis=1)))


def summarize(values,ids):
    return np.stack([values[ids==i].mean(axis=0) for i in np.unique(ids)])


def run(data,seed,trained,confirm=False):
    device = torch.device('cuda')
    scale = np.maximum((data['motion0'][:,2:]**2).mean(axis=(0,1))**.5,1e-6)
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device=device)
    contexts,labels,truth = [],[],[]
    for split in range(3):
        motion = data[f'motion{split}']
        hand = data[f'hand{split}'][:,None]
        contexts.append(tensor(np.concatenate(((motion[:,:2]/scale).reshape(-1,12),hand),axis=1)))
        labels.append(tensor(motion[:,2:]/scale))
        truth.append(endpoint(motion[:,2:]))
    torch.manual_seed(seed)
    model = WristField().to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0008)
    ids = data['group0']
    gen = torch.Generator(device=device).manual_seed(2300+seed)
    weight = tensor(1/np.bincount(ids)[ids])
    @torch.no_grad()
    def generate(split,mode,nfe,draw):
        rng = torch.Generator(device=device).manual_seed(1161+draw)
        state = torch.randn(labels[split].shape,device=device,generator=rng)
        outputs = []
        for x,h in zip(state.split(256),contexts[split].split(256)):
            for j in range(nfe):
                sigma = x.new_full((len(x),1),1-j/nfe)
                x = x-model(x,sigma,h,mode)/nfe
            outputs.append(x.cpu().numpy()*scale)
        return np.concatenate(outputs)
    best = np.inf
    for step in range(1,401):
        ix = torch.multinomial(weight,64,replacement=True,generator=gen)
        x = labels[0][ix]
        noise = torch.randn(x.shape,device=device,generator=gen)
        s = torch.rand((len(ix),1),device=device,generator=gen)
        pred = model((1-s[:,:,None])*x+s[:,:,None]*noise,s,contexts[0][ix],trained)
        loss = (pred-noise+x).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        if step in (200,400):
            model.eval()
            obs = errors(endpoint(generate(1,trained,4,100)),truth[1])
            val = summarize(obs,data['group1'])[:,0].mean()
            if val < best:
                best,selected = val,step
                checkpoint = {k:v.detach().clone() for k,v in model.state_dict().items()}
            model.train()
    model.load_state_dict(checkpoint)
    model.eval()
    ids = data['group2']
    out = {}
    def record(name,values):
        out[name] = summarize(values,ids).tolist()
    for name,x in [('hold',np.zeros_like(data['motion2'][:,2:])),
                   ('continue',np.repeat(data['motion2'][:,1:2],4,axis=1))]:
        record(name,errors(endpoint(x),truth[2]))
    record('oracle_add',errors(endpoint(data['motion2'][:,2:],True),truth[2]))
    def chord(a,b):
        return np.linalg.norm(a-b,axis=(1,2))/np.sqrt(2)
    for name,x in [('hold',np.zeros_like(data['motion2'][:,2:])),
                   ('continue',np.repeat(data['motion2'][:,1:2],4,axis=1))]:
        record(name+'/chord_energy',chord(endpoint(x)[1],truth[2][1])[:,None])
    arms = [('once',4),('damped',4),('once',8),('naive',4),('extra_local',4)] if trained=='once' else [('damped',4),('once',4)]
    latency = {}
    for mode,nfe in arms:
        obs,approx,rotations = [],[],[]
        for j in range(6):
            draws = generate(2,mode,nfe,j)
            predicted = endpoint(draws)
            rotations.append(predicted[1])
            obs.append(errors(predicted,truth[2]))
            approx.append(errors(endpoint(draws,True),truth[2]))
        key = f'{mode}/{nfe}'
        record(key,np.mean(obs,axis=0))
        energy = [(chord(a,truth[2][1])+chord(b,truth[2][1])-chord(a,b))/2
                  for a,b in zip(rotations[::2],rotations[1::2])]
        record(key+'/chord_energy',np.mean(energy,axis=0)[:,None])
        record(key+'/add',np.mean(approx,axis=0))
        with torch.inference_mode():
            h = contexts[2][:1]
            x = labels[2][:1]
            measurements = []
            for i in range(15):
                torch.cuda.synchronize()
                start = time.perf_counter()
                y = x
                for j in range(nfe):
                    y = y-model(y,y.new_full((1,1),1-j/nfe),h,mode)/nfe
                torch.cuda.synchronize()
                if i>=3:
                    measurements.append(1000*(time.perf_counter()-start))
            latency[key]=float(np.median(measurements))
    provenance = {str(i):dict(windows=len(data[f'group{i}']),episodes=len(data[f'uid{i}']),
                              fingerprint=hashlib.sha256('\n'.join(data[f'uid{i}']).encode()).hexdigest()) for i in range(3)}
    if confirm:
        mode = trained
        pooled, one, other = [], [], []
        for j in range(0,6,2):
            p1,r1 = endpoint(generate(2,mode,4,j))
            p2,r2 = endpoint(generate(2,mode,4,j+1))
            midpoint = r1 @ exp_so3(.5*log_regular(r1.transpose(0,2,1) @ r2))
            pooled.append(errors(((p1+p2)/2,midpoint),truth[2]))
            one.append(errors((p1,r1),truth[2]))
            other.append(errors((p2,r2),truth[2]))
        record('midpoint2',np.mean(pooled,axis=0))
        np.testing.assert_allclose(summarize(np.mean(one+other,axis=0),ids),
                                   np.array(out[f'{mode}/4']),rtol=1e-6,atol=1e-6)
    return dict(metrics=['deg','mm'],seed=seed,trained=trained,selected=selected,splits=provenance,
                parameters=sum(p.numel() for p in model.parameters()),split_uid_hashes=[[hashlib.sha256(str(u).encode()).hexdigest() for u in data[f'uid{i}']] for i in range(3)],
                unreadable_count=len(data['unreadable']),
                gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__),batch1_ms=latency,records=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel');p.add_argument('seed',type=int);p.add_argument('trained',choices=['once','damped'])
    p.add_argument('--extension',help='Retain original train and validation; replace only test with fresh recordings')
    args=p.parse_args()
    with np.load(args.panel) as saved:
        data=dict(saved)
    if args.extension:
        original=set(data['uid2'])
        with np.load(args.extension) as ext:
            for name in ('group2','uid2','motion2','hand2','episode2'):
                data[name]=ext[name]
        if original.intersection(data['uid2']):
            raise ValueError('confirmatory recordings overlap pilot test')
    print(json.dumps(run(data,args.seed,args.trained,bool(args.extension)),allow_nan=False))
