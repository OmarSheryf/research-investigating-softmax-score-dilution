"""Factorial prefix K, prefix V and read-row rotation experiment."""
import argparse
import gzip
import json
from itertools import product
from pathlib import Path

import torch
from causal_pivot import BASE, SCALE, Model, data, forward, full, project, read, scores, update

MODES = [''.join(bits) for bits in product('01', repeat=3)]


def replay(model, embedded, caches, mode, slot):
    kp,vp,rp = map(int,mode)
    x = embedded[:,-1:]
    diagnostics = []
    for i,block in enumerate(model.blocks):
        q,k,v = project(block,x)
        k = torch.cat([caches[kp][i][2][:,:,:-1],k],dim=2)
        v = torch.cat([caches[vp][i][3][:,:,:-1],v],dim=2)
        logits = scores(block,q,k)[rp]
        p = logits.softmax(-1)
        idx = slot[:,None,None,None].expand(-1,4,1,1)
        target = logits.gather(-1,idx)
        other = logits.scatter(-1,idx,-torch.inf)
        rank = 1 + (other > target).sum(-1)
        margin = target.squeeze(-1) - other.amax(-1)
        mass = p.gather(-1,idx).squeeze(-1)
        assert torch.equal(rank == 1,margin >= 0)
        diagnostics.append(torch.cat([rank,margin,mass],dim=-1))
        x = update(block,x,p,v)
    return read(model,x),torch.cat(diagnostics,dim=1)


def evaluate(model,a,b,r,calibrate):
    data.POPULATION = 171000000 if calibrate else 181000000
    data.EXAMPLES = 16
    t,y = data.examples(128,a,b,r)
    match = t[:,:256:2] == t[:,-2:-1]
    assert (match.sum(1)==1).all()
    slot = 2*match.long().argmax(1)+1
    assert torch.equal(t.gather(1,slot[:,None]).flatten()-128,y[:,0])
    x = model.embed(t[:,:-1])
    refs,caches = zip(*(full(model,x,policy) for policy in (['000'] if calibrate else ['000','111'])))
    runs = {}
    for mode in (['000'] if calibrate else MODES):
        z,diag = replay(model,x,caches,mode,slot)
        if mode in ('000','111'):
            ref = model(t)[0] if mode=='000' else forward(model,t,scale=SCALE)[0]
            for expected in (refs[int(mode[0])],ref[:,0]):
                torch.testing.assert_close(z,expected,atol=2e-4,rtol=2e-4)
        assert torch.isfinite(diag).all()
        runs[mode] = dict(pred=z.argmax(-1).tolist(),heads=diag.tolist())
    return dict(a=a,b=b,rep=r,truth=y[:,0].tolist(),slot=slot.tolist(),runs=runs)


@torch.inference_mode()
def run(seed,root):
    torch.set_num_threads(1)
    state = torch.load(BASE/'ratio-replication'/f'seed-{seed}'/'cap32.pt',weights_only=True,map_location='cpu')
    assert (state['seed'],state['length'],state['tokens']) == (seed,32,1112864)
    model = Model().eval()
    model.load_state_dict(state['model'])
    cal = [evaluate(model,a,b,0,True) for a,b in product(range(5),repeat=2)]
    cells = [evaluate(model,a,b,r,False) for a,b,r in product(range(5),range(5),range(2))]
    root.mkdir(exist_ok=True,parents=True)
    with gzip.open(root/f'{seed}.json.gz','wt',encoding='utf-8') as f:
        json.dump(dict(seed=seed,calibration=cal,cells=cells),f,separators=(',',':'),allow_nan=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seed',type=int,choices=range(336,436,11))
    p.add_argument('--root',type=Path,default=BASE/'key-ranking')
    args = p.parse_args()
    run(args.seed,args.root)
