"""Paired interventions on the first readout. CPU inference only."""
import argparse
import json
from itertools import product
from pathlib import Path

import torch
import test_rope_length_transfer as data
from causal_transformer_experiment import Model
from test_distractor_geometry import rotate
from test_local_rope_compression import forward
from test_rope_length_ratio import compression

BASE = Path(__file__).resolve().parent
SCALE = compression(32,128)
data.POPULATION = 161000000
data.EXAMPLES = 16


def project(block,x):
    return block.attn.qkv(block.n1(x)).view(len(x),-1,3,4,16).permute(2,0,3,1,4).unbind(0)


def scores(block,q,k):
    pos = torch.arange(k.size(2)).expand(len(k),-1)
    src = pos[:,-q.size(2):]
    f = block.attn.freq
    def dot(a,b):
        return rotate(q,a,f) @ rotate(k,b,f).transpose(-1,-2) / 4
    dist = (src[:,:,None]-pos[:,None,:])[:,None]
    ordinary = dot(src,pos).masked_fill(dist<0,-torch.inf)
    ratio = torch.where(dist>16,dot(src*SCALE+16*(1-SCALE),pos*SCALE),ordinary)
    return ordinary,ratio


def update(block,x,attn,v):
    x = x + block.attn.out((attn @ v).transpose(1,2).reshape_as(x))
    return x + block.ff(block.n2(x))


def entropy(p):
    return -(p*p.clamp_min(1e-30).log()).sum(-1,keepdim=True)


def match(logits,target):
    lo,hi = torch.zeros_like(target),torch.full_like(target,128.)
    for _ in range(22):
        mid = (lo+hi)/2
        high = entropy((mid*logits).softmax(-1)) > target
        lo,hi = torch.where(high,mid,lo),torch.where(high,hi,mid)
    return (logits*((lo+hi)/2)).softmax(-1)


def read(model,x):
    return model.read(model.norm(x[:,-1]))


def full(model,x,policy):
    cache = []
    for block,mode in zip(model.blocks,policy):
        q,k,v = project(block,x)
        p = scores(block,q,k)[int(mode)].softmax(-1)
        cache.append((x[:,-1:],q[:,:,-1:],k,v,entropy(p[:,:,-1:])))
        x = update(block,x,p,v)
    return read(model,x),cache


def patch(model,base,donor,mode,kind,layers,head=None):
    # Earlier tokens cannot depend on this query. Recompute its own K,V each layer.
    x = base[min(layers)][0]
    errors = []
    for i in range(min(layers),3):
        block = model.blocks[i]
        active = i in layers
        if active and kind == 'residual':
            x = donor[i][0]
        q,k,v = project(block,x)
        k = torch.cat([base[i][2][:,:,:-1],k],2)
        v = torch.cat([base[i][3][:,:,:-1],v],2)
        h = slice(None) if head is None else slice(head,head+1)
        if active and kind in ('q','shuffle','k','v'):
            j = dict(q=1,shuffle=1,k=2,v=3)[kind]
            source = donor[i][j]
            if kind == 'shuffle':
                source = source.roll(1,0)
            dest = [None,q,k,v][j].clone()
            dest[:,h] = source[:,h]
            if j == 1:
                q = dest
            elif j == 2:
                k = dest
            else:
                v = dest
        pair = scores(block,q,k)
        logits = pair[mode].clone()
        if active and kind == 'geometry':
            logits[:,h] = pair[1-mode][:,h]
        p = logits.softmax(-1)
        if active and kind == 'entropy':
            target = donor[i][4]
            p = match(logits,target)
            errors.append((entropy(p)-target).abs().flatten())
        x = update(block,x,p,v)
    return read(model,x),errors


def evaluate(model,tokens):
    # Drop the future second query, retaining the original 259-token policy scale.
    x = model.embed(tokens[:,:-1])
    result = {}
    cache = {}
    for bits in product('01',repeat=3):
        key = ''.join(bits)
        out,c = full(model,x,bits)
        result[key] = out.argmax(-1).tolist()
        if key in ('000','111'):
            ref = model(tokens)[0] if key == '000' else forward(model,tokens,scale=SCALE)[0]
            torch.testing.assert_close(out,ref[:,0],atol=2e-4,rtol=2e-4)
            cache[int(key[0])] = c
    errors = []
    for mode,label in enumerate(('rescue','reverse')):
        base,donor = cache[mode],cache[1-mode]
        for layer,layers in [('all',[0,1,2]),('1',[0]),('2',[1]),('3',[2])]:
            for kind in ('q','k','v','geometry','residual','shuffle','entropy'):
                if mode and kind in ('shuffle','entropy'):
                    continue
                heads = [None]
                if layer != 'all' and kind in ('q','k','v','geometry'):
                    heads += list(range(4))
                for head in heads:
                    out,err = patch(model,base,donor,mode,kind,layers,head)
                    name = f'{label}_{kind}_{layer}' + ('' if head is None else f'_h{head+1}')
                    result[name] = out.argmax(-1).tolist()
                    errors.extend(err)
        for kind in ('q','k','v','residual'):
            assert result[f'{label}_{kind}_1'] == result[str(mode)*3]
        assert result[f'{label}_residual_all'] == result[f'{label}_residual_3']
    return result,torch.cat(errors)


@torch.inference_mode()
def run(seed,root):
    torch.set_num_threads(1)
    state = torch.load(BASE/'ratio-replication'/f'seed-{seed}'/'cap32.pt',weights_only=True,map_location='cpu')
    assert (state['seed'],state['length'],state['tokens']) == (seed,32,1112864)
    model = Model().eval()
    model.load_state_dict(state['model'])
    cells = []
    for a,b,r in product(range(5),range(5),range(2)):
        tokens,y = data.examples(128,a,b,r)
        pred,err = evaluate(model,tokens)
        cells.append(dict(a=a,b=b,rep=r,truth=y[:,0].tolist(),pred=pred,
                          entropy_mae=err.mean().item(),entropy_max=err.max().item()))
        if len(cells)%10 == 0:
            print(seed,len(cells),flush=True)
    root.mkdir(parents=True,exist_ok=True)
    (root/f'{seed}.json').write_text(json.dumps(cells))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seed',type=int,choices=range(336,436,11))
    p.add_argument('--root',type=Path,default=BASE/'causal-pivot')
    args = p.parse_args()
    run(args.seed,args.root)
