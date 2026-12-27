"""Frozen two-pass retrieval with an external deterministic key router."""
import argparse
import json
from pathlib import Path

import torch
from causal_transformer_experiment import Model, KEYS, SEP
from test_local_rope_compression import forward
from test_rope_length_ratio import compression

BASE = Path(__file__).resolve().parent
LENGTHS = (32, 48, 64, 80, 96, 128)


def examples(n, a, b, rep):
    g = torch.Generator().manual_seed(151000000 + n*1000 + rep*100 + a*5 + b)
    def pick(k):
        return torch.randint(k, (), generator=g).item()
    batch = []
    for _ in range(16):
        i = a*n//5 + pick((a+1)*n//5 - a*n//5)
        candidates = [j for j in range(b*n//5, (b+1)*n//5) if j != i]
        j = candidates[pick(len(candidates))]
        source = 8 + pick(120)
        dest = pick(8)
        other = [k for k in range(8, 128) if k != source]
        rest = [k for k in range(8) if k != dest]
        rest += [other[k] for k in torch.randperm(119, generator=g)[:n-9].tolist()]
        keys = [rest[k] for k in torch.randperm(n-2, generator=g).tolist()]
        for index, key in sorted([(i, source), (j, dest)]):
            keys.insert(index, key)
        assert len(set(keys)) == n and keys[i] == source and keys[j] == dest
        vals = torch.randint(8, (n,), generator=g).tolist()
        vals[i] = dest
        alt = (dest + 1 + pick(7)) % 8
        t = [x for k,v in zip(keys,vals) for x in (k,KEYS+v)] + [SEP,source,source]
        batch.append((t,i,dest,vals[j],alt,vals[keys.index(alt)]))
    return tuple(torch.tensor(x) for x in zip(*batch))


def predict(model, x, scale):
    logits = model(x)[0] if scale == 1 else forward(model, x, scale=scale)[0]
    return logits.argmax(-1)


def chain(model, x, dest, scale):
    first = predict(model, x, scale)[:,0]
    routed = x.clone()
    routed[:,-1] = first
    reads = predict(model, routed, scale)
    assert torch.equal(first, reads[:,0])
    answer = reads[:,1]
    oracle = answer.clone()
    wrong = first != dest
    if wrong.any():
        control = x[wrong].clone()
        control[:,-1] = dest[wrong]
        oracle[wrong] = predict(model, control, scale)[:,1]
    return torch.stack((first,answer,oracle),1).tolist()


@torch.inference_mode()
def run(seed, root):
    torch.set_num_threads(1)
    state = torch.load(BASE/'ratio-replication'/f'seed-{seed}'/'cap32.pt', weights_only=True, map_location='cpu')
    assert (state['seed'],state['length'],state['tokens']) == (seed,32,1112864)
    model = Model().eval()
    model.load_state_dict(state['model'])
    root.mkdir(parents=True,exist_ok=True)
    for n in LENGTHS:
        cells = []
        for a in range(5):
            for b in range(5):
                for rep in range(2):
                    x,i,d,y,alt,z = examples(n,a,b,rep)
                    changed = x.clone()
                    changed[torch.arange(len(i)),2*i+1] = KEYS+alt
                    assert ((x != changed).sum(1) == 1).all()
                    cell = dict(a=a,b=b,rep=rep,truth=torch.stack((d,y,alt,z),1).tolist())
                    for mode,scale in [('ordinary',1),('fixed',.5),('ratio',compression(32,n))]:
                        if mode == 'ratio' and scale == 1:
                            cell[mode] = cell['ordinary']
                            continue
                        cell[mode] = [chain(model,x,d,scale)]
                        if n == 128:
                            cell[mode].append(chain(model,changed,alt,scale))
                    cells.append(cell)
        (root/f'{seed}-{n}.json').write_text(json.dumps(cells),encoding='utf-8')
        print(seed,n,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int, choices=range(336,436,11))
    parser.add_argument('--root', type=Path, default=BASE/'two-hop')
    args = parser.parse_args()
    run(args.seed,args.root)
