"""Validate per-head observations and compute paired training-seed contrasts."""
import gzip
import json
from itertools import product
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent/'key-ranking'
SEEDS = list(range(336,436,11))
MODES = [f'{i:03b}' for i in range(8)]
METRICS = ['accuracy','rank','top','margin','mass']
PAIRS = [('000','100'),('001','101'),('000','010'),('001','011'),
         ('100','110'),('101','111'),('000','001'),('000','111')]


def validate(cells,cal):
    assert [(c['a'],c['b'],c['rep']) for c in cells] == list(product(range(5),range(5),range(1 if cal else 2)))
    for c in cells:
        assert len(c['truth']) == len(c['slot']) == 16 and set(c['truth']) <= set(range(8))
        assert all(s%2 and c['a']*128//5 <= s//2 < (c['a']+1)*128//5 for s in c['slot'])
        assert set(c['runs']) == ({'000'} if cal else set(MODES))
        for v in c['runs'].values():
            assert len(v['pred']) == len(v['heads']) == 16 and set(v['pred']) <= set(range(8))
            for heads in v['heads']:
                assert len(heads)==12
                for rank,margin,mass in heads:
                    assert 1 <= rank <= 258 and int(rank)==rank and isfinite(margin)
                    assert (rank==1)==(margin>=0) and 0 <= mass <= 1
    return [(c['truth'],c['slot']) for c in cells]


def stats(values):
    center = mean(values)
    half = 2.262157163*stdev(values)/sqrt(10)
    return dict(mean=center,interval=[center-half,center+half],positive=sum(v>0 for v in values),values=values)


def summarize(heads):
    n = len(heads)
    return dict(rank=sum(h[0] for h in heads)/n,top=sum(h[0]==1 for h in heads)/n,
                margin=sum(h[1] for h in heads)/n,mass=sum(h[2] for h in heads)/n)


def compare(before,after):
    counts = {name:[0,0,0] for name in ['corrected','damaged','both_right','both_wrong']}
    for (a,x),(b,y) in zip(before,after):
        key = ('both_right' if b else 'damaged') if a else ('corrected' if b else 'both_wrong')
        counts[key][1+(y>x)-(y<x)] += 1
    return counts


def crossings(before,after):
    # Rows group answer transitions. Columns are target top-one before/after.
    out = {name:[0]*4 for name in ['corrected','damaged','both_right','both_wrong']}
    for (a,x),(b,y) in zip(before,after):
        key = ('both_right' if b else 'damaged') if a else ('corrected' if b else 'both_wrong')
        out[key][2*(x==1)+(y==1)] += 1
    return out


def analyze(seed,reference):
    with gzip.open(ROOT/f'{seed}.json.gz','rt') as f:
        d = json.load(f)
    assert d['seed']==seed
    cal,cells = d['calibration'],d['cells']
    signature = (validate(cal,True),validate(cells,False))
    assert reference is None or signature==reference
    masses = [mean(h[i][2] for c in cal for h in c['runs']['000']['heads']) for i in range(12)]
    i = max(range(12),key=masses.__getitem__)
    scores,observations = {},{}
    for m in MODES:
        rows = [(p==y,h) for c in cells for p,y,h in zip(c['runs'][m]['pred'],c['truth'],c['runs'][m]['heads'])]
        observations[m] = [(ok,h[i][0]) for ok,h in rows]
        scores[m] = dict(accuracy=mean(ok for ok,h in rows),**summarize([h[i] for ok,h in rows]),
                         pooled=summarize([item for ok,h in rows for item in h]),
                         heads=[summarize([h[j] for ok,h in rows]) for j in range(12)])
    counts = {a+'_'+b:compare(observations[a],observations[b]) for a,b in PAIRS}
    transitions = {a+'_'+b:crossings(observations[a],observations[b]) for a,b in PAIRS}
    return dict(seed=seed,layer=i//4+1,head=i%4+1,calibration=masses,scores=scores,
                counts=counts,transitions=transitions),signature


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    runs = []
    ref = None
    for seed in SEEDS:
        run,ref = analyze(seed,ref)
        runs.append(run)
    scores = [r['scores'] for r in runs]
    means = {m:{k:mean(s[m][k] for s in scores) for k in METRICS} for m in MODES}
    pooled = {m:{k:mean(s[m]['pooled'][k] for s in scores) for k in METRICS[1:]} for m in MODES}
    effects = {}
    counts = {}
    transitions = {}
    for a,b in PAIRS:
        name = a+'_'+b
        effects[name] = {k:stats([s[b][k]-s[a][k] for s in scores]) for k in METRICS}
        counts[name] = {g:[sum(r['counts'][name][g][j] for r in runs) for j in range(3)]
                        for g in runs[0]['counts'][name]}
        assert sum(map(sum,counts[name].values()))==8000
        transitions[name] = {g:[sum(r['transitions'][name][g][j] for r in runs) for j in range(4)]
                             for g in counts[name]}
        for g in counts[name]:
            assert sum(transitions[name][g]) == sum(counts[name][g])
    for name,pos,neg in [('interaction',['111','000'],['001','110']),
                         ('key_interaction',['101','000'],['001','100']),
                         ('value_interaction_given_keys',['111','100'],['101','110'])]:
        effects[name] = {k:stats([sum(s[m][k] for m in pos)-sum(s[m][k] for m in neg) for s in scores])
                         for k in METRICS}
    result = dict(means=means,all_heads=pooled,effects=effects,
                  rank_change_order=['improved','same','worsened'],counts=counts,runs=runs,
                  top_one_before_after=['00','01','10','11'],transitions=transitions)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Calibration heads',[(r['layer'],r['head']) for r in runs])
    for m in MODES:
        print(m,*[round(v,5) for v in means[m].values()],'all',*[round(v,5) for v in pooled[m].values()])
    for name,e in effects.items():
        v = e['accuracy']
        print(name,*[round(100*x,3) for x in [v['mean'],*v['interval']]],v['positive'])
        if name in ['000_100','001_101','000_111']:
            print(counts[name])
            print('Top-one crossings',transitions[name])
            print('top change',e['top']['mean'],e['top']['interval'])


if __name__ == '__main__':
    main()
