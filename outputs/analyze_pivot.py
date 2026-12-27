"""Validate all intervention predictions and compute paired seed statistics."""
import json
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent/'causal-pivot'
SEEDS = list(range(336,436,11))


def conditions():
    names = {''.join(b) for b in product('01',repeat=3)}
    for direction in ('rescue','reverse'):
        kinds = ['q','k','v','geometry','residual']
        if direction == 'rescue':
            kinds.extend(['shuffle','entropy'])
        for k in kinds:
            for l in ['1','2','3','all']:
                name = f'{direction}_{k}_{l}'
                names.add(name)
                if l != 'all' and k in kinds[:4]:
                    names.update(f'{name}_h{h}' for h in range(1,5))
    return sorted(names)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    names = conditions()
    reference = None
    rows = {name:[] for name in names}
    errors = []
    for seed in SEEDS:
        cells = json.loads((ROOT/f'{seed}.json').read_text())
        assert [(c['a'],c['b'],c['rep']) for c in cells] == list(product(range(5),range(5),range(2)))
        truth = [x for c in cells for x in c['truth']]
        assert len(truth) == 800 and set(truth) <= set(range(8))
        assert reference is None or truth == reference
        reference = truth
        for c in cells:
            assert set(c['pred']) == set(names) and len(c['truth']) == 16
            assert all(len(v)==16 and set(v)<=set(range(8)) for v in c['pred'].values())
            errors.append((c['entropy_mae'],c['entropy_max']))
        hits = {name:[p == t for c in cells for p,t in zip(c['pred'][name],c['truth'])] for name in names}
        for name,v in hits.items():
            base = hits['111' if name.startswith('reverse') else '000']
            fixed = sum(b and not a for a,b in zip(base,v))
            broken = sum(a and not b for a,b in zip(base,v))
            assert fixed-broken == sum(v)-sum(base)
            rows[name].append(dict(seed=seed,accuracy=mean(v),change=(fixed-broken)/800,
                                   corrected=fixed,damaged=broken))
    lines = ['# First-read interventions','',
             'Reverse changes use 111 as the reference. Other rows use 000. Changes and paired 95% intervals are in percentage points. Counts pool 8,000 model-example observations per row. Head numbers are local to each trained model.','',
             '| Intervention | Accuracy | Change | Interval | Corrected | Damaged |',
             '|---|---:|---:|---:|---:|---:|']
    summary = {}
    for name,values in rows.items():
        diffs = [v['change'] for v in values]
        avg = mean(diffs)
        half = 2.262157163*stdev(diffs)/sqrt(10)
        acc = mean(v['accuracy'] for v in values)
        fixed,broken = (sum(v[k] for v in values) for k in ['corrected','damaged'])
        summary[name] = dict(accuracy=acc,change=avg,interval=[avg-half,avg+half],
                             corrected=fixed,damaged=broken,wins=sum(x>0 for x in diffs),runs=values)
        lines.append(f'| {name} | {acc:.3%} | {100*avg:+.3f} | [{100*(avg-half):+.3f}, {100*(avg+half):+.3f}] | {fixed} | {broken} |')
        if '_h' not in name and (not name.startswith('reverse') or name.endswith('all')):
            print(lines[-1],summary[name]['wins'])
    match = dict(mae=mean(v[0] for v in errors),maximum=max(v[1] for v in errors))
    print('Entropy matching errors in nats',match)
    # Reverse read-row geometry leaves the entire prefix compressed.
    effects = [a['accuracy']-b['accuracy']-c['accuracy']+d['accuracy']
               for a,b,c,d in zip(rows['111'],rows['rescue_geometry_all'],
                                  rows['reverse_geometry_all'],rows['000'])]
    half = 2.262157163*stdev(effects)/sqrt(10)
    interaction = dict(mean=mean(effects),interval=[mean(effects)-half,mean(effects)+half],by_seed=effects)
    print('Prefix by read geometry interaction',interaction)
    (ROOT/'results.json').write_text(json.dumps(dict(entropy=match,interaction=interaction,summary=summary),indent=2))
    (ROOT/'metrics.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
