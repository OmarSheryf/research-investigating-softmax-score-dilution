"""Recompute two-hop results from prediction triples using the standard library."""
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent / 'two-hop'
MODES = ['ordinary','fixed','ratio']
SEEDS = list(range(336,436,11))


def score(cells, mode, n):
    measures = {k: [] for k in ('first','answer','oracle','chain')}
    if n == 128:
        measures['edit_pair'] = []
    for c in cells:
        outputs = c[mode]
        assert len(outputs) == (2 if n == 128 else 1)
        assert len(c['truth']) == 16 and all(len(o) == 16 for o in outputs)
        for i,(d,y,alt,z) in enumerate(c['truth']):
            assert d != alt
            for k,(target,value) in enumerate([(d,y),(alt,z)][:len(outputs)]):
                p,q,r = outputs[k][i]
                assert all(v in range(8) for v in (target,value,p,q,r))
                assert p != target or q == r
            p,q,r = outputs[0][i]
            measures['first'].append(p == d)
            measures['answer'].append(q == y)
            measures['oracle'].append(r == y)
            measures['chain'].append(p == d and q == y)
            if n == 128 and y != z:
                measures['edit_pair'].append(q == y and outputs[1][i][1] == z)
    return {k:mean(v) for k,v in measures.items()}, {k:len(v) for k,v in measures.items()}


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions to validate results')
    summary = []
    for n in (32,48,64,80,96,128):
        reference = None
        rows = []
        for seed in SEEDS:
            cells = json.loads((ROOT/f'{seed}-{n}.json').read_text())
            assert [(c['a'],c['b'],c['rep']) for c in cells] == [
                (a,b,r) for a in range(5) for b in range(5) for r in range(2)]
            truth = [c['truth'] for c in cells]
            assert reference is None or truth == reference
            reference = truth
            if n == 32:
                assert all(c['ratio'] == c['ordinary'] for c in cells)
            row = {}
            for mode in MODES:
                row[mode], counts = score(cells,mode,n)
            rows.append(row)
        for metric,count in counts.items():
            scores = {m:[r[m][metric] for r in rows] for m in MODES}
            diff = [x-y for x,y in zip(scores['ratio'],scores['fixed'])]
            delta = mean(diff)
            half = 2.262157163*stdev(diff)/sqrt(10)
            averages = {m:mean(v) for m,v in scores.items()}
            wins = sum(x > 0 for x in diff)
            summary.append(dict(length=n,metric=metric,examples=count,by_seed=scores,
                                means=averages,delta=delta,interval=[delta-half,delta+half],wins=wins))
            if n == 128 or metric == 'chain':
                print(n,metric,count,*(f'{v:.3%}' for v in averages.values()),
                      f'{delta:.3%} [{delta-half:.3%}, {delta+half:.3%}]',wins)
    (ROOT/'results.json').write_text(json.dumps(dict(seeds=SEEDS,summary=summary),indent=2))


if __name__ == '__main__':
    main()
