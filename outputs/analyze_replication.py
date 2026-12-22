"""Validate the complete replication and calculate seed-level paired contrasts."""
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent / 'ratio-replication'
SEEDS = list(range(336, 436, 11))
LENGTHS = [32, 48, 64, 80, 96, 128]
MODES = ['ordinary', 'fixed', 'ratio']
METRICS = ['composition', 'early_first', 'early_second', 'both']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def acquisition(folder, seed, cap):
    data = read(folder / f'cap{cap}.json')
    assert (data['seed'], data['cap'], data['tokens'], data['updates']) == (
        seed, cap, 1112864, {32: 1235, 64: 1171}[cap])
    cells = data['test']
    assert len(cells) == 20
    assert {(c['n'], c['position'], c['replicate']) for c in cells} == {
        (n, p/4, r) for n in (8, 16) for p in range(5) for r in range(2)}
    scores = {}
    for n in (8, 16):
        for task in ('single', 'two'):
            bits = [bit for c in cells if c['n'] == n for bit in c['correct_' + task]]
            assert len(bits) == 1280 and set(bits) <= {0, 1}
            scores[f'{n}-{task}'] = mean(bits)
    result = dict(scores=scores, passed=min(scores.values()) >= .95)
    assert result == read(folder / 'acquisition.json')['acquisition'][str(cap)]
    return result


def measure(folder, seed, cap, n):
    run = read(folder / f'seed-{seed}-cap{cap}-length{n}.json')
    assert (run['seed'], run['cap'], run['length'], run['population']) == (seed, cap, n, 131000000)
    assert run['scale'] == min(1, (2*cap-14)/(2*n-14))
    cells = run['cells']
    indexed = {(c['first_region'], c['second_region'], c['replicate'], c['mode']): c['codes']
               for c in cells}
    assert len(cells) == len(indexed) == 150
    for c in cells:
        codes = c['codes']
        assert len(codes) == 16 and set(codes) <= set(range(8))
        assert c['counts'] == [codes.count(i) for i in range(8)]
    scores = {}
    for mode in MODES:
        rows = [(a, b, code) for a in range(5) for b in range(5) for r in range(2)
                for code in indexed[a, b, r, mode]]
        scores[mode] = dict(composition=mean(x >= 4 for _, _, x in rows),
                            early_first=mean(bool(x & 1) for a, _, x in rows if a == 0),
                            early_second=mean(bool(x & 2) for _, b, x in rows if b == 0),
                            both=mean((x & 3) == 3 for _, _, x in rows))
    if n <= cap:
        assert all(indexed[a,b,r,'ordinary'] == indexed[a,b,r,'ratio'] for a,b,r,_ in indexed)
    return scores


def summarize(rows, metric):
    values = {mode: [row['scores'][mode][metric] for row in rows] for mode in MODES}
    changes = {}
    for base in MODES[:2]:
        diffs = [x-y for x,y in zip(values['ratio'], values[base])]
        assert len(diffs) == 10
        delta = mean(diffs)
        half = 2.262157163 * stdev(diffs) / sqrt(10)
        changes[base] = dict(mean=delta, interval=[delta-half, delta+half],
                             wins=sum(x > 0 for x in diffs), differences=diffs)
    acquired = [row for row in rows if row['acquired']]
    return dict(metric=metric, scores={m: mean(values[m]) for m in MODES}, changes=changes,
                acquired_count=len(acquired),
                acquired_scores={m: mean(row['scores'][m][metric] for row in acquired)
                                 for m in MODES} if acquired else None)


def main():
    assert __debug__, 'Validation requires assertions'
    results = []
    summary = []
    for cap in (32, 64):
        for seed in SEEDS:
            folder = ROOT / f'seed-{seed}'
            for file in ('shared.pt', f'cap{cap}.pt'):
                assert (folder / file).stat().st_size > 0
            acquired = acquisition(folder, seed, cap)['passed']
            for n in LENGTHS:
                results.append(dict(seed=seed, cap=cap, length=n, acquired=acquired,
                                    scores=measure(folder, seed, cap, n)))
        for n in LENGTHS:
            rows = [r for r in results if r['cap'] == cap and r['length'] == n]
            for metric in METRICS:
                summary.append(dict(cap=cap, length=n, **summarize(rows, metric)))
    output = dict(seeds=SEEDS, summary=summary, runs=results)
    (ROOT / 'results.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    lines = ['# Accuracy by training cap and evaluation length', '',
             'All ten seeds contribute equally. Changes and paired 95% t intervals are in percentage points.',
             'Early means the queried record was in the first fifth. Both requires two correct reads.',
             'The last column gives ordinary, fixed and ratio accuracy among acquired seeds only.', '',
             '| Cap | Records | Metric | Ordinary | Fixed | Ratio | Ratio minus fixed [95%] | Wins | Acquired (n) |',
             '|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in summary:
        change = row['changes']['fixed']
        lo, hi = change['interval']
        def display(scores):
            return [f'{scores[m]:.2%}' for m in MODES] if scores else ['—']
        scores = ' | '.join(display(row['scores']))
        subset = ' / '.join(display(row['acquired_scores']))
        lines.append(f"| {row['cap']} | {row['length']} | {row['metric']} | {scores} | "
                     f"{100*change['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | "
                     f"{change['wins']} | {subset} ({row['acquired_count']}) |")
        if row['metric'] == 'composition' or row['length'] == 128:
            print(lines[-1])
    (ROOT / 'metrics.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
