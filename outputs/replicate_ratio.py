"""Run one fresh paired training seed in an isolated output directory."""
import argparse
import platform
from pathlib import Path

import torch

import test_context_scale_up as train
import test_rope_ratio_transfer as transfer
from causal_transformer_experiment import verify
from stabilize_causal_training import atomic_json, task_scores

ROOT = Path(__file__).resolve().parent / 'ratio-replication'
SEEDS = list(range(336, 436, 11))
POPULATION = 131000000


def run(seed, root):
    out = root / f'seed-{seed}'
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    verify()
    train.OUT = root
    train.POPULATION = 141000000
    train.LENGTHS = [8, 16]  # Acquisition only. Transfer runs separately below.
    transfer.OUT = out
    transfer.CHECKPOINTS = root
    transfer.POPULATION = POPULATION
    acquisition = {}
    for result in train.run(seed):
        scores = task_scores(result['test'])
        acquisition[result['cap']] = dict(scores=scores, passed=min(scores.values()) >= .95)
    atomic_json(out / 'acquisition.json', dict(seed=seed, python=platform.python_version(),
                torch=str(torch.__version__), acquisition=acquisition))
    for cap in transfer.CAPS:
        for length in transfer.LENGTHS:
            transfer.evaluate(seed, cap, length)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int, choices=SEEDS)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.seed, args.root)
