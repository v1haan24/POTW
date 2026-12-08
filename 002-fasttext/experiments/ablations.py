import argparse
from statistics import mean, pstdev
from time import perf_counter

from experiments.ag_news import load_data
from experiments.log import run_logged
from src.train import fit, accuracy

BASE = dict(dim=10, ngram=2, buckets=2000000, loss='softmax')
RUNS = [
    ('Baseline (bigram)', {}),
    ('Unigrams', {'ngram': 1}),
    ('Trigrams', {'ngram': 3}),
    ('Dim 50', {'dim': 50}),
    ('Hierarchical', {'loss': 'hs'}),
    ('100K buckets', {'buckets': 100000}),
]


def main(seeds):
    train, test = load_data('train'), load_data('test')
    for name, change in RUNS:
        settings = {**BASE, **change}
        scores = []
        for seed in range(seeds):
            start = perf_counter()
            model = fit(train, seed=seed, **settings)
            elapsed = perf_counter() - start
            scores.append(accuracy(model, test))
            print(f'{settings} seed={seed} accuracy={scores[-1]:.2f}% | train={elapsed:.1f}s')
            del model
        print(f'RESULT {name}: {mean(scores):.2f} +/- {pstdev(scores):.2f}% over {seeds} seed(s)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=3)
    args = parser.parse_args()
    run_logged('ablations', lambda: main(args.seeds))
