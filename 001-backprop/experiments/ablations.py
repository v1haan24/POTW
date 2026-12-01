import argparse

import numpy as np

from src.data import mirror_data
from src.model import forward, solved_count
from src.train import fit
from experiments.log import run_logged

RATES = [0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.2, 0.3, 0.4]
MOMENTA = [0.0, 0.5, 0.9]


def sweep(x, y, seeds, **settings):
    runs = [fit(x, y, seed=seed, **settings)[0] for seed in range(seeds)]
    return runs, sum(solved_count(p, x, y) == len(x) for p in runs)


def main(seeds):
    x, y = mirror_data()
    print(f'seeds per setting: {seeds}')
    print('\nlearning rate and momentum, 1425 epochs')
    for momentum in MOMENTA:
        for lr in RATES:
            _, solved = sweep(x, y, seeds, lr=lr, momentum=momentum)
            print(f'grid momentum={momentum} lr={lr} solved={solved}')
    print('\ntraining length, paper settings')
    for epochs in [500, 1425, 3000, 5000, 20000]:
        _, solved = sweep(x, y, seeds, epochs=epochs)
        print(f'length epochs={epochs} solved={solved}')
    print('\nhidden units, paper settings')
    for hidden in [1, 2, 3, 4, 8]:
        _, solved = sweep(x, y, seeds, hidden=hidden)
        print(f'width hidden={hidden} solved={solved}')
    print('\nfailed runs, paper settings')
    runs, solved = sweep(x, y, seeds)
    failed = [p for p in runs if solved_count(p, x, y) < len(x)]
    never = sum(bool(np.all(forward(p, x)[1] < 0.5)) for p in failed)
    correct = [solved_count(p, x, y) for p in failed]
    print(f'failed={len(failed)} never_say_symmetric={never} median_correct={np.median(correct):.0f}')
    print('\nweights of solved runs')
    mirrored, ratios = 0, []
    for p in runs:
        if solved_count(p, x, y) == len(x):
            w = p[0]
            mirrored += bool(np.all(np.abs(w + w[::-1]) < 0.05 * np.abs(w).max()))
            size = np.sort(np.abs(w[:3]), axis=0)
            ratios.extend((size / size[0]).T)
    middle, large = np.median(ratios, axis=0)[1:]
    print(f'solved={solved} mirrored={mirrored} median_ratio=1:{middle:.2f}:{large:.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=50)
    args = parser.parse_args()
    run_logged('ablations', lambda: main(args.seeds))
