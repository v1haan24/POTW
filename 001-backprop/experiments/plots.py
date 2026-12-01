import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.data import mirror_data
from src.model import solved_count
from src.train import fit
from experiments.ablations import MOMENTA, RATES


def save(name):
    plt.tight_layout()
    plt.savefig(f'assets/{name}.png', dpi=150)
    plt.close()


def plot_runs(x, y):
    runs = [fit(x, y, seed=seed) for seed in range(50)]
    solved = [solved_count(p, x, y) == len(x) for p, _ in runs]
    plt.figure(figsize=(8, 4))
    for (_, history), ok in zip(runs, solved):
        plt.plot(history, color='tab:green' if ok else 'tab:red', alpha=.4, linewidth=1)
    plt.plot([], color='tab:green', label=f'solved ({sum(solved)})')
    plt.plot([], color='tab:red', label=f'stuck ({len(solved) - sum(solved)})')
    plt.xlabel('Epoch')
    plt.ylabel('Total squared error')
    plt.title('50 seeds with the paper settings')
    plt.legend()
    save('loss-across-seeds')

    ratios = []
    for (params, _), ok in zip(runs, solved):
        size = np.sort(np.abs(params[0][:3, 0]))
        ratios.append(np.abs(size / size[0] - [1, 2, 4]).sum() if ok else np.inf)
    typical = int(np.argmin(ratios))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, seed in zip(axes, [0, typical]):
        weights = runs[seed][0][0]
        for unit, offset in enumerate((-.2, .2)):
            ax.bar(np.arange(1, 7) + offset, weights[:, unit], width=.4, label=f'hidden {unit + 1}')
        ax.axhline(0, color='black', linewidth=.8)
        ax.set_title(f'seed {seed}')
        ax.set_xlabel('Input bit')
        ax.legend()
    axes[0].set_ylabel('Weight')
    save('weights')


def plot_grid(log):
    found = {(float(m), float(lr)): int(s) for m, lr, s in
             re.findall(r'grid momentum=([\d.]+) lr=([\d.]+) solved=(\d+)', log)}
    table = np.array([[found[m, lr] for lr in RATES] for m in MOMENTA])
    plt.figure(figsize=(9, 3))
    plt.imshow(table, cmap='viridis', aspect='auto', vmin=0, vmax=50)
    for i, j in np.ndindex(table.shape):
        plt.text(j, i, table[i, j], ha='center', va='center',
                 color='white' if table[i, j] < 30 else 'black')
    plt.xticks(range(len(RATES)), RATES)
    plt.yticks(range(len(MOMENTA)), MOMENTA)
    plt.xlabel('Learning rate')
    plt.ylabel('Momentum')
    plt.title('Seeds solved out of 50 (1425 epochs)')
    save('lr-momentum')


def plot_sizes(log):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, key, label in ((axes[0], 'length epochs', 'Epochs'), (axes[1], 'width hidden', 'Hidden units')):
        rows = re.findall(rf'{key}=(\d+) solved=(\d+)', log)
        bars = ax.bar([a for a, _ in rows], [int(b) for _, b in rows])
        ax.bar_label(bars)
        ax.set_xlabel(label)
        ax.set_ylim(0, 55)
    axes[0].set_ylabel('Seeds solved out of 50')
    save('epochs-and-width')


def main():
    Path('assets').mkdir(exist_ok=True)
    log = Path('results/ablations.log').read_text(encoding='utf8')
    x, y = mirror_data()
    plot_runs(x, y)
    plot_grid(log)
    plot_sizes(log)
    print('Saved plots to assets/')


if __name__ == '__main__':
    main()
