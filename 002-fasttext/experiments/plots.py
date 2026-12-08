import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.ablations import RUNS

NAMES = [name for name, _ in RUNS]


def read_ablations(path):
    text = Path(path).read_text(encoding='utf8')
    results = re.findall(r'RESULT .+: ([\d.]+) \+/- ([\d.]+)%', text)
    losses = [float(x) for x in re.findall(r'Epoch \d+: loss = ([\d.]+)', text)]
    if len(results) != len(NAMES):
        raise SystemExit('Log is incomplete. Run: python -m experiments.ablations')
    size = len(losses) // len(NAMES)
    epochs = size // (len(re.findall(r'seed=\d+ accuracy', text)) // len(NAMES))
    return [
        (float(mean), float(spread), losses[i * size:i * size + epochs])
        for i, (mean, spread) in enumerate(results)
    ]


def main():
    runs = read_ablations('results/ablations.log')
    Path('assets').mkdir(exist_ok=True)

    plt.figure(figsize=(8, 4))
    accuracy = [acc for acc, _, _ in runs]
    spread = [std for _, std, _ in runs]
    plt.errorbar(accuracy, NAMES, xerr=spread, fmt='o', capsize=4)
    for name, value in zip(NAMES, accuracy):
        plt.annotate(f'{value:.2f}', (value, name), xytext=(6, 6), textcoords='offset points')
    plt.gca().invert_yaxis()
    plt.margins(x=.15)
    plt.xlabel('Test accuracy (%)')
    plt.title('AG News ablations (mean and spread, 3 seeds)')
    plt.grid(axis='x', alpha=.3)
    plt.tight_layout()
    plt.savefig('assets/ablation-accuracy.png', dpi=150)

    plt.figure(figsize=(8, 4))
    for name, (_, _, losses) in zip(NAMES, runs):
        plt.plot(range(1, len(losses) + 1), losses, marker='o', label=name)
    plt.xticks(range(1, len(runs[0][2]) + 1))
    plt.xlabel('Epoch')
    plt.ylabel('Training loss')
    plt.title('Training loss per epoch (seed 0)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('assets/training-loss.png', dpi=150)
    print('Saved assets/ablation-accuracy.png and assets/training-loss.png')


if __name__ == '__main__':
    main()
