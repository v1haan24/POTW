import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Same order as the runs in ablations.py.
NAMES = ['Baseline (bigram)', 'Unigrams', 'Trigrams', 'Dim 50', 'Hierarchical', '100K buckets']


def read_ablations(path):
    runs, losses = [], []
    for line in Path(path).read_text(encoding='utf8').splitlines():
        if match := re.match(r'Epoch \d+: loss = ([\d.]+)', line):
            losses.append(float(match[1]))
        elif match := re.search(r'accuracy=([\d.]+)%', line):
            runs.append((float(match[1]), losses))
            losses = []
    if len(runs) != len(NAMES):
        raise SystemExit('Log is incomplete. Run: python -m experiments.ablations')
    return runs


def main():
    runs = read_ablations('results/ablations.log')
    Path('assets').mkdir(exist_ok=True)

    plt.figure(figsize=(8, 4))
    accuracy = [acc for acc, _ in runs]
    plt.plot(accuracy, NAMES, 'o')
    for name, value in zip(NAMES, accuracy):
        plt.annotate(f'{value:.2f}', (value, name), xytext=(6, -3), textcoords='offset points')
    plt.gca().invert_yaxis()
    plt.margins(x=.15)
    plt.xlabel('Test accuracy (%)')
    plt.title('AG News ablations')
    plt.grid(axis='x', alpha=.3)
    plt.tight_layout()
    plt.savefig('assets/ablation-accuracy.png', dpi=150)

    plt.figure(figsize=(8, 4))
    for name, (_, losses) in zip(NAMES, runs):
        plt.plot(range(1, len(losses) + 1), losses, marker='o', label=name)
    plt.xticks(range(1, len(runs[0][1]) + 1))
    plt.xlabel('Epoch')
    plt.ylabel('Training loss')
    plt.title('Training loss per epoch')
    plt.legend()
    plt.tight_layout()
    plt.savefig('assets/training-loss.png', dpi=150)
    print('Saved assets/ablation-accuracy.png and assets/training-loss.png')


if __name__ == '__main__':
    main()
