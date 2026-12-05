import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    log = Path('results/ag_news.log').read_text(encoding='utf8')
    # The log has all unigram tuning runs first, then all bigram runs.
    val = re.findall(r'lr=([\d.]+): validation accuracy ([\d.]+)%', log)
    mine = re.findall(r'RESULT N-gram \d: ([\d.]+)', log)
    paper = [91.5, 92.5]
    half = len(val) // 2
    Path('assets').mkdir(exist_ok=True)

    plt.figure(figsize=(7, 4))
    for name, rows in (('Unigrams', val[:half]), ('Bigrams', val[half:])):
        plt.plot([lr for lr, _ in rows], [float(a) for _, a in rows], marker='o', label=name)
    plt.xlabel('Initial learning rate')
    plt.ylabel('Validation accuracy (%)')
    plt.title('Learning rate tuning (AG News)')
    plt.grid(alpha=.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('assets/lr-tuning.png', dpi=150)

    plt.figure(figsize=(7, 4))
    for offset, label, values in ((-.2, 'Paper', paper), (.2, 'Mine', [float(x) for x in mine])):
        bars = plt.bar([i + offset for i in range(2)], values, width=.4, label=label)
        plt.bar_label(bars, fmt='%.2f')
    plt.xticks(range(2), ['Unigrams', 'Bigrams'])
    plt.ylim(0, 110)
    plt.ylabel('Test accuracy (%)')
    plt.title('AG News: paper vs this implementation')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('assets/paper-comparison.png', dpi=150)
    print('Saved assets/lr-tuning.png and assets/paper-comparison.png')


if __name__ == '__main__':
    main()
