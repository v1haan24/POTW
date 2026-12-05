import argparse
import csv
from pathlib import Path
from urllib.request import urlretrieve
from time import perf_counter
from src.train import fit, accuracy, tune
from experiments.log import run_logged

URL = 'https://raw.githubusercontent.com/srviest/char-cnn-text-classification-pytorch/master/data/ag_news_csv/'


def load_data(name):
    path = Path('data') / (name + '.csv')
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urlretrieve(URL + path.name, path)
    with path.open(encoding='utf8', newline='') as f:
        return [(title + ' ' + body, label) for label, title, body in csv.reader(f)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--buckets', type=int, default=10000000)
    p.add_argument('--seeds', type=int, default=1)
    args = p.parse_args()
    train, test = load_data('train'), load_data('test')
    for ngram, paper in [(1, 91.5), (2, 92.5)]:
        settings = dict(epochs=args.epochs, buckets=args.buckets, ngram=ngram)
        lr = tune(train, **settings)
        scores = []
        for seed in range(args.seeds):
            start = perf_counter()
            model = fit(train, lr=lr, seed=seed, **settings)
            elapsed = perf_counter() - start
            scores.append(accuracy(model, test))
            print(f'N-gram {ngram} seed {seed}: {scores[-1]:.2f}% | paper {paper}% | train {elapsed:.1f}s')
            del model
        mean = sum(scores) / len(scores)
        spread = (sum((x - mean) ** 2 for x in scores) / len(scores)) ** .5
        print(f'RESULT N-gram {ngram}: {mean:.2f} +/- {spread:.2f}% over {len(scores)} seed(s)')


if __name__ == '__main__':
    run_logged('ag_news', main)
