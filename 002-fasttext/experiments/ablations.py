from time import perf_counter
from experiments.ag_news import load_data
from src.train import fit, accuracy
from experiments.log import run_logged


def main():
    train, test = load_data('train'), load_data('test')
    base = dict(dim=10, ngram=2, buckets=2000000, loss='softmax')
    for change in [{}, {'ngram': 1}, {'ngram': 3}, {'dim': 50},
                   {'loss': 'hs'}, {'buckets': 100000}]:
        settings = {**base, **change}
        start = perf_counter()
        model = fit(train, **settings)
        elapsed = perf_counter() - start
        print(settings, f'accuracy={accuracy(model, test):.2f}% | train={elapsed:.1f}s')
        del model


if __name__ == '__main__':
    run_logged('ablations', main)
