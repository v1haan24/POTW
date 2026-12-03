import argparse
import csv
import numpy as np
from .features import tokenize, build_vocab
from .model import FastText


def read_csv(path):
    with open(path, encoding='utf8', newline='') as f:
        return [(row['text'], row['label']) for row in csv.DictReader(f)]


def fit(data, epochs=5, lr=.25, dim=10, ngram=2, buckets=100000,
        loss='softmax', seed=0, min_count=1, verbose=True):
    labels = sorted({label for _, label in data})
    if len(labels) < 2:
        raise ValueError('Training needs at least two labels')
    label_ids = {label: i for i, label in enumerate(labels)}
    y = np.array([label_ids[label] for _, label in data])
    vocab = build_vocab([tokenize(text) for text, _ in data], min_count)
    model = FastText(vocab, labels, np.bincount(y), dim, ngram, buckets, loss, seed)
    docs = [model.encode(text) for text, _ in data]
    rng = np.random.default_rng(seed)
    step = 0
    for epoch in range(epochs):
        total_loss = 0.
        for i in rng.permutation(len(data)):
            rate = lr * (1 - step / (epochs * len(data)))
            total_loss += model.train_step(docs[i], y[i], rate)
            step += 1
        if verbose:
            print(f'Epoch {epoch+1}: loss = {total_loss/len(data):.4f}')
    return model


def accuracy(model, data):
    correct = 0
    for text, label in data:
        ids, _ = model.top_k(model.encode(text))
        correct += model.labels[ids[0]] == label
    return 100 * correct / len(data)


def tune(data, grid=(.05, .1, .25, .5), **settings):
    # Stratified validation split, before building any vocabulary.
    rng = np.random.default_rng(settings.get('seed', 0))
    train, val = [], []
    for label in sorted({label for _, label in data}):
        group = [row for row in data if row[1] == label]
        rng.shuffle(group)
        n = min(len(group)-1, max(1, len(group)//10))
        val.extend(group[:n])
        train.extend(group[n:])
    if not val:
        raise ValueError('Not enough examples for validation')
    scores = {}
    for lr in grid:
        model = fit(train, lr=lr, **settings, verbose=False)
        scores[lr] = accuracy(model, val)
        print(f'lr={lr}: validation accuracy {scores[lr]:.2f}%')
        del model
    return max(scores, key=scores.get)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csv')
    p.add_argument('--test')
    p.add_argument('--model', default='model.npz')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--lr', type=float, default=.25)
    p.add_argument('--dim', type=int, default=10)
    p.add_argument('--ngram', type=int, default=2)
    p.add_argument('--buckets', type=int, default=100000)
    p.add_argument('--loss', choices=['softmax', 'hs'], default='softmax')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--min-count', type=int, default=1)
    p.add_argument('--tune', action='store_true')
    args = p.parse_args()
    data = read_csv(args.csv)
    settings = dict(epochs=args.epochs, dim=args.dim, ngram=args.ngram,
                    buckets=args.buckets, loss=args.loss, seed=args.seed, min_count=args.min_count)
    lr = tune(data, **settings) if args.tune else args.lr
    model = fit(data, lr=lr, **settings)
    model.save(args.model)
    if args.test:
        print(f'Test accuracy: {accuracy(model, read_csv(args.test)):.2f}%')


if __name__ == '__main__':
    main()
