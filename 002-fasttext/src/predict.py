import argparse
from .model import FastText


def main():
    p = argparse.ArgumentParser()
    p.add_argument('text')
    p.add_argument('--model', default='model.npz')
    p.add_argument('--top-k', type=int, default=1)
    args = p.parse_args()
    model = FastText.load(args.model)
    ids = model.encode(args.text)
    if not len(ids):
        print('No usable features in the input.')
        return
    labels, probs = model.top_k(ids, args.top_k)
    for label, prob in zip(labels, probs):
        print(f'{model.labels[label]}: {prob:.4f}')


if __name__ == '__main__':
    main()
