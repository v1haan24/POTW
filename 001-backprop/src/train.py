import argparse

import numpy as np

from .data import mirror_data
from .model import gradients, init_weights, loss, solved_count


def fit(x, y, seed=0, lr=0.1, momentum=0.9, epochs=1425, hidden=2):
    params = init_weights(seed, x.shape[1], hidden)
    velocity = [np.zeros_like(p) for p in params]
    history = []
    for _ in range(epochs):
        history.append(loss(params, x, y))
        grads = gradients(params, x, y)
        velocity = [momentum * v - lr * g for v, g in zip(velocity, grads)]
        params = [p + v for p, v in zip(params, velocity)]
    history.append(loss(params, x, y))
    return params, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--epochs', type=int, default=1425)
    parser.add_argument('--hidden', type=int, default=2)
    args = parser.parse_args()
    x, y = mirror_data()
    params, history = fit(x, y, **vars(args))
    for epoch in [1, *range(100, args.epochs, 100), args.epochs]:
        print(f'epoch {epoch:5d} | error {history[epoch - 1]:.5f}')
    print(f'final error {history[-1]:.5f} | correct {solved_count(params, x, y)}/{len(x)}')
    for name, value in zip(('input to hidden', 'hidden bias', 'hidden to output', 'output bias'), params):
        print(f'\n{name}\n{np.round(value, 2)}')


if __name__ == '__main__':
    main()
