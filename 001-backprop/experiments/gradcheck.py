import numpy as np

from src.data import mirror_data
from src.model import gradients, init_weights, loss
from experiments.log import run_logged


def main(step=1e-5):
    x, y = mirror_data()
    params = init_weights(0)
    analytic = gradients(params, x, y)
    for name, param, grad in zip(('w1', 'b1', 'w2', 'b2'), params, analytic):
        numeric = np.zeros_like(param)
        for i in np.ndindex(param.shape):
            old = param[i]
            param[i] = old + step
            high = loss(params, x, y)
            param[i] = old - step
            low = loss(params, x, y)
            param[i] = old
            numeric[i] = (high - low) / (2 * step)
        print(f'{name}: largest difference {np.abs(numeric - grad).max():.2e}')


if __name__ == '__main__':
    run_logged('gradcheck', main)
