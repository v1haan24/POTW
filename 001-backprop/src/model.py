import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def init_weights(seed, inputs=6, hidden=2):
    rng = np.random.RandomState(seed)
    shapes = [(inputs, hidden), (1, hidden), (hidden, 1), (1, 1)]
    return [rng.uniform(-0.3, 0.3, shape) for shape in shapes]


def forward(params, x):
    w1, b1, w2, b2 = params
    h = sigmoid(x @ w1 + b1)
    return h, sigmoid(h @ w2 + b2)


def loss(params, x, y):
    return 0.5 * np.sum((forward(params, x)[1] - y) ** 2)


def gradients(params, x, y):
    h, out = forward(params, x)
    delta_out = (out - y) * out * (1 - out)
    delta_hidden = delta_out @ params[2].T * h * (1 - h)
    return [
        x.T @ delta_hidden,
        delta_hidden.sum(axis=0, keepdims=True),
        h.T @ delta_out,
        delta_out.sum(axis=0, keepdims=True),
    ]


def solved_count(params, x, y):
    out = forward(params, x)[1]
    return int((((out >= 0.8) & (y == 1)) | ((out <= 0.2) & (y == 0))).sum())
