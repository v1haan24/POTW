import numpy as np

BITS = 6


def mirror_data(bits=BITS):
    x = np.array([[int(c) for c in format(i, f'0{bits}b')] for i in range(2 ** bits)], dtype=float)
    y = (x == x[:, ::-1]).all(axis=1, keepdims=True).astype(float)
    return x, y
