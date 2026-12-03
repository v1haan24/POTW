import numpy as np


def softmax(scores):
    exp = np.exp(scores - scores.max())
    return exp / exp.sum()


def loss_and_grad(scores, label):
    shifted = scores - scores.max()
    loss = np.log(np.exp(shifted).sum()) - shifted[label]
    grad = softmax(scores)
    grad[label] -= 1
    return loss, grad
