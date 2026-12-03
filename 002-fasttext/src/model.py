import json
import numpy as np
from .features import tokenize, features
from . import softmax, hierarchical_softmax as hs


class FastText:
    def __init__(self, vocab, labels, counts, dim=10, ngram=2,
                 buckets=100000, loss='softmax', seed=0, weights=None):
        self.vocab, self.labels = vocab, labels
        self.counts = list(map(int, counts))
        self.ngram, self.buckets, self.loss = ngram, buckets, loss
        self.tree = hs.HuffmanTree(counts) if loss == 'hs' else None
        if weights is not None:
            self.A, self.B = weights
        else:
            rows = len(vocab) + (buckets if ngram > 1 else 0)
            self.A = np.random.default_rng(seed).random((rows, dim), dtype=np.float32)
            self.A *= 2 / dim
            self.A -= 1 / dim
            self.B = np.zeros((len(labels) - int(self.tree is not None), dim), dtype=np.float32)

    def encode(self, text):
        return features(tokenize(text), self.vocab, self.ngram, self.buckets)

    def hidden(self, ids):
        if len(ids) == 0:
            return np.zeros(self.A.shape[1], dtype=self.A.dtype)
        return self.A[ids].mean(axis=0)

    def train_step(self, ids, label, lr):
        if len(ids) == 0:
            return 0.
        hidden = self.hidden(ids)
        if self.tree is None:
            scores = self.B @ hidden
            loss, grad = softmax.loss_and_grad(scores, label)
            grad_hidden = self.B.T @ grad
            self.B -= lr * np.outer(grad, hidden)
        else:
            rows, codes = self.tree.paths[label]
            scores = self.B[rows] @ hidden
            loss, grad = hs.loss_and_grad(scores, codes)
            grad_hidden = self.B[rows].T @ grad
            self.B[rows] -= lr * np.outer(grad, hidden)
        # add.at accumulates gradients even when a feature occurs several times.
        np.add.at(self.A, ids, -lr * grad_hidden / len(ids))
        return float(loss)

    def top_k(self, ids, k=1):
        hidden = self.hidden(ids)
        if self.tree is not None:
            return self.tree.top_k(self.B, hidden, k)
        probs = softmax.softmax(self.B @ hidden)
        best = np.argsort(-probs)[:k]
        return best, probs[best]

    def save(self, path):
        meta = dict(vocab=self.vocab, labels=self.labels, counts=self.counts,
                    dim=self.A.shape[1], ngram=self.ngram, buckets=self.buckets, loss=self.loss)
        np.savez(path, A=self.A, B=self.B, meta=json.dumps(meta))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['meta']))
            return cls(**meta, weights=(data['A'], data['B']))
