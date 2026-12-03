import heapq
import numpy as np


class HuffmanTree:
    def __init__(self, counts):
        self.k = len(counts)
        self.children = {}
        heap = [(int(count), i) for i, count in enumerate(counts)]
        heapq.heapify(heap)
        # Join the two least frequent nodes until only the root remains.
        while len(heap) > 1:
            a, left = heapq.heappop(heap)
            b, right = heapq.heappop(heap)
            node = self.k + len(self.children)
            self.children[node] = (left, right)
            heapq.heappush(heap, (a + b, node))
        self.root = heap[0][1]
        self.paths = {}
        stack = [(self.root, [], [])]
        while stack:
            node, rows, codes = stack.pop()
            if node < self.k:
                self.paths[node] = (np.array(rows, dtype=int), np.array(codes, dtype=np.float32))
            else:
                left, right = self.children[node]
                stack.append((left, rows + [node-self.k], codes + [0]))
                stack.append((right, rows + [node-self.k], codes + [1]))

    def top_k(self, B, hidden, k):
        # Expand the most probable branch first, using negative log probabilities.
        heap = [(0., self.root)]
        labels, probs = [], []
        while heap and len(labels) < k:
            cost, node = heapq.heappop(heap)
            if node < self.k:
                labels.append(node)
                probs.append(np.exp(-cost))
            else:
                score = B[node-self.k] @ hidden
                left, right = self.children[node]
                heapq.heappush(heap, (cost + np.logaddexp(0, score), left))
                heapq.heappush(heap, (cost + np.logaddexp(0, -score), right))
        return np.array(labels), np.array(probs)


def loss_and_grad(scores, codes):
    # Binary cross-entropy at each node of the correct label's path.
    loss = np.logaddexp(0, (1 - 2*codes) * scores).sum()
    probs = (1 + np.tanh(scores / 2)) / 2
    return loss, probs - codes
