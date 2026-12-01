# Backpropagation notes

## The problem

A network with inputs wired straight to the output can't detect mirror symmetry. No single bit tells you anything: what matters is whether pairs of bits match. So the network needs hidden units, and before this paper the awkward part was deciding how to train them, because nobody tells a hidden unit what its output should be.

## The idea

Use the chain rule. The error is known at the output, so pass it backwards and work out how much each weight contributed.

## Forward pass

```
h = sigmoid(x W1 + b1)
o = sigmoid(h W2 + b2)
E = 1/2 * sum (o - y)^2
```

## Backward pass

The slope of the sigmoid is `s(z) * (1 - s(z))`, which is cheap because the forward pass already has `s(z)`.

```
delta_o = (o - y) * o * (1 - o)
delta_h = (delta_o W2^T) * h * (1 - h)

dE/dW2 = h^T delta_o
dE/dW1 = x^T delta_h
```

Biases get the same deltas, summed over the patterns.

## Weight update

Gradients are summed over all 64 patterns, then the weights move once. That is one sweep.

```
dw(t) = -lr * dE/dw + momentum * dw(t-1)
```

The paper uses lr = 0.1, momentum = 0.9, initial weights between -0.3 and 0.3, and 1425 sweeps.

## Why 2 hidden units are enough

In a working solution, mirrored positions get equal and opposite weights:

```
[ a,  b,  c, -c, -b, -a ]
```

For a symmetric input everything cancels. The hidden units then only see their negative bias, both stay off, and the output turns on.

For any other input the sum is not zero, one of the two units turns on (the second one has the signs flipped) and it pushes the output down.

This only works if a mismatch can never cancel another mismatch. So the 8 possible patterns on one half must all give different sums. Weights in the ratio 1 : 2 : 4 do that, like binary digits.

It isn't the only choice. My seed 0 run learned roughly 1 : 1.5 : 2, which gives the sums 0, 1, 1.5, 2, 2.5, 3, 3.5 and 4.5. All different, so it works too.

## Checking the gradients

A wrong gradient can still reduce the loss, so a falling curve proves little. `experiments/gradcheck.py` nudges each weight up and down and compares the change in loss with my formula. The largest difference is below 1e-10.
