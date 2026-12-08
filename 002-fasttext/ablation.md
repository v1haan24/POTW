# Ablations

Each row changes one thing from the baseline: dimension 10, bigrams, 2 million buckets, flat softmax. All runs use AG News (120,000 train, 7,600 test), 5 epochs and a learning rate of 0.25 with linear decay. Accuracy is the mean and standard deviation over seeds 0, 1 and 2.

| Experiment | Dimension | N-grams | Buckets | Loss | Accuracy |
|---|---:|---:|---:|---|---:|
| Baseline | 10 | 2 | 2M | Softmax | 92.39 ± 0.09% |
| Unigrams | 10 | 1 | None | Softmax | 91.41 ± 0.09% |
| Trigrams | 10 | 3 | 2M | Softmax | 92.46 ± 0.02% |
| Larger embeddings | 50 | 2 | 2M | Softmax | 92.49 ± 0.09% |
| Hierarchical softmax | 10 | 2 | 2M | Hierarchical | 92.16 ± 0.07% |
| Smaller hash table | 10 | 2 | 100K | Softmax | 91.95 ± 0.06% |

![Ablation accuracy](assets/ablation-accuracy.png)

## What I take from this

- Bigrams add about 1 point over unigrams. This is the clearest effect.
- A small hash table costs about 0.4 points, probably from collisions.
- Hierarchical softmax is about 0.2 points lower.
- Trigrams and dimension 50 are within noise of the baseline.
- Seed 0 alone gives the baseline 92.50%, which matches the paper exactly. The 3 seed mean is 92.39%, so that exact match was partly luck.

Three seeds is still a small sample, so I wouldn't lean on differences of 0.1.

## Training loss (seed 0)

| Epoch | Baseline | Unigrams | Trigrams | Dim 50 | Hierarchical | Small buckets |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.4070 | 0.3904 | 0.4497 | 0.4158 | 0.4460 | 0.4091 |
| 2 | 0.1664 | 0.2478 | 0.1398 | 0.1665 | 0.1863 | 0.1717 |
| 3 | 0.0919 | 0.2090 | 0.0594 | 0.0915 | 0.1100 | 0.0996 |
| 4 | 0.0520 | 0.1804 | 0.0313 | 0.0517 | 0.0692 | 0.0594 |
| 5 | 0.0344 | 0.1572 | 0.0214 | 0.0341 | 0.0499 | 0.0399 |

![Training loss](assets/training-loss.png)

Trigrams reach the lowest training loss without doing better on the test set.

Full output: [results/ablations.log](results/ablations.log). To run it again:

```sh
python -m experiments.ablations --seeds 3
```
