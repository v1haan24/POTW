## Ablation Experiments

Each experiment changes one setting from the baseline. Removing bigrams is a component ablation; the dimension and bucket comparisons are sensitivity experiments.

### Setup

AG News: 120,000 training and 7,600 test examples. All runs use 5 epochs, initial learning rate 0.25 with linear decay, seed 0, minimum count 1, online SGD, float32 weights and CRC32 hashing. One run per configuration.

Baseline: dimension 10, bigrams, 2 million buckets and flat softmax. The main benchmark uses 10 million buckets instead. Times include vocabulary construction, initialization and feature encoding, but exclude test evaluation.

| Experiment | Dimension | N-grams | Buckets | Loss function | Accuracy | Training time |
|---|---:|---:|---:|---|---:|---:|
| Baseline | 10 | 2 | 2M | Softmax | 92.50% | 51.9s |
| Unigrams | 10 | 1 | None | Softmax | 91.38% | 42.9s |
| Trigrams | 10 | 3 | 2M | Softmax | 92.47% | 70.7s |
| Larger embeddings | 50 | 2 | 2M | Softmax | 92.59% | 83.3s |
| Hierarchical softmax | 10 | 2 | 2M | Hierarchical | 92.13% | 50.0s |
| Smaller hash table | 10 | 2 | 100K | Softmax | 91.97% | 45.3s |

Full output of the latest run: [results/ablations.log](results/ablations.log).

The unigram run receives the same bucket setting but allocates no hash rows.

### Training Loss

| Epoch | Baseline | Unigrams | Trigrams | Dim 50 | Hierarchical | Small buckets |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.4070 | 0.3904 | 0.4497 | 0.4158 | 0.4460 | 0.4091 |
| 2 | 0.1664 | 0.2478 | 0.1398 | 0.1665 | 0.1863 | 0.1717 |
| 3 | 0.0919 | 0.2090 | 0.0594 | 0.0915 | 0.1100 | 0.0996 |
| 4 | 0.0520 | 0.1804 | 0.0313 | 0.0517 | 0.0692 | 0.0594 |
| 5 | 0.0344 | 0.1572 | 0.0214 | 0.0341 | 0.0499 | 0.0399 |

### Observations

- Bigrams improved accuracy by 1.12 percentage points compared with unigrams, supporting the paper's use of word n-grams.
- Trigrams reduced training loss but did not improve test accuracy.
- Increasing the embedding dimension from 10 to 50 provided only a small accuracy improvement despite considerably longer training.
- Hierarchical softmax was slightly less accurate than flat softmax. Its training time was higher in an earlier run and slightly lower in the latest one, so these runs do not show a speed difference. AG News has only four classes; large label spaces would need a separate scaling experiment.
- Reducing the hash table from 2 million to 100,000 buckets reduced accuracy by 0.53 percentage points, potentially due to increased hash collisions.
- The baseline bigram model matched the paper's reported AG News accuracy of 92.50%.

These results are from the current simplified implementation, with single experimental runs. Training times changed noticeably between runs, so small timing differences should not be interpreted. Small accuracy differences may not be statistically significant.

### Reproduce

```bash
python -m experiments.ablations
```

## Graphs

Generated from `results/ablations.log` with `python -m experiments.plots`.

![Ablation accuracy](assets/ablation-accuracy.png)

![Training loss](assets/training-loss.png)
