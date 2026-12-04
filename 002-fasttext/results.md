# Results

## AG News Benchmark

### Experimental setup

- Dataset: AG News
- Training samples: 120,000
- Test samples: 7,600
- Epochs: 5
- Implementation: Python + NumPy, from scratch
- CPU: AMD Ryzen AI 7 350
- RAM: 24 GB
- Dedicated GPU: None

### Learning rate tuning

| Learning rate | Unigrams | Bigrams |
|---|---:|---:|
| 0.05 | 91.65% | 91.70% |
| 0.10 | 91.61% | 92.28% |
| 0.25 | 91.72% | 92.53% |
| 0.50 | 91.73% | 92.42% |

Learning rates were selected based on validation accuracy.

### Final test results

| Model | Paper accuracy | Reproduced accuracy | Training time |
|---|---:|---:|---:|
| Unigrams | 91.50% | 91.32% | 45.8s |
| Bigrams | 92.50% | 92.47% | 56.5s |

These results were obtained with the current simplified implementation. Times measure end-to-end fitting (including vocabulary, initialization and feature encoding), excluding tuning and test evaluation.

Both models use dimension 10, seed 0, minimum count 1, float32 weights, flat softmax, online SGD and linear learning-rate decay. The bigram model uses 10 million CRC32 hash buckets; unigrams allocate none. Tuning uses a stratified 10% training-only validation split, then fits on the full training set.
<details>
<summary><b>Terminal Output — AG News Benchmark</b></summary>

![AG News benchmark](assets/ag-news.png)

</details>

### Training loss

| Epoch | Unigrams | Bigrams |
|---|---:|---:|
| 1 | 0.3717 | 0.4070 |
| 2 | 0.2487 | 0.1661 |
| 3 | 0.2092 | 0.0916 |
| 4 | 0.1792 | 0.0518 |
| 5 | 0.1532 | 0.0342 |

### Observations

- Adding word bigrams improved test accuracy by 1.15 percentage points.
- Bigram training took approximately 23% longer than unigram training.
- The best initial learning rates were 0.5 for unigrams and 0.25 for bigrams.
- The bigram implementation achieved an accuracy within 0.03 percentage points of the original paper.
- The results above are from the simplified version, not the earlier implementation.

### Limitations

This is an independent educational implementation using NumPy and single-threaded SGD. The original fastText implementation uses optimized C++ and asynchronous multicore training.

These results reproduce the AG News classification experiment, not the entire paper. Results are from a single benchmark run, rather than an average across multiple random seeds.

## Reproduce

```bash
python -m experiments.ag_news
```
