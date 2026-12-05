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
| Unigrams | 91.50% | 91.32% | 44.0s |
| Bigrams | 92.50% | 92.47% | 47.5s |

These results were obtained with the current simplified implementation. Times measure end-to-end fitting (including vocabulary, initialization and feature encoding), excluding tuning and test evaluation.

Both models use dimension 10, seed 0, minimum count 1, float32 weights, flat softmax, online SGD and linear learning-rate decay. The bigram model uses 10 million CRC32 hash buckets; unigrams allocate none. Tuning uses a stratified 10% training-only validation split, then fits on the full training set.
Full output of the latest run: [results/ag_news.log](results/ag_news.log).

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
- Bigram training took approximately 8% longer than unigram training in the latest run (23% in an earlier one), so timing varies between runs.
- The best initial learning rates were 0.5 for unigrams and 0.25 for bigrams.
- The bigram implementation achieved an accuracy within 0.03 percentage points of the original paper.
- The results above are from the simplified version, not the earlier implementation.

### Limitations

This is an independent educational implementation using NumPy and single-threaded SGD. The original fastText implementation uses optimized C++ and asynchronous multicore training.

These results reproduce the AG News classification experiment, not the entire paper. Results are from a single benchmark run, rather than an average across multiple random seeds.

## Graphs

Ablation runs (2M buckets, fixed learning rate 0.25). See [ablations](ablation.md).

![Ablation accuracy](assets/ablation-accuracy.png)

![Training loss](assets/training-loss.png)

### Tuning and paper comparison

Generated from `results/ag_news.log` with `python -m experiments.more_plots`.

![Learning rate tuning](assets/lr-tuning.png)

![Paper comparison](assets/paper-comparison.png)

## Reproduce

```bash
python -m experiments.ag_news
```
