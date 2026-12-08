# Results

## Setup

AG News with 120,000 training and 7,600 test examples, 5 epochs, dimension 10, flat softmax, online SGD with linear learning rate decay, seed 0. The bigram model uses 10 million hash buckets. Run on a laptop with an AMD Ryzen AI 7 350 and 24 GB RAM, no dedicated GPU.

## Learning rate

Picked on a validation split of 10% of the training data, with the same share from each class. The model is then trained on the full training set.

| Learning rate | Unigrams | Bigrams |
|---|---:|---:|
| 0.05 | 91.65% | 91.70% |
| 0.10 | 91.61% | 92.28% |
| 0.25 | 91.72% | 92.53% |
| 0.50 | 91.73% | 92.42% |

Unigrams picked 0.5 and bigrams 0.25. For unigrams all four are so close that the choice hardly matters.

![Learning rate tuning](assets/lr-tuning.png)

## Test accuracy

| Model | Paper | Mine | Training time |
|---|---:|---:|---:|
| Unigrams | 91.50% | 91.32% | 44.0s |
| Bigrams | 92.50% | 92.47% | 47.5s |

Time covers building the vocabulary, encoding and training, not tuning or testing. It moves a fair bit between runs.

![Paper comparison](assets/paper-comparison.png)

This is one seed. The [ablations](ablation.md) show how much seeds move the number.

Full output: [results/ag_news.log](results/ag_news.log).
