# 002: fastText

**Paper:** [Bag of Tricks for Efficient Text Classification](https://arxiv.org/abs/1607.01759) (2016), by Armand Joulin, Edouard Grave, Piotr Bojanowski and Tomas Mikolov.

A NumPy implementation of the paper: average word and n-gram embeddings, multiply by a small output matrix, and train both matrices using SGD and manual gradients.

<details>
<summary><b>Architecture & intuition</b></summary>

![Architecture](assets/fasttext.png)

</details>

## Run locally

Python 3.10+; run from this folder.

```sh
python -m pip install -r requirements.txt
python -m src.train experiments/demo.csv --epochs 10
python -m src.predict "great phone" --top-k 3
```

Use `--loss hs` for hierarchical softmax, `--ngram 1` for words only, and `--tune` to choose the learning rate on a training-only validation split. Custom CSVs need `text,label` headers. Use `--test path.csv` for a separate test set. `--model path.npz` selects the saved model for both training and prediction.

## Code

- `features.py`: vocabulary, tokenization and hashed word n-grams.
- `model.py`: matrices A and B, mean pooling, gradients and weight updates.
- `softmax.py`: flat softmax and cross-entropy.
- `hierarchical_softmax.py`: Huffman tree, binary loss and exact top-k search.
- `train.py`: SGD, learning rate decay and validation.
- `predict.py`: load a model and classify text.

## Experiments

```sh
python -m experiments.ag_news
python -m experiments.ablations
```

These download AG News into `data/`, print test accuracy and training time, and save the output to `results/`. Run `python -m experiments.plots` after the ablations to redraw the graphs. Use `--seeds 3` with `ag_news` to average over several seeds. The benchmark uses 10 million buckets for bigrams (roughly 400 MB for embeddings alone); use `--buckets 100000` for a lighter run. The ablations vary n-grams, dimension, loss and bucket count.

The current simplified implementation reaches **91.32% with unigrams and 92.47% with bigrams** on AG News. See [results](results.md), [ablations](ablation.md) and [paper notes](notes.md).

AG News is downloaded from the [AG News CSV mirror](https://github.com/srviest/char-cnn-text-classification-pytorch/tree/master/data/ag_news_csv), following the dataset used by Zhang, Zhao and LeCun in [Character-level Convolutional Networks for Text Classification](https://arxiv.org/abs/1509.01626). The loader uses the mirror’s master branch, which may change. Downloaded data is not included in the repository. The toy CSV is synthetic, not evidence of real-world generalization.

## Limitations

Independent educational implementation, not the official library. Single-threaded SGD, CRC32 hashing and a simple tokenizer differ from the original implementation. Exact tree search can visit many nodes in the worst case. The reported benchmark and ablations are from the current simplified code. Tree inference uses exact best-first search rather than the paper’s depth-first pruning. This reproduces the AG News experiment, not the entire paper. A smaller default bucket count saves memory but can reduce accuracy through collisions; the benchmark retains the larger settings. Prediction scores are not calibrated confidence.
