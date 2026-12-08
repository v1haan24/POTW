# 002: fastText

**Paper:** [Bag of Tricks for Efficient Text Classification](https://arxiv.org/abs/1607.01759) (2016), by Armand Joulin, Edouard Grave, Piotr Bojanowski and Tomas Mikolov.

The paper's model in NumPy: average the word and n-gram embeddings, multiply by a small output matrix, and train both with SGD and hand written gradients.

On AG News it gets **91.32% with unigrams and 92.47% with bigrams**. The paper reports 91.5% and 92.5%.

## What surprised me

- A model with no hidden nonlinearity gets past 92% on news classification, training on a laptop CPU in under a minute.
- When I ran the ablations on 3 seeds, most of the gaps I had been reading into were about the size of the noise. Bigrams are the one change that clearly matters.
- Hierarchical softmax is meant to be the fast option, but with only 4 classes there is nothing to speed up.

<details>
<summary><b>Architecture and intuition</b></summary>

![Architecture](assets/fasttext.png)

</details>

## Run it

Python 3.10+, from this folder.

```sh
python -m pip install -r requirements.txt
python -m src.train experiments/demo.csv --epochs 10
python -m src.predict "great phone" --top-k 3
```

`--loss hs` switches to hierarchical softmax, `--ngram 1` uses words only, and `--tune` picks the learning rate on a validation split taken from the training data. Your own CSV needs `text,label` headers. `--test path.csv` evaluates on a separate file, and `--model path.npz` chooses where the model is saved or loaded.

## Code

- `src/features.py`: vocabulary, tokenizer and hashed n-grams.
- `src/model.py`: matrices A and B, mean pooling and updates.
- `src/softmax.py`: softmax and cross entropy.
- `src/hierarchical_softmax.py`: Huffman tree, its loss and top-k search.
- `src/train.py`: SGD, learning rate decay and validation.
- `src/predict.py`: load a model and classify text.

## Experiments

```sh
python -m experiments.ag_news
python -m experiments.ablations
python -m experiments.plots
python -m experiments.more_plots
```

The first two download AG News into `data/` from [this mirror](https://github.com/srviest/char-cnn-text-classification-pytorch/tree/master/data/ag_news_csv) and write logs to `results/`. The bigram benchmark uses 10 million hash buckets, about 400 MB of embeddings, so use `--buckets 100000` if you want something lighter.

More in [notes](notes.md), [results](results.md) and [ablations](ablation.md). There is also [ALMOST](almost.md), a word game I built after reading about fastText.

## Limitations

This is for learning, not a replacement for the official library. It runs single threaded, uses CRC32 hashing and a simple tokenizer, and searches the tree best first where the paper prunes depth first. It reproduces the AG News experiment only. The output probabilities are not calibrated.
