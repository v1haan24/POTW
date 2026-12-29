# fastText, the way I understood it

I read [Bag of Tricks for Efficient Text Classification](https://arxiv.org/abs/1607.01759), then built it in NumPy. This is me explaining it like I would to a friend.

## So what's the job?

Text goes in, a label comes out. A review goes in, you get *positive* or *negative*. That's text classification.

## Why not use what we already had?

You had two choices.

**Way 1: a simple linear model.** Count words, each word votes for a label, add the votes. It's fast. But "great" and "awesome" have nothing to do with each other for this model. It learns them separately.

**Way 2: deep learning.** CNNs, LSTMs and so on. They can pick up harder patterns, but they're slow and you'd like a GPU.

fastText basically says: keep Way 1, just make it smarter.

## What happens inside

Say the input is `movie not good`.

```mermaid
flowchart LR
    S[movie not good] --> L[Look up in A] --> V[Average] --> M[Multiply by B] --> P[Softmax]
```

1. Every word (and word pair) has a small list of numbers in table **A**.
2. Average those lists. Now the whole sentence is one list.
3. Multiply by table **B**. You get one score per label.
4. Softmax turns scores into probabilities.

That's the whole model. No nonlinear hidden layer. When it's wrong, it nudges the numbers in A and B a little and tries the next example.

## The tricks

**Small middle layer.** A direct words × labels table gets huge: 297K words × 312K tags is about 93 billion numbers. Going through a list of size 50 brings it to about 30 million.

**Word pairs.** Averaging forgets order. Adding `not_good` as its own feature helps the model see that it isn't the same as `good`.

**Hashing.** There are too many pairs to keep a list of, so a hash function drops each one into a bucket. Sometimes two pairs share a bucket. We live with that.

**Hierarchical softmax.** With lakhs of labels, scoring every one is slow. So put them in a tree and answer left or right till you reach one.

## Did mine work?

| AG News | Paper | Mine |
|---|---:|---:|
| Single words | 91.50% | 91.32% |
| With bigrams | 92.50% | 92.47% |

Yes, and it trains in under a minute on my laptop.

![Paper vs mine](assets/paper-comparison.png)

## Then I started breaking it

I changed one thing at a time, 3 seeds each.

![Ablations](assets/ablation-accuracy.png)

- Bigrams matter. About 1 point better than single words.
- A small hash table costs about 0.4 points.
- Hierarchical softmax didn't help. I only have 4 labels, so there's nothing to speed up.
- Trigrams and bigger vectors barely changed anything.

One thing that got me: seed 0 gave exactly 92.50%, same as the paper. I was happy, then the 3-seed average came out as 92.39%. So some of that was luck.

## Where to look in the code

- [features.py](src/features.py): splits text and hashes the pairs
- [model.py](src/model.py): tables A and B, average, update
- [softmax.py](src/softmax.py): probabilities and loss
- [hierarchical_softmax.py](src/hierarchical_softmax.py): the tree
- [train.py](src/train.py): the training loop and learning rate tuning

## And then I made a game

[**ALMOST**](https://v1haan24.github.io/Almost/): guess the secret word, and every guess gets a rank by how close it is in meaning.

It doesn't use my classifier. It uses fastText's [pretrained word vectors](https://fasttext.cc/docs/en/english-vectors), shrunk so they run in your browser.

If the secret is `ocean`, then `sea` is #1, `beach` is #27 and `guitar` is #2,813. And for `hot`, the closest word is `cold`, because people use them in the same kind of sentences.

[Code for the game](https://github.com/v1haan24/Almost)

## What it can't do

It's still a simple model. Sarcasm or a long twisty sentence can fool it. Also, this is my learning version, not a replacement for the real library.

More detail: [notes](notes.md) · [results](results.md) · [ablations](ablation.md)
