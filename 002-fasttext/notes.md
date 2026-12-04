# fastText paper

Paper: *Bag of Tricks for Efficient Text Classification* (Facebook AI Research, 2016)

**In one line:** You don't need a deep network for text classification. A simple model with a few tricks can achieve almost the same accuracy while being much faster.

## 1. Problem

Text classification = give some text, predict its label.

**Way 1: Simple linear model (BoW)**

- Fast.
- Problem 1: No shared learned embedding. "great" and "awesome" are learned separately.
- Problem 2: Rare labels may be harder to learn with fewer examples.
- Problem 3: Too many numbers. 297K words x 312K labels = 93 billion.

**Way 2: Deep learning (CNN, LSTM)**

- Can capture more complex patterns.
- Tradeoff: Often needs more computation. The deep models compared in the 2016 paper took longer to train.

---

## 2. Paper's idea

Take a simple model and make it **smaller and faster**. Call it **fastText**.

---

## 3. Architecture (5 steps)

```
Sentence -> Look up -> Average -> Multiply -> Softmax
```

1. **Sentence:** "movie not good"
2. **Look up:** Get each word's list of numbers from table **A**.
3. **Average:** Average all the lists into one list. No nonlinear hidden activation.
4. **Multiply:** Multiply with matrix **B** to get one score per label.
5. **Softmax:** Convert scores into percentages. The highest one is the answer.

**How did it become smaller?**

Instead of a giant table directly connecting words to labels, use a small list in between (size `h`, such as 10 or 50):

- Before: 297,141 x 312,116 = **93 billion** numbers
- Now (h = 50): 297,141 x 50 + 50 x 312,116 = **~30 million** numbers
- Around **3000x smaller**

This saves parameters when h is small relative to the vocabulary and label count. With 100,000 features and four labels, a direct linear classifier has 400,000 weights, while h = 10 uses 1,000,040 (excluding extra n-gram buckets).

The small representation is shared across all labels, allowing rare labels to benefit from what the model learns from other labels. The paper calls this a "rank constraint".

---

## 4. There were still problems, fixed using 3 tricks

### Trick 1: Hierarchical softmax (tree)

- **Problem:** Calculating scores for 312K labels is slow.
- **Fix:** Put labels at the leaves of a tree. Instead of checking every label, train along the target label’s path (roughly logarithmic for a balanced tree). During testing, skip branches that cannot beat the best candidates.
- **Tradeoff:** Rare labels generally have longer Huffman paths. Exact top-k search can visit many nodes in the worst case. This implementation uses a priority queue.

### Trick 2: N-grams

- **Problem:** Averaging loses word order ("not good" = "good not").
- **Fix:** Add word pairs like `not_good` as extra words.
- **Tradeoff:** Only nearby words are considered, and memory usage increases.

### Trick 3: Hashing trick

- **Problem:** There are too many possible word pairs to store in a table.
- **Fix:** A formula maps each pair into one of 10M buckets.
- **Tradeoff:** Two different pairs can end up in the same bucket (collision), causing some information to get mixed up.

### The architecture's own tradeoff

The model is only linear. It struggles to learn deep meaning or long-range relationships between words.

---

## 5. Worked example (made-up numbers)

Sentence: **"movie not good"**, true label: **NEGATIVE**

Words used: `movie`, `not`, `good`, and the pair `not_good` (4 total). The other bigram `movie_not` is deliberately omitted to keep the arithmetic short; the actual encoder includes both. Each word has a list of 2 numbers (h = 2). There are 2 labels.

### Step 1: Look up from table A

```
movie    = [ 0.2,  0.1]
not      = [-0.3,  0.4]
good     = [ 0.6, -0.1]
not_good = [-0.5,  0.9]
```

### Step 2: Average

```
first  : 0.2 - 0.3 + 0.6 - 0.5 = 0.0
second : 0.1 + 0.4 - 0.1 + 0.9 = 1.3
divide by 4  ->  sentence list = [0.0, 0.325]
```

### Step 3: Multiply with matrix B

```
B:  POS row = [ 1.2, -1.5]
    NEG row = [-0.4,  2.0]

POS score = 1.2 x 0 + (-1.5) x 0.325 = -0.488
NEG score = -0.4 x 0 + ( 2.0) x 0.325 =  0.650
```

### Step 4: Softmax

```
e^-0.488 = 0.614
e^0.650  = 1.916
total    = 2.530

POS = 0.614 / 2.530 = 24%
NEG = 1.916 / 2.530 = 76%   -> model says NEGATIVE (correct)

loss = -ln(0.757) = 0.278
```

### Step 5: Learning (fix the numbers)

```
gap from truth = [0.243, -0.243]
pushed back through B -> [0.389, -0.850]
average shares blame equally (divide by 4):
    each word list gets [0.097, -0.212]

new = old - 0.5 x change      (0.5 = learning rate)
not_good: [-0.5, 0.9] -> [-0.549, 1.006]
```

The rows of B are also updated in a similar way. This process is repeated over millions of sentences. In the paper, multiple CPU threads do this work at the same time.

### Tree example (4 labels A, B, C, D)

```
root : 70% left, 30% right
left : 90% A, 10% B
right: 60% C, 40% D

A = 0.7 x 0.9 = 0.63    B = 0.07
C = 0.3 x 0.6 = 0.18    D = 0.12
```

The best answer so far is A = 0.63. The entire right branch has a probability of only 0.3, which is less than 0.63. So we can skip C and D.

Only two internal nodes need to be evaluated in this example; exact search is not always this cheap.

---

## 6. Paper's results

- On 8 text classification datasets, accuracy is similar to or slightly better than char-CNN, but slightly lower than VDCNN.
- Training: the paper reports **1–10 seconds per epoch** for fastText on 20 CPU threads, versus much longer times for the evaluated CNNs on a GPU. This is a historical comparison, not a universal hardware benchmark.
- Tag prediction (312K labels): **More than 10x faster training**, around **600x faster testing** than Tagspace, with better accuracy.

Original paper: https://arxiv.org/pdf/1607.01759
