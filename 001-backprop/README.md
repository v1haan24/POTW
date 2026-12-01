# 001: Backpropagation

**Paper:** [Learning representations by back-propagating errors](https://www.iro.umontreal.ca/~vincentp/ift3395/lectures/backprop_old.pdf) (1986), by David Rumelhart, Geoffrey Hinton and Ronald Williams.

I rebuilt the mirror symmetry experiment from the paper in NumPy. The network sees 6 bits and has to say whether they read the same from both ends. It has 6 inputs, 2 hidden units and 1 output, and all the gradients are written by hand.

## What surprised me

- My first run solved all 64 patterns, so I thought I was done. Then I tried 50 seeds with the same settings and only 19 solved it. Seed 0 was just a good one.
- Almost every stuck network (30 of 31) does the same thing: it says "not symmetric" to everything. That still scores 56/64, which looks decent until you notice it has learned nothing useful.
- Adding hidden units made it worse, not better, with the same learning rate and momentum.
- In the runs that work, the weights usually land very close to the 1 : 2 : 4 ratio described in the paper. My seed 0 run doesn't, and still solves the task.

![Loss across 50 seeds](assets/loss-across-seeds.png)

## Run it

Python 3.10+, from this folder.

```sh
python -m pip install -r requirements.txt
python -m src.train
python -m src.train --seed 3 --lr 0.04
```

The other flags are `--momentum`, `--epochs` and `--hidden`.

## Code

- `src/data.py`: all 64 patterns and their labels.
- `src/model.py`: forward pass, loss and gradients.
- `src/train.py`: full batch gradient descent with momentum.
- `experiments/gradcheck.py`: compares my gradients with numerical ones.
- `experiments/ablations.py`: the multi-seed experiments.
- `experiments/plots.py`: the graphs.

## Experiments

```sh
python -m experiments.gradcheck
python -m experiments.ablations
python -m experiments.plots
```

Logs go to `results/` and graphs to `assets/`. The ablations take a few minutes on a laptop.

More in [notes](notes.md), [results](results.md) and [ablations](ablation.md).

## Limitations

This covers one experiment from the paper, not the family tree task. The dataset is all 64 inputs, so there is no test set and nothing here says anything about generalisation. Initial weights come from my own random seeds, so I can't match the authors' exact run.
