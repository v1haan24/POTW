# Results

## One run with the paper's settings

lr 0.1, momentum 0.9, 1425 sweeps, seed 0.

| Epoch | Total squared error |
|---:|---:|
| 1 | 5.23069 |
| 100 | 3.54337 |
| 300 | 2.53668 |
| 500 | 0.10580 |
| 1000 | 0.01295 |
| 1425 | 0.00681 |

After the last update the error is 0.00680 and all 64 patterns are correct. A pattern counts as correct if the output is at least 0.8 when symmetric, or at most 0.2 when not.

Full output, including the weights: [results/train.log](results/train.log).

## Across 50 seeds

19 of 50 seeds solve the task with these settings.

![Loss across seeds](assets/loss-across-seeds.png)

## Weights

Both runs below have mirrored weights. Seed 0 is on the left. On the right is the solved run closest to 1 : 2 : 4.

![Weights](assets/weights.png)

All 19 solved runs have mirrored weights, and their median ratio is 1 : 1.99 : 3.97.
