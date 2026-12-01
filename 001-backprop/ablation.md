# Experiments

Each setting is run on 50 seeds. The number is how many solve all 64 patterns. Full output: [results/ablations.log](results/ablations.log).

## Learning rate and momentum

![Learning rate and momentum](assets/lr-momentum.png)

- With momentum 0.9, lr 0.04 solved 49 of 50. The paper's 0.1 solved 19.
- With momentum 0.9 and lr 0.2 or higher, nothing solved it.
- Without momentum, nothing solved it up to lr 0.2. At lr 0.4, 32 seeds did.
- With momentum 0.5 and lr 0.4, all 50 did.

So momentum is not strictly needed. It helps at small learning rates, and the best learning rate depends heavily on how much momentum there is.

## Training length and hidden units

![Epochs and hidden units](assets/epochs-and-width.png)

- Training longer rescues a lot of runs: 46 of 50 by 20,000 sweeps. Many "stuck" networks are just sitting on a long plateau.
- One hidden unit never works.
- More than 2 hidden units did worse here. My guess is that summed gradients make the steps too large for bigger networks, but I haven't tested that with a tuned learning rate for each size.
