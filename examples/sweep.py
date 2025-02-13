from multiprocessing import Pool

import torch
from torch import nn

from mnist import evaluate, load_mnist, make_model, prepare

BATCH_SIZES = [8, 16, 32, 64, 128, 256, 512]
LRS = [0.025, 0.05, 0.1, 0.2, 0.4]
SEEDS = 3
TARGET_LOSS = 0.2
MAX_STEPS = 3000
WORKERS = 4


def steps_to_target(batch_size, lr, seed):
    """Steps to reach the target loss, inf if never reached."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y = load_mnist()
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    step = 0
    while step < MAX_STEPS:
        # check often at first, then about every 5% of the run
        for _ in range(max(1, step // 20)):
            idx = torch.randint(len(x), (batch_size,))
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(prepare(x[idx])), y[idx]).backward()
            optimizer.step()
            step += 1
        if evaluate(model, x, y) < TARGET_LOSS:
            return step
    return float("inf")


def fit(batch_sizes, steps):
    """Fit steps = a + b / batch_size (relative least squares)."""
    b, s = torch.tensor(batch_sizes).double(), torch.tensor(steps).double()
    A = torch.stack([1 / s, 1 / (b * s)], dim=1)
    return torch.linalg.lstsq(A, torch.ones(len(s), 1).double()).solution.flatten().tolist()


def main():
    load_mnist()  # download once, before the workers start
    jobs = [(b, lr, seed) for b in BATCH_SIZES for lr in LRS for seed in range(SEEDS)]
    with Pool(WORKERS) as pool:
        results = pool.starmap(steps_to_target, jobs, chunksize=1)

    # average over seeds, then keep the best learning rate
    steps = torch.tensor(results).view(len(BATCH_SIZES), len(LRS), SEEDS).double().mean(2)
    best, best_lr = steps.min(1)
    for b, s, i in zip(BATCH_SIZES, best.tolist(), best_lr.tolist()):
        print(f"batch {b:4d}  lr {LRS[i]:<5}  steps {s:4.0f}  examples {s * b:6.0f}")

    min_steps, min_examples = fit(BATCH_SIZES, best.tolist())
    print(f"critical batch size: {min_examples / min_steps:.0f}")


if __name__ == "__main__":
    main()
