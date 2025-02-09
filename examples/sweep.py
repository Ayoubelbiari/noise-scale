"""Measure the critical batch size on MNIST the expensive way.

For each batch size, count the steps needed to reach a target training loss
with the best learning rate of a small grid. The paper predicts

    steps = min_steps + min_examples / batch_size

and defines the critical batch size as min_examples / min_steps.
"""

import argparse
from multiprocessing import get_context
from statistics import mean

import torch
from torch import nn

from common import evaluate, load_mnist, make_model, prepare


def steps_to_target(job):
    """Steps to reach the target loss, or None if it takes more than max_steps."""
    batch_size, lr, seed, target, max_steps = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y = load_mnist()
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    step = 0
    while step < max_steps:
        # check often at first, then about every 5% of the run
        for _ in range(max(1, step // 20)):
            idx = torch.randint(len(x), (batch_size,))
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(prepare(x[idx])), y[idx]).backward()
            optimizer.step()
            step += 1
        if evaluate(model, x, y) < target:
            return step
    return None


def fit(batch_sizes, steps):
    """Least squares on the relative error of steps = a + b / batch_size."""
    s = torch.tensor(steps, dtype=torch.double)
    inv = 1 / torch.tensor(batch_sizes, dtype=torch.double)
    A = torch.stack([1 / s, inv / s], dim=1)
    return torch.linalg.lstsq(A, torch.ones(len(s), 1).double()).solution.flatten().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch-sizes", type=int, nargs="+",
                        default=[8, 16, 32, 64, 128, 256, 512])
    parser.add_argument("--lrs", type=float, nargs="+",
                        default=[0.025, 0.05, 0.1, 0.2, 0.4])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--target", type=float, default=0.2)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    load_mnist()  # download once, before the workers start
    jobs = [(b, lr, seed, args.target, args.max_steps)
            for b in args.batch_sizes for lr in args.lrs for seed in range(args.seeds)]
    with get_context("spawn").Pool(args.workers) as pool:
        results = dict(zip(jobs, pool.map(steps_to_target, jobs, chunksize=1)))

    print(f"{'batch':>6} {'best lr':>8} {'steps':>7} {'examples':>9}")
    batch_sizes, steps = [], []
    for b in args.batch_sizes:
        candidates = []
        for lr in args.lrs:
            runs = [results[b, lr, seed, args.target, args.max_steps]
                    for seed in range(args.seeds)]
            if None not in runs:
                candidates.append((mean(runs), lr))
        if not candidates:
            print(f"{b:6d}  target not reached")
            continue
        best, lr = min(candidates)
        batch_sizes.append(b)
        steps.append(best)
        print(f"{b:6d} {lr:8g} {best:7.0f} {best * b:9.0f}")

    if len(steps) < 2:
        raise SystemExit("not enough batch sizes reached the target to fit the curve")
    min_steps, min_examples = fit(batch_sizes, steps)
    print(f"\nmin steps {min_steps:.0f}, min examples {min_examples:.0f}")
    print(f"critical batch size: {min_examples / min_steps:.0f}")


if __name__ == "__main__":
    main()
