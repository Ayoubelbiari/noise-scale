"""Train a small CNN on MNIST and print the noise scale along the way."""

import argparse

import torch
from torch import nn

from common import evaluate, load_mnist, make_model, prepare
from noise_scale import NoiseScale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--decay", type=float, default=0.98)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    x, y = load_mnist()
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    noise_scale = NoiseScale(args.decay)

    print(f"{'step':>5} {'loss':>8} {'noise scale':>12}")
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(x), (args.batch_size,))
        optimizer.zero_grad()
        noise_scale.backward(
            model, nn.functional.cross_entropy, prepare(x[idx]), y[idx], args.chunks
        )
        optimizer.step()
        if step % 50 == 0:
            print(f"{step:5d} {evaluate(model, x, y):8.4f} {noise_scale.value:12.0f}")


if __name__ == "__main__":
    main()
