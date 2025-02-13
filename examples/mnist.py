import torch
from torch import nn
from torchvision import datasets

from noise_scale import NoiseScale

BATCH_SIZE = 256
LR = 0.1
STEPS = 600


def load_mnist():
    """MNIST training images and labels."""
    data = datasets.MNIST("data", train=True, download=True)
    return data.data.unsqueeze(1), data.targets


def prepare(x):
    return (x.float() / 255 - 0.1307) / 0.3081


def make_model():
    return nn.Sequential(
        nn.Conv2d(1, 8, 5, stride=2), nn.ReLU(),
        nn.Conv2d(8, 16, 5, stride=2), nn.ReLU(),
        nn.Flatten(), nn.Linear(16 * 4 * 4, 10),
    )


@torch.no_grad()
def evaluate(model, x, y):
    """Loss on the first 2000 training images."""
    return nn.functional.cross_entropy(model(prepare(x[:2000])), y[:2000]).item()


def main():
    torch.manual_seed(0)
    x, y = load_mnist()
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)
    noise_scale = NoiseScale(decay=0.98)

    for step in range(1, STEPS + 1):
        idx = torch.randint(len(x), (BATCH_SIZE,))
        optimizer.zero_grad()
        noise_scale.backward(model, nn.functional.cross_entropy, prepare(x[idx]), y[idx])
        optimizer.step()
        if step % 50 == 0:
            loss = evaluate(model, x, y)
            print(f"step {step:3d}  loss {loss:.2f}  noise scale {noise_scale.value:.0f}")


if __name__ == "__main__":
    main()
