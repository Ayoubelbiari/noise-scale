"""MNIST data, model and evaluation shared by the two examples."""

import torch
from torch import nn
from torchvision import datasets


def load_mnist(root="data"):
    """Training set as (images, labels). Images stay uint8 to save memory."""
    data = datasets.MNIST(root, train=True, download=True)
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
def evaluate(model, x, y, n=2000):
    """Loss on the first n training images."""
    return nn.functional.cross_entropy(model(prepare(x[:n])), y[:n]).item()
