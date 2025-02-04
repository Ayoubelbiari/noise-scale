import math

import pytest
import torch
from torch import nn

from noise_scale import NoiseScale, grad_sq_norm


def test_recovers_exact_values():
    # feed the expected norms directly: |G|^2 = 2, tr(Sigma) = 100
    ns = NoiseScale(decay=0.9)
    for _ in range(3):
        ns.update(2 + 100 / 4, 2 + 100 / 32, 4, 32)
    assert ns.grad_sq == pytest.approx(2)
    assert ns.trace == pytest.approx(100)
    assert ns.value == pytest.approx(50)


def test_gaussian_gradients():
    # loss = -w.x, so the per-example gradient is -x and everything is known:
    # G = -mean, tr(Sigma) = dim * std^2
    torch.manual_seed(0)
    dim, mean, std = 50, 0.2, 3.0
    model = nn.Linear(dim, 1, bias=False)
    ns = NoiseScale(decay=0.999)
    for _ in range(3000):
        x = mean + std * torch.randn(64, dim)
        model.zero_grad()
        ns.backward(model, lambda out, y: -out.mean(), x, x)
    assert ns.value == pytest.approx(std**2 / mean**2, rel=0.1)


def test_backward_matches_plain_backward():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 16), nn.Tanh(), nn.Linear(16, 3))
    loss_fn = nn.CrossEntropyLoss()
    x, y = torch.randn(32, 10), torch.randint(3, (32,))

    loss = loss_fn(model(x), y)
    loss.backward()
    expected = [p.grad.clone() for p in model.parameters()]

    model.zero_grad()
    assert NoiseScale().backward(model, loss_fn, x, y) == pytest.approx(loss.item())
    for p, g in zip(model.parameters(), expected):
        torch.testing.assert_close(p.grad, g)


def test_matches_per_example_covariance():
    # with chunks of one example, tr(Sigma) is the usual unbiased variance
    torch.manual_seed(0)
    model = nn.Linear(5, 1).double()
    x, y = torch.randn(16, 5).double(), torch.randn(16, 1).double()
    grads = []
    for i in range(16):
        model.zero_grad()
        nn.functional.mse_loss(model(x[i : i + 1]), y[i : i + 1]).backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    expected = torch.stack(grads).var(dim=0).sum().item()

    model.zero_grad()
    ns = NoiseScale()
    ns.backward(model, nn.functional.mse_loss, x, y, n_chunks=16)
    assert ns.trace == pytest.approx(expected)


def test_unused_parameter():
    model = nn.Linear(4, 1)
    model.unused = nn.Parameter(torch.ones(3))
    x = torch.randn(8, 4)
    NoiseScale().backward(model, nn.functional.mse_loss, x, torch.zeros(8, 1))
    assert model.unused.grad is None
    assert grad_sq_norm(model.parameters()) > 0


def test_no_estimate_yet():
    assert math.isnan(NoiseScale().value)


def test_bad_arguments():
    model, x = nn.Linear(4, 1), torch.randn(10, 4)
    with pytest.raises(ValueError):
        NoiseScale(decay=1)
    with pytest.raises(ValueError):
        NoiseScale().update(1, 1, 8, 8)
    with pytest.raises(ValueError):
        NoiseScale().backward(model, nn.functional.mse_loss, x, x, n_chunks=3)


def test_refuses_leftover_gradients():
    model, x, y = nn.Linear(4, 1), torch.randn(8, 4), torch.zeros(8, 1)
    ns = NoiseScale()
    ns.backward(model, nn.functional.mse_loss, x, y)
    with pytest.raises(RuntimeError):
        ns.backward(model, nn.functional.mse_loss, x, y)
