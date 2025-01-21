import math

import pytest

from noise_scale import NoiseScale


def test_recovers_exact_values():
    # feed the expected norms directly: |G|^2 = 2, tr(Sigma) = 100
    ns = NoiseScale(decay=0.9)
    for _ in range(3):
        ns.update(2 + 100 / 4, 2 + 100 / 32, 4, 32)
    assert ns.grad_sq == pytest.approx(2)
    assert ns.trace == pytest.approx(100)
    assert ns.value == pytest.approx(50)


def test_no_estimate_yet():
    assert math.isnan(NoiseScale().value)
