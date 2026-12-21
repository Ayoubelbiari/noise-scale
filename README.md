# noise-scale

Estimate a good batch size for a PyTorch model from the noise in its gradients,
following [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162)
(McCandlish et al., 2018).

Bigger batches reduce the number of training steps, but only up to a point. The
paper calls that point the critical batch size and approximates it by

    B_simple = tr(Σ) / |G|²

where G is the gradient and Σ the covariance of the per-example gradients. Both
are estimated during normal training by splitting each batch into chunks.

## Usage

    pip install -e .

```python
from noise_scale import NoiseScale

noise_scale = NoiseScale()

for x, y in loader:  # use drop_last=True
    optimizer.zero_grad()
    loss = noise_scale.backward(model, loss_fn, x, y, n_chunks=8)
    optimizer.step()

print(noise_scale.value)
```

The batch size must be a multiple of `n_chunks` and the loss must be a mean.

## Results on MNIST

    pip install -e ".[dev]"
    python examples/mnist.py    # noise scale during one training run
    python examples/sweep.py    # critical batch size by brute force, a few minutes

Steps needed to reach a training loss of 0.2:

| batch size | steps | examples |
|-----------:|------:|---------:|
|          8 |   864 |     6909 |
|         32 |   302 |     9653 |
|        128 |   151 |    19371 |
|        512 |   121 |    61781 |

The full sweep gives a critical batch size of **54**. The noise scale goes from
about 40 to 200 over the same part of training: the right order of magnitude,
but on the high side, as in the paper.

## Notes

- The noise scale grows during training and depends on the learning rate, so
  measure it on a reasonably well tuned run.
- If `value` is `nan`, use a higher `decay` or a bigger batch.
