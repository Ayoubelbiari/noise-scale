# noise-scale

Estimate a good batch size for a PyTorch model from the noise in its gradients,
following [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162)
(McCandlish et al., 2018).

## The idea

Small batches give noisy gradients, so doubling the batch size roughly halves
the number of training steps. Past some point the gradient is already accurate
and the extra examples are wasted. The paper calls the turning point the
*critical batch size* and shows it can be predicted, to an order of magnitude, by

    B_simple = tr(Σ) / |G|²

where G is the true gradient and Σ the covariance of the per-example gradients.
Training at the critical batch size takes about twice the minimum number of
steps and twice the minimum number of examples.

Neither quantity is known exactly, but the squared norm of a gradient averaged
over B examples has expectation |G|² + tr(Σ)/B. Measuring it at two batch sizes
gives two equations and two unknowns. Here the small batches are chunks of the
normal training batch, so the estimate costs no additional backward passes.

## Usage

    pip install -e .

```python
from noise_scale import NoiseScale

noise_scale = NoiseScale(decay=0.99)

for x, y in loader:  # use drop_last=True
    optimizer.zero_grad()
    loss = noise_scale.backward(model, loss_fn, x, y, n_chunks=8)
    optimizer.step()

print(noise_scale.value)
```

`backward` replaces `loss.backward()` and leaves the usual gradient in place.
The batch must split into equal chunks and the loss must be a mean.

With data parallel training the chunks already exist: call
`noise_scale.update(small_sq, big_sq, b_small, b_big)` with the squared gradient
norms before (averaged over devices) and after the all-reduce.

## Results on MNIST

    pip install -e ".[dev]"
    python examples/mnist.py
    python examples/sweep.py    # a few minutes on CPU

`sweep.py` finds the critical batch size by brute force: number of SGD steps to
get to a training loss of 0.2, with the best of 5 learning rates, averaged over
3 seeds.

| batch size | best lr | steps | examples |
|-----------:|--------:|------:|---------:|
|          8 |     0.1 |   864 |     6909 |
|         16 |     0.2 |   480 |     7685 |
|         32 |     0.2 |   302 |     9653 |
|         64 |     0.2 |   182 |    11669 |
|        128 |     0.2 |   151 |    19371 |
|        256 |     0.2 |   142 |    36267 |
|        512 |     0.2 |   121 |    61781 |

Fitting `steps = min_steps + min_examples / batch_size` gives a critical batch
size of **54**.

`mnist.py` estimates the noise scale in a single run instead:

| step | loss | noise scale |
|-----:|-----:|------------:|
|   50 | 0.60 |          40 |
|  100 | 0.30 |          91 |
|  200 | 0.21 |         203 |
|  400 | 0.14 |         557 |
|  600 | 0.10 |         700 |

So on the way to a loss of 0.2 it goes from about 40 to 200: the right order of
magnitude, but on the high side. The paper also finds that B_simple overshoots
on MNIST.

## Things to know

- The noise scale grows during training, so there is no single best batch size.
- It depends on the learning rate. Measure it on a run that is reasonably well
  tuned; a learning rate that is too small inflates it.
- `value` is `nan` when the |G|² estimate is not positive. Use a higher `decay`
  or a bigger batch.
- With batch norm the chunks are normalised separately, so the gradient is not
  quite the one you would get from the full batch.
- B_simple ignores the Hessian. The paper's B_noise takes it into account but is
  a lot more expensive, and is not implemented here.

## Tests

    pytest
