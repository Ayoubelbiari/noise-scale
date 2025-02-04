"""Gradient noise scale, from "An Empirical Model of Large-Batch Training"
(McCandlish et al., 2018, https://arxiv.org/abs/1812.06162).

The "simple" noise scale is

    B_simple = tr(Sigma) / |G|^2

with G the true gradient and Sigma the per-example gradient covariance. It
approximates the critical batch size: below it, doubling the batch roughly
halves the number of steps; well above it, extra examples are mostly wasted.
"""


class NoiseScale:
    """Running estimate of B_simple (appendix A.1 of the paper).

    A single step is far too noisy to be useful, so |G|^2 and tr(Sigma) are
    each smoothed with a moving average, and only then divided.
    """

    def __init__(self, decay=0.99):
        if not 0 <= decay < 1:
            raise ValueError("decay must be in [0, 1)")
        self.decay = decay
        self._g2 = 0.0
        self._trace = 0.0
        self._weight = 0.0

    def update(self, small_sq, big_sq, b_small, b_big):
        """Add one measurement.

        small_sq: squared norm of the gradient of a batch of b_small examples,
            ideally averaged over several such batches
        big_sq: same for a batch of b_big examples
        """
        if not 0 < b_small < b_big:
            raise ValueError("need 0 < b_small < b_big")

        # E|G_B|^2 = |G|^2 + tr(Sigma) / B, solved for the two unknowns (eq. A.2)
        g2 = (b_big * big_sq - b_small * small_sq) / (b_big - b_small)
        trace = (small_sq - big_sq) / (1 / b_small - 1 / b_big)

        d = self.decay
        self._g2 = d * self._g2 + (1 - d) * g2
        self._trace = d * self._trace + (1 - d) * trace
        self._weight = d * self._weight + (1 - d)

    @property
    def grad_sq(self):
        """Smoothed estimate of |G|^2."""
        return self._g2 / self._weight if self._weight else float("nan")

    @property
    def trace(self):
        """Smoothed estimate of tr(Sigma)."""
        return self._trace / self._weight if self._weight else float("nan")

    @property
    def value(self):
        """Current noise scale, or nan if there is no usable estimate yet.

        The |G|^2 estimate can come out negative when the gradient is buried
        in noise. That means "average for longer or use a bigger batch".
        """
        return self.trace / self.grad_sq if self.grad_sq > 0 else float("nan")

    def backward(self, model, loss_fn, x, y, n_chunks=8):
        """Replacement for loss.backward() that also updates the estimate.

        Splits the batch into n_chunks equal chunks (the small batches) and
        leaves the full batch gradient in p.grad, so optimizer.step() can be
        called as usual. loss_fn must average over the batch. Expects the
        gradients to be zeroed beforehand. Returns the mean loss.
        """
        n = len(x)
        if n_chunks < 2 or n % n_chunks:
            raise ValueError(f"can't split {n} examples into {n_chunks} equal chunks")

        params = [p for p in model.parameters() if p.requires_grad]
        if any(p.grad is not None and p.grad.any() for p in params):
            raise RuntimeError("gradients are not zero, call optimizer.zero_grad() first")

        total_loss = 0.0
        small_sq = 0.0
        sums = [0.0] * len(params)
        for xb, yb in zip(x.chunk(n_chunks), y.chunk(n_chunks)):
            for p in params:
                p.grad = None
            loss = loss_fn(model(xb), yb)
            loss.backward()
            total_loss += loss.item()
            small_sq += grad_sq_norm(params)
            sums = [s if p.grad is None else s + p.grad for s, p in zip(sums, params)]

        for p, s in zip(params, sums):
            # still a float if the parameter was never used
            p.grad = None if isinstance(s, float) else s / n_chunks

        self.update(small_sq / n_chunks, grad_sq_norm(params), n // n_chunks, n)
        return total_loss / n_chunks


def grad_sq_norm(params):
    """Squared L2 norm of the gradients of params."""
    return sum(p.grad.pow(2).sum().item() for p in params if p.grad is not None)
