# noise-scale

Estimate a good batch size for a PyTorch model from the noise in its gradients,
following [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162)
(McCandlish et al., 2018).
