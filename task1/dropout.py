"""Inverted dropout layer for IN3063, Task 1 part 1c, using NumPy."""

import numpy as np

from base import Layer


class Dropout(Layer):
    """Inverted dropout.

    Training: each value is kept with probability (1 - p) and set to 0 with probability p.
              Kept values are divided by (1 - p), so the expected output equals the input.
    Inference: the layer does nothing, because the scaling was already done during training.

    p is the probability of DROPPING a unit (the same convention PyTorch uses for Task 2).
    """

    def __init__(self, p=0.5, rng=None):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("p must be at least 0 and below 1")
        self.p = p
        # A seeded Generator makes runs repeatable, which matters when comparing results in 1f.
        self.rng = rng if rng is not None else np.random.default_rng()
        self.mask = None

    def forward(self, x, training=False):
        if not training or self.p == 0.0:
            # Inference (or p = 0): pass values through unchanged. No rescaling is needed here,
            # which is the whole point of inverted dropout.
            self.mask = None
            return x

        keep_prob = 1.0 - self.p
        # Bernoulli mask: True with probability keep_prob. Dividing by keep_prob here
        # (instead of multiplying by keep_prob at test time) keeps E[output] = x.
        self.mask = (self.rng.random(x.shape) < keep_prob) / keep_prob
        return x * self.mask

    def backward(self, grad_out):
        # Forward was y = x * mask, so dy/dx = mask. Chain rule: dL/dx = dL/dy * mask.
        # Dropped units get zero gradient; kept units get their gradient scaled by 1 / keep_prob.
        if self.mask is None:
            return grad_out
        return grad_out * self.mask
