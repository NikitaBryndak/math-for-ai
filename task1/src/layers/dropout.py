# Inverted dropout layer (Task 1c).

import numpy as np

from task1.src.layers.layer import Layer


class Dropout(Layer):
    # Inverted dropout. p is the probability of dropping a unit.
    # Kept values are scaled by 1 / (1 - p) during training, so nothing
    # needs to change at test time.


    def __init__(self, p=0.5, rng=None):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("p must be at least 0 and below 1")
        self.p = p
        self.rng = rng if rng is not None else np.random.default_rng()
        self.mask = None

    def forward(self, x, training=False):
        if not training or self.p == 0.0:
            self.mask = None
            return x

        keep_prob = 1.0 - self.p
        self.mask = (self.rng.random(x.shape) < keep_prob) / keep_prob
        return x * self.mask

    def backward(self, grad_out):
        if self.mask is None:
            return grad_out
        return grad_out * self.mask
