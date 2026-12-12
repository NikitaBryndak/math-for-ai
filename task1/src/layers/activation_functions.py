"""Activation layers for IN3063, Task 1 part 1b, using NumPy."""

import numpy as np

from task1.src.layers.layer import Layer


class Identity(Layer):
    """Linear output layer used for regression.
       Values pass through without being changed."""

    def forward(self, x, training=False):
        return x

    def backward(self, grad_out):
        return grad_out


class Sigmoid(Layer):
    """sigmoid(x) = 1/(1 + e^-x).
       Sigmoid squashes every value between 0 and 1."""

    def __init__(self):
        super().__init__()
        self.out = None

    def forward(self, x, training=False):
        # Piecewise form: e^(-|x|) is between 0 and 1, so it never overflows.
        # Unlike clipping the input, it needs no cut-off value and stays exact for every x.
        z = np.exp(-np.abs(x))
        self.out = np.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))
        return self.out

    def backward(self, grad_out):
        # Chain rule: dL/dx = dL/dy * dy/dx, where sigmoid'(x) = y * (1 - y).
        # Uses cached self.out from forward() to avoid recomputing exponentials.
        return grad_out * self.out * (1.0 - self.out)


class ReLU(Layer):
    """ReLU(x) = max(0, x).
       ReLU outputs x for positive inputs and 0 for negative inputs."""

    def __init__(self):
        super().__init__()
        self.mask = None

    def forward(self, x, training=False):
        self.mask = x > 0  # True when input is positive
        # Negative values become 0, positive values are passed unchanged.
        return np.maximum(x, 0.0)

    def backward(self, grad_out):
        # Chain rule: dL/dx = dL/dy * dy/dx, where local derivative dy/dx is 1 if x > 0 else 0.
        return grad_out * self.mask  # Boolean is converted into True=1, False=0.


# Optional activation function (1b allows additional activation functions)
class LeakyReLU(Layer):
    """LeakyReLU(x) = x for positive inputs and alpha * x otherwise.
       The small slope for negative inputs means a unit never stops passing gradient back,
       which avoids the "dying ReLU" problem where a unit outputs 0 for every input."""

    def __init__(self, alpha=0.01):
        super().__init__()
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must be at least 0 and below 1")
        self.alpha = alpha
        self.mask = None

    def forward(self, x, training=False):
        self.mask = x > 0  # True when input is positive
        # Keep positive values unchanged and scale non-positive values by small slope alpha.
        return np.where(self.mask, x, self.alpha * x)

    def backward(self, grad_out):
        # Chain rule: dL/dx = dL/dy * dy/dx, where local derivative dy/dx is 1 if x > 0 else alpha.
        # Allows a small gradient (grad_out * alpha) to flow back even when x <= 0.
        return grad_out * np.where(self.mask, 1.0, self.alpha)


class Softmax(Layer):
    """Softmax(x_i) = e^(x_i) / sum(e^(x_j)).
       Turns each row of raw scores (logits) into probabilities between 0 and 1 that sum to 1."""

    def __init__(self):
        super().__init__()
        self.out = None

    def forward(self, x, training=False):
        # Shift each row by its max so the largest exponent is e^0 = 1.
        # This prevents exp() overflow while leaving the final ratios unchanged.
        exps = np.exp(x - x.max(axis=1, keepdims=True))
        # Divide each row by its sum so every row becomes a probability distribution summing to 1.
        self.out = exps / exps.sum(axis=1, keepdims=True)
        return self.out

    def backward(self, grad_out):
        # Every output in a row depends on every input in that row
        # (each row is divided by its own total).
        # Instead of building a full Jacobian matrix per sample, compute the vectorised
        # product directly, with s = self.out and g = grad_out:
        # dL/dx = s * (g - sum(g * s)), where sum(g * s) is each row's weighted average gradient.
        s = self.out
        g = grad_out
        return s * (g - np.sum(g * s, axis=1, keepdims=True))
