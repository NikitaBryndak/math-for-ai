"""Stochastic gradient descent with momentum, Task 1 part 1d."""

import numpy as np

from task1.src.optimisers.optimiser import Optimiser


class SGDMomentum(Optimiser):
    """SGD with momentum optimiser
       Every weight keeps its velocity that remembers earlier gradients.
    """

    def __init__(self, lr, momentum=0.9) -> None:
        """Initialisation of the momentum SGD optimiser

        Args:
            lr (float): learning rate for the optimiser
            momentum (float): momentum for the optimiser. Defaults to 0.9.
        """
        super().__init__(lr)
        self.velocities = {}
        if not 0 <= momentum < 1:
            raise ValueError("momentum must be at least 0 and less than 1")
        self.momentum = momentum

    def step(self, weights_and_grads) -> None:
        """Move each weight against its grad, in place, for every pair."""
        for w, g in weights_and_grads:
            if id(w) not in self.velocities:
                self.velocities[id(w)] = np.zeros_like(w)
            v = self.velocities[id(w)]
            # Update velocity with the new gradient
            v *= self.momentum
            v += g
            # In place subtraction of the velocity weighted by learning rate
            w -= v * self.lr
