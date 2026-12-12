"""Stochastic gradient descent, Task 1 part 1d."""

from task1.src.optimisers.optimiser import Optimiser


class SGD(Optimiser):
    """SGD optimiser
       Every weight takes a step of size lr based on gradient.
    """

    def step(self, weights_and_grads) -> None:
        """Move each weight against its grad, in place, for every pair."""
        for w, g in weights_and_grads:
            # In place subtraction weighted by learning rate
            w -= g * self.lr
