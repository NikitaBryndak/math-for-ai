"""Base class for every optimiser, Task 1 part 1d."""

from abc import ABC, abstractmethod

class Optimiser(ABC):
    """Base class for all optimisers.

    Subclasses must implement step.
    lr is the learning rate: how far each update moves along the gradient.
    """

    def __init__(self, lr) -> None:
        """lr must be greater than 0, otherwise ValueError is raised."""
        super().__init__()
        if (lr <= 0):
            raise ValueError("`lr` must be bigger than 0")
        self.lr = lr

    @abstractmethod
    def step(self, weights_and_grads) -> None:
        """Update every weight in place using its gradient.

        weights_and_grads is a list of (weight, grad) NumPy array pairs.
        """
