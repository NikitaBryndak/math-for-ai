"""Shared base class for every layer."""
from abc import ABC, abstractmethod

import numpy as np


class Layer(ABC):
    """Base class for all layers.

    Subclasses must implement forward and backward. 
    Layers with learnable weights store them in self.params and the matching gradients in self.grads, under the same keys.
    """

    def __init__(self) -> None:
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}

    @abstractmethod
    def forward(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        """Return the output for x, of shape (n_samples, n_features).

        training is True during training and False at inference e.g. Dropout is off.
        """

    @abstractmethod
    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        """Return dL/dx given dL/d(output), and fill self.grads if the layer has weights."""