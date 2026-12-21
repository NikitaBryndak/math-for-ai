from abc import ABC, abstractmethod
import numpy as np 

class Loss(ABC):
    @abstractmethod
    def get_loss(self, y_pred, y_true):
        """Return the loss and its grdadient for the prediction"""


class MSE(Loss):
    def get_loss(self, y_pred, y_true):
        error = y_pred - y_true
        return np.mean(error ** 2), 2 * error / error.size # (loss, grad)
