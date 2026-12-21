from typing import List
from task1.src.layers.layer import Layer
from task1.src.layers.dense import Dense
from task1.src.optimisers.optimiser import Optimiser
from task1.src.loss.loss import Loss

class NeuralNetwork():
    """ Flexible Neural Network class that stores the layers and allowes to do forward and backward path through each layer
    """
    def __init__(self, layers:List[Layer], optimiser:Optimiser, loss : Loss) -> None:
        self.layers = layers
        self.optimiser = optimiser
        self.loss = loss

    def forward(self, x, train=False):
        """ Forward pass trhough each layer in Neural Network
        """
        for layer in self.layers:
            x = layer.forward(x, train)
        return x

    def backward(self, grad_out):
        """ Backward pass trhough each layer in Neural Network
        """
        for layer in reversed(self.layers):
            grad_out = layer.backward(grad_out)
        return grad_out

    def _params_and_grads(self):
        res = []
        for layer in self.layers:
            if not isinstance(layer, Dense):
                continue
            for k, v in layer.params.items():
                res.append([v, layer.grads[k]])
        return res

    def _step(self):
        self.optimiser.step(self._params_and_grads())

    def train_step(self, x, y):
        pred = self.forward(x, True)
        loss, grad = self.loss.get_loss(pred,y)
        self.backward(grad)
        self._step()
        return loss
