from task1.src.layers.layer import Layer
import numpy as np 

class Dense(Layer):
    """ Dense layer of interconnected neurons that accepts number of input and outputs from the layer    
    """
    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.params["w"] = np.random.default_rng().normal(0,1,(in_dim, out_dim))
        self.params["b"] = np.zeros(out_dim)

    def forward(self, x, training = False):
        self.x = x
        return x @ self.params["w"] + self.params["b"]

    def backward(self, grad_out):
        self.grads["b"] = grad_out.sum(axis=0)
        self.grads["w"] = self.x.T @ grad_out
        return grad_out @ self.params["w"].T

    