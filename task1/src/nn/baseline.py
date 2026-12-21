import numpy as np

from task1.src.layers.dense import Dense
from task1.src.layers.activation_functions import ReLU
from task1.src.nn.neural_network import NeuralNetwork
from task1.src.optimisers.sgd import SGD
from task1.src.loss.loss import MSE

layers = [
    Dense(2,3),
    ReLU(),
    Dense(3,2)
]
sgd = SGD(0.01)
mse = MSE()
network = NeuralNetwork(layers, sgd, mse)

x = np.array([[2,3]])
y = np.array([[3,3]])

steps = 100

for _ in range(0, steps):
    pred = network.forward(x)
    print(pred)
    loss = network.train_step(x,y)
    print(loss)




