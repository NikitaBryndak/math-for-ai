"""Checks for activation_functions.py.

Run from the repo folder with `python task1/test_activation_functions.py`
(use `py` or `python3` instead if `python` isn't found).
"""
import numpy as np

from base import Layer
from activation_functions import Identity, LeakyReLU, ReLU, Sigmoid, Softmax


def test_layer_base_class_cannot_be_used_directly():
    try:
        Layer()
    except TypeError:
        return
    raise AssertionError("Layer() should raise TypeError because forward and backward are abstract")


def test_every_activation_builds_on_layer():
    for cls in (Identity, Sigmoid, ReLU, LeakyReLU, Softmax):
        assert issubclass(cls, Layer) # All classes must be built on Layer