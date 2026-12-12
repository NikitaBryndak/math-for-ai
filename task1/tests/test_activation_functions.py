"""Checks for activation_functions.py.

Run from the repo folder with `python -m task1.tests.test_activation_functions`
(use `py` or `python3` instead if `python` isn't found).
"""
import numpy as np

from task1.src.layers.layer import Layer
from task1.src.layers.activation_functions import Identity, LeakyReLU, ReLU, Sigmoid, Softmax


# Set-up checks
# These tests check each class is built correctly, without running forward or backward.
def test_layer_base_class_cannot_be_used_directly():
    try:
        Layer()
    except TypeError:
        return
    raise AssertionError("Layer() should raise TypeError because forward and backward are abstract")


def test_every_activation_builds_on_layer():
    for cls in (Identity, Sigmoid, ReLU, LeakyReLU, Softmax):
        assert issubclass(cls, Layer)  # All classes must be built on Layer


def test_leaky_relu_rejects_bad_alpha():
    for bad in (-0.1, 1.0):
        try:
            LeakyReLU(bad)
        except ValueError:
            continue
        raise AssertionError(f"LeakyReLU({bad}) should raise ValueError")


# Behaviour checks
# These tests check that forward gives the values each activation should.
def test_every_activation_keeps_the_shape():
    x = np.random.default_rng(7).normal(size=(4, 3))
    for layer in (Identity(), Sigmoid(), ReLU(), LeakyReLU(), Softmax()):
        assert layer.forward(x).shape == x.shape  # one output for every input number


def test_identity_passes_values_through():
    x = np.array([[-2.0, 0.0, 3.0]])
    assert np.allclose(Identity().forward(x), x)  # values come out unchanged


def test_sigmoid_handles_huge_inputs():
    with np.errstate(over="raise"):  # stop with an error if e^x gets too big for a float
        out = Sigmoid().forward(np.array([[-1000.0, 0.0, 1000.0]]))
    assert np.allclose(out, [[0.0, 0.5, 1.0]])


def test_relu_zeroes_negatives():
    out = ReLU().forward(np.array([[-2.0, 0.0, 3.0]]))
    assert np.allclose(out, [[0.0, 0.0, 3.0]])  # negatives become 0, positives unchanged


def test_leaky_relu_forward_scales_negatives():
    out = LeakyReLU(alpha=0.1).forward(np.array([[-2.0, 3.0]]))
    assert np.allclose(out, [[-0.2, 3.0]])  # negatives scaled by alpha


def test_softmax_rows_are_probabilities():
    # x1000 pushes scores far past 710, where e^x is too big for a float,
    # so this only passes because forward subtracts each row's max first
    probs = Softmax().forward(np.random.default_rng(5).normal(size=(6, 3)) * 1000)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.all(probs >= 0)


# Backward checks
# These tests check that backward gives the slopes each activation should.
def test_leaky_relu_keeps_small_slope_for_negatives():
    layer = LeakyReLU(alpha=0.1)
    layer.forward(np.array([[-2.0, 3.0]]))  # backward needs the mask that forward saves
    assert np.allclose(layer.backward(np.ones((1, 2))), [[0.1, 1.0]])  # slope alpha, then 1


def test_softmax_with_cross_entropy_gives_p_minus_y():
    rng = np.random.default_rng(6)
    scores = rng.normal(size=(5, 3))  # 3 classes for cheap, mid and expensive
    y = np.eye(3)[rng.integers(0, 3, size=5)]  # one-hot labels
    softmax = Softmax()
    p = softmax.forward(scores)
    grad_wrt_p = -y / p  # gradient of the loss sum(-y * log p)
    assert np.allclose(softmax.backward(grad_wrt_p), p - y)


# Gradient checks
# These tests check that each layer's backward matches what its forward
# actually does, by measuring the real slopes with nudges and comparing them with the
# formulas in activation_functions.py.
def numerical_input_grad(layer, x, grad_out, h=1e-6):
    """Central-difference estimate of dLoss/dx, where Loss = sum(layer.forward(x) * grad_out)."""
    x = x.astype(float).copy()
    grad = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        original = x[idx]
        x[idx] = original + h
        loss_plus = np.sum(layer.forward(x) * grad_out)
        x[idx] = original - h
        loss_minus = np.sum(layer.forward(x) * grad_out)
        x[idx] = original
        grad[idx] = (loss_plus - loss_minus) / (2 * h)
    return grad


def check_layer(layer, x, seed=0):
    """Compare a layer's backward pass with the numerical estimate."""
    grad_out = np.random.default_rng(seed).normal(size=layer.forward(x).shape)
    layer.forward(x)
    analytic = layer.backward(grad_out)
    numeric = numerical_input_grad(layer, x, grad_out)
    assert np.allclose(analytic, numeric, rtol=1e-5, atol=1e-7), np.abs(analytic - numeric).max()


def test_identity_gradient():
    check_layer(Identity(), np.random.default_rng(1).normal(size=(4, 3)))


def test_sigmoid_gradient():
    check_layer(Sigmoid(), np.random.default_rng(2).normal(size=(4, 3)))


def test_relu_gradient():
    x = np.random.default_rng(3).normal(size=(4, 3))
    x[np.abs(x) < 1e-2] = 0.5  # keep inputs away from 0, where ReLU has no derivative
    check_layer(ReLU(), x)


def test_leaky_relu_gradient():
    x = np.random.default_rng(8).normal(size=(4, 3))
    x[np.abs(x) < 1e-2] = 0.5  # keep inputs away from 0, where the slope changes
    check_layer(LeakyReLU(alpha=0.1), x)


def test_softmax_gradient():
    check_layer(Softmax(), np.random.default_rng(4).normal(size=(4, 3)))


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed: {test.__name__}")
    print(f"All {len(tests)} checks passed.")