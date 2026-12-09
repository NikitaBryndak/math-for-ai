"""Checks for dropout.py.

Run from the repo folder with `python task1/test_dropout.py`
"""
import numpy as np

from activation_functions import ReLU, Softmax
from base import Layer
from dropout import Dropout


def test_dropout_builds_on_layer():
    assert issubclass(Dropout, Layer)


def test_dropout_rejects_bad_p():
    for bad in (-0.1, 1.0):
        try:
            Dropout(bad)
        except ValueError:
            continue
        raise AssertionError(f"Dropout({bad}) should raise ValueError")


def test_inference_leaves_input_unchanged():
    x = np.random.default_rng(0).normal(size=(4, 5))
    layer = Dropout(p=0.5)
    assert np.array_equal(layer.forward(x, training=False), x)
    g = np.ones_like(x)
    assert np.array_equal(layer.backward(g), g)  # gradient passes straight through


def test_p_zero_is_identity_in_training():
    x = np.random.default_rng(1).normal(size=(4, 5))
    assert np.array_equal(Dropout(p=0.0).forward(x, training=True), x)


def test_kept_values_are_scaled_and_dropped_values_are_zero():
    p = 0.3
    x = np.full((200, 50), 2.0)
    out = Dropout(p=p, rng=np.random.default_rng(2)).forward(x, training=True)
    # Every value is either 0 (dropped) or 2 / (1 - p) (kept and rescaled).
    assert np.all(np.isclose(out, 0.0) | np.isclose(out, 2.0 / (1 - p)))
    # About p of the values are dropped.
    assert abs(np.mean(out == 0.0) - p) < 0.02


def test_expected_output_equals_input():
    # Inverted dropout keeps the mean the same as the input, so no change is needed at test time.
    x = np.ones((1000, 100))
    out = Dropout(p=0.5, rng=np.random.default_rng(3)).forward(x, training=True)
    assert abs(out.mean() - 1.0) < 0.01


def test_backward_uses_the_same_mask_as_forward():
    p = 0.4
    layer = Dropout(p=p, rng=np.random.default_rng(4))
    x = np.random.default_rng(5).normal(size=(6, 7))
    out = layer.forward(x, training=True)
    grad = layer.backward(np.ones_like(x))
    dropped = out == 0.0
    assert np.all(grad[dropped] == 0.0)  # no gradient flows through dropped units
    assert np.allclose(grad[~dropped], 1.0 / (1 - p))  # kept units scale the gradient by 1/(1-p)


def test_dropout_gradient():
    # Numerical check: re-seed before every forward so each call uses the same mask,
    # then compare backward with a central-difference estimate.
    x = np.random.default_rng(6).normal(size=(4, 3))
    grad_out = np.random.default_rng(7).normal(size=x.shape)
    layer = Dropout(p=0.5)

    def loss(inp):
        layer.rng = np.random.default_rng(8)
        return np.sum(layer.forward(inp, training=True) * grad_out)

    h = 1e-6
    numeric = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        original = x[idx]
        x[idx] = original + h
        loss_plus = loss(x)
        x[idx] = original - h
        loss_minus = loss(x)
        x[idx] = original
        numeric[idx] = (loss_plus - loss_minus) / (2 * h)

    loss(x)  # forward once more so the cached mask matches
    analytic = layer.backward(grad_out)
    assert np.allclose(analytic, numeric, rtol=1e-5, atol=1e-7), np.abs(analytic - numeric).max()


def test_dropout_chains_with_activation_layers():
    # Dropout sits between the 1b activations in a network, e.g. ReLU -> Dropout -> Softmax.
    # Check the chained backward pass against a numerical estimate, reusing one mask throughout.
    x = np.random.default_rng(9).normal(size=(4, 3))
    x[np.abs(x) < 1e-2] = 0.5  # keep inputs away from 0, where ReLU has no derivative
    grad_out = np.random.default_rng(10).normal(size=x.shape)
    layers = [ReLU(), Dropout(p=0.5), Softmax()]

    def loss(inp):
        layers[1].rng = np.random.default_rng(11)
        for layer in layers:
            inp = layer.forward(inp, training=True)
        return np.sum(inp * grad_out)

    h = 1e-6
    numeric = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        original = x[idx]
        x[idx] = original + h
        loss_plus = loss(x)
        x[idx] = original - h
        loss_minus = loss(x)
        x[idx] = original
        numeric[idx] = (loss_plus - loss_minus) / (2 * h)

    loss(x)
    analytic = grad_out
    for layer in reversed(layers):
        analytic = layer.backward(analytic)
    assert np.allclose(analytic, numeric, rtol=1e-5, atol=1e-7), np.abs(analytic - numeric).max()


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed: {test.__name__}")
    print(f"All {len(tests)} checks passed.")
