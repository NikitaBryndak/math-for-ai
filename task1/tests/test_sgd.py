"""Checks for sgd.py.

Run from the repo folder with `python -m task1.tests.test_sgd`
(use `py` or `python3` instead if `python` isn't found).
"""
import numpy as np

from task1.src.optimisers.optimiser import Optimiser
from task1.src.optimisers.sgd import SGD


def test_optimiser_abstract_class_cannot_be_initialised():
    try:
        Optimiser(0.1)
    except TypeError:
        return
    raise AssertionError("We can not initialise abstract class Optimiser() - raise TypeError")


def test_sgd_builds_on_optimiser():
    assert issubclass(SGD, Optimiser)


def test_sgd_rejects_bad_learning_rate():
    for bad in (0.0, -0.1):
        try:
            SGD(bad)
        except ValueError:
            continue
        raise AssertionError(f"SGD({bad}) should raise ValueError")


# Behaviour checks
# These tests check that step moves the parameters the way SGD should.
def test_step_moves_params_against_the_gradient():
    param = np.array([1.0, 2.0])
    grad = np.array([0.5, 0.5])
    SGD(lr=0.1).step([(param, grad)])
    assert np.allclose(param, [0.95, 1.95])  # w - lr * grad = 1 - 0.05 and 2 - 0.05


def test_step_updates_the_original_array_in_place():
    param = np.array([1.0, 2.0])
    same_array = param  # a second pointer to the array
    SGD(lr=0.1).step([(param, np.array([0.5, 0.5]))])
    assert np.allclose(same_array, [0.95, 1.95])  # the original data was edited inplace

def test_step_does_not_change_the_gradient():
    grad = np.array([0.5, -0.5])
    SGD(lr=0.1).step([(np.zeros(2), grad)])
    assert np.array_equal(grad, [0.5, -0.5])


def test_step_updates_every_pair():
    w, b = np.array([[1.0, 1.0]]), np.array([1.0])
    SGD(lr=0.5).step([(w, np.array([[2.0, 4.0]])), (b, np.array([2.0]))])
    assert np.allclose(w, [[0.0, -1.0]])
    assert np.allclose(b, [0.0])


# Full check on basic curve
def test_sgd_finds_the_minimum_of_a_parabola():
    w = np.array([10.0])
    optimiser = SGD(lr=0.1)
    steps = 100
    for _ in range(steps):
        grad = 2 * (w + 1) # recomputed because w changes every step
        optimiser.step([(w, grad)])
    assert np.allclose(w, -1.0, atol=1e-6)


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed: {test.__name__}")
    print(f"All {len(tests)} checks passed.")
