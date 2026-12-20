"""Checks for sgd_momentum.py.

Run from the repo folder with `python -m task1.tests.test_sgd_momentum`
(use `py` or `python3` instead if `python` isn't found).
"""
import numpy as np

from task1.src.optimisers.optimiser import Optimiser
from task1.src.optimisers.sgd_momentum import SGDMomentum
from task1.src.optimisers.sgd import SGD


def test_sgd_momentum_inherits_optimiser():
    assert issubclass(SGDMomentum, Optimiser)


def test_sgd_momentum_wrong_momentum():
    for bad in (-0.1, 1.0):
        try:
            SGDMomentum(0.5, bad)
        except ValueError:
            continue
        raise AssertionError(f"SGDMomentum(lr, {bad}) should raise ValueError")


def test_sgd_momentum_first_step_and_second_step():
    w1 = np.array([1.0, 2.0])
    w2 = np.array([1.0, 2.0])
    g = np.array([0.5, 0.5])
    lr = 0.1

    sgd = SGD(lr)
    sgd_momentum = SGDMomentum(lr)

    sgd.step([(w1, g)])
    sgd_momentum.step([(w2, g)])

    # First step of both optimisers must be equal
    assert np.allclose(w1, w2)

    sgd.step([(w1, g)])
    sgd_momentum.step([(w2, g)])

    # Second step of both optimisers must be different
    assert not np.allclose(w1, w2)


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed: {test.__name__}")
    print(f"All {len(tests)} checks passed.")
