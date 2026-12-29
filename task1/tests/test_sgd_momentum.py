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


def test_sgd_momentum_first_two_steps_match_hand_calculation():
    w = np.array([1.0, 2.0])
    g = np.array([0.5, 0.5])
    optimiser = SGDMomentum(lr=0.1, momentum=0.9)

    # Step 1: velocity = 0.9 * 0 + 0.5 = 0.5, so each weight moves by 0.1 * 0.5 = 0.05
    optimiser.step([(w, g)])
    assert np.allclose(w, [0.95, 1.95])

    # Step 2: velocity = 0.9 * 0.5 + 0.5 = 0.95, so each weight moves by 0.1 * 0.95 = 0.095
    optimiser.step([(w, g)])
    assert np.allclose(w, [0.855, 1.855])


def test_sgd_momentum_keeps_a_separate_velocity_for_each_weight():
    # Two arrays with different gradients, like the weights and biases of a Dense layer
    w, b = np.array([[1.0, 1.0]]), np.array([1.0])
    pairs = [(w, np.array([[2.0, 4.0]])), (b, np.array([-1.0]))]
    optimiser = SGDMomentum(lr=0.1, momentum=0.5)
    optimiser.step(pairs)
    optimiser.step(pairs)

    # w: velocity is [2, 4] then [3, 6], so it moves by 0.1 * [5, 10] in total
    assert np.allclose(w, [[0.5, 0.0]])
    # b: velocity is -1 then -1.5, so it moves by 0.1 * -2.5 in total
    assert np.allclose(b, [1.25])


def test_sgd_momentum_of_zero_matches_sgd():
    w1 = np.array([1.0, 2.0])
    w2 = np.array([1.0, 2.0])
    sgd = SGD(lr=0.1)
    sgd_momentum = SGDMomentum(lr=0.1, momentum=0.0)

    # With no momentum nothing is remembered, so every step should be a plain SGD step,
    # even when the gradient changes
    for g in (np.array([0.5, 0.5]), np.array([-1.0, 2.0]), np.array([3.0, 0.0])):
        sgd.step([(w1, g)])
        sgd_momentum.step([(w2, g)])
        assert np.allclose(w1, w2)


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed: {test.__name__}")
    print(f"All {len(tests)} checks passed.")
