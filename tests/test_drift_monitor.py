
import numpy as np
import pytest

from pipeline.drift_monitor import calculate_psi, classify_drift


def test_identical_distributions_have_zero_psi():
    values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

    psi = calculate_psi(values, values)

    assert psi == pytest.approx(0.0)


def test_different_distributions_have_positive_psi():
    reference = np.arange(1, 101)
    current = np.arange(51, 151)

    psi = calculate_psi(reference, current)

    assert psi > 0


def test_empty_reference_raises_error():
    with pytest.raises(ValueError):
        calculate_psi([], [1, 2, 3])


def test_empty_current_raises_error():
    with pytest.raises(ValueError):
        calculate_psi([1, 2, 3], [])


def test_low_drift_classification():
    assert classify_drift(0.05) == "low"


def test_moderate_drift_classification():
    assert classify_drift(0.15) == "moderate"


def test_high_drift_classification():
    assert classify_drift(0.25) == "high"
