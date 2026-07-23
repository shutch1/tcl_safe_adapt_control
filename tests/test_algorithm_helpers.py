import numpy as np
import pytest

pytest.importorskip("cvxpy")

from tcl_safe_adapt.algorithms.safe_adapt import (
    build_alpha_list_from_input_rows,
    wang_thermal_poly_coeffs,
)


def test_wang_thermal_coefficients_are_normalized():
    alpha, beta = wang_thermal_poly_coeffs()

    assert alpha.shape == beta.shape == (12,)
    assert np.all(np.isfinite(alpha))
    assert np.all(np.isfinite(beta))


def test_build_alpha_list_from_input_rows():
    alphas = build_alpha_list_from_input_rows([[1.0, -2.0, 3.0]], num_groups=3)

    assert len(alphas) == 1
    np.testing.assert_allclose(alphas[0].ravel(), [0.0, 0.0, 0.0, 1.0, -2.0, 3.0])
