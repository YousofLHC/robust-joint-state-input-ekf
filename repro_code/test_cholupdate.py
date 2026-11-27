"""Numerical regression check for the SR-UKF rank-one Cholesky routine."""
import numpy as np

from core import cholupdate


def main():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4))
    covariance = matrix @ matrix.T + 5.0 * np.eye(4)
    factor = np.linalg.cholesky(covariance)
    vector = rng.normal(size=4)

    updated = cholupdate(factor, vector, 1.0)
    np.testing.assert_allclose(
        updated @ updated.T,
        covariance + np.outer(vector, vector),
        rtol=1e-12,
        atol=1e-12,
    )

    downdate_vector = 0.1 * vector
    downdated = cholupdate(factor, downdate_vector, -1.0)
    np.testing.assert_allclose(
        downdated @ downdated.T,
        covariance - np.outer(downdate_vector, downdate_vector),
        rtol=1e-12,
        atol=1e-12,
    )
    print("Cholesky update and downdate identities passed.")


if __name__ == "__main__":
    main()
