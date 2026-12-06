import unittest

import numpy as np

from core import RJSIEKF, build_scenarios, shape_innovation, simulate_plant


class RobustInnovationTests(unittest.TestCase):
    def test_radial_shape_is_invariant_to_invertible_measurement_coordinates(self):
        covariance = np.array([[2.0, 0.7], [0.7, 1.4]])
        innovation = np.array([4.0, -1.5])
        transform = np.array([[1.2, -0.3], [0.4, 1.8]])

        shaped, _ = shape_innovation(innovation, covariance, 2.5, "radial")
        transformed_shaped, _ = shape_innovation(
            transform @ innovation,
            transform @ covariance @ transform.T,
            2.5,
            "radial",
        )

        np.testing.assert_allclose(
            transformed_shaped, transform @ shaped, rtol=1e-12, atol=1e-12
        )

    def test_componentwise_mode_preserves_existing_pseudo_huber_rule(self):
        covariance = np.diag([4.0, 0.25])
        innovation = np.array([8.0, -2.0])
        sigma = np.sqrt(np.diag(covariance))
        expected_weight = 1.0 / np.sqrt(1.0 + (innovation / (2.5 * sigma)) ** 2)

        shaped, matrix = shape_innovation(
            innovation, covariance, 2.5, "componentwise"
        )

        np.testing.assert_allclose(shaped, expected_weight * innovation)
        np.testing.assert_allclose(matrix, np.diag(expected_weight))

    def test_radial_influence_is_bounded_in_whitened_norm(self):
        covariance = np.array([[3.0, 0.8], [0.8, 1.0]])
        innovation = np.array([1e6, -2e6])
        gamma = 2.5

        shaped, _ = shape_innovation(innovation, covariance, gamma, "radial")
        whitened_norm = np.linalg.norm(
            np.linalg.solve(np.linalg.cholesky(covariance), shaped)
        )

        self.assertLessEqual(whitened_norm, gamma + 1e-9)

    def test_invalid_mode_and_scale_are_rejected(self):
        covariance = np.eye(2)
        innovation = np.ones(2)
        with self.assertRaises(ValueError):
            shape_innovation(innovation, covariance, 0.0, "radial")
        with self.assertRaises(ValueError):
            shape_innovation(innovation, covariance, 2.5, "unknown")

    def test_adaptive_beta_disabled_preserves_fixed_gain_recursion(self):
        dynamics, channel, _ = build_scenarios()["Step"]
        data = simulate_plant(dynamics, 81234, channel)
        default = RJSIEKF(Qd=0.005, beta=0.3).run(data)
        disabled = RJSIEKF(
            Qd=0.005, beta=0.3, adaptive_beta=False
        ).run(data)

        np.testing.assert_array_equal(default["xhat"], disabled["xhat"])
        np.testing.assert_array_equal(default["dhat"], disabled["dhat"])
        np.testing.assert_array_equal(default["Pd"], disabled["Pd"])
        np.testing.assert_array_equal(disabled["beta"], np.full(1001, 0.3))

    def test_adaptive_beta_is_bounded_and_records_trigger_statistic(self):
        dynamics, channel, _ = build_scenarios()["Step"]
        data = simulate_plant(dynamics, 81234, channel)
        result = RJSIEKF(
            Qd=0.005,
            beta=0.3,
            adaptive_beta=True,
            beta_max=0.7,
            cusum_reference=0.5,
            cusum_threshold=0.001,
            adaptive_hold_steps=5,
        ).run(data)

        active = np.flatnonzero(result["beta"][1:] > 0.3)
        self.assertGreaterEqual(len(active), 5)
        np.testing.assert_array_equal(active[:5], np.arange(active[0], active[0] + 5))
        self.assertTrue(np.all(result["beta"] >= 0.3))
        self.assertTrue(np.all(result["beta"] <= 0.7))
        self.assertTrue(np.all(result["cusum"] >= 0.0))

    def test_invalid_adaptive_beta_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            RJSIEKF(beta=0.5, beta_max=0.4, adaptive_beta=True)
        with self.assertRaises(ValueError):
            RJSIEKF(cusum_reference=-0.1)
        with self.assertRaises(ValueError):
            RJSIEKF(cusum_threshold=0.0)
        with self.assertRaises(ValueError):
            RJSIEKF(adaptive_hold_steps=0)

    def test_fixed_beta_one_is_not_limited_by_unused_adaptive_ceiling(self):
        fixed = RJSIEKF(beta=1.0, beta_max=0.7)
        self.assertEqual(fixed.beta, 1.0)
        with self.assertRaises(ValueError):
            RJSIEKF(beta=1.0, beta_max=0.7, adaptive_beta=True)


if __name__ == "__main__":
    unittest.main()
