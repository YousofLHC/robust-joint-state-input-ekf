import unittest

import numpy as np

from core import (
    DT,
    H_FULL,
    N_STEPS,
    PD0,
    R_BASE,
    RJSIEKF,
    X0_TRUE,
    f_fun,
    G4,
    d_ramp_arr,
    d_step_arr,
    detection_delays,
    is_step_profile,
    input_coverage,
    input_rmse,
    run_filter_with_status,
    sinusoid_lag_amp,
    trajectory_for_output,
)


class InputTimeAlignmentTests(unittest.TestCase):
    def test_input_rmse_uses_post_measurement_estimate_for_each_transition(self):
        d_true = np.array([0.0, 0.5, -0.3])
        dhat = np.array([99.0, 0.0, 0.5, -0.3])

        self.assertEqual(input_rmse(d_true, dhat), 0.0)

    def test_input_coverage_uses_covariance_from_the_same_update(self):
        d_true = np.array([0.0, 0.5, -0.3])
        dhat = np.array([99.0, 0.0, 0.5, -0.3])
        pd = np.array([0.0, 0.01, 0.01, 0.01])

        self.assertEqual(input_coverage(d_true, dhat, pd), 1.0)

    def test_initial_input_covariance_is_recorded_at_prior_index(self):
        result = RJSIEKF(Qd=0.005, beta=0.3).run(
            {
                "y": np.zeros((N_STEPS, 3)),
                "R_filters": np.repeat(R_BASE[None, :, :], N_STEPS, axis=0),
            }
        )
        self.assertEqual(result["Pd"][0], PD0)

    def test_detection_delay_excludes_stale_pre_transition_estimate(self):
        d_true = np.array([0.0, 1.0, 1.0])
        dhat = np.array([0.0, 1.0, 0.0, 1.0])

        self.assertEqual(detection_delays(d_true, dhat), [2 * DT])

    def test_lag_and_amplitude_use_transition_aligned_estimates(self):
        d_true = np.random.default_rng(42).normal(size=128)
        dhat = np.r_[123.0, d_true]

        lag, amplitude = sinusoid_lag_amp(d_true, dhat)

        self.assertEqual(lag, 0.0)
        self.assertAlmostEqual(amplitude, 1.0)

    def test_positive_lag_means_estimate_is_delayed(self):
        d_true = np.random.default_rng(42).normal(size=128)
        delayed = np.r_[np.repeat(d_true[0], 3), d_true[:-3]]

        lag, _ = sinusoid_lag_amp(d_true, np.r_[0.0, delayed])

        self.assertEqual(lag, 3.0)

    def test_input_metrics_require_initial_estimate_slot(self):
        with self.assertRaises(ValueError):
            input_rmse(np.array([0.0, 1.0]), np.array([0.0, 1.0]))

    def test_deterministic_constant_step_and_ramp_use_transition_indexing(self):
        step = d_step_arr()
        ramp = d_ramp_arr()
        profiles = (np.full(N_STEPS, 0.5), step, ramp)
        step_result = None

        for d_true in profiles:
            x = X0_TRUE.copy()
            x_hist = np.zeros((N_STEPS + 1, 4))
            x_hist[0] = x
            y = np.zeros((N_STEPS, 3))
            for k in range(N_STEPS):
                x = f_fun(x) + G4[:, 0] * d_true[k]
                x_hist[k + 1] = x
                y[k] = H_FULL @ x

            data = {
                "x_hist": x_hist,
                "y": y,
                "R_filters": np.repeat(R_BASE[None, :, :], N_STEPS, axis=0),
                "pos_only": False,
            }
            result = RJSIEKF(Qd=0.005, beta=0.3).run(data)
            expected = np.sqrt(np.mean((result["dhat"][1:] - d_true) ** 2))
            self.assertAlmostEqual(input_rmse(d_true, result["dhat"]), expected)
            self.assertEqual(result["dhat"][0], 0.0)
            if d_true is step:
                step_result = result

        self.assertIsNotNone(step_result)
        self.assertGreater(step_result["dhat"][101], step_result["dhat"][100])
        self.assertTrue(is_step_profile(step))
        self.assertFalse(is_step_profile(ramp))

    def test_filter_exception_is_reported_without_freezing_the_partial_trace(self):
        class FailingFilter(RJSIEKF):
            def step(self, k, yk, Rk=None):
                if k == 3:
                    raise RuntimeError("forced audit failure")
                super().step(k, yk, Rk)

        data = {
            "y": np.zeros((N_STEPS, 3)),
            "R_filters": np.repeat(R_BASE[None, :, :], N_STEPS, axis=0),
        }
        result, diagnostics = run_filter_with_status(FailingFilter(), data)

        self.assertEqual(diagnostics["status"], "exception")
        self.assertFalse(diagnostics["completed"])
        self.assertEqual(diagnostics["failure_step"], 3)
        self.assertEqual(diagnostics["exception_type"], "RuntimeError")
        self.assertEqual(diagnostics["exception_message"], "forced audit failure")
        self.assertTrue(np.all(result["xhat"][4] == 0.0))
        trajectory = trajectory_for_output(result, diagnostics)
        self.assertTrue(np.all(np.isnan(trajectory["xhat"][4:])))
        self.assertTrue(np.all(np.isfinite(trajectory["xhat"][:4])))

    def test_condition_number_warning_is_recorded_without_changing_filter_run(self):
        class ConditionFilter(RJSIEKF):
            def step(self, k, yk, Rk=None):
                if k == 0:
                    self.check_condition(np.diag([1e-14, 1.0]), k, "test matrix")
                super().step(k, yk, Rk)

        data = {
            "y": np.zeros((N_STEPS, 3)),
            "R_filters": np.repeat(R_BASE[None, :, :], N_STEPS, axis=0),
        }
        _, diagnostics = run_filter_with_status(ConditionFilter(), data)

        self.assertTrue(diagnostics["completed"])
        self.assertTrue(diagnostics["condition_warning"])
        self.assertGreaterEqual(diagnostics["max_condition_number"], 1e14)
        self.assertIn("test matrix condition number", diagnostics["warning_log"])


if __name__ == "__main__":
    unittest.main()
