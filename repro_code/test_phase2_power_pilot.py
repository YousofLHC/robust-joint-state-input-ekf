import unittest

import numpy as np

from run_phase2_power_pilot import (
    MAX_ABS_INPUT,
    MIN_DWELL_STEPS,
    MIN_LEVEL_CHANGE,
    N_CHANGES,
    _required_n,
    generate_input_profile,
)


class Phase2PowerPilotTests(unittest.TestCase):
    def test_profile_is_reproducible_and_obeys_registered_bounds(self):
        first = generate_input_profile(817263)
        second = generate_input_profile(817263)

        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[1], second[1])
        self.assertEqual(first[2], second[2])

        profile, change_steps, levels = first
        self.assertEqual(len(change_steps), N_CHANGES)
        self.assertEqual(len(levels), N_CHANGES + 1)
        self.assertTrue(np.all(np.abs(profile) <= MAX_ABS_INPUT))
        self.assertTrue(
            all(
                right - left >= MIN_DWELL_STEPS
                for left, right in zip([0, *change_steps], [*change_steps, len(profile)])
            )
        )
        self.assertTrue(
            all(
                abs(right - left) >= MIN_LEVEL_CHANGE
                for left, right in zip(levels, levels[1:])
            )
        )
        self.assertEqual(
            np.flatnonzero(np.diff(profile) != 0).tolist(),
            [step - 1 for step in change_steps],
        )

    def test_power_sample_size_grows_with_noise_and_smaller_effect(self):
        alpha = 0.05 / 4
        n_small_effect = _required_n(0.10, np.log1p(0.02), alpha, 0.80)
        n_large_effect = _required_n(0.10, np.log1p(0.10), alpha, 0.80)
        n_high_variance = _required_n(0.20, np.log1p(0.05), alpha, 0.80)
        n_low_variance = _required_n(0.10, np.log1p(0.05), alpha, 0.80)

        self.assertGreater(n_small_effect, n_large_effect)
        self.assertGreater(n_high_variance, n_low_variance)


if __name__ == "__main__":
    unittest.main()
