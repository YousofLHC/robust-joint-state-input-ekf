import unittest
import json
from pathlib import Path

from analyze_phase2_confirmatory import analyze_trials, holm_adjust
from run_phase2_confirmatory import (
    AUTHORIZATION_VALUE,
    require_execution_authorization,
    validate_config,
)


CELLS = (
    "full_gaussian",
    "full_outlier",
    "position_gaussian",
    "position_outlier",
)
METHODS = ("RJSI-EKF-robust", "RJSI-EKF-Gaussian", "AEKF-AUG")


def make_complete_rows(replicates=4):
    rows = []
    for cell_index, cell in enumerate(CELLS):
        for replicate in range(replicates):
            base = 1.0 + 0.01 * replicate + 0.02 * cell_index
            values = {
                "RJSI-EKF-robust": (
                    base * (0.97 if cell.endswith("_outlier") else 1.0),
                    base * 0.8,
                    base * 0.2,
                ),
                "RJSI-EKF-Gaussian": (base, base * 0.82, base * 0.21),
                "AEKF-AUG": (base * 1.1, base * 0.9, base * 0.25),
            }
            for method in METHODS:
                input_value, position_value, velocity_value = values[method]
                rows.append({
                    "cell": cell,
                    "replicate": replicate,
                    "method": method,
                    "status": "completed",
                    "usable": "1",
                    "input_rmse": input_value,
                    "position_rmse": position_value,
                    "velocity_rmse": velocity_value,
                })
    return rows


class ConfirmatoryAnalysisTests(unittest.TestCase):
    def test_holm_adjustment_preserves_original_order(self):
        self.assertEqual(
            holm_adjust([0.01, 0.04, 0.03]),
            [0.03, 0.06, 0.06],
        )

    def test_complete_dummy_campaign_returns_all_predeclared_cells(self):
        result = analyze_trials(make_complete_rows(), expected_replicates=4)

        self.assertEqual(result["status"], "complete")
        self.assertEqual(len(result["primary"]), 4)
        self.assertEqual(len(result["secondary"]), 8)
        self.assertEqual(len(result["descriptive_aekf_aug"]), 12)
        self.assertTrue(all(item["status"] == "complete" for item in result["primary"]))
        self.assertIsNotNone(result["primary"][0]["equivalence"]["tost_p_holm"])

    def test_incomplete_primary_contrast_counts_as_one_in_holm_family(self):
        rows = make_complete_rows()
        failing = next(
            row for row in rows
            if row["cell"] == "position_outlier"
            and row["replicate"] == 2
            and row["method"] == "RJSI-EKF-robust"
        )
        failing.update({"status": "exception", "usable": "0", "input_rmse": ""})

        result = analyze_trials(rows, expected_replicates=4)
        position_outlier = result["primary"][3]
        self.assertIsNone(position_outlier["superiority_test"]["p"])
        self.assertEqual(position_outlier["superiority_test"]["p_holm"], 1.0)
        self.assertIsNotNone(result["primary"][0]["superiority_test"]["p_holm"])

    def test_primary_failure_blocks_inference_but_keeps_complete_pair_description(self):
        rows = make_complete_rows()
        failing = next(
            row for row in rows
            if row["cell"] == "position_outlier"
            and row["replicate"] == 2
            and row["method"] == "RJSI-EKF-robust"
        )
        failing.update({
            "status": "exception",
            "usable": "0",
            "input_rmse": "",
        })

        result = analyze_trials(rows, expected_replicates=4)
        cell = next(
            item for item in result["primary"]
            if item["cell"] == "position_outlier"
        )

        self.assertEqual(cell["status"], "inconclusive_failures")
        self.assertEqual(cell["complete_pair_descriptive"]["n"], 3)
        self.assertIsNone(cell["superiority_test"]["p"])
        self.assertIsNone(cell["noninferiority_test"]["p"])

    def test_missing_registered_replicate_is_incomplete_not_successful(self):
        rows = [
            row for row in make_complete_rows()
            if not (
                row["cell"] == "full_gaussian"
                and row["replicate"] == 3
            )
        ]

        result = analyze_trials(rows, expected_replicates=4)
        cell = result["primary"][0]

        self.assertEqual(cell["status"], "incomplete")
        self.assertEqual(cell["missing_replicates"], [3])
        self.assertIsNone(cell["superiority_test"]["p"])

    def test_missing_descriptive_row_marks_trial_table_incomplete(self):
        rows = [
            row for row in make_complete_rows()
            if not (
                row["cell"] == "full_gaussian"
                and row["replicate"] == 0
                and row["method"] == "AEKF-AUG"
            )
        ]

        result = analyze_trials(rows, expected_replicates=4)

        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(
            result["missing_trial_rows"],
            [{"cell": "full_gaussian", "replicate": 0, "method": "AEKF-AUG"}],
        )

    def test_duplicate_trial_key_is_rejected(self):
        rows = make_complete_rows()
        rows.append(dict(rows[0]))

        with self.assertRaisesRegex(ValueError, "Duplicate"):
            analyze_trials(rows, expected_replicates=4)

    def test_execution_requires_flag_and_exact_authorization(self):
        with self.assertRaises(PermissionError):
            require_execution_authorization(False, AUTHORIZATION_VALUE)
        with self.assertRaises(PermissionError):
            require_execution_authorization(True, "yes")

        require_execution_authorization(True, AUTHORIZATION_VALUE)

    def test_config_matches_frozen_design(self):
        config_path = Path(__file__).with_name("phase2_confirmatory_config.json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        validate_config(config)
        config["replicates_per_cell"] -= 1
        with self.assertRaisesRegex(ValueError, "configuration"):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
