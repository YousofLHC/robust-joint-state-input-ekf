import unittest

from generate_phase2_confirmatory_registry import (
    generate_registry,
    serialize_registry,
    validate_registry_rows,
)


class ConfirmatoryRegistryTests(unittest.TestCase):
    def test_small_registry_is_reproducible_valid_and_serializes_stably(self):
        first = generate_registry(replicates_per_cell=2, entropy=912345)
        second = generate_registry(replicates_per_cell=2, entropy=912345)

        self.assertEqual(first, second)
        self.assertEqual(serialize_registry(first), serialize_registry(second))
        validate_registry_rows(first, replicates_per_cell=2)

    def test_duplicate_seed_is_rejected(self):
        rows = generate_registry(replicates_per_cell=1, entropy=772211)
        rows[0]["simulation_seed"] = rows[0]["profile_seed"]

        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_registry_rows(rows, replicates_per_cell=1)

    def test_missing_replicate_is_rejected(self):
        rows = generate_registry(replicates_per_cell=2, entropy=334455)
        rows.pop()

        with self.assertRaisesRegex(ValueError, "missing"):
            validate_registry_rows(rows, replicates_per_cell=2)


if __name__ == "__main__":
    unittest.main()
