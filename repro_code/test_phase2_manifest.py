import unittest

from build_phase2_manifest import FROZEN_FILES, expected_manifest


class Phase2ManifestTests(unittest.TestCase):
    def test_manifest_covers_complete_frozen_input_set(self):
        manifest = expected_manifest()

        self.assertEqual(set(manifest["sha256"]), set(FROZEN_FILES))
        self.assertEqual(manifest["registry_row_count"], 10264)
        self.assertEqual(manifest["protocol_tag"], "phase2-confirmatory-v1.0")
        self.assertTrue(
            all(len(digest) == 64 for digest in manifest["sha256"].values())
        )


if __name__ == "__main__":
    unittest.main()
