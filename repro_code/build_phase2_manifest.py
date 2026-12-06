"""Create or verify the source/data hashes for the frozen Phase 2 protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
CONFIG_PATH = ROOT / "phase2_confirmatory_config.json"
MANIFEST_PATH = (
    REPO_ROOT / "protocols" / "phase2_confirmatory_manifest.json"
)
FROZEN_FILES = (
    ".gitattributes",
    "protocols/phase2_confirmatory_protocol.md",
    "repro_code/core.py",
    "repro_code/run_phase2_power_pilot.py",
    "repro_code/generate_phase2_confirmatory_registry.py",
    "repro_code/run_phase2_confirmatory.py",
    "repro_code/analyze_phase2_confirmatory.py",
    "repro_code/phase2_confirmatory_config.json",
    "repro_code/build_phase2_manifest.py",
    "repro_code/test_phase2_manifest.py",
    "repro_code/test_phase2_confirmatory_registry.py",
    "repro_code/test_phase2_confirmatory_analysis.py",
    "repro_code/test_phase2_power_pilot.py",
    "repro_code/test_robust_innovation.py",
    "repro_code/test_cholupdate.py",
    "data/phase2_confirmatory_seed_registry.csv",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_manifest() -> dict:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {
        "protocol_version": config["protocol_version"],
        "protocol_tag": config["protocol_tag"],
        "seed_entropy": config["seed_entropy"],
        "replicates_per_cell": config["replicates_per_cell"],
        "registry_row_count": len(config["cells"]) * config["replicates_per_cell"],
        "sha256": {
            relative: _sha256(REPO_ROOT / relative)
            for relative in FROZEN_FILES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true",
                      help="write the manifest only if it does not exist")
    mode.add_argument("--refresh", action="store_true",
                      help="replace a pre-freeze manifest after input changes")
    mode.add_argument("--check", action="store_true",
                      help="compare current frozen inputs against the manifest")
    args = parser.parse_args()
    expected = expected_manifest()

    if args.write or args.refresh:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        mode = "x" if args.write else "w"
        with MANIFEST_PATH.open(mode, encoding="utf-8", newline="\n") as stream:
            json.dump(expected, stream, indent=2, sort_keys=True)
            stream.write("\n")
        action = "Wrote" if args.write else "Refreshed"
        print(f"{action} manifest: {MANIFEST_PATH}")
        return

    actual = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if actual != expected:
        raise SystemExit("Frozen Phase 2 manifest does not match current inputs")
    print(f"Frozen Phase 2 hashes verified: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
