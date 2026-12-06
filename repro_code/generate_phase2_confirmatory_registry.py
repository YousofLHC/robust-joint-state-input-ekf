"""Generate or verify the frozen Phase 2 seed registry; never simulates data."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from run_phase2_power_pilot import (
    CELLS,
    DT,
    MIN_DWELL_STEPS,
    MIN_LEVEL_CHANGE,
    MAX_ABS_INPUT,
    N_CHANGES,
    N_STEPS,
    generate_input_profile,
)


ROOT = Path(__file__).resolve().parent
REGISTRY_PATH = ROOT.parent / "data" / "phase2_confirmatory_seed_registry.csv"
CONFIRMATORY_ENTROPY = 20261207
REPLICATES_PER_CELL = 2566
FIELDS = (
    "cell",
    "replicate",
    "profile_seed",
    "simulation_seed",
    "pos_only",
    "contaminated",
    "change_steps",
    "change_times_s",
    "input_levels_mps2",
)


def _seed64(sequence: np.random.SeedSequence) -> int:
    words = sequence.generate_state(2, dtype=np.uint32)
    return (int(words[0]) << 32) | int(words[1])


def generate_registry(
    replicates_per_cell: int = REPLICATES_PER_CELL,
    entropy: int = CONFIRMATORY_ENTROPY,
) -> list[dict]:
    if replicates_per_cell < 1:
        raise ValueError("replicates_per_cell must be positive")

    n_units = replicates_per_cell * len(CELLS)
    unit_streams = np.random.SeedSequence(entropy).spawn(n_units)
    rows = []
    for cell_index, (cell_name, pos_only, contaminated) in enumerate(CELLS):
        for replicate in range(replicates_per_cell):
            unit_index = cell_index * replicates_per_cell + replicate
            profile_sequence, simulation_sequence = unit_streams[
                unit_index
            ].spawn(2)
            profile_seed = _seed64(profile_sequence)
            simulation_seed = _seed64(simulation_sequence)
            _, change_steps, levels = generate_input_profile(profile_seed)
            rows.append({
                "cell": cell_name,
                "replicate": replicate,
                "profile_seed": profile_seed,
                "simulation_seed": simulation_seed,
                "pos_only": int(pos_only),
                "contaminated": int(contaminated),
                "change_steps": json.dumps(
                    change_steps, separators=(",", ":")
                ),
                "change_times_s": json.dumps(
                    [round(step * DT, 1) for step in change_steps],
                    separators=(",", ":"),
                ),
                "input_levels_mps2": json.dumps(
                    levels, separators=(",", ":")
                ),
            })

    validate_registry_rows(rows, replicates_per_cell)
    return rows


def validate_registry_rows(
    rows: list[dict],
    replicates_per_cell: int = REPLICATES_PER_CELL,
) -> None:
    expected_keys = {
        (cell_name, replicate)
        for cell_name, _, _ in CELLS
        for replicate in range(replicates_per_cell)
    }
    found_keys = [(row["cell"], int(row["replicate"])) for row in rows]
    if len(found_keys) != len(set(found_keys)) or set(found_keys) != expected_keys:
        raise ValueError("Registry has duplicate, missing, or unexpected cell/replicate keys")

    all_seeds = []
    cell_settings = {name: (int(pos_only), int(contaminated))
                     for name, pos_only, contaminated in CELLS}
    for row in rows:
        cell_name = row["cell"]
        if (int(row["pos_only"]), int(row["contaminated"])) != cell_settings[cell_name]:
            raise ValueError(f"Incorrect measurement flags for {cell_name}")

        profile_seed = int(row["profile_seed"])
        simulation_seed = int(row["simulation_seed"])
        if not (0 <= profile_seed < 2**64 and 0 <= simulation_seed < 2**64):
            raise ValueError("Seeds must be unsigned 64-bit integers")
        all_seeds.extend((profile_seed, simulation_seed))

        profile, change_steps, levels = generate_input_profile(profile_seed)
        if json.loads(row["change_steps"]) != change_steps:
            raise ValueError(f"Input change steps do not match profile seed in {cell_name}")
        if json.loads(row["change_times_s"]) != [
            round(step * DT, 1) for step in change_steps
        ]:
            raise ValueError(f"Input change times do not match profile seed in {cell_name}")
        if json.loads(row["input_levels_mps2"]) != levels:
            raise ValueError(f"Input levels do not match profile seed in {cell_name}")
        if (
            len(change_steps) != N_CHANGES
            or len(levels) != N_CHANGES + 1
            or len(profile) != N_STEPS
            or np.any(np.abs(profile) > MAX_ABS_INPUT)
            or any(
                right - left < MIN_DWELL_STEPS
                for left, right in zip(
                    [0, *change_steps], [*change_steps, N_STEPS]
                )
            )
            or any(
                abs(right - left) < MIN_LEVEL_CHANGE
                for left, right in zip(levels, levels[1:])
            )
        ):
            raise ValueError(f"Input profile violates registered bounds in {cell_name}")

    if len(all_seeds) != len(set(all_seeds)):
        raise ValueError("Registry contains a duplicate profile or simulation seed")


def serialize_registry(rows: list[dict]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream, fieldnames=FIELDS, lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true",
                      help="write the registry only if the target does not exist")
    mode.add_argument("--check", action="store_true",
                      help="regenerate in memory and compare byte-for-byte")
    args = parser.parse_args()

    expected = serialize_registry(generate_registry())
    if args.write:
        REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with REGISTRY_PATH.open("xb") as stream:
            stream.write(expected)
        print(f"Wrote {len(expected)} bytes to {REGISTRY_PATH}")
        return

    actual = REGISTRY_PATH.read_bytes()
    if actual != expected:
        raise SystemExit("Registry differs from deterministic regeneration")
    print(f"Registry verified byte-for-byte: {REGISTRY_PATH}")


if __name__ == "__main__":
    main()
