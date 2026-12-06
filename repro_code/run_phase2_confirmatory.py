"""Guarded Phase 2 runner; do not invoke without a frozen tag and explicit approval."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import numpy as np

from analyze_phase2_confirmatory import analyze_trials
from core import (
    AEKFAug,
    RJSIEKF,
    input_rmse,
    position_rmse,
    run_filter_with_status,
    simulate_plant,
    velocity_rmse,
)
from generate_phase2_confirmatory_registry import (
    CONFIRMATORY_ENTROPY,
    FIELDS as REGISTRY_FIELDS,
    REPLICATES_PER_CELL,
    generate_registry,
    serialize_registry,
    validate_registry_rows,
)
from run_phase2_power_pilot import CELLS, N_STEPS, generate_input_profile


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
CONFIG_PATH = ROOT / "phase2_confirmatory_config.json"
MANIFEST_PATH = REPO_ROOT / "protocols" / "phase2_confirmatory_manifest.json"
PROTOCOL_PATH = REPO_ROOT / "protocols" / "phase2_confirmatory_protocol.md"
REGISTRY_PATH = REPO_ROOT / "data" / "phase2_confirmatory_seed_registry.csv"
TRIALS_PATH = REPO_ROOT / "data" / "phase2_confirmatory_trials.csv"
RUN_DIR = REPO_ROOT / "data" / "phase2_confirmatory"
EVENTS_PATH = RUN_DIR / "events.jsonl"
RUN_MANIFEST_PATH = RUN_DIR / "run_manifest.json"
AUTHORIZATION_VALUE = "I_APPROVE_PHASE2_CONFIRMATORY_EXECUTION"
TRIAL_FIELDS = (
    "cell",
    "replicate",
    "method",
    "attempt",
    "profile_seed",
    "simulation_seed",
    "dataset_sha256",
    "input_rmse",
    "position_rmse",
    "velocity_rmse",
    "status",
    "usable",
    "completed_steps",
    "failure_step",
    "exception_type",
    "exception_message",
    "warning_log",
)
METHOD_NAMES = (
    "RJSI-EKF-robust",
    "RJSI-EKF-Gaussian",
    "AEKF-AUG",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_execution_authorization(
    execute_flag: bool,
    authorization_value: str | None,
) -> None:
    if not execute_flag:
        raise PermissionError(
            "Execution requires --execute-confirmatory; preflight alone does not run filters."
        )
    if authorization_value != AUTHORIZATION_VALUE:
        raise PermissionError(
            "Set RJSI_CONFIRMATORY_AUTHORIZATION to the exact researcher-approval value "
            "only after separately authorizing the frozen campaign."
        )


def _git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def verify_frozen_gate(
    manifest_path: Path = MANIFEST_PATH,
    require_clean_worktree: bool = True,
    allow_run_outputs: bool = False,
) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_tag = manifest["protocol_tag"]
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    validate_config(config)
    if config["protocol_tag"] != expected_tag:
        raise RuntimeError("Manifest and configuration protocol tags disagree")
    head = _git("rev-parse", "HEAD")
    tags_at_head = _git("tag", "--points-at", "HEAD").splitlines()
    if expected_tag not in tags_at_head:
        raise RuntimeError(f"HEAD is not tagged with required tag {expected_tag}")
    if require_clean_worktree:
        dirty_lines = _git(
            "status", "--porcelain", "--untracked-files=all"
        ).splitlines()
        allowed_outputs = {
            "data/phase2_confirmatory_trials.csv",
            "data/phase2_confirmatory/analysis.json",
            "data/phase2_confirmatory/events.jsonl",
            "data/phase2_confirmatory/run_manifest.json",
        } if allow_run_outputs else set()
        unexpected = [
            line for line in dirty_lines
            if line[3:].replace("\\", "/") not in allowed_outputs
        ]
        if unexpected:
            raise RuntimeError(
                "Worktree has changes outside preserved run outputs: "
                + "; ".join(unexpected[:5])
            )

    verified = {}
    for relative_path, expected_hash in manifest["sha256"].items():
        file_path = REPO_ROOT / relative_path
        actual_hash = sha256_file(file_path)
        if actual_hash != expected_hash:
            raise RuntimeError(f"Frozen file hash mismatch: {relative_path}")
        verified[relative_path] = actual_hash
    return {
        "protocol_tag": expected_tag,
        "commit": head,
        "verified_sha256": verified,
        "registry_sha256": sha256_file(REGISTRY_PATH),
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
    }


def validate_config(config: dict) -> None:
    expected_cells = [
        {"name": name, "pos_only": bool(pos_only), "contaminated": bool(contaminated)}
        for name, pos_only, contaminated in CELLS
    ]
    if (
        config.get("protocol_version") != "1.0"
        or config.get("protocol_tag") != "phase2-confirmatory-v1.0"
        or config.get("seed_entropy") != CONFIRMATORY_ENTROPY
        or config.get("replicates_per_cell") != REPLICATES_PER_CELL
        or config.get("simulation_steps") != N_STEPS
        or config.get("cells") != expected_cells
        or config.get("outlier_probability") != 0.05
        or config.get("outlier_sigma_multiplier") != 8.0
        or config.get("primary_endpoint") != "input_rmse"
        or config.get("primary_metric_alignment") != "dhat[k+1] versus d_phys[k]"
        or config.get("primary_contrasts") != len(CELLS)
        or config.get("secondary_contrasts") != 2 * len(CELLS)
        or config.get("alpha_family") != 0.05
        or config.get("target_power") != 0.8
        or config.get("planning_effect_ratio") != 1.05
        or config.get("planning_sd") != 0.7395746123871602
        or config.get("equivalence_ratio_margin") != 1.05
        or config.get("noninferiority_ratio_margin") != 1.05
    ):
        raise ValueError("Confirmatory configuration differs from the frozen design")
    expected_estimators = {
        "robust": {
            "name": "RJSI-EKF-robust",
            "class": "RJSIEKF",
            "Qd": 0.005,
            "beta": 0.3,
            "robust": True,
            "gamma": 2.5,
            "robust_mode": "componentwise",
        },
        "gaussian": {
            "name": "RJSI-EKF-Gaussian",
            "class": "RJSIEKF",
            "Qd": 0.005,
            "beta": 0.3,
            "robust": False,
            "gamma": 2.5,
            "robust_mode": "componentwise",
        },
        "descriptive": {
            "name": "AEKF-AUG",
            "class": "AEKFAug",
            "Qd": 0.005,
        },
    }
    if config.get("estimators") != expected_estimators:
        raise ValueError("Estimator settings differ from the frozen protocol")


def _read_registry() -> list[dict]:
    with REGISTRY_PATH.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != REGISTRY_FIELDS:
            raise ValueError("Confirmatory registry has an unexpected schema")
        rows = list(reader)
    expected_count = 4 * 2566
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} registry rows, found {len(rows)}")
    parsed = [
        {
            **row,
            "replicate": int(row["replicate"]),
            "profile_seed": int(row["profile_seed"]),
            "simulation_seed": int(row["simulation_seed"]),
            "pos_only": int(row["pos_only"]),
            "contaminated": int(row["contaminated"]),
        }
        for row in rows
    ]
    validate_registry_rows(parsed)
    if REGISTRY_PATH.read_bytes() != serialize_registry(parsed):
        raise ValueError("Registry bytes differ from deterministic serialization")
    if generate_registry() != parsed:
        raise ValueError("Registry differs from deterministic seed regeneration")
    return parsed


def _dataset_digest(data: dict) -> str:
    digest = hashlib.sha256()
    for name in sorted(data):
        value = data[name]
        digest.update(name.encode("utf-8"))
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())
        else:
            digest.update(json.dumps(value, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load_existing_trials(resume: bool) -> dict[tuple[str, int, str], dict]:
    if not TRIALS_PATH.exists():
        return {}
    if not resume:
        raise FileExistsError(
            f"{TRIALS_PATH} already exists; use --resume to preserve and continue it."
        )
    with TRIALS_PATH.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != TRIAL_FIELDS:
            raise ValueError("Existing trial results have an unexpected schema")
        rows = list(reader)
    completed = {}
    for row in rows:
        key = (row["cell"], int(row["replicate"]), row["method"])
        if key in completed:
            raise ValueError(f"Duplicate stored trial result: {key}")
        completed[key] = row
    return completed


def _validate_existing_trials(
    previous: dict[tuple[str, int, str], dict],
    registry: list[dict],
    methods: tuple[str, ...] = METHOD_NAMES,
) -> None:
    registry_by_unit = {
        (row["cell"], row["replicate"]): row for row in registry
    }
    valid_keys = {
        (row["cell"], row["replicate"], method)
        for row in registry for method in methods
    }
    hashes_by_unit: dict[tuple[str, int], set[str]] = {}
    for key, result in previous.items():
        if key not in valid_keys:
            raise ValueError(f"Existing output has a result outside the registry: {key}")
        cell, replicate, _ = key
        registry_row = registry_by_unit[(cell, replicate)]
        if (
            int(result["profile_seed"]) != registry_row["profile_seed"]
            or int(result["simulation_seed"]) != registry_row["simulation_seed"]
        ):
            raise ValueError(f"Existing output seed mismatch for {key}")
        if int(result["attempt"]) < 1:
            raise ValueError(f"Invalid attempt count for {key}")
        hashes_by_unit.setdefault((cell, replicate), set()).add(
            result["dataset_sha256"]
        )
    if any(len(hashes) != 1 for hashes in hashes_by_unit.values()):
        raise ValueError("Estimator rows in a replicate do not share one dataset hash")


def _append_trial_row(row: dict) -> None:
    TRIALS_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not TRIALS_PATH.exists()
    with TRIALS_PATH.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRIAL_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def _make_estimator(method: str, pos_only: bool, config: dict):
    if method == "RJSI-EKF-robust":
        settings = config["estimators"]["robust"]
        return RJSIEKF(
            pos_only=pos_only,
            Qd=settings["Qd"],
            beta=settings["beta"],
            robust=settings["robust"],
            gamma=settings["gamma"],
            robust_mode=settings["robust_mode"],
        )
    if method == "RJSI-EKF-Gaussian":
        settings = config["estimators"]["gaussian"]
        return RJSIEKF(
            pos_only=pos_only,
            Qd=settings["Qd"],
            beta=settings["beta"],
            robust=settings["robust"],
            gamma=settings["gamma"],
            robust_mode=settings["robust_mode"],
        )
    if method == "AEKF-AUG":
        settings = config["estimators"]["descriptive"]
        return AEKFAug(pos_only=pos_only, Qd=settings["Qd"])
    raise ValueError(f"Unexpected method: {method}")


def run_campaign(resume: bool = False) -> dict:
    gate = verify_frozen_gate(allow_run_outputs=resume)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    registry = _read_registry()
    previous = _load_existing_trials(resume)
    _validate_existing_trials(previous, registry)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    run_manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_tag": gate["protocol_tag"],
        "commit": gate["commit"],
        "hashes": gate["verified_sha256"],
        "registry_sha256": gate["registry_sha256"],
        "config_sha256": sha256_file(CONFIG_PATH),
        "environment": _environment_record(),
        "resume": resume,
        "status": "running",
    }
    if RUN_MANIFEST_PATH.exists():
        if not resume:
            raise FileExistsError(f"Existing run manifest: {RUN_MANIFEST_PATH}")
        old_manifest = json.loads(RUN_MANIFEST_PATH.read_text(encoding="utf-8"))
        for key in ("protocol_tag", "commit", "hashes", "registry_sha256", "config_sha256"):
            if old_manifest.get(key) != run_manifest.get(key):
                raise RuntimeError(f"Resume manifest mismatch for {key}")
        if old_manifest.get("environment") != run_manifest["environment"]:
            raise RuntimeError(
                "Resume environment differs from the original run; refusing to mix outputs."
            )
        run_manifest["started_utc"] = old_manifest["started_utc"]
        run_manifest["resumed_utc"] = datetime.now(timezone.utc).isoformat()
    else:
        if resume:
            raise FileNotFoundError(
                "Cannot resume without the original run manifest."
            )
    RUN_MANIFEST_PATH.write_text(
        json.dumps(run_manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    methods = list(METHOD_NAMES)
    event_starts: dict[tuple[str, int, str], int] = {}
    for event in _read_events():
        if event.get("event") == "started":
            key = (
                event["cell"],
                int(event["replicate"]),
                event["method"],
            )
            event_starts[key] = event_starts.get(key, 0) + 1
    registry_by_unit = {
        (row["cell"], row["replicate"]): row for row in registry
    }
    for (cell, replicate), registry_row in registry_by_unit.items():
        unit = (cell, replicate)
        if all((cell, replicate, method) in previous for method in methods):
            continue
        d_arr, change_steps, levels = generate_input_profile(
            registry_row["profile_seed"]
        )
        if (
            json.loads(registry_row["change_steps"]) != change_steps
            or json.loads(registry_row["input_levels_mps2"]) != levels
        ):
            raise RuntimeError(f"Input profile metadata mismatch for {unit}")
        cell_config = next(
            item for item in config["cells"] if item["name"] == cell
        )
        channel = {"pos_only": cell_config["pos_only"]}
        if cell_config["contaminated"]:
            channel["contamination"] = (
                config["outlier_probability"],
                config["outlier_sigma_multiplier"],
            )
        data = simulate_plant(
            d_arr, seed=registry_row["simulation_seed"], channel=channel
        )
        dataset_sha256 = _dataset_digest(data)
        prior_hashes = {
            previous[(cell, replicate, method)]["dataset_sha256"]
            for method in methods
            if (cell, replicate, method) in previous
        }
        if prior_hashes and prior_hashes != {dataset_sha256}:
            raise RuntimeError(
                f"Regenerated observations differ from stored results for {unit}"
            )
        _append_jsonl(EVENTS_PATH, {
            "event": "dataset_ready",
            "utc": datetime.now(timezone.utc).isoformat(),
            "cell": cell,
            "replicate": replicate,
            "dataset_sha256": dataset_sha256,
        })

        for method in methods:
            key = (cell, replicate, method)
            if key in previous:
                continue
            attempt = event_starts.get(key, 0) + 1
            event_starts[key] = attempt
            _append_jsonl(EVENTS_PATH, {
                "event": "started",
                "utc": datetime.now(timezone.utc).isoformat(),
                "cell": cell,
                "replicate": replicate,
                "method": method,
                "attempt": attempt,
                "dataset_sha256": dataset_sha256,
            })
            try:
                estimator = _make_estimator(
                    method, bool(cell_config["pos_only"]), config
                )
                result, diagnostics = run_filter_with_status(estimator, data)
            except Exception as exc:
                result = {}
                diagnostics = {
                    "status": "exception",
                    "usable": False,
                    "completed_steps": 0,
                    "failure_step": 0,
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "warning_log": "",
                }
            after_digest = _dataset_digest(data)
            if after_digest != dataset_sha256:
                raise RuntimeError(
                    f"Estimator modified shared dataset for {unit}, {method}"
                )
            usable = bool(
                diagnostics["usable"]
                and diagnostics["status"] == "completed"
            )
            metrics = {
                "input_rmse": "",
                "position_rmse": "",
                "velocity_rmse": "",
            }
            if diagnostics["usable"]:
                try:
                    if result.get("dhat") is not None:
                        metrics["input_rmse"] = input_rmse(
                            data["d_phys"], result["dhat"]
                        )
                    if result.get("xhat") is not None:
                        metrics["position_rmse"] = position_rmse(
                            data["x_hist"], result["xhat"]
                        )
                        metrics["velocity_rmse"] = velocity_rmse(
                            data["x_hist"], result["xhat"]
                        )
                except Exception as exc:
                    metrics = {
                        "input_rmse": "",
                        "position_rmse": "",
                        "velocity_rmse": "",
                    }
                    diagnostics["status"] = "metric_error"
                    diagnostics["usable"] = False
                    diagnostics["exception_type"] = type(exc).__name__
                    diagnostics["exception_message"] = str(exc)
                    usable = False
            row = {
                "cell": cell,
                "replicate": replicate,
                "method": method,
                "attempt": attempt,
                "profile_seed": registry_row["profile_seed"],
                "simulation_seed": registry_row["simulation_seed"],
                "dataset_sha256": dataset_sha256,
                **metrics,
                "status": diagnostics["status"],
                "usable": int(usable),
                "completed_steps": diagnostics["completed_steps"],
                "failure_step": (
                    "" if diagnostics["failure_step"] is None
                    else diagnostics["failure_step"]
                ),
                "exception_type": diagnostics["exception_type"],
                "exception_message": diagnostics["exception_message"],
                "warning_log": diagnostics["warning_log"],
            }
            _append_trial_row(row)
            _append_jsonl(EVENTS_PATH, {
                "event": "finished",
                "utc": datetime.now(timezone.utc).isoformat(),
                "cell": cell,
                "replicate": replicate,
                "method": method,
                "attempt": attempt,
                "status": diagnostics["status"],
                "usable": usable,
                "dataset_sha256": dataset_sha256,
            })
            previous[key] = row

    with TRIALS_PATH.open(newline="", encoding="utf-8") as stream:
        trial_rows = list(csv.DictReader(stream))
    analysis = analyze_trials(
        trial_rows,
        expected_replicates=int(config["replicates_per_cell"]),
    )
    analysis_path = RUN_DIR / "analysis.json"
    analysis_path.write_text(
        json.dumps(analysis, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    run_manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    run_manifest["status"] = (
        "completed" if len(previous) == len(registry) * len(methods)
        else "incomplete"
    )
    run_manifest["trial_rows"] = len(trial_rows)
    run_manifest["analysis_status"] = analysis["status"]
    RUN_MANIFEST_PATH.write_text(
        json.dumps(run_manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return run_manifest


def _read_events() -> list[dict]:
    if not EVENTS_PATH.exists():
        return []
    events = []
    with EVENTS_PATH.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                events.append(json.loads(line))
    return events


def _environment_record() -> dict:
    import scipy

    blas_output = StringIO()
    with redirect_stdout(blas_output):
        np.show_config()
    return {
        "python": sys.version.replace("\n", " "),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "blas_configuration": blas_output.getvalue().strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true",
                      help="verify frozen hashes, tag, registry, and worktree; never run filters")
    mode.add_argument("--execute-confirmatory", action="store_true",
                      help="execute only after independent researcher authorization")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.preflight:
        gate = verify_frozen_gate()
        rows = _read_registry()
        print(json.dumps({
            "status": "preflight_passed",
            "registry_rows": len(rows),
            "protocol_tag": gate["protocol_tag"],
            "commit": gate["commit"],
            "registry_sha256": gate["registry_sha256"],
            "confirmatory_runs_started": False,
        }, indent=2))
        return

    require_execution_authorization(
        args.execute_confirmatory,
        os.environ.get("RJSI_CONFIRMATORY_AUTHORIZATION"),
    )
    result = run_campaign(resume=args.resume)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
