"""Exploratory real-data validation on UrbanNav-HK-Medium-Urban-1.

This is a sensor-adapted RJSI-EKF experiment, not a rerun of the paper's
synthetic planar-robot benchmark. It uses real F9P NMEA position/speed, Xsens
AHRS heading, and SPAN-CPT position/velocity as reference.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Real_Data" / "UrbanNav-HK-Medium-Urban-1"
OUT = Path(__file__).resolve().parent / "results"
GNSS_FILE = "UrbanNav-HK-Medium-Urban-1.ublox.f9p.nmea"
GT_FILE = "UrbanNav_TST_GT_raw.txt"
IMU_FILE = "xsense_imu_medium_urban1.csv"
RINEX_FILE = "gnss_rinex_bundle.zip"
CALIBRATION_FRACTION = 0.10
VALIDATION_FRACTION = 0.20
GAMMA = 2.5
BETA = 0.3
DT_SECONDS = 1.0
Q_STATE_PER_SECOND = np.array([0.1, 0.1, 0.1, 0.1])
Q_INPUT_PER_SECOND = 0.05
INPUT_NOISE_GRID = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4)
BETA_GRID = (0.3, 0.5, 0.75, 1.0)
GAMMA_GRID = (1.5, 2.5, 5.0, 10.0, 20.0)


def wrap_radians(angle: float | np.ndarray) -> float | np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def nmea_degrees(value: str, hemisphere: str) -> float:
    raw = float(value)
    degrees = int(raw // 100)
    result = degrees + (raw - 100 * degrees) / 60.0
    return -result if hemisphere in ("S", "W") else result


def geodetic_to_enu(
    latitude_deg: float,
    longitude_deg: float,
    origin_latitude_deg: float,
    origin_longitude_deg: float,
) -> tuple[float, float]:
    semi_major = 6378137.0
    eccentricity_sq = 6.69437999014e-3

    def ecef(latitude: float, longitude: float) -> np.ndarray:
        lat = math.radians(latitude)
        lon = math.radians(longitude)
        normal = semi_major / math.sqrt(1.0 - eccentricity_sq * math.sin(lat) ** 2)
        return np.array(
            [
                normal * math.cos(lat) * math.cos(lon),
                normal * math.cos(lat) * math.sin(lon),
                normal * (1.0 - eccentricity_sq) * math.sin(lat),
            ]
        )

    lat0 = math.radians(origin_latitude_deg)
    lon0 = math.radians(origin_longitude_deg)
    delta = ecef(latitude_deg, longitude_deg) - ecef(
        origin_latitude_deg, origin_longitude_deg
    )
    east = -math.sin(lon0) * delta[0] + math.cos(lon0) * delta[1]
    north = (
        -math.sin(lat0) * math.cos(lon0) * delta[0]
        - math.sin(lat0) * math.sin(lon0) * delta[1]
        + math.cos(lat0) * delta[2]
    )
    return float(east), float(north)


def parse_ground_truth(path: Path) -> dict[int, dict[str, float | int]]:
    rows: dict[int, dict[str, float | int]] = {}
    with path.open(encoding="ascii") as stream:
        next(stream)
        next(stream)
        for line_number, line in enumerate(stream, start=3):
            fields = line.split()
            if not fields:
                continue
            if len(fields) < 20:
                raise ValueError(f"{path}:{line_number}: expected 20 columns")

            def dms(degrees: str, minutes: str, seconds: str) -> float:
                sign = -1.0 if float(degrees) < 0 else 1.0
                return sign * (
                    abs(float(degrees))
                    + float(minutes) / 60.0
                    + float(seconds) / 3600.0
                )

            timestamp = int(round(float(fields[0])))
            rows[timestamp] = {
                "latitude": dms(*fields[3:6]),
                "longitude": dms(*fields[6:9]),
                "speed": math.hypot(float(fields[10]), float(fields[11])),
                "heading_deg": float(fields[18]),
                "quality": int(fields[19]),
            }

    if len(rows) < 100:
        raise ValueError(f"Only {len(rows)} ground-truth epochs were parsed")

    first = rows[min(rows)]
    origin_lat = float(first["latitude"])
    origin_lon = float(first["longitude"])
    for row in rows.values():
        row["east"], row["north"] = geodetic_to_enu(
            float(row["latitude"]),
            float(row["longitude"]),
            origin_lat,
            origin_lon,
        )
    return rows


def parse_rmc(path: Path) -> tuple[dict[int, dict[str, float]], dict[str, int]]:
    observations: dict[int, dict[str, float]] = {}
    counts = {"rmc_lines": 0, "active_fixes": 0, "bad_checksum": 0}
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.startswith(("$GNRMC,", "$GPRMC,")):
                continue
            counts["rmc_lines"] += 1
            line = line.strip()
            body, separator, checksum_text = line.partition("*")
            if separator:
                checksum = 0
                for char in body[1:]:
                    checksum ^= ord(char)
                try:
                    if checksum != int(checksum_text[:2], 16):
                        counts["bad_checksum"] += 1
                        continue
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid NMEA checksum") from exc

            fields = body[1:].split(",")
            if len(fields) < 10 or fields[2] != "A":
                continue
            try:
                time_text = fields[1]
                date_text = fields[9]
                seconds = float(time_text[4:])
                whole_seconds = int(seconds)
                microseconds = int(round((seconds - whole_seconds) * 1_000_000))
                year = int(date_text[4:6])
                year += 2000 if year < 80 else 1900
                stamp = dt.datetime(
                    year,
                    int(date_text[2:4]),
                    int(date_text[:2]),
                    int(time_text[:2]),
                    int(time_text[2:4]),
                    whole_seconds,
                    microseconds,
                    tzinfo=dt.timezone.utc,
                ).timestamp()
                latitude = nmea_degrees(fields[3], fields[4])
                longitude = nmea_degrees(fields[5], fields[6])
                speed = float(fields[7] or "0") * 0.514444
                course = float(fields[8]) if fields[8] else math.nan
            except (ValueError, IndexError) as exc:
                raise ValueError(f"{path}:{line_number}: malformed active RMC record") from exc

            epoch = int(round(stamp))
            if abs(stamp - epoch) > 0.2:
                continue
            observations[epoch] = {
                "timestamp": stamp,
                "latitude": latitude,
                "longitude": longitude,
                "speed": speed,
                "course_deg": course,
            }
            counts["active_fixes"] += 1

    if not observations:
        raise ValueError(f"No valid active RMC fixes found in {path}")
    return observations, counts


def parse_imu_data(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    timestamps: list[float] = []
    yaw: list[float] = []
    quaternions: list[tuple[float, float, float, float]] = []
    accelerations: list[tuple[float, float, float]] = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = ("%time", "field.orientation.x", "field.orientation.y",
                    "field.orientation.z", "field.orientation.w",
                    "field.linear_acceleration.x", "field.linear_acceleration.y",
                    "field.linear_acceleration.z")
        if reader.fieldnames is None or any(key not in reader.fieldnames for key in required):
            raise ValueError(f"Missing required IMU columns in {path}")
        for line_number, row in enumerate(reader, start=2):
            try:
                stamp = int(row["%time"]) * 1e-9
                x, y, z, w = (
                    float(row[f"field.orientation.{axis}"])
                    for axis in ("x", "y", "z", "w")
                )
                acceleration = tuple(
                    float(row[f"field.linear_acceleration.{axis}"])
                    for axis in ("x", "y", "z")
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: malformed IMU record") from exc
            norm = math.sqrt(x * x + y * y + z * z + w * w)
            if not 0.95 <= norm <= 1.05:
                raise ValueError(f"{path}:{line_number}: invalid quaternion norm {norm}")
            x, y, z, w = x / norm, y / norm, z / norm, w / norm
            timestamps.append(stamp)
            yaw.append(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
            quaternions.append((x, y, z, w))
            accelerations.append(acceleration)

    if len(timestamps) < 1000:
        raise ValueError(f"Only {len(timestamps)} IMU samples were parsed")
    time_array = np.asarray(timestamps)
    yaw_array = np.unwrap(np.asarray(yaw))
    if not np.all(np.diff(time_array) > 0):
        raise ValueError("IMU timestamps are not strictly increasing")
    return (
        time_array,
        yaw_array,
        np.asarray(quaternions),
        np.asarray(accelerations),
    )


def robust_sigma(values: np.ndarray, floor: float) -> float:
    centered = values - np.median(values)
    sigma = 1.4826 * float(np.median(np.abs(centered)))
    return max(sigma, floor)


def load_aligned_data() -> dict[str, Any]:
    gt = parse_ground_truth(DATA / GT_FILE)
    rmc, rmc_counts = parse_rmc(DATA / GNSS_FILE)
    imu_time, imu_yaw, imu_quaternion, imu_acceleration = parse_imu_data(
        DATA / IMU_FILE
    )

    start_epoch = next(
        (
            epoch
            for epoch, observation in sorted(rmc.items())
            if observation["speed"] >= 1.0
            and math.isfinite(observation["course_deg"])
            and epoch in gt
            and imu_time[0] <= epoch <= imu_time[-1]
        ),
        None,
    )
    if start_epoch is None:
        raise ValueError("Could not find a synchronized moving GNSS course for heading alignment")

    yaw_at_start = float(np.interp(start_epoch, imu_time, imu_yaw))
    course_at_start = math.radians(rmc[start_epoch]["course_deg"])
    grid = np.arange(start_epoch, max(gt) + 1, dtype=np.int64)
    aligned: list[dict[str, Any]] = []
    for epoch in grid:
        reference = gt.get(int(epoch))
        if reference is None:
            continue
        yaw_now = float(np.interp(float(epoch), imu_time, imu_yaw))
        heading = float(wrap_radians(course_at_start - (yaw_now - yaw_at_start)))
        observation = rmc.get(int(epoch))
        if observation is not None:
            east, north = geodetic_to_enu(
                observation["latitude"],
                observation["longitude"],
                float(gt[min(gt)]["latitude"]),
                float(gt[min(gt)]["longitude"]),
            )
            observation = {**observation, "east": east, "north": north}
        aligned.append(
            {
                "time": int(epoch),
                "seconds": float(epoch - start_epoch),
                "gt_east": float(reference["east"]),
                "gt_north": float(reference["north"]),
                "gt_speed": float(reference["speed"]),
                "gt_heading_deg": float(reference["heading_deg"]),
                "gt_quality": int(reference["quality"]),
                "imu_heading": heading,
                "gnss": observation,
            }
        )

    if len(aligned) < 100:
        raise ValueError(f"Only {len(aligned)} synchronized evaluation epochs: {len(aligned)}")

    epoch_times = np.asarray([row["time"] for row in aligned], dtype=float)
    epoch_heading = np.unwrap(
        np.asarray([row["imu_heading"] for row in aligned], dtype=float)
    )
    world_acceleration = Rotation.from_quat(imu_quaternion).apply(imu_acceleration)
    world_acceleration[:, 2] -= 9.80665
    sample_heading = np.interp(imu_time, epoch_times, epoch_heading)
    forward_acceleration = (
        world_acceleration[:, 0] * np.sin(sample_heading)
        + world_acceleration[:, 1] * np.cos(sample_heading)
    )
    epoch_index = np.searchsorted(epoch_times, imu_time, side="left")
    valid_samples = (
        (epoch_index > 0)
        & (epoch_index < len(aligned))
        & (imu_time <= epoch_times[-1])
    )
    counts = np.bincount(epoch_index[valid_samples], minlength=len(aligned))
    sums = np.bincount(
        epoch_index[valid_samples],
        weights=forward_acceleration[valid_samples],
        minlength=len(aligned),
    )
    if np.any(counts[1:] == 0):
        raise ValueError("At least one one-second epoch has no synchronized IMU samples")
    for index, row in enumerate(aligned):
        row["imu_acceleration_raw"] = (
            0.0 if index == 0 else float(sums[index] / counts[index])
        )

    train_count = max(30, int(round(len(aligned) * CALIBRATION_FRACTION)))
    train = aligned[:train_count]
    position_errors = [[], []]
    speed_errors: list[float] = []
    heading_errors: list[float] = []
    for row in train:
        obs = row["gnss"]
        if obs is None:
            continue
        position_errors[0].append(obs["east"] - row["gt_east"])
        position_errors[1].append(obs["north"] - row["gt_north"])
        speed_errors.append(obs["speed"] - row["gt_speed"])
        if row["gt_speed"] >= 2.0:
            heading_errors.append(
                float(wrap_radians(row["imu_heading"] - math.radians(row["gt_heading_deg"])))
            )

    if min(map(len, position_errors)) < 20 or len(speed_errors) < 20 or len(heading_errors) < 20:
        raise ValueError("Calibration split has too few synchronized sensor/reference samples")

    sigmas = {
        "east_m": robust_sigma(np.asarray(position_errors[0]), 0.5),
        "north_m": robust_sigma(np.asarray(position_errors[1]), 0.5),
        "speed_mps": robust_sigma(np.asarray(speed_errors), 0.15),
        "heading_rad": robust_sigma(np.asarray(heading_errors), math.radians(3.0)),
    }
    return {
        "rows": aligned,
        "start_epoch": start_epoch,
        "train_count": train_count,
        "sigmas": sigmas,
        "rmc_counts": rmc_counts,
        "imu_count": len(imu_time),
        "imu_duration_s": float(imu_time[-1] - imu_time[0]),
    }


def fit_imu_acceleration(
    rows: list[dict[str, Any]], calibration_end: int
) -> dict[str, float | int]:
    indices = np.arange(1, calibration_end)
    dt = np.asarray(
        [rows[i]["time"] - rows[i - 1]["time"] for i in indices], dtype=float
    )
    raw_acceleration = np.asarray(
        [rows[i]["imu_acceleration_raw"] for i in indices], dtype=float
    )
    reference_speed = np.asarray([row["gt_speed"] for row in rows], dtype=float)
    reference_acceleration = np.diff(reference_speed)[indices - 1] / dt
    moving = (
        (reference_speed[indices] >= 2.0)
        & np.isfinite(raw_acceleration)
        & np.isfinite(reference_acceleration)
    )
    if int(np.count_nonzero(moving)) < 20:
        raise ValueError("Too few moving calibration epochs to calibrate IMU acceleration")

    design = np.column_stack(
        [raw_acceleration[moving], np.ones(int(np.count_nonzero(moving)))]
    )
    scale, bias = np.linalg.lstsq(design, reference_acceleration[moving], rcond=None)[0]
    residual = reference_acceleration[moving] - design @ np.array([scale, bias])
    if not math.isfinite(float(scale)) or scale <= 0.0 or not math.isfinite(float(bias)):
        raise ValueError("Invalid affine IMU acceleration calibration")
    variance = max(
        float(np.sum(residual**2) / max(len(residual) - 2, 1)),
        1e-4,
    )
    return {
        "scale": float(scale),
        "bias_mps2": float(bias),
        "residual_sigma_mps2": math.sqrt(variance),
        "sample_count": int(len(residual)),
        "rmse_mps2": float(np.sqrt(np.mean(residual**2))),
    }


def filter_track(
    rows: list[dict[str, Any]],
    sigmas: dict[str, float],
    *,
    estimate_input: bool,
    robust: bool,
    beta: float,
    gamma: float = GAMMA,
    input_noise_per_second: float = Q_INPUT_PER_SECOND,
    input_decay_tau_s: float | None = None,
    known_acceleration: np.ndarray | None = None,
    acceleration_variance: float = 0.0,
    diagnostic_indices: set[int] | None = None,
) -> dict[str, Any]:
    if input_decay_tau_s is not None and input_decay_tau_s <= 0.0:
        raise ValueError("input_decay_tau_s must be positive when provided")
    if known_acceleration is not None and estimate_input:
        raise ValueError("Known acceleration control cannot be combined with input estimation")
    if known_acceleration is not None and len(known_acceleration) != len(rows):
        raise ValueError("Known acceleration must contain one value per epoch")
    if not math.isfinite(acceleration_variance) or acceleration_variance < 0.0:
        raise ValueError("acceleration_variance must be finite and nonnegative")

    initial = next(row for row in rows if row["gnss"] is not None)
    initial_gnss = initial["gnss"]
    x = np.array(
        [
            initial_gnss["east"],
            initial_gnss["north"],
            initial["imu_heading"],
            initial_gnss["speed"],
        ],
        dtype=float,
    )
    input_mean = 0.0
    r_east = sigmas["east_m"] ** 2
    r_north = sigmas["north_m"] ** 2
    r_speed = sigmas["speed_mps"] ** 2
    r_heading = sigmas["heading_rad"] ** 2
    px = np.diag([r_east, r_north, r_heading, r_speed])
    if estimate_input:
        p = np.zeros((5, 5))
        p[:4, :4] = px
        p[4, 4] = 1.0
    else:
        p = px.copy()

    state_hist = np.full((len(rows), 4), np.nan)
    input_hist = np.full(len(rows), np.nan)
    diagnostic_rows: list[dict[str, Any]] = []
    min_eig = math.inf
    psd_failures = 0
    state_hist[0] = x
    input_hist[0] = (
        float(known_acceleration[0]) if known_acceleration is not None else input_mean
    )

    for k in range(1, len(rows)):
        dt_s = float(rows[k]["time"] - rows[k - 1]["time"])
        if dt_s <= 0.0:
            raise ValueError("Aligned timestamps must strictly increase")
        row = rows[k]
        decay_without_gnss = (
            estimate_input
            and input_decay_tau_s is not None
            and row["gnss"] is None
        )
        input_transition = (
            math.exp(-dt_s / input_decay_tau_s) if decay_without_gnss else 1.0
        )
        east, north, heading, speed = x
        f = np.eye(4)
        if known_acceleration is not None:
            acceleration = float(known_acceleration[k])
            unbounded_speed = speed + acceleration * dt_s
            speed_active = unbounded_speed > 0.0
            predicted_speed = max(0.0, unbounded_speed)
            mean_speed = 0.5 * (speed + predicted_speed)
            speed_derivative = 1.0 if speed_active else 0.0
            mean_speed_derivative = 0.5 * (1.0 + speed_derivative)
            f[0, 2] = mean_speed * math.cos(heading) * dt_s
            f[0, 3] = mean_speed_derivative * math.sin(heading) * dt_s
            f[1, 2] = -mean_speed * math.sin(heading) * dt_s
            f[1, 3] = mean_speed_derivative * math.cos(heading) * dt_s
            f[3, 3] = speed_derivative
            x_pred = np.array(
                [
                    east + mean_speed * math.sin(heading) * dt_s,
                    north + mean_speed * math.cos(heading) * dt_s,
                    heading,
                    predicted_speed,
                ]
            )
        else:
            f[0, 2] = speed * math.cos(heading) * dt_s
            f[0, 3] = math.sin(heading) * dt_s
            f[1, 2] = -speed * math.sin(heading) * dt_s
            f[1, 3] = math.cos(heading) * dt_s
            x_pred = np.array(
                [
                    east + speed * math.sin(heading) * dt_s,
                    north + speed * math.cos(heading) * dt_s,
                    heading,
                    speed + (input_mean * dt_s if estimate_input else 0.0),
                ]
            )

        q_x = np.diag(Q_STATE_PER_SECOND * dt_s)
        if known_acceleration is not None and speed_active:
            acceleration_jacobian = np.array(
                [
                    0.5 * dt_s**2 * math.sin(heading),
                    0.5 * dt_s**2 * math.cos(heading),
                    0.0,
                    dt_s,
                ]
            )
            q_x += acceleration_variance * np.outer(
                acceleration_jacobian, acceleration_jacobian
            )
        if estimate_input:
            a = np.eye(5)
            a[:4, :4] = f
            a[3, 4] = dt_s
            q = np.zeros((5, 5))
            q[:4, :4] = q_x
            q[4, 4] = input_noise_per_second * dt_s
            a[4, 4] = input_transition
            p_pred = a @ p @ a.T + q
            z_pred = np.r_[x_pred, input_transition * input_mean]
            h_full = np.zeros((4, 5))
            h_full[:, :4] = np.eye(4)
        else:
            p_pred = f @ p @ f.T + q_x
            z_pred = x_pred.copy()
            h_full = np.eye(4)

        h_indices = [2]
        measurement = [row["imu_heading"]]
        variances = [r_heading]
        obs = row["gnss"]
        if obs is not None:
            h_indices = [0, 1, 2, 3]
            measurement = [
                obs["east"],
                obs["north"],
                row["imu_heading"],
                obs["speed"],
            ]
            variances = [r_east, r_north, r_heading, r_speed]
        h = h_full[h_indices, :]
        y = np.asarray(measurement, dtype=float)
        r = np.diag(variances)
        innovation = y - h @ z_pred
        heading_position = h_indices.index(2)
        innovation[heading_position] = wrap_radians(innovation[heading_position])
        s = h @ p_pred @ h.T + r
        gain = np.linalg.solve(s, h @ p_pred).T

        if robust:
            scale = np.sqrt(np.maximum(np.diag(s), 1e-12))
            d_diag = 1.0 / np.sqrt(1.0 + (innovation / (gamma * scale)) ** 2)
            shaped_innovation = d_diag * innovation
            d_matrix = np.diag(d_diag)
        else:
            shaped_innovation = innovation
            d_matrix = np.eye(len(innovation))

        if estimate_input:
            x = z_pred[:4] + gain[:4] @ shaped_innovation
            input_mean = float(z_pred[4] + beta * gain[4] @ shaped_innovation)
            gain_applied = gain.copy()
            gain_applied[4] *= beta
            c = gain_applied @ d_matrix
            identity = np.eye(5)
            p = (identity - c @ h) @ p_pred @ (identity - c @ h).T + c @ r @ c.T
        else:
            x = z_pred + gain @ shaped_innovation
            c = gain @ d_matrix
            identity = np.eye(4)
            p = (identity - c @ h) @ p_pred @ (identity - c @ h).T + c @ r @ c.T
            if known_acceleration is not None:
                input_mean = float(known_acceleration[k])

        p = 0.5 * (p + p.T)
        eigen_min = float(np.linalg.eigvalsh(p)[0])
        min_eig = min(min_eig, eigen_min)
        if eigen_min < -1e-9:
            psd_failures += 1
        state_hist[k] = x
        input_hist[k] = input_mean
        if diagnostic_indices is not None and k in diagnostic_indices:
            gt_acceleration = (
                (float(row["gt_speed"]) - float(rows[k - 1]["gt_speed"])) / dt_s
            )
            input_gain = (
                gain[4].copy() if estimate_input else np.zeros(len(innovation))
            )
            effective_input_gain = input_gain * beta
            covariance_eigenvalues = np.linalg.eigvalsh(p)
            diagnostic_rows.append(
                {
                    "index": k,
                    "time": int(row["time"]),
                    "gnss_available": obs is not None,
                    "measurement_channels": list(h_indices),
                    "input_mean_prior": float(
                        z_pred[4] if estimate_input else input_mean
                    ),
                    "input_mean_post": float(input_mean),
                    "input_reference_from_gt_speed": gt_acceleration,
                    "input_mean_prior_variance": float(
                        p_pred[4, 4] if estimate_input else np.nan
                    ),
                    "input_mean_post_variance": float(
                        p[4, 4] if estimate_input else np.nan
                    ),
                    "state_covariance_prior": (
                        p_pred[:4, :4].copy() if estimate_input else p_pred.copy()
                    ),
                    "state_covariance_post": p[:4, :4].copy(),
                    "state_input_cross_prior": (
                        p_pred[:4, 4].copy() if estimate_input else np.full(4, np.nan)
                    ),
                    "state_input_cross_post": (
                        p[:4, 4].copy() if estimate_input else np.full(4, np.nan)
                    ),
                    "state_prior": x_pred.copy(),
                    "state_post": x.copy(),
                    "state_reference": np.array(
                        [
                            row["gt_east"],
                            row["gt_north"],
                            math.radians(float(row["gt_heading_deg"])),
                            row["gt_speed"],
                        ],
                        dtype=float,
                    ),
                    "state_prediction_error": x_pred - np.array(
                        [
                            row["gt_east"],
                            row["gt_north"],
                            math.radians(float(row["gt_heading_deg"])),
                            row["gt_speed"],
                        ],
                        dtype=float,
                    ),
                    "innovation": innovation.copy(),
                    "innovation_covariance": s.copy(),
                    "measurement_matrix": h.copy(),
                    "state_gain": gain[:4].copy(),
                    "input_gain": input_gain,
                    "effective_input_gain": effective_input_gain,
                    "robust_weights": np.diag(d_matrix).copy(),
                    "beta": float(beta if estimate_input else 0.0),
                    "input_process_noise_per_second": float(
                        input_noise_per_second if estimate_input else 0.0
                    ),
                    "robust_threshold": float(gamma),
                    "condition_number": float(np.linalg.cond(s)),
                    "covariance_min_eigenvalue": float(covariance_eigenvalues[0]),
                    "covariance_max_eigenvalue": float(covariance_eigenvalues[-1]),
                    "position_error_m": float(
                        np.hypot(
                            x[0] - float(row["gt_east"]),
                            x[1] - float(row["gt_north"]),
                        )
                    ),
                }
            )

    result = {
        "state": state_hist,
        "input": input_hist,
        "min_eigenvalue": min_eig,
        "psd_failures": psd_failures,
    }
    if diagnostic_indices is not None:
        result["diagnostics"] = diagnostic_rows
    return result


def position_metrics(
    estimates: np.ndarray, rows: list[dict[str, Any]], indices: np.ndarray
) -> dict[str, float | int]:
    truth = np.array([[rows[i]["gt_east"], rows[i]["gt_north"]] for i in indices])
    errors = np.linalg.norm(estimates[indices, :2] - truth, axis=1)
    return {
        "n": int(len(errors)),
        "rmse_m": float(np.sqrt(np.mean(errors**2))),
        "mae_m": float(np.mean(errors)),
        "median_m": float(np.median(errors)),
        "p95_m": float(np.quantile(errors, 0.95)),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_figures(
    rows: list[dict[str, Any]],
    results: dict[str, dict[str, Any]],
    test_start: int,
    test_fix_indices: np.ndarray,
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    colors = {
        "RJSI-EKF (selected)": "#0072B2",
        "RJSI-EKF (paper settings)": "#56B4E9",
        "Augmented EKF (selected)": "#D55E00",
        "Huber EKF (no input)": "#009E73",
        "EKF (no input)": "#CC79A7",
        "IMU-aided EKF (calibrated)": "#E69F00",
    }

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    truth = np.array([[r["gt_east"], r["gt_north"]] for r in rows])
    gps = np.array(
        [
            [r["gnss"]["east"], r["gnss"]["north"]]
            for r in rows
            if r["gnss"] is not None
        ]
    )
    ax.plot(truth[:, 0], truth[:, 1], color="black", lw=1.8, label="SPAN-CPT reference")
    ax.scatter(gps[:, 0], gps[:, 1], s=7, alpha=0.35, color="#999999", label="F9P GNSS")
    for name, result in results.items():
        state = result["state"]
        ax.plot(state[test_start:, 0], state[test_start:, 1], lw=1.3,
                color=colors[name], label=name)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title("UrbanNav real-data trajectory (held-out evaluation)")
    ax.grid(alpha=0.2)
    ax.legend(loc="best", frameon=True)
    fig.savefig(OUT / "urbannav_trajectory.png", dpi=240)
    fig.savefig(OUT / "urbannav_trajectory.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    ax.plot(truth[:, 0], truth[:, 1], color="black", lw=1.8, label="SPAN-CPT reference")
    ax.scatter(gps[:, 0], gps[:, 1], s=7, alpha=0.35, color="#999999", label="F9P GNSS")
    for name, result in results.items():
        state = result["state"]
        ax.plot(state[test_start:, 0], state[test_start:, 1], lw=1.3,
                color=colors[name], label=name)
    east_margin = max(25.0, 0.15 * float(np.ptp(truth[:, 0])))
    north_margin = max(25.0, 0.15 * float(np.ptp(truth[:, 1])))
    ax.set_xlim(float(np.min(truth[:, 0]) - east_margin),
                float(np.max(truth[:, 0]) + east_margin))
    ax.set_ylim(float(np.min(truth[:, 1]) - north_margin),
                float(np.max(truth[:, 1]) + north_margin))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title("Trajectory detail; out-of-range outage drift is clipped, not scored away")
    ax.text(
        0.98,
        0.02,
        "Predictions outside this view remain included in all metrics;\n"
        "see the full-extent trajectory and position-error plots.",
        transform=ax.transAxes,
        fontsize=9,
        va="bottom",
        ha="right",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#999999"},
    )
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    fig.savefig(OUT / "urbannav_trajectory_zoom.png", dpi=240)
    fig.savefig(OUT / "urbannav_trajectory_zoom.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    seconds = np.array([r["seconds"] for r in rows])
    for name, result in results.items():
        state = result["state"]
        error = np.linalg.norm(state[:, :2] - truth, axis=1)
        ax.plot(seconds[test_start:], error[test_start:], lw=1.0,
                color=colors[name], label=name)
    for i in range(1, len(rows)):
        if rows[i]["gnss"] is None:
            ax.axvspan(seconds[i] - 0.5, seconds[i] + 0.5, color="#F0E442", alpha=0.18)
    ax.set_xlabel("Seconds from first aligned moving epoch")
    ax.set_ylabel("Horizontal position error (m)")
    ax.set_title("Held-out position error; shaded intervals have no GNSS RMC fix")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")
    fig.savefig(OUT / "urbannav_position_error.png", dpi=240)
    fig.savefig(OUT / "urbannav_position_error.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    for name, result in results.items():
        state = result["state"]
        error = np.linalg.norm(state[:, :2] - truth, axis=1)
        ax.plot(seconds[test_start:], error[test_start:], lw=1.0,
                color=colors[name], label=name)
    for i in range(1, len(rows)):
        if rows[i]["gnss"] is None:
            ax.axvspan(seconds[i] - 0.5, seconds[i] + 0.5, color="#F0E442", alpha=0.18)
    ax.set_ylim(0.0, 20.0)
    ax.set_xlabel("Seconds from first aligned moving epoch")
    ax.set_ylabel("Horizontal position error (m)")
    ax.set_title("Position-error detail (values above 20 m clipped; full-scale plot retained)")
    ax.text(
        0.02,
        0.98,
        "Clipping is for detail only; every epoch is retained in metrics.csv.",
        transform=ax.transAxes,
        fontsize=9,
        va="top",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#999999"},
    )
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")
    fig.savefig(OUT / "urbannav_position_error_zoom.png", dpi=240)
    fig.savefig(OUT / "urbannav_position_error_zoom.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    labels = ["F9P GNSS"] + list(results)
    values = []
    raw_errors = [
        math.hypot(
            rows[i]["gnss"]["east"] - rows[i]["gt_east"],
            rows[i]["gnss"]["north"] - rows[i]["gt_north"],
        )
        for i in test_fix_indices
    ]
    values.append(float(np.sqrt(np.mean(np.square(raw_errors)))))
    for name in results:
        values.append(
            position_metrics(results[name]["state"], rows, test_fix_indices)["rmse_m"]
        )
    bars = ax.barh(
        labels,
        values,
        color=["#999999"] + [colors[name] for name in results],
    )
    ax.bar_label(bars, fmt="%.2f m", padding=4)
    ax.invert_yaxis()
    ax.set_xlabel("Horizontal RMSE (m)")
    ax.set_title("Matched held-out GNSS epochs")
    ax.set_xlim(0.0, max(values) * 1.25)
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(OUT / "urbannav_matched_rmse.png", dpi=240)
    fig.savefig(OUT / "urbannav_matched_rmse.pdf")
    plt.close(fig)


def main() -> None:
    observation_file = DATA / "UrbanNav-HK-Medium-Urban-1.ublox.f9p.obs"
    for required in (
        DATA / GNSS_FILE,
        DATA / GT_FILE,
        DATA / IMU_FILE,
        DATA / RINEX_FILE,
        observation_file,
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Required source data is missing: {required}")

    loaded = load_aligned_data()
    rows = loaded["rows"]
    calibration_end = loaded["train_count"]
    validation_end = int(round(len(rows) * VALIDATION_FRACTION))
    if validation_end <= calibration_end + 20 or validation_end >= len(rows) - 30:
        raise ValueError("The fixed calibration/validation/test splits are too small")
    validation_indices = np.arange(calibration_end, validation_end)
    imu_calibration = fit_imu_acceleration(rows, validation_end)
    imu_acceleration = np.asarray(
        [
            imu_calibration["scale"] * row["imu_acceleration_raw"]
            + imu_calibration["bias_mps2"]
            for row in rows
        ],
        dtype=float,
    )
    imu_acceleration[0] = 0.0
    validation_fix_indices = np.array(
        [i for i in validation_indices if rows[i]["gnss"] is not None], dtype=int
    )
    test_start = validation_end
    test_indices = np.arange(test_start, len(rows))
    test_fix_indices = np.array(
        [i for i in test_indices if rows[i]["gnss"] is not None], dtype=int
    )
    test_no_fix_indices = np.array(
        [i for i in test_indices if rows[i]["gnss"] is None], dtype=int
    )
    if len(validation_fix_indices) < 20 or len(test_fix_indices) < 30:
        raise ValueError("Too few validation or held-out GNSS fixes")

    grid_rows: list[dict[str, float]] = []
    for input_noise in INPUT_NOISE_GRID:
        for beta in BETA_GRID:
            for gamma in GAMMA_GRID:
                candidate = filter_track(
                    rows,
                    loaded["sigmas"],
                    estimate_input=True,
                    robust=True,
                    beta=beta,
                    gamma=gamma,
                    input_noise_per_second=input_noise,
                )
                score = position_metrics(
                    candidate["state"], rows, validation_fix_indices
                )["rmse_m"]
                grid_rows.append(
                    {
                        "validation_rmse_m": float(score),
                        "input_noise_per_second": input_noise,
                        "beta": beta,
                        "gamma": gamma,
                    }
                )
    grid_rows.sort(
        key=lambda item: (
            item["validation_rmse_m"],
            item["input_noise_per_second"],
            item["beta"],
            item["gamma"],
        )
    )
    selected_rjsi = grid_rows[0]

    aekf_rows: list[dict[str, float]] = []
    for input_noise in INPUT_NOISE_GRID:
        candidate = filter_track(
            rows,
            loaded["sigmas"],
            estimate_input=True,
            robust=False,
            beta=1.0,
            input_noise_per_second=input_noise,
        )
        score = position_metrics(
            candidate["state"], rows, validation_fix_indices
        )["rmse_m"]
        aekf_rows.append(
            {"validation_rmse_m": float(score), "input_noise_per_second": input_noise}
        )
    aekf_rows.sort(
        key=lambda item: (item["validation_rmse_m"], item["input_noise_per_second"])
    )
    selected_aekf = aekf_rows[0]

    methods = {
        "RJSI-EKF (selected)": dict(
            estimate_input=True,
            robust=True,
            beta=selected_rjsi["beta"],
            gamma=selected_rjsi["gamma"],
            input_noise_per_second=selected_rjsi["input_noise_per_second"],
        ),
        "RJSI-EKF (paper settings)": dict(
            estimate_input=True,
            robust=True,
            beta=BETA,
            gamma=GAMMA,
            input_noise_per_second=Q_INPUT_PER_SECOND,
        ),
        "Augmented EKF (selected)": dict(
            estimate_input=True,
            robust=False,
            beta=1.0,
            input_noise_per_second=selected_aekf["input_noise_per_second"],
        ),
        "Huber EKF (no input)": dict(
            estimate_input=False,
            robust=True,
            beta=0.0,
            gamma=selected_rjsi["gamma"],
        ),
        "EKF (no input)": dict(
            estimate_input=False,
            robust=False,
            beta=0.0,
        ),
        "IMU-aided EKF (calibrated)": dict(
            estimate_input=False,
            robust=False,
            beta=0.0,
            known_acceleration=imu_acceleration,
            acceleration_variance=imu_calibration["residual_sigma_mps2"] ** 2,
        ),
    }
    results = {
        name: filter_track(rows, loaded["sigmas"], **settings)
        for name, settings in methods.items()
    }

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "hyperparameter_search.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(grid_rows[0]))
        writer.writeheader()
        writer.writerows(grid_rows)

    metrics: list[dict[str, Any]] = []
    for name, result in results.items():
        evaluated_splits = (
            (
                ("test_all_seconds", test_indices),
                ("test_gnss_epochs", test_fix_indices),
                ("test_no_gnss_seconds", test_no_fix_indices),
            )
            if name == "IMU-aided EKF (calibrated)"
            else (
            ("validation_gnss_epochs", validation_fix_indices),
            ("test_all_seconds", test_indices),
            ("test_gnss_epochs", test_fix_indices),
            ("test_no_gnss_seconds", test_no_fix_indices),
            )
        )
        for split, indices in evaluated_splits:
            if len(indices) == 0:
                continue
            metrics.append(
                {
                    "method": name,
                    "split": split,
                    **position_metrics(result["state"], rows, indices),
                    "psd_failures": result["psd_failures"],
                    "minimum_covariance_eigenvalue": result["min_eigenvalue"],
                }
            )
    raw = np.array(
        [
            [
                rows[i]["gnss"]["east"] - rows[i]["gt_east"],
                rows[i]["gnss"]["north"] - rows[i]["gt_north"],
            ]
            for i in test_fix_indices
        ]
    )
    raw_norm = np.linalg.norm(raw, axis=1)
    metrics.append(
        {
            "method": "F9P GNSS (unfiltered)",
            "split": "test_gnss_epochs",
            "n": int(len(raw_norm)),
            "rmse_m": float(np.sqrt(np.mean(raw_norm**2))),
            "mae_m": float(np.mean(raw_norm)),
            "median_m": float(np.median(raw_norm)),
            "p95_m": float(np.quantile(raw_norm, 0.95)),
            "psd_failures": "",
            "minimum_covariance_eigenvalue": "",
        }
    )

    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    with (OUT / "estimates.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "utc_epoch_s", "seconds_from_start", "gt_east_m", "gt_north_m",
            "gt_speed_mps", "gt_quality", "gnss_available", "gnss_east_m",
            "gnss_north_m", "gnss_speed_mps", "imu_heading_deg",
        ]
        for name in results:
            safe = (
                name.lower()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("-", "_")
            )
            fields.extend([f"{safe}_east_m", f"{safe}_north_m", f"{safe}_speed_mps"])
            if methods[name]["estimate_input"]:
                fields.append(f"{safe}_input_accel_mps2")
            elif methods[name].get("known_acceleration") is not None:
                fields.append(f"{safe}_imu_accel_mps2")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows):
            out_row: dict[str, Any] = {
                "utc_epoch_s": row["time"],
                "seconds_from_start": row["seconds"],
                "gt_east_m": row["gt_east"],
                "gt_north_m": row["gt_north"],
                "gt_speed_mps": row["gt_speed"],
                "gt_quality": row["gt_quality"],
                "gnss_available": int(row["gnss"] is not None),
                "gnss_east_m": "" if row["gnss"] is None else row["gnss"]["east"],
                "gnss_north_m": "" if row["gnss"] is None else row["gnss"]["north"],
                "gnss_speed_mps": "" if row["gnss"] is None else row["gnss"]["speed"],
                "imu_heading_deg": math.degrees(row["imu_heading"]),
            }
            for name, result in results.items():
                safe = (
                    name.lower()
                    .replace(" ", "_")
                    .replace("(", "")
                    .replace(")", "")
                    .replace("-", "_")
                )
                out_row[f"{safe}_east_m"] = result["state"][i, 0]
                out_row[f"{safe}_north_m"] = result["state"][i, 1]
                out_row[f"{safe}_speed_mps"] = result["state"][i, 3]
                if methods[name]["estimate_input"]:
                    out_row[f"{safe}_input_accel_mps2"] = result["input"][i]
                elif methods[name].get("known_acceleration") is not None:
                    out_row[f"{safe}_imu_accel_mps2"] = result["input"][i]
            writer.writerow(out_row)

    source_files = [
        DATA / GNSS_FILE,
        observation_file,
        DATA / GT_FILE,
        DATA / IMU_FILE,
        DATA / RINEX_FILE,
    ]
    provenance = {
        "dataset": "UrbanNav-HK-Medium-Urban-1",
        "official_repository": "https://github.com/IPNL-POLYU/UrbanNavDataset",
        "paper_doi": "10.33012/navi.602",
        "source_urls": {
            GNSS_FILE: "https://www.dropbox.com/sh/2haoy68xekg95zl/AAAkcN4FwhFxkPY1lXsxbJrxa?dl=0",
            observation_file.name: "https://www.dropbox.com/sh/2haoy68xekg95zl/AAAkcN4FwhFxkPY1lXsxbJrxa?dl=0",
            GT_FILE: "https://www.dropbox.com/s/twsvwftucoytfpc/UrbanNav_TST_GT_raw.txt?dl=1",
            IMU_FILE: "https://www.dropbox.com/s/2rh1rs15ihpf63u/xsense_imu_medium_urban1.csv?dl=1",
            RINEX_FILE: "https://www.dropbox.com/sh/2haoy68xekg95zl/AAAkcN4FwhFxkPY1lXsxbJrxa?dl=0",
        },
        "source_file_sha256": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in source_files
        },
        "downloaded_raw_data_has_not_been_modified": True,
        "note": "The dataset's redistribution license must be checked before public redistribution.",
    }
    (OUT / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )

    no_fix_run = longest_run(test_no_fix_indices)
    report_lines = [
        "UrbanNav real-data validation",
        "==============================",
        "This is a sensor-adapted exploratory validation, not the paper's synthetic benchmark.",
        "Data: F9P NMEA position/speed, Xsens AHRS heading, and SPAN-CPT position/velocity reference.",
        "The RINEX observations were verified to contain the same 131-second outage as the NMEA PVT stream.",
        "Baseline model: planar ENU position, AHRS heading observation, GNSS speed, and unknown random-walk acceleration.",
        "Additional IMU-aided EKF uses body-to-world Xsens linear acceleration, gravity removal, forward projection, and a nonnegative-speed constraint.",
        "The synthetic simulator's fixed turn rate and nominal-speed drag are not used.",
        "Initial heading is aligned once using the first moving GNSS course; AHRS yaw changes are then applied.",
        f"Synchronized epochs: {len(rows)}; 1 Hz GNSS fixes: {sum(r['gnss'] is not None for r in rows)}.",
        f"Calibration: first {calibration_end} epochs ({CALIBRATION_FRACTION:.0%}).",
        f"Validation: next {validation_end - calibration_end} epochs; final test: {len(test_indices)} epochs ({1.0 - VALIDATION_FRACTION:.0%}).",
        f"Longest held-out no-GNSS run: {no_fix_run} s.",
        f"GNSS RMC checksums rejected: {loaded['rmc_counts']['bad_checksum']}.",
        "For baseline methods, observation-noise scales are estimated on the first 10% and filter hyperparameters are selected on the next 10%.",
        "The IMU-aided EKF's acceleration scale and bias are fitted by least squares to SPAN-CPT speed increments in the first 20% pretest block; that method has no independent validation score, and the final 80% remains held out.",
        "The single drive is temporally correlated; no p-values or cross-drive generalization claims are made.",
        "Unknown-acceleration estimates are not treated as ground truth; the primary metric is horizontal position error.",
        "",
        "Validation-selected parameters:",
        json.dumps(
            {
                "RJSI_EKF": selected_rjsi,
                "Augmented_EKF": selected_aekf,
                "grid_size": len(grid_rows),
            },
            indent=2,
        ),
        "",
        "Calibration standard deviations:",
        json.dumps(loaded["sigmas"], indent=2),
        "",
        "IMU acceleration calibration (first 20% only):",
        json.dumps(imu_calibration, indent=2),
        "",
        "Validation and held-out metrics:",
    ]
    for metric in metrics:
        report_lines.append(
            f"{metric['method']} | {metric['split']} | n={metric['n']} | "
            f"RMSE={metric['rmse_m']:.3f} m | MAE={metric['mae_m']:.3f} m | "
            f"median={metric['median_m']:.3f} m | p95={metric['p95_m']:.3f} m"
        )
    report_lines.extend(
        [
            "",
            "Interpretation limits:",
            "- Compare methods only within the same split and this single trajectory.",
            "- Any improvement is route-specific evidence, not proof of broad superiority.",
            "- GNSS outages are retained; test_all_seconds includes dead-reckoning while the GNSS output is absent.",
            "- The robust method can be disadvantaged at GNSS reacquisition because bounded innovations limit correction size.",
            "- Check dataset redistribution terms and cite Hsu et al. (2023), DOI 10.33012/navi.602.",
        ]
    )
    (OUT / "report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    save_figures(rows, results, test_start, test_fix_indices)

    print(f"Aligned epochs: {len(rows)}; held-out GNSS fixes: {len(test_fix_indices)}")
    for row in metrics:
        if not str(row["split"]).startswith("test_"):
            continue
        print(
            f"{row['method']:22s} {row['split']:24s} n={row['n']:3d} "
            f"RMSE={row['rmse_m']:.3f} m, p95={row['p95_m']:.3f} m"
        )
    print(f"Results written to: {OUT}")


def longest_run(indices: np.ndarray) -> int:
    if len(indices) == 0:
        return 0
    max_length = current_length = 1
    previous = int(indices[0])
    for value in indices[1:]:
        value = int(value)
        current_length = current_length + 1 if value == previous + 1 else 1
        max_length = max(max_length, current_length)
        previous = value
    return max_length


if __name__ == "__main__":
    main()
