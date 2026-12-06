# UrbanNav outage diagnosis (Phase 0)

## Evidence inspected

- Dataset: UrbanNav-HK-Medium-Urban-1; the release package contains its data provenance and SHA-256 records. The processing code uses F9P NMEA position/speed, Xsens AHRS heading, and SPAN-CPT position/speed reference, aligns records chronologically, estimates sensor scales on the first 10%, selects filter parameters on the next 10%, and reports the final 622 epochs as held-out.
- Held-out sequence: 492 GNSS-present epochs and a contiguous 130-epoch GNSS outage. RINEX observations were checked against the NMEA PVT outage.
- The saved UrbanNav selected-RJSI trace was replayed with per-epoch instrumentation in the audit clone. Replay estimates match the saved state/input trace to `4.55e-13`, so the instrumentation did not change filter behavior.
- During the outage, measurements contain heading only. The selected model has no direct speed measurement or independent known acceleration during this segment.

## Observed outage dynamics

- Selected setting: `beta=.3`, `gamma=5`, input-process noise intensity `0.4/s`.
- The estimate `d_hat` remains near `-0.593 m/s^2`; the input-gain norm peaks at only `5.36e-7` and the input estimate changes by about `1e-12` over the outage.
- Estimated speed falls from about `0.192 m/s` to `-76.323 m/s`; the position error increases from about `3.04 m` to `4685.78 m`.
- The SPAN-CPT reference speed remains between 0 and 10.36 m/s. The reported input reference is derived offline from reference-speed differences; it is not a direct measurement of the unknown physical acceleration.
- The paper-setting and selected RJSI variants are both poor over the long outage; the no-input EKF/Huber controls remain near 241–243 m outage RMSE in the reported held-out sequence. The separately calibrated IMU-aided EKF is a different sensor-aided method.

## Most plausible causal explanation

The strongest supported mechanism is practical loss of speed/input observability during the outage, followed by propagation of a nearly frozen negative acceleration estimate through the speed and position state equations. The near-zero input gain and constant `d_hat` are direct numerical evidence. This is more precise than saying only “double integration”: position integrates speed and speed evolves under acceleration, but the code's Jacobian and the observed effective gains determine the actual pathway.

The evidence does **not** establish that the real vehicle experienced `-0.593 m/s^2`; that is the filter's prior-driven estimate. Nor does it prove that the estimator is numerically unstable. The trace replay is stable and covariance diagnostics do not identify a numerical failure as the trigger. The benchmark's fixed-turn-rate/nominal-speed-regulation model is not used in this sensor-adapted replay.

## What remains unestablished

- No direct accelerometer-based ground truth for the unknown acceleration during the held-out outage.
- One temporally correlated drive only; no independent drives or population-level uncertainty.
- Heading-only observations cannot independently identify speed and unknown acceleration over the blackout under this model.
- The causal attribution is therefore a well-supported mechanism diagnosis, not a population-level or physical ground-truth proof.
- The archived paper statistics remain descriptive; there are no independent-sample p-values or cross-drive generalization claims.

## Phase 1/2 follow-up proposal (not executed)

Prespecify a separate sensor-adaptation/observability study before changing estimator behavior: report input gain and local information diagnostics, keep the current failure as a locked baseline, evaluate repeated independent drives if licensed data are available, and distinguish known-IMU control from unknown-input reconstruction. Do not tune against the held-out 622 epochs.
