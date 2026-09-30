import dataclasses
import math

import numpy as np
import pytest

from common.config import StateEstConfig
from common.messages import OwnTelemetry, TargetGnss, Track
from state_est.estimator import StateEstimator
from state_est.geo import LocalFrame
from state_est.gnss_fusion import FusionStatus

ORIGIN = (39.9334, 32.8597, 850.0)
FRAME = LocalFrame(*ORIGIN)
TARGET_VELOCITY = np.array([15.0, 5.0, 0.0])
TARGET_START = np.array([400.0, 300.0, -200.0])  # NED, orijine göre


def target_fix(t: float, offset=(0.0, 0.0, 0.0)) -> TargetGnss:
    lat, lon, alt = FRAME.to_geodetic(tuple(TARGET_START + TARGET_VELOCITY * t + offset))
    return TargetGnss(lat, lon, alt, speed_mps=float(np.linalg.norm(TARGET_VELOCITY)), timestamp=t)


def own_telemetry(t: float, ned=(0.0, 0.0, -100.0)) -> OwnTelemetry:
    lat, lon, alt = FRAME.to_geodetic(ned)
    return OwnTelemetry(lat, lon, alt, 12.0, 0.0, 0.0, 0.0, timestamp=t)


def test_returns_none_without_any_input():
    assert StateEstimator().update([]) is None


def test_returns_none_until_both_target_fix_and_own_telemetry_are_known():
    estimator = StateEstimator()
    assert estimator.update([], target_gnss=target_fix(0.0)) is None
    other = StateEstimator()
    assert other.update([], own=own_telemetry(0.0)) is None


def test_relative_position_is_target_minus_own_in_ned():
    estimator = StateEstimator()
    state = estimator.update([], target_gnss=target_fix(0.0), own=own_telemetry(0.0))
    assert state is not None
    assert state.position_ned_m == pytest.approx((400.0, 300.0, -100.0), abs=1e-6)
    assert state.range_m == pytest.approx(math.sqrt(400.0**2 + 300.0**2 + 100.0**2), abs=1e-6)
    assert state.timestamp == 0.0
    assert state.track_id is None


def test_velocity_is_the_targets_absolute_velocity_not_relative_to_us():
    estimator = StateEstimator()
    state = None
    for t in range(15):
        state = estimator.update(
            [],
            target_gnss=target_fix(float(t)),
            own=own_telemetry(float(t), (t * 12.0, 0.0, -100.0)),
        )
    assert state is not None
    assert state.velocity_ned_mps == pytest.approx(tuple(TARGET_VELOCITY), abs=0.05)


def test_state_is_extrapolated_to_the_latest_input_time():
    estimator = StateEstimator()
    for t in range(15):
        estimator.update([], target_gnss=target_fix(float(t)), own=own_telemetry(float(t)))
    state = estimator.update([], own=own_telemetry(16.5))  # hedef ölçümü gelmedi (kayıp)
    assert state is not None
    assert state.timestamp == 16.5
    expected = TARGET_START + TARGET_VELOCITY * 16.5 - np.array([0.0, 0.0, -100.0])
    assert state.position_ned_m == pytest.approx(tuple(expected), abs=1.0)


def test_covariance_is_a_valid_six_by_six_tuple_and_grows_during_dropout():
    estimator = StateEstimator()
    for t in range(15):
        fresh = estimator.update([], target_gnss=target_fix(float(t)), own=own_telemetry(float(t)))
    stale = estimator.update([], own=own_telemetry(20.0))
    assert fresh is not None
    assert stale is not None
    assert fresh.covariance is not None
    assert stale.covariance is not None
    assert len(stale.covariance) == 6
    assert np.trace(np.array(stale.covariance)) > np.trace(np.array(fresh.covariance))


def test_gnss_outlier_does_not_move_the_state():
    estimator = StateEstimator()
    for t in range(15):
        estimator.update([], target_gnss=target_fix(float(t)), own=own_telemetry(float(t)))
    state = estimator.update(
        [], target_gnss=target_fix(15.0, offset=(300.0, -200.0, 0.0)), own=own_telemetry(15.0)
    )
    assert state is not None
    expected = TARGET_START + TARGET_VELOCITY * 15.0 - np.array([0.0, 0.0, -100.0])
    assert state.position_ned_m == pytest.approx(tuple(expected), abs=1.0)


def test_no_state_when_our_telemetry_is_too_old():
    config = dataclasses.replace(StateEstConfig(), max_own_telemetry_age_s=1.0)
    estimator = StateEstimator(config)
    estimator.update([], target_gnss=target_fix(0.0), own=own_telemetry(0.0))
    assert estimator.update([], target_gnss=target_fix(0.5)) is not None  # 0.5 s eski: olur
    assert estimator.update([], target_gnss=target_fix(2.0)) is None  # 2 s eski: olmaz


def test_no_state_after_the_target_data_expires():
    config = dataclasses.replace(StateEstConfig(), max_prediction_age_s=3.0)
    estimator = StateEstimator(config)
    estimator.update([], target_gnss=target_fix(0.0), own=own_telemetry(0.0))
    assert estimator.update([], own=own_telemetry(2.0)) is not None
    assert estimator.update([], own=own_telemetry(3.5)) is None


def test_stale_own_telemetry_does_not_overwrite_newer_one():
    estimator = StateEstimator()
    estimator.update([], target_gnss=target_fix(5.0), own=own_telemetry(5.0, (0.0, 0.0, -100.0)))
    estimator.update([], own=own_telemetry(4.0, (999.0, 0.0, -100.0)))  # eski paket, yok sayılır
    state = estimator.update([], own=own_telemetry(5.0, (0.0, 0.0, -100.0)))
    assert state is not None
    assert state.position_ned_m[0] == pytest.approx(
        TARGET_START[0] + TARGET_VELOCITY[0] * 5.0, abs=1e-3
    )


def test_tracks_are_accepted_but_do_not_change_the_gnss_estimate_yet():
    track = Track(1, (10, 10, 50, 40), 0.9, 0, 0.0)
    with_tracks, without = StateEstimator(), StateEstimator()
    a = with_tracks.update([track], target_gnss=target_fix(0.0), own=own_telemetry(0.0))
    b = without.update([], target_gnss=target_fix(0.0), own=own_telemetry(0.0))
    assert a == b


def test_reset_clears_the_estimate():
    estimator = StateEstimator()
    estimator.update([], target_gnss=target_fix(0.0), own=own_telemetry(0.0))
    estimator.reset()
    assert estimator.update([], own=own_telemetry(1.0)) is None


def test_last_fusion_reports_what_happened_to_the_latest_target_fix():
    estimator = StateEstimator()
    before_any_fix = estimator.last_fusion

    estimator.update([], target_gnss=target_fix(0.0), own=own_telemetry(0.0))
    after_first_fix = estimator.last_fusion

    for t in range(1, 10):
        estimator.update([], target_gnss=target_fix(float(t)), own=own_telemetry(float(t)))
    outlier = target_fix(10.0, offset=(400.0, 0.0, 0.0))
    estimator.update([], target_gnss=outlier, own=own_telemetry(10.0))
    after_outlier = estimator.last_fusion

    assert before_any_fix is None
    assert after_first_fix is not None
    assert after_first_fix.status is FusionStatus.INITIALIZED
    assert after_outlier is not None
    assert after_outlier.status is FusionStatus.REJECTED_OUTLIER
