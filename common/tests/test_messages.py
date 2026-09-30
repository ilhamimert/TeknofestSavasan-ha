import dataclasses
import math

import pytest

from common.messages import (
    Detection,
    GuidanceCommand,
    LockStatus,
    MissionPhase,
    OwnTelemetry,
    TargetGnss,
    TargetState,
    Track,
)


def test_detection_center_and_size():
    det = Detection(bbox=(10, 20, 30, 60), conf=0.9, class_id=0, timestamp=1.0)
    assert det.center_px == (20.0, 40.0)
    assert det.size_px == (20.0, 40.0)


def test_messages_are_immutable():
    track = Track(track_id=1, bbox=(0, 0, 1, 1), conf=0.5, class_id=0, timestamp=1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        track.conf = 0.9  # type: ignore[misc]
    assert dataclasses.replace(track, conf=0.9).conf == 0.9


@pytest.mark.parametrize("bbox", [(5, 0, 1, 1), (0, 5, 1, 1), (0, 0, 1), (0, 0, float("nan"), 1)])
def test_invalid_bbox_rejected(bbox):
    with pytest.raises(ValueError):
        Detection(bbox=bbox, conf=0.5, class_id=0, timestamp=0.0)


def test_conf_out_of_range_rejected():
    with pytest.raises(ValueError):
        Detection(bbox=(0, 0, 1, 1), conf=1.5, class_id=0, timestamp=0.0)


def test_negative_track_id_rejected():
    with pytest.raises(ValueError):
        Track(track_id=-1, bbox=(0, 0, 1, 1), conf=0.5, class_id=0, timestamp=0.0)


def test_nan_timestamp_rejected():
    with pytest.raises(ValueError):
        Detection(bbox=(0, 0, 1, 1), conf=0.5, class_id=0, timestamp=math.nan)


def test_target_state_range_and_optional_covariance():
    state = TargetState(position_ned_m=(3.0, 4.0, 0.0), velocity_ned_mps=(0, 0, 0), timestamp=0.0)
    assert state.range_m == 5.0
    assert state.covariance is None


def test_target_state_covariance_shape_checked():
    with pytest.raises(ValueError):
        TargetState(
            position_ned_m=(0, 0, 0),
            velocity_ned_mps=(0, 0, 0),
            timestamp=0.0,
            covariance=((1.0,) * 3,) * 3,
        )


def test_guidance_command_defaults_and_phase():
    cmd = GuidanceCommand(
        timestamp=0.0, roll_rad=0.1, pitch_rad=0.0, yaw_rate_rps=0.2, throttle=0.5
    )
    assert cmd.phase is MissionPhase.IDLE


@pytest.mark.parametrize(
    "fields",
    [
        {"roll_rad": math.radians(61), "pitch_rad": 0, "yaw_rate_rps": 0, "throttle": 0.5},
        {"roll_rad": 0, "pitch_rad": -math.radians(61), "yaw_rate_rps": 0, "throttle": 0.5},
        {"roll_rad": 0, "pitch_rad": 0, "yaw_rate_rps": 0, "throttle": 1.2},
        {"roll_rad": math.nan, "pitch_rad": 0, "yaw_rate_rps": 0, "throttle": 0.5},
        {"roll_rad": 0, "pitch_rad": 0, "yaw_rate_rps": math.inf, "throttle": 0.5},
    ],
)
def test_invalid_guidance_command_rejected(fields):
    with pytest.raises(ValueError):
        GuidanceCommand(timestamp=0.0, **fields)


def test_lock_status_requires_rect_when_locked():
    assert not LockStatus(is_locked=False, timestamp=0.0).is_locked
    with pytest.raises(ValueError):
        LockStatus(is_locked=True, timestamp=0.0)
    with pytest.raises(ValueError):
        LockStatus(is_locked=True, timestamp=0.0, rect=(5, 5, 1, 1))


def test_target_gnss_range_checks():
    TargetGnss(lat_deg=39.9, lon_deg=32.8, alt_m=100.0, speed_mps=18.0, timestamp=0.0)
    with pytest.raises(ValueError):
        TargetGnss(lat_deg=91.0, lon_deg=0.0, alt_m=0.0, speed_mps=0.0, timestamp=0.0)
    with pytest.raises(ValueError):
        TargetGnss(lat_deg=0.0, lon_deg=0.0, alt_m=math.nan, speed_mps=0.0, timestamp=0.0)


def test_own_telemetry_rejects_bad_longitude():
    with pytest.raises(ValueError):
        OwnTelemetry(0.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
