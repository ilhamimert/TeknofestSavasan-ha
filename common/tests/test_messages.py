import dataclasses
import math

import pytest

from common.messages import CommandMode, Detection, GuidanceCommand, TargetState, Track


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


def test_guidance_attitude_requires_all_fields():
    cmd = GuidanceCommand.attitude(
        timestamp=0.0, roll_rad=0.1, pitch_rad=0.0, yaw_rad=1.0, throttle=0.5
    )
    assert cmd.mode is CommandMode.ATTITUDE
    with pytest.raises(ValueError):
        GuidanceCommand(mode=CommandMode.ATTITUDE, timestamp=0.0, roll_rad=0.1)


def test_guidance_velocity_and_throttle_range():
    cmd = GuidanceCommand.velocity(timestamp=0.0, vn_mps=1.0, ve_mps=0.0, vd_mps=0.0)
    assert cmd.mode is CommandMode.VELOCITY
    with pytest.raises(ValueError):
        GuidanceCommand.attitude(
            timestamp=0.0, roll_rad=0, pitch_rad=0, yaw_rad=0, throttle=1.2
        )


def test_nan_in_command_or_timestamp_rejected():
    with pytest.raises(ValueError):
        GuidanceCommand.attitude(
            timestamp=0.0, roll_rad=math.nan, pitch_rad=0, yaw_rad=0, throttle=0.5
        )
    with pytest.raises(ValueError):
        GuidanceCommand.velocity(timestamp=0.0, vn_mps=1.0, ve_mps=math.inf, vd_mps=0.0)
    with pytest.raises(ValueError):
        Detection(bbox=(0, 0, 1, 1), conf=0.5, class_id=0, timestamp=math.nan)
