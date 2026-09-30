import math

import numpy as np
import pytest

from common.config import StateEstConfig
from state_est.motion_models import STATE_DIM, MotionModel, build_motion_models
from state_est.trajectories import OrbitTrajectory


def _state(orbit: OrbitTrajectory, t: float) -> np.ndarray:
    truth = orbit.at(t)
    return np.array([*truth.position_ned_m, *truth.velocity_ned_mps])


def test_straight_model_is_the_constant_velocity_transition():
    model = MotionModel("quiet", accel_sigma_mps2=1.0, vertical_accel_sigma_mps2=0.5)
    expected = np.eye(STATE_DIM)
    expected[:3, 3:] = 2.0 * np.eye(3)
    assert model.transition(2.0) == pytest.approx(expected)


def test_turn_model_reduces_to_constant_velocity_as_the_rate_vanishes():
    straight = MotionModel("q", 1.0, 0.5).transition(3.0)
    nearly = MotionModel("t", 1.0, 0.5, turn_rate_rps=1e-12).transition(3.0)
    assert nearly == pytest.approx(straight, abs=1e-9)


@pytest.mark.parametrize("clockwise", [True, False])
@pytest.mark.parametrize("dt", [0.1, 1.0, 7.3])
def test_turn_model_reproduces_exact_circular_motion(clockwise, dt):
    orbit = OrbitTrajectory((10.0, -20.0), 150.0, 20.0, 120.0, clockwise=clockwise)
    model = MotionModel("ct", 1.0, 0.5, turn_rate_rps=orbit.angular_rate_rps)
    predicted = model.transition(dt) @ _state(orbit, 5.0)
    assert predicted == pytest.approx(_state(orbit, 5.0 + dt), abs=1e-9)


def test_turn_model_keeps_speed_and_altitude():
    model = MotionModel("ct", 1.0, 0.5, turn_rate_rps=0.2)
    x = np.array([0.0, 0.0, -100.0, 18.0, 7.0, 0.0])
    y = model.transition(4.0) @ x
    assert np.linalg.norm(y[3:5]) == pytest.approx(np.linalg.norm(x[3:5]))
    assert y[2] == pytest.approx(-100.0)


def test_process_noise_is_symmetric_positive_semidefinite():
    q = MotionModel("m", 3.0, 0.5, turn_rate_rps=0.1).process_noise(1.5)
    assert q == pytest.approx(q.T)
    assert np.linalg.eigvalsh(q).min() >= -1e-12


def test_process_noise_matches_the_piecewise_constant_acceleration_model():
    dt, sigma = 2.0, 3.0
    q = MotionModel("m", sigma, 0.5).process_noise(dt)
    assert q[0, 0] == pytest.approx(sigma**2 * dt**4 / 4)
    assert q[0, 3] == pytest.approx(sigma**2 * dt**3 / 2)
    assert q[3, 3] == pytest.approx(sigma**2 * dt**2)
    assert q[2, 2] == pytest.approx(0.5**2 * dt**4 / 4)  # dikey eksen kendi σ'sıyla


def test_zero_time_step_changes_nothing():
    model = MotionModel("m", 3.0, 0.5, turn_rate_rps=0.2)
    assert model.transition(0.0) == pytest.approx(np.eye(STATE_DIM))
    assert model.process_noise(0.0) == pytest.approx(np.zeros((STATE_DIM, STATE_DIM)))


def test_default_config_builds_quiet_maneuver_and_two_turn_models():
    models = build_motion_models(StateEstConfig())
    assert [m.name for m in models] == ["quiet", "maneuver", "turn+0.15", "turn-0.15"]
    assert [m.turn_rate_rps for m in models] == [0.0, 0.0, 0.15, -0.15]


def test_models_can_be_disabled_down_to_a_single_constant_velocity_model():
    config = StateEstConfig(maneuver_accel_mps2=0.0, turn_rates_rps=())
    assert [m.name for m in build_motion_models(config)] == ["quiet"]


def test_each_turn_rate_adds_a_clockwise_and_a_counter_clockwise_model():
    config = StateEstConfig(turn_rates_rps=(0.1, 0.3))
    names = [m.name for m in build_motion_models(config)]
    assert names == ["quiet", "maneuver", "turn+0.10", "turn-0.10", "turn+0.30", "turn-0.30"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"accel_sigma_mps2": 0.0, "vertical_accel_sigma_mps2": 0.5},
        {"accel_sigma_mps2": 1.0, "vertical_accel_sigma_mps2": -1.0},
        {"accel_sigma_mps2": math.nan, "vertical_accel_sigma_mps2": 0.5},
        {"accel_sigma_mps2": 1.0, "vertical_accel_sigma_mps2": 0.5, "turn_rate_rps": math.inf},
    ],
)
def test_invalid_model_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        MotionModel("bad", **kwargs)
