import math

import numpy as np
import pytest

from state_est.trajectories import OrbitTrajectory, StraightTrajectory


def _norm(vector) -> float:
    return float(np.linalg.norm(vector))


def test_straight_trajectory_is_linear_in_time():
    path = StraightTrajectory(start_ned_m=(10.0, -5.0, -100.0), velocity_ned_mps=(15.0, 2.0, 0.0))
    state = path.at(4.0)
    assert state.position_ned_m == pytest.approx((70.0, 3.0, -100.0))
    assert state.velocity_ned_mps == (15.0, 2.0, 0.0)


def test_orbit_keeps_constant_radius_and_speed():
    path = OrbitTrajectory(
        center_ned_m=(50.0, -20.0), radius_m=150.0, speed_mps=20.0, altitude_m=120.0
    )
    for t in np.linspace(0.0, 120.0, 37):
        state = path.at(float(t))
        radial = (state.position_ned_m[0] - 50.0, state.position_ned_m[1] + 20.0)
        assert _norm(radial) == pytest.approx(150.0, abs=1e-9)
        assert _norm(state.velocity_ned_mps) == pytest.approx(20.0, abs=1e-9)


def test_orbit_returns_to_start_after_one_period():
    path = OrbitTrajectory(center_ned_m=(0.0, 0.0), radius_m=100.0, speed_mps=25.0, altitude_m=50.0)
    period = 2.0 * math.pi * 100.0 / 25.0
    assert path.at(period).position_ned_m == pytest.approx(path.at(0.0).position_ned_m, abs=1e-9)


def test_velocity_is_tangent_to_the_circle():
    path = OrbitTrajectory(center_ned_m=(0.0, 0.0), radius_m=100.0, speed_mps=25.0, altitude_m=50.0)
    state = path.at(7.3)
    radial = np.array(state.position_ned_m[:2])
    tangent = np.array(state.velocity_ned_mps[:2])
    assert float(radial @ tangent) == pytest.approx(0.0, abs=1e-9)


def test_clockwise_orbit_starting_north_of_center_heads_east():
    clockwise = OrbitTrajectory(
        center_ned_m=(0.0, 0.0), radius_m=100.0, speed_mps=10.0, altitude_m=0.0
    )
    counter = OrbitTrajectory(
        center_ned_m=(0.0, 0.0), radius_m=100.0, speed_mps=10.0, altitude_m=0.0, clockwise=False
    )
    assert clockwise.at(0.0).position_ned_m[:2] == pytest.approx((100.0, 0.0))
    assert clockwise.at(0.0).velocity_ned_mps[:2] == pytest.approx((0.0, 10.0))
    assert counter.at(0.0).velocity_ned_mps[:2] == pytest.approx((0.0, -10.0))


def test_altitude_is_reported_as_negative_down():
    path = OrbitTrajectory(
        center_ned_m=(0.0, 0.0), radius_m=100.0, speed_mps=10.0, altitude_m=120.0
    )
    assert path.at(3.0).position_ned_m[2] == -120.0
    assert path.at(3.0).velocity_ned_mps[2] == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"radius_m": 0.0, "speed_mps": 10.0},
        {"radius_m": -5.0, "speed_mps": 10.0},
        {"radius_m": 100.0, "speed_mps": -1.0},
        {"radius_m": math.nan, "speed_mps": 10.0},
    ],
)
def test_invalid_orbit_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        OrbitTrajectory(center_ned_m=(0.0, 0.0), altitude_m=10.0, **kwargs)
