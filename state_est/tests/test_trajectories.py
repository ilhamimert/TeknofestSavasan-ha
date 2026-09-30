import math
from typing import Any

import numpy as np
import pytest

from state_est.trajectories import OrbitTrajectory, RacetrackTrajectory, StraightTrajectory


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


def _race(**overrides: Any) -> RacetrackTrajectory:
    params: dict[str, Any] = {
        "center_ned_m": (0.0, 0.0),
        "straight_length_m": 600.0,
        "turn_radius_m": 120.0,
        "speed_mps": 20.0,
        "altitude_m": 100.0,
    }
    return RacetrackTrajectory(**(params | overrides))


def test_racetrack_lap_length_and_periodicity():
    race = _race()
    assert race.lap_length_m == pytest.approx(2 * 600.0 + 2 * math.pi * 120.0)
    period = race.lap_length_m / 20.0
    assert race.at(period + 3.7).position_ned_m == pytest.approx(
        race.at(3.7).position_ned_m, abs=1e-6
    )


def test_racetrack_speed_is_constant_everywhere():
    race = _race(heading_rad=0.7)
    for t in np.linspace(0.0, 200.0, 97):
        assert _norm(race.at(float(t)).velocity_ned_mps) == pytest.approx(20.0, abs=1e-9)


def test_racetrack_path_is_continuous_and_velocity_matches_the_position_derivative():
    race = _race(heading_rad=1.1)
    eps = 1e-4
    for t in np.linspace(0.0, 160.0, 161):  # düz hat ve dönüş birleşimlerini de kapsar
        before, after = race.at(float(t) - eps), race.at(float(t) + eps)
        numeric = (np.array(after.position_ned_m) - np.array(before.position_ned_m)) / (2 * eps)
        assert numeric == pytest.approx(race.at(float(t)).velocity_ned_mps, abs=1e-3)


def test_racetrack_has_centripetal_acceleration_only_in_the_turns():
    race = _race()
    eps = 1e-3

    def acceleration(t: float) -> float:
        v_before = np.array(race.at(t - eps).velocity_ned_mps)
        v_after = np.array(race.at(t + eps).velocity_ned_mps)
        return float(np.linalg.norm(v_after - v_before) / (2 * eps))

    assert acceleration(10.0) == pytest.approx(0.0, abs=1e-6)  # 1. düz hat
    turn_time = (600.0 + math.pi * 120.0 / 2) / 20.0  # 1. dönüşün ortası
    assert acceleration(turn_time) == pytest.approx(20.0**2 / 120.0, rel=1e-3)


def test_racetrack_starts_at_the_beginning_of_the_first_straight():
    race = _race(center_ned_m=(50.0, -30.0))
    state = race.at(0.0)
    assert state.position_ned_m == pytest.approx((50.0 - 300.0, -30.0 - 120.0, -100.0))
    assert state.velocity_ned_mps == pytest.approx((20.0, 0.0, 0.0))


def test_counter_clockwise_racetrack_mirrors_the_clockwise_one():
    clockwise, counter = _race(), _race(clockwise=False)
    for t in (5.0, 40.0, 70.0, 120.0):
        a, b = clockwise.at(t), counter.at(t)
        assert b.position_ned_m[0] == pytest.approx(a.position_ned_m[0])
        assert b.position_ned_m[1] == pytest.approx(-a.position_ned_m[1])
        assert b.velocity_ned_mps[1] == pytest.approx(-a.velocity_ned_mps[1])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"straight_length_m": -1.0},
        {"turn_radius_m": 0.0},
        {"speed_mps": -5.0},
        {"speed_mps": math.nan},
    ],
)
def test_invalid_racetrack_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        _race(**kwargs)
