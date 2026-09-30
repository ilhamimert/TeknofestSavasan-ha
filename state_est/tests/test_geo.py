import math

import numpy as np
import pytest

from state_est.geo import (
    WGS84_A_M,
    WGS84_E2,
    WGS84_F,
    LocalFrame,
    ecef_to_geodetic,
    geodetic_to_ecef,
)

WGS84_B_M = WGS84_A_M * (1.0 - WGS84_F)
ANKARA = (39.9334, 32.8597, 850.0)


def test_ecef_of_known_points():
    assert geodetic_to_ecef(0.0, 0.0, 0.0) == pytest.approx((WGS84_A_M, 0.0, 0.0), abs=1e-6)
    assert geodetic_to_ecef(0.0, 90.0, 0.0) == pytest.approx((0.0, WGS84_A_M, 0.0), abs=1e-6)
    assert geodetic_to_ecef(90.0, 0.0, 0.0) == pytest.approx((0.0, 0.0, WGS84_B_M), abs=1e-6)


def test_altitude_moves_point_along_the_ellipsoid_normal_at_equator():
    x, _, _ = geodetic_to_ecef(0.0, 0.0, 1000.0)
    assert x == pytest.approx(WGS84_A_M + 1000.0, abs=1e-6)


def test_geodetic_ecef_round_trip_over_the_whole_globe():
    rng = np.random.default_rng(1)
    for _ in range(500):
        lat = rng.uniform(-90.0, 90.0)
        lon = rng.uniform(-180.0, 180.0)
        alt = rng.uniform(-400.0, 30_000.0)
        lat2, lon2, alt2 = ecef_to_geodetic(*geodetic_to_ecef(lat, lon, alt))
        assert lat2 == pytest.approx(lat, abs=1e-9)
        assert alt2 == pytest.approx(alt, abs=1e-6)
        if abs(lat) < 89.999:  # kutuplarda boylam tanımsız
            assert lon2 == pytest.approx(lon, abs=1e-9)


def test_origin_maps_to_zero():
    frame = LocalFrame(*ANKARA)
    assert frame.to_ned(*ANKARA) == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)


def test_small_northward_step_matches_meridian_radius_plus_altitude():
    lat0, lon0, alt0 = ANKARA
    frame = LocalFrame(lat0, lon0, alt0)
    step_deg = 1e-3
    sin_lat = math.sin(math.radians(lat0))
    meridian_radius = WGS84_A_M * (1.0 - WGS84_E2) / (1.0 - WGS84_E2 * sin_lat**2) ** 1.5
    north, east, _ = frame.to_ned(lat0 + step_deg, lon0, alt0)
    assert north == pytest.approx((meridian_radius + alt0) * math.radians(step_deg), abs=1e-3)
    assert east == pytest.approx(0.0, abs=1e-3)


def test_small_eastward_step_matches_prime_vertical_radius():
    lat0, lon0, alt0 = ANKARA
    frame = LocalFrame(lat0, lon0, alt0)
    step_deg = 1e-3
    sin_lat = math.sin(math.radians(lat0))
    prime_vertical = WGS84_A_M / math.sqrt(1.0 - WGS84_E2 * sin_lat**2)
    expected = (prime_vertical + alt0) * math.cos(math.radians(lat0)) * math.radians(step_deg)
    _, east, _ = frame.to_ned(lat0, lon0 + step_deg, alt0)
    assert east == pytest.approx(expected, abs=1e-3)


def test_down_axis_points_toward_the_earth():
    lat0, lon0, alt0 = ANKARA
    frame = LocalFrame(lat0, lon0, alt0)
    _, _, down = frame.to_ned(lat0, lon0, alt0 + 10.0)
    assert down == pytest.approx(-10.0, abs=1e-6)


def test_local_frame_round_trip_within_tens_of_kilometres():
    frame = LocalFrame(*ANKARA)
    rng = np.random.default_rng(2)
    for _ in range(200):
        ned = tuple(rng.uniform(-50_000.0, 50_000.0, size=3))
        back = frame.to_ned(*frame.to_geodetic(ned))
        assert back == pytest.approx(ned, abs=1e-6)


@pytest.mark.parametrize(
    ("lat", "lon", "alt"),
    [
        (91.0, 0.0, 0.0),
        (-90.5, 0.0, 0.0),
        (0.0, 181.0, 0.0),
        (math.nan, 0.0, 0.0),
        (0.0, 0.0, math.inf),
    ],
)
def test_invalid_geodetic_input_is_rejected(lat, lon, alt):
    with pytest.raises(ValueError):
        geodetic_to_ecef(lat, lon, alt)
    with pytest.raises(ValueError):
        LocalFrame(lat, lon, alt)
