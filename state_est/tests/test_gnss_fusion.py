import dataclasses
import math

import numpy as np
import pytest
from scipy.stats import chi2

from common.config import StateEstConfig
from state_est.gnss_fusion import FusionStatus, TargetGnssFilter
from state_est.trajectories import OrbitTrajectory

CONFIG = StateEstConfig()
VELOCITY = np.array([15.0, 5.0, 0.0])
START = np.array([100.0, -50.0, -120.0])


def truth(t: float) -> np.ndarray:
    return START + VELOCITY * t


def feed_clean(kf: TargetGnssFilter, samples: int, dt: float = 1.0) -> float:
    """Gürültüsüz sabit hız ölçümleri verir; son zamanı döndürür."""
    t = 0.0
    for i in range(samples):
        t = i * dt
        kf.update(t, tuple(truth(t)))
    return t


def test_estimate_before_any_measurement_is_none():
    assert TargetGnssFilter(CONFIG).estimate(0.0) is None


def test_first_fix_initializes_with_configured_uncertainties():
    kf = TargetGnssFilter(CONFIG)
    result = kf.update(5.0, (1.0, 2.0, -3.0))
    assert result.status is FusionStatus.INITIALIZED
    assert result.mahalanobis_sq is None
    estimate = kf.estimate(5.0)
    assert estimate is not None
    assert estimate.position_ned_m == (1.0, 2.0, -3.0)
    assert estimate.velocity_ned_mps == (0.0, 0.0, 0.0)
    expected_diag = [
        CONFIG.measurement_noise_pos_m**2,
        CONFIG.measurement_noise_pos_m**2,
        CONFIG.measurement_noise_alt_m**2,
        *[CONFIG.initial_velocity_sigma_mps**2] * 3,
    ]
    assert np.diag(estimate.covariance) == pytest.approx(expected_diag)


def test_converges_to_true_velocity_on_noise_free_constant_velocity_data():
    kf = TargetGnssFilter(CONFIG)
    last = feed_clean(kf, 20)
    estimate = kf.estimate(last)
    assert estimate is not None
    assert estimate.position_ned_m == pytest.approx(tuple(truth(last)), abs=0.05)
    assert estimate.velocity_ned_mps == pytest.approx(tuple(VELOCITY), abs=0.05)


def test_estimate_extrapolates_along_velocity_and_inflates_covariance():
    kf = TargetGnssFilter(CONFIG)
    last = feed_clean(kf, 20)
    now = kf.estimate(last)
    later = kf.estimate(last + 5.0)
    assert now is not None
    assert later is not None
    # dönüş modellerinin küçük payı yüzünden tam sabit-hız ekstrapolasyonundan ~1 m sapabilir
    assert later.position_ned_m == pytest.approx(tuple(truth(last + 5.0)), abs=2.0)
    assert later.age_s == pytest.approx(5.0)
    assert np.trace(later.covariance) > np.trace(now.covariance)


def test_estimate_does_not_change_filter_state():
    a, b = TargetGnssFilter(CONFIG), TargetGnssFilter(CONFIG)
    last = feed_clean(a, 10)
    feed_clean(b, 10)
    assert a.estimate(last + 8.0) is not None  # yalnızca a sorgulanır
    a.update(last + 1.0, tuple(truth(last + 1.0) + 2.0))
    b.update(last + 1.0, tuple(truth(last + 1.0) + 2.0))
    assert a.estimate(last + 1.0) == b.estimate(last + 1.0)


def test_estimate_before_last_update_time_reports_the_state_time():
    kf = TargetGnssFilter(CONFIG)
    last = feed_clean(kf, 5)
    estimate = kf.estimate(last - 10.0)
    assert estimate is not None
    assert estimate.timestamp == last
    assert estimate.age_s == 0.0


def test_isolated_outlier_is_rejected_and_does_not_disturb_the_estimate():
    kf = TargetGnssFilter(CONFIG)
    last = feed_clean(kf, 15)
    before = kf.estimate(last)
    result = kf.update(last + 1.0, tuple(truth(last + 1.0) + np.array([250.0, -100.0, 0.0])))
    assert result.status is FusionStatus.REJECTED_OUTLIER
    assert result.mahalanobis_sq is not None
    assert result.mahalanobis_sq > kf.gate_threshold
    assert not result.is_accepted
    after = kf.estimate(last + 1.0)
    assert before is not None
    assert after is not None
    assert after.position_ned_m == pytest.approx(tuple(truth(last + 1.0)), abs=0.5)
    # rejection sayacı sıfırlanır: sonraki temiz ölçüm kabul edilir
    assert kf.update(last + 2.0, tuple(truth(last + 2.0))).status is FusionStatus.ACCEPTED


def test_persistent_offset_reinitializes_after_the_configured_number_of_rejections():
    config = dataclasses.replace(CONFIG, max_consecutive_rejections=3)
    kf = TargetGnssFilter(config)
    last = feed_clean(kf, 15)
    offset = np.array([300.0, 0.0, 0.0])
    statuses = [
        kf.update(last + i, tuple(truth(last + i) + offset)).status for i in (1.0, 2.0, 3.0)
    ]
    assert statuses == [
        FusionStatus.REJECTED_OUTLIER,
        FusionStatus.REJECTED_OUTLIER,
        FusionStatus.REINITIALIZED,
    ]
    estimate = kf.estimate(last + 3.0)
    assert estimate is not None
    assert estimate.position_ned_m == pytest.approx(tuple(truth(last + 3.0) + offset), abs=1e-9)
    assert estimate.velocity_ned_mps == pytest.approx(tuple(VELOCITY), abs=0.5)  # hız korunur
    assert np.diag(estimate.covariance)[3] == pytest.approx(config.initial_velocity_sigma_mps**2)
    assert FusionStatus.REINITIALIZED.value == "reinitialized"
    assert kf.update(last + 4.0, tuple(truth(last + 4.0) + offset)).status is FusionStatus.ACCEPTED


def test_out_of_order_measurement_is_rejected_without_side_effects():
    a, b = TargetGnssFilter(CONFIG), TargetGnssFilter(CONFIG)
    last = feed_clean(a, 10)
    feed_clean(b, 10)
    result = a.update(last - 3.0, (0.0, 0.0, 0.0))
    assert result.status is FusionStatus.REJECTED_OUT_OF_ORDER
    assert a.estimate(last) == b.estimate(last)


def test_measurement_with_duplicate_timestamp_is_processed():
    kf = TargetGnssFilter(CONFIG)
    last = feed_clean(kf, 10)
    result = kf.update(last, tuple(truth(last) + 1.0))
    assert result.status is FusionStatus.ACCEPTED
    estimate = kf.estimate(last)
    assert estimate is not None
    assert all(math.isfinite(v) for v in estimate.position_ned_m)


def test_estimate_expires_after_max_prediction_age():
    config = dataclasses.replace(CONFIG, max_prediction_age_s=4.0)
    kf = TargetGnssFilter(config)
    last = feed_clean(kf, 5)
    assert kf.estimate(last + 3.9) is not None
    assert kf.estimate(last + 4.1) is None


def test_age_counts_from_last_accepted_measurement_not_from_rejected_ones():
    kf = TargetGnssFilter(CONFIG)
    last = feed_clean(kf, 15)
    kf.update(last + 1.0, tuple(truth(last + 1.0) + 500.0))  # reddedilir
    estimate = kf.estimate(last + 1.0)
    assert estimate is not None
    assert estimate.age_s == pytest.approx(1.0)


def test_reset_forgets_everything():
    kf = TargetGnssFilter(CONFIG)
    feed_clean(kf, 5)
    kf.reset()
    assert not kf.is_initialized
    assert kf.estimate(10.0) is None
    assert kf.update(10.0, (0.0, 0.0, 0.0)).status is FusionStatus.INITIALIZED


def test_gate_threshold_is_the_chi_square_quantile_with_three_dof():
    kf = TargetGnssFilter(dataclasses.replace(CONFIG, gate_probability=0.99))
    assert kf.gate_threshold == pytest.approx(float(chi2.ppf(0.99, df=3)))


def test_covariance_stays_symmetric_and_positive_definite_with_dropouts():
    rng = np.random.default_rng(0)
    kf = TargetGnssFilter(CONFIG)
    t = 0.0
    for _ in range(1000):
        t += float(rng.choice([0.2, 1.0, 1.0, 6.0]))  # düzensiz örnekleme ve uzun kayıplar
        kf.update(t, tuple(truth(t) + rng.normal(0.0, 5.0, size=3)))
        estimate = kf.estimate(t)
        if estimate is None:
            continue
        cov = np.array(estimate.covariance)
        assert cov == pytest.approx(cov.T, rel=1e-9, abs=1e-9)
        assert np.linalg.eigvalsh(cov).min() > 0.0


def _reference_filter(
    times: np.ndarray, measurements: np.ndarray, config: StateEstConfig
) -> np.ndarray:
    """Bağımsız, doğrudan denklemlerle yazılmış Kalman filtresi (kapı ve sıfırlama yok)."""
    r = np.diag([config.measurement_noise_pos_m**2] * 2 + [config.measurement_noise_alt_m**2])
    h = np.hstack([np.eye(3), np.zeros((3, 3))])
    x = np.r_[measurements[0], np.zeros(3)]
    p = np.diag(np.r_[np.diag(r), [config.initial_velocity_sigma_mps**2] * 3])
    sigmas = [config.quiet_accel_mps2] * 2 + [config.process_noise_vertical_accel_mps2]
    history = [x.copy()]
    for k in range(1, len(times)):
        dt = times[k] - times[k - 1]
        f = np.eye(6)
        f[:3, 3:] = dt * np.eye(3)
        q = np.zeros((6, 6))
        for axis, sigma in enumerate(sigmas):
            q[axis, axis] = sigma**2 * dt**4 / 4
            q[axis, axis + 3] = q[axis + 3, axis] = sigma**2 * dt**3 / 2
            q[axis + 3, axis + 3] = sigma**2 * dt**2
        x, p = f @ x, f @ p @ f.T + q
        gain = p @ h.T @ np.linalg.inv(h @ p @ h.T + r)
        x = x + gain @ (measurements[k] - h @ x)
        p = (np.eye(6) - gain @ h) @ p
        history.append(x.copy())
    return np.array(history)


def test_single_model_configuration_matches_an_independent_kalman_implementation():
    rng = np.random.default_rng(5)
    config = dataclasses.replace(
        CONFIG,
        gate_probability=1.0 - 1e-12,  # kapı fiilen kapalı
        quiet_accel_mps2=3.0,
        maneuver_accel_mps2=0.0,  # tek model: saf sabit hız filtresi
        turn_rates_rps=(),
    )
    times = np.cumsum(rng.uniform(0.3, 2.5, size=60))
    measurements = np.array([truth(t) + rng.normal(0.0, 6.0, size=3) for t in times])
    expected = _reference_filter(times, measurements, config)

    kf = TargetGnssFilter(config)
    for i, (t, z) in enumerate(zip(times, measurements, strict=True)):
        kf.update(float(t), tuple(z))
        estimate = kf.estimate(float(t))
        assert estimate is not None
        actual = np.r_[estimate.position_ned_m, estimate.velocity_ned_mps]
        assert actual == pytest.approx(expected[i], abs=1e-6)


CV_ONLY = dataclasses.replace(
    CONFIG, quiet_accel_mps2=0.5, maneuver_accel_mps2=0.0, turn_rates_rps=()
)


@pytest.mark.parametrize("config", [CONFIG, CV_ONLY], ids=["imm", "cv_only"])
def test_filter_is_not_overconfident_on_model_consistent_data(config):
    """NEES ortalaması durum boyutunu (6) belirgin aşmamalı; aşarsa filtre fazla güveniyordur."""
    rng = np.random.default_rng(9)
    sigma = np.array([config.measurement_noise_pos_m] * 2 + [config.measurement_noise_alt_m])
    nees = []
    for _ in range(80):
        kf = TargetGnssFilter(config)
        for i in range(40):
            t = float(i)
            kf.update(t, tuple(truth(t) + rng.normal(size=3) * sigma))
            estimate = kf.estimate(t)
            assert estimate is not None
            if i >= 10:
                actual = np.r_[estimate.position_ned_m, estimate.velocity_ned_mps]
                error = actual - np.r_[truth(t), VELOCITY]
                nees.append(float(error @ np.linalg.solve(np.array(estimate.covariance), error)))
    assert np.mean(nees) < 6.0 * 1.2


def test_no_false_rejections_on_model_consistent_noise():
    rng = np.random.default_rng(10)
    sigma = np.array([CONFIG.measurement_noise_pos_m] * 2 + [CONFIG.measurement_noise_alt_m])
    kf = TargetGnssFilter(CONFIG)
    rejected = 0
    total = 3000
    for i in range(total):
        t = float(i)
        result = kf.update(t, tuple(truth(t) + rng.normal(size=3) * sigma))
        rejected += result.status is FusionStatus.REJECTED_OUTLIER
    assert rejected / total < 0.005


@pytest.mark.parametrize(
    ("timestamp", "position"),
    [
        (math.nan, (0.0, 0.0, 0.0)),
        (0.0, (math.inf, 0.0, 0.0)),
        (0.0, (0.0, 0.0, math.nan)),
        (0.0, (0.0, 0.0)),
    ],
)
def test_malformed_measurements_raise_instead_of_corrupting_the_state(timestamp, position):
    kf = TargetGnssFilter(CONFIG)
    with pytest.raises(ValueError, match="sonlu"):
        kf.update(timestamp, position)
    assert not kf.is_initialized


def _circular_truth(t: float) -> np.ndarray:
    orbit = OrbitTrajectory((0.0, 0.0), 133.0, 20.0, 120.0)
    return np.array(orbit.at(t).position_ned_m)


def test_model_probabilities_are_reported_and_sum_to_one():
    kf = TargetGnssFilter(CONFIG)
    feed_clean(kf, 10)
    estimate = kf.estimate(9.0)
    assert estimate is not None
    names = [name for name, _ in estimate.model_probabilities]
    assert names == list(kf.model_names) == ["quiet", "maneuver", "turn+0.15", "turn-0.15"]
    assert sum(p for _, p in estimate.model_probabilities) == pytest.approx(1.0)


def test_quiet_model_dominates_on_straight_flight():
    kf = TargetGnssFilter(CONFIG)
    last = feed_clean(kf, 30)
    estimate = kf.estimate(last)
    assert estimate is not None
    assert dict(estimate.model_probabilities)["quiet"] > 0.8


def test_clockwise_turn_model_takes_over_on_a_circling_target():
    rng = np.random.default_rng(2)
    kf = TargetGnssFilter(CONFIG)
    for i in range(40):
        t = float(i)
        kf.update(t, tuple(_circular_truth(t) + rng.normal(size=3) * 2.0))
    estimate = kf.estimate(39.0)
    assert estimate is not None
    probabilities = dict(estimate.model_probabilities)
    assert probabilities["turn+0.15"] > 0.5
    assert probabilities["turn-0.15"] < 0.1


def test_turn_models_make_coasting_through_a_turn_much_more_accurate():
    def coast_error(config: StateEstConfig) -> float:
        rng = np.random.default_rng(4)
        kf = TargetGnssFilter(config)
        for i in range(40):
            t = float(i)
            kf.update(t, tuple(_circular_truth(t) + rng.normal(size=3) * 3.0))
        estimate = kf.estimate(47.0)  # 8 sn veri kaybı
        assert estimate is not None
        return float(np.linalg.norm(np.subtract(estimate.position_ned_m, _circular_truth(47.0))))

    assert coast_error(CONFIG) < 0.5 * coast_error(CV_ONLY)


def test_maneuver_model_keeps_the_filter_alive_when_the_target_turns_harder_than_expected():
    """Tek sakin model sert manevrada ölçümleri 'aykırı' sayıp kilitlenir; IMM sayamaz."""
    tight = OrbitTrajectory((0.0, 0.0), 60.0, 25.0, 120.0)  # merkezcil ivme ~10 m/s²
    rng = np.random.default_rng(6)
    sigma = np.array([5.0, 5.0, 8.0])
    measurements = [
        (float(t), np.array(tight.at(float(t)).position_ned_m) + rng.normal(size=3) * sigma)
        for t in range(120)
    ]

    def rejections(config: StateEstConfig) -> int:
        kf = TargetGnssFilter(config)
        return sum(
            kf.update(t, tuple(z)).status is FusionStatus.REJECTED_OUTLIER for t, z in measurements
        )

    assert rejections(CV_ONLY) > 10
    assert rejections(CONFIG) <= 3
