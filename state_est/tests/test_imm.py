import math

import numpy as np
import pytest
from filterpy.kalman import IMMEstimator, KalmanFilter

from state_est.imm import (
    ModelBank,
    collapse,
    correct,
    predict,
    propagate,
    transition_matrix,
)
from state_est.motion_models import POS_DIM, STATE_DIM, MotionModel
from state_est.trajectories import OrbitTrajectory

H = np.hstack([np.eye(POS_DIM), np.zeros((POS_DIM, POS_DIM))])
R = np.diag([25.0, 25.0, 64.0])
QUIET = MotionModel("quiet", 0.5, 0.5)
TURN = MotionModel("turn", 1.0, 0.5, turn_rate_rps=0.15)
TURN_LEFT = MotionModel("turn-", 1.0, 0.5, turn_rate_rps=-0.15)
DWELL = 20.0


def make_bank(models, x0, p0=None, probs=None) -> ModelBank:
    count = len(models)
    p0 = np.diag([25.0] * 3 + [100.0] * 3) if p0 is None else p0
    return ModelBank(
        means=np.tile(x0, (count, 1)),
        covs=np.tile(p0, (count, 1, 1)),
        probs=np.full(count, 1.0 / count) if probs is None else np.asarray(probs),
    )


def test_transition_matrix_is_stochastic_and_identity_at_zero_time():
    pi = transition_matrix(4, 1.0, DWELL)
    assert pi.sum(axis=1) == pytest.approx(np.ones(4))
    assert np.all(pi > 0.0)
    assert transition_matrix(4, 0.0, DWELL) == pytest.approx(np.eye(4))


def test_transition_matrix_forgets_the_past_for_long_intervals():
    assert transition_matrix(4, 1e6, DWELL) == pytest.approx(np.full((4, 4), 0.25))


def test_leaving_probability_grows_like_dt_over_dwell_time_for_short_steps():
    pi = transition_matrix(3, 0.01, DWELL)
    assert 1.0 - pi[0, 0] == pytest.approx(0.01 / DWELL, rel=1e-2)


def test_transition_matrix_is_a_semigroup_in_time():
    """P(a + b) = P(a) P(b): kapalı biçimin sürekli zamanlı zincirle tutarlı olduğunun sınaması."""
    a, b = 1.3, 4.1
    combined = transition_matrix(4, a + b, DWELL)
    assert combined == pytest.approx(
        transition_matrix(4, a, DWELL) @ transition_matrix(4, b, DWELL)
    )


def test_single_model_has_a_trivial_transition():
    assert transition_matrix(1, 5.0, DWELL) == pytest.approx(np.array([[1.0]]))


def test_bank_arrays_are_read_only_and_copied_from_the_inputs():
    means = np.zeros((1, STATE_DIM))
    bank = ModelBank(means, np.eye(STATE_DIM)[None], np.array([1.0]))
    with pytest.raises(ValueError, match="read-only"):
        bank.means[0, 0] = 1.0
    means[0, 0] = 5.0  # dışarıdaki dizi değişse de banka etkilenmez
    assert bank.means[0, 0] == 0.0


@pytest.mark.parametrize("probs", [[0.5, 0.6], [1.5, -0.5], [0.0, 0.0]])
def test_bank_rejects_invalid_probabilities(probs):
    with pytest.raises(ValueError, match="olasılık"):
        ModelBank(np.zeros((2, STATE_DIM)), np.tile(np.eye(STATE_DIM), (2, 1, 1)), np.array(probs))


def test_bank_rejects_inconsistent_shapes():
    with pytest.raises(ValueError, match="şekil"):
        ModelBank(
            np.zeros((2, STATE_DIM)), np.tile(np.eye(STATE_DIM), (3, 1, 1)), np.array([0.5, 0.5])
        )


def test_predict_with_one_model_is_the_plain_kalman_prediction():
    x0 = np.array([100.0, -50.0, -120.0, 15.0, 5.0, 0.0])
    p0 = np.diag([25.0, 30.0, 40.0, 4.0, 5.0, 6.0])
    bank = make_bank([QUIET], x0, p0)
    prior = predict(bank, [QUIET], dt=2.0, dwell_time_s=DWELL)
    f, q = QUIET.transition(2.0), QUIET.process_noise(2.0)
    assert prior.means[0] == pytest.approx(f @ x0)
    assert prior.covs[0] == pytest.approx(f @ p0 @ f.T + q)


def test_mixing_identical_models_changes_nothing_when_no_time_passes():
    x0 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    bank = make_bank([QUIET, TURN, TURN_LEFT], x0, probs=[0.2, 0.3, 0.5])
    prior = predict(bank, [QUIET, TURN, TURN_LEFT], dt=0.0, dwell_time_s=DWELL)
    assert prior.means == pytest.approx(bank.means)
    assert prior.covs == pytest.approx(bank.covs)
    assert prior.probs == pytest.approx(bank.probs)


def test_predict_does_not_modify_the_input_bank():
    bank = make_bank([QUIET, TURN], np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    before = (bank.means.copy(), bank.covs.copy(), bank.probs.copy())
    predict(bank, [QUIET, TURN], dt=3.0, dwell_time_s=DWELL)
    assert bank.means == pytest.approx(before[0])
    assert bank.covs == pytest.approx(before[1])
    assert bank.probs == pytest.approx(before[2])


def test_collapse_follows_the_law_of_total_covariance():
    means = np.array([[0.0] * 6, [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    covs = np.array([np.eye(STATE_DIM) * 2.0, np.eye(STATE_DIM) * 4.0])
    bank = ModelBank(means, covs, np.array([0.25, 0.75]))
    mean, cov = collapse(bank)
    assert mean[0] == pytest.approx(7.5)
    # pn varyansı: 0.25*2 + 0.75*4 + (0.25*7.5² + 0.75*2.5²) = 3.5 + 18.75
    assert cov[0, 0] == pytest.approx(22.25)
    assert cov[1, 1] == pytest.approx(0.25 * 2.0 + 0.75 * 4.0)


def test_propagate_moves_every_model_without_mixing_or_changing_probabilities():
    x0 = np.array([0.0, 0.0, -100.0, 10.0, 0.0, 0.0])
    bank = make_bank([QUIET, TURN], x0, probs=[0.3, 0.7])
    moved = propagate(bank, [QUIET, TURN], dt=4.0)
    assert moved.probs == pytest.approx([0.3, 0.7])
    assert moved.means[0] == pytest.approx(QUIET.transition(4.0) @ x0)
    assert moved.means[1] == pytest.approx(TURN.transition(4.0) @ x0)
    assert moved.covs[1] == pytest.approx(
        TURN.transition(4.0) @ bank.covs[1] @ TURN.transition(4.0).T + TURN.process_noise(4.0)
    )


def test_correct_with_one_model_matches_filterpy_kalman_update():
    x0 = np.array([100.0, -50.0, -120.0, 15.0, 5.0, 0.0])
    p0 = np.diag([25.0, 30.0, 40.0, 4.0, 5.0, 6.0])
    z = np.array([104.0, -47.0, -118.0])

    reference = KalmanFilter(dim_x=STATE_DIM, dim_z=POS_DIM)
    reference.x, reference.P, reference.H, reference.R = x0.reshape(-1, 1), p0, H, R
    reference.update(z)

    bank = correct(make_bank([QUIET], x0, p0), z, H, R)
    assert bank.means[0] == pytest.approx(reference.x[:, 0])
    assert bank.covs[0] == pytest.approx(reference.P)


def _circular_measurements(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    orbit = OrbitTrajectory((0.0, 0.0), 133.0, 20.0, 120.0)
    truth = np.array(
        [
            [*orbit.at(float(t)).position_ned_m, *orbit.at(float(t)).velocity_ned_mps]
            for t in range(count)
        ]
    )
    noise = rng.normal(size=(count, 3)) * np.array([5.0, 5.0, 8.0])
    return truth, truth[:, :3] + noise


def test_full_cycle_matches_filterpy_imm_estimator_step_by_step():
    models = [QUIET, TURN, TURN_LEFT]
    _, measurements = _circular_measurements(40, seed=3)
    dt = 1.0
    transition = transition_matrix(len(models), dt, DWELL)
    p0 = np.diag([25.0, 25.0, 64.0, 100.0, 100.0, 100.0])
    x0 = np.r_[measurements[0], np.zeros(3)]

    filters = []
    for model in models:
        kf = KalmanFilter(dim_x=STATE_DIM, dim_z=POS_DIM)
        kf.x, kf.P, kf.H, kf.R = x0.reshape(-1, 1).copy(), p0.copy(), H, R
        kf.F, kf.Q = model.transition(dt), model.process_noise(dt)
        filters.append(kf)
    reference = IMMEstimator(filters, np.full(3, 1.0 / 3.0), transition)

    bank = make_bank(models, x0, p0)
    for z in measurements[1:]:
        reference.predict()
        reference.update(z)
        bank = correct(predict(bank, models, dt, DWELL), z, H, R, min_probability=0.0)
        mean, cov = collapse(bank)
        assert mean == pytest.approx(reference.x[:, 0], abs=1e-6)
        assert cov == pytest.approx(reference.P, abs=1e-5)
        assert bank.probs == pytest.approx(reference.mu, abs=1e-9)


def test_mode_probability_concentrates_on_the_model_that_generated_the_data():
    models = [QUIET, TURN, TURN_LEFT]
    truth, _ = _circular_measurements(40, seed=0)
    bank = make_bank(models, truth[0])
    for state in truth[1:]:
        bank = correct(predict(bank, models, 1.0, DWELL), state[:3], H, R)
    assert bank.probs[1] > 0.9  # saat yönü dönüş modeli (truth saat yönünde dönüyor)


def test_straight_flight_favours_the_quiet_model():
    models = [QUIET, TURN, TURN_LEFT]
    start = np.array([0.0, 0.0, -100.0, 20.0, 0.0, 0.0])
    bank = make_bank(models, start)
    for k in range(1, 40):
        truth = start + np.array([20.0 * k, 0.0, 0.0, 0.0, 0.0, 0.0])
        bank = correct(predict(bank, models, 1.0, DWELL), truth[:3], H, R)
    assert bank.probs[0] > 0.8


def test_probability_floor_keeps_every_model_alive():
    models = [QUIET, TURN]
    truth, _measurements = _circular_measurements(60, seed=1)
    bank = make_bank(models, truth[0], probs=[0.5, 0.5])
    for state in truth[1:]:
        bank = correct(predict(bank, models, 1.0, DWELL), state[:3], H, R, min_probability=1e-3)
    assert bank.probs.min() >= 1e-3 - 1e-12
    assert bank.probs.sum() == pytest.approx(1.0)


def test_correct_survives_an_absurd_measurement_without_nans():
    models = [QUIET, TURN]
    bank = make_bank(models, np.array([0.0, 0.0, -100.0, 10.0, 0.0, 0.0]))
    result = correct(bank, np.array([1e9, -1e9, 1e9]), H, R)
    assert np.all(np.isfinite(result.means))
    assert np.all(np.isfinite(result.covs))
    assert result.probs.sum() == pytest.approx(1.0)
    assert not math.isnan(result.probs[0])


def test_corrected_covariances_stay_symmetric_positive_definite():
    models = [QUIET, TURN, TURN_LEFT]
    truth, measurements = _circular_measurements(100, seed=5)
    bank = make_bank(models, truth[0])
    for z in measurements[1:]:
        bank = correct(predict(bank, models, 1.0, DWELL), z, H, R)
        for cov in bank.covs:
            assert cov == pytest.approx(cov.T, abs=1e-9)
            assert np.linalg.eigvalsh(cov).min() > 0.0


def test_probability_floor_is_applied_to_a_hopeless_model():
    """Taban, gerçekten umutsuz bir modelin olasılığını sıfıra gitmekten alıkoymalı."""
    good = np.array([0.0, 0.0, -100.0, 10.0, 0.0, 0.0])
    hopeless = good + np.array([5000.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    bank = ModelBank(
        np.stack([good, hopeless]),
        np.tile(np.eye(STATE_DIM) * 25.0, (2, 1, 1)),
        np.array([0.5, 0.5]),
    )
    measurement = good[:3]

    unfloored = correct(bank, measurement, H, R, min_probability=0.0)
    floored = correct(bank, measurement, H, R, min_probability=1e-3)

    assert unfloored.probs[1] < 1e-9  # tabansız model fiilen ölür
    assert floored.probs[1] == pytest.approx(1e-3 / (1.0 + 1e-3), rel=1e-6)
    assert floored.probs.sum() == pytest.approx(1.0)
