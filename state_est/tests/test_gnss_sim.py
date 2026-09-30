import math

import numpy as np
import pytest

from state_est.geo import LocalFrame
from state_est.gnss_sim import (
    Fault,
    GnssFaultConfig,
    GnssFaultSimulator,
    ScriptedJump,
    TimeWindow,
)
from state_est.trajectories import StraightTrajectory

FRAME = LocalFrame(39.9334, 32.8597, 850.0)
PATH = StraightTrajectory(start_ned_m=(0.0, 0.0, -100.0), velocity_ned_mps=(15.0, 5.0, 0.0))
CLEAN = GnssFaultConfig(
    horizontal_noise_std_m=0.0,
    vertical_noise_std_m=0.0,
    speed_noise_std_mps=0.0,
    jump_probability=0.0,
    dropout_start_probability=0.0,
)


def _ned(simulator_frame: LocalFrame, fix) -> tuple[float, float, float]:
    return simulator_frame.to_ned(fix.lat_deg, fix.lon_deg, fix.alt_m)


def test_clean_config_reproduces_truth_exactly():
    sim = GnssFaultSimulator(CLEAN, FRAME, seed=0)
    obs = sim.observe(PATH, 12.0)
    assert obs.faults is Fault.NONE
    assert obs.fix is not None
    assert obs.fix.timestamp == 12.0
    assert _ned(FRAME, obs.fix) == pytest.approx(PATH.at(12.0).position_ned_m, abs=1e-6)
    assert obs.fix.speed_mps == pytest.approx(math.hypot(15.0, 5.0))


def test_gaussian_noise_has_the_requested_statistics():
    config = GnssFaultConfig(
        horizontal_noise_std_m=5.0,
        vertical_noise_std_m=8.0,
        speed_noise_std_mps=1.0,
        jump_probability=0.0,
        dropout_start_probability=0.0,
    )
    sim = GnssFaultSimulator(config, FRAME, seed=3)
    count = 20_000
    errors = np.empty((count, 3))
    for i in range(count):
        fix = sim.observe(PATH, 0.0).fix
        assert fix is not None
        errors[i] = np.subtract(_ned(FRAME, fix), PATH.at(0.0).position_ned_m)
    assert errors.mean(axis=0) == pytest.approx((0.0, 0.0, 0.0), abs=0.3)
    assert errors.std(axis=0) == pytest.approx((5.0, 5.0, 8.0), rel=0.03)


def test_speed_never_goes_negative():
    config = GnssFaultConfig(
        speed_noise_std_mps=50.0, jump_probability=0.0, dropout_start_probability=0.0
    )
    sim = GnssFaultSimulator(config, FRAME, seed=4)
    speeds = []
    for t in range(500):
        fix = sim.observe(PATH, float(t)).fix
        assert fix is not None
        speeds.append(fix.speed_mps)
    assert min(speeds) >= 0.0


def test_same_seed_gives_identical_output_and_different_seed_differs():
    config = GnssFaultConfig(jump_probability=0.2, dropout_start_probability=0.2)
    first = [GnssFaultSimulator(config, FRAME, seed=7).observe(PATH, 1.0) for _ in range(2)]
    other = GnssFaultSimulator(config, FRAME, seed=8).observe(PATH, 1.0)
    assert first[0] == first[1]
    assert first[0] != other


def test_scripted_dropout_window_delivers_nothing_inside_it():
    config = GnssFaultConfig(
        jump_probability=0.0,
        dropout_start_probability=0.0,
        scripted_dropouts=(TimeWindow(10.0, 15.0),),
    )
    sim = GnssFaultSimulator(config, FRAME, seed=0)
    inside = sim.observe(PATH, 12.0)
    assert inside.fix is None
    assert inside.faults is Fault.DROPOUT
    assert sim.observe(PATH, 9.0).fix is not None
    assert sim.observe(PATH, 15.0).fix is not None  # pencere sağdan açık


def test_scripted_jump_shifts_position_by_exact_offset_only_inside_its_window():
    config = GnssFaultConfig(
        horizontal_noise_std_m=0.0,
        vertical_noise_std_m=0.0,
        speed_noise_std_mps=0.0,
        jump_probability=0.0,
        dropout_start_probability=0.0,
        scripted_jumps=(
            ScriptedJump(start_s=20.0, duration_s=3.0, offset_ned_m=(100.0, -50.0, 10.0)),
        ),
    )
    sim = GnssFaultSimulator(config, FRAME, seed=0)
    for t, jumped in [(19.0, False), (20.0, True), (22.0, True), (23.0, False)]:
        obs = sim.observe(PATH, t)
        assert obs.fix is not None
        error = np.subtract(_ned(FRAME, obs.fix), PATH.at(t).position_ned_m)
        if jumped:
            assert Fault.JUMP in obs.faults
            assert error == pytest.approx((100.0, -50.0, 10.0), abs=1e-6)
        else:
            assert obs.faults is Fault.NONE
            assert error == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)


def test_random_jump_is_a_burst_with_constant_offset_and_bounded_magnitude():
    config = GnssFaultConfig(
        horizontal_noise_std_m=0.0,
        vertical_noise_std_m=0.0,
        speed_noise_std_mps=0.0,
        jump_probability=1.0,
        jump_min_m=50.0,
        jump_max_m=300.0,
        jump_duration_samples=3,
        dropout_start_probability=0.0,
    )
    sim = GnssFaultSimulator(config, FRAME, seed=5)
    offsets = []
    for t in range(9):
        obs = sim.observe(PATH, float(t))
        assert Fault.JUMP in obs.faults
        assert obs.fix is not None
        offsets.append(np.subtract(_ned(FRAME, obs.fix), PATH.at(float(t)).position_ned_m))
    for burst in (offsets[0:3], offsets[3:6], offsets[6:9]):
        assert burst[1] == pytest.approx(burst[0], abs=1e-6)
        assert burst[2] == pytest.approx(burst[0], abs=1e-6)
        assert 50.0 - 1e-6 <= np.linalg.norm(burst[0]) <= 300.0 + 1e-6
    assert not np.allclose(offsets[0], offsets[3])  # her sıçrama yeni rastgele bir ofset


def test_dropout_bursts_follow_the_configured_markov_model():
    start_probability, mean_length = 0.05, 4.0
    config = GnssFaultConfig(
        jump_probability=0.0,
        dropout_start_probability=start_probability,
        dropout_mean_length_samples=mean_length,
    )
    sim = GnssFaultSimulator(config, FRAME, seed=11)
    lost = [sim.observe(PATH, float(t)).fix is None for t in range(60_000)]
    runs, current = [], 0
    for is_lost in lost:
        if is_lost:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    exit_probability = 1.0 / mean_length
    assert np.mean(runs) == pytest.approx(mean_length, rel=0.05)
    assert np.mean(lost) == pytest.approx(
        start_probability / (start_probability + exit_probability), rel=0.05
    )


def test_latency_delivers_stale_position_with_current_timestamp():
    config = GnssFaultConfig(
        horizontal_noise_std_m=0.0,
        vertical_noise_std_m=0.0,
        speed_noise_std_mps=0.0,
        jump_probability=0.0,
        dropout_start_probability=0.0,
        latency_s=2.0,
    )
    obs = GnssFaultSimulator(config, FRAME, seed=0).observe(PATH, 10.0)
    assert Fault.STALE in obs.faults
    assert obs.fix is not None
    assert obs.fix.timestamp == 10.0
    assert _ned(FRAME, obs.fix) == pytest.approx(PATH.at(8.0).position_ned_m, abs=1e-6)


def test_noise_is_identical_across_fault_settings_for_the_same_seed():
    """Ortak rastgele sayılar: arıza ayarı değişince gürültü gerçeklemesi değişmemeli."""
    quiet = GnssFaultConfig(jump_probability=0.0, dropout_start_probability=0.0)
    faulty = GnssFaultConfig(jump_probability=0.3, dropout_start_probability=0.3)
    sim_quiet = GnssFaultSimulator(quiet, FRAME, seed=21)
    sim_faulty = GnssFaultSimulator(faulty, FRAME, seed=21)
    compared = 0
    for t in range(200):
        a, b = sim_quiet.observe(PATH, float(t)), sim_faulty.observe(PATH, float(t))
        if b.faults is Fault.NONE:
            assert a.fix == b.fix
            compared += 1
    assert compared > 20


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizontal_noise_std_m": -1.0},
        {"vertical_noise_std_m": math.nan},
        {"jump_probability": 1.5},
        {"dropout_start_probability": -0.1},
        {"jump_min_m": 100.0, "jump_max_m": 50.0},
        {"jump_duration_samples": 0},
        {"dropout_mean_length_samples": 0.5},
        {"latency_s": -1.0},
    ],
)
def test_invalid_fault_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        GnssFaultConfig(**kwargs)


def test_invalid_scripted_events_are_rejected():
    with pytest.raises(ValueError):
        TimeWindow(5.0, 5.0)
    with pytest.raises(ValueError):
        ScriptedJump(start_s=1.0, duration_s=0.0, offset_ned_m=(1.0, 0.0, 0.0))


def test_jump_burst_keeps_running_during_lost_samples():
    config = GnssFaultConfig(
        horizontal_noise_std_m=0.0,
        vertical_noise_std_m=0.0,
        speed_noise_std_mps=0.0,
        jump_probability=1.0,
        jump_duration_samples=3,
        dropout_start_probability=0.0,
        scripted_dropouts=(TimeWindow(0.5, 1.5),),  # t=1 kayıp
    )
    sim = GnssFaultSimulator(config, FRAME, seed=6)
    first, lost, third, fourth = (sim.observe(PATH, float(t)) for t in range(4))
    assert lost.fix is None
    assert first.fix is not None
    assert third.fix is not None
    assert fourth.fix is not None
    error = {
        name: np.subtract(_ned(FRAME, obs.fix), PATH.at(float(t)).position_ned_m)
        for name, t, obs in (("first", 0, first), ("third", 2, third), ("fourth", 3, fourth))
    }
    assert error["third"] == pytest.approx(error["first"], abs=1e-6)  # aynı patlama sürüyor
    assert not np.allclose(error["fourth"], error["first"])  # 4. örnekte yeni patlama
