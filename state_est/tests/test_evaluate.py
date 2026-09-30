import dataclasses

import pytest

from common.config import StateEstConfig
from state_est.evaluate import (
    DEFAULT_SCENARIOS,
    SINGLE_MODEL_CONFIG,
    Scenario,
    format_reports,
    run_scenario,
)
from state_est.gnss_sim import GnssFaultConfig, ScriptedJump, TimeWindow
from state_est.trajectories import OrbitTrajectory

ORBIT = OrbitTrajectory(center_ned_m=(0.0, 0.0), radius_m=150.0, speed_mps=20.0, altitude_m=120.0)
NOISE_ONLY = GnssFaultConfig(jump_probability=0.0, dropout_start_probability=0.0)


def test_filter_beats_raw_gnss_on_noise_only_data():
    report = run_scenario(Scenario("noise", ORBIT, NOISE_ONLY, duration_s=200.0, seed=1))
    assert report.filtered_rmse_m < 0.75 * report.raw_rmse_m
    assert report.jumps_injected == 0
    assert report.false_rejections / report.samples < 0.02  # kapı %99.9 -> az sayıda yanlış ret


def test_scripted_jump_is_detected_and_does_not_leak_into_the_estimate():
    faults = dataclasses.replace(
        NOISE_ONLY,
        scripted_jumps=(
            ScriptedJump(60.0, 1.0, (250.0, -120.0, 0.0)),
            ScriptedJump(120.0, 2.0, (-200.0, 180.0, 30.0)),
        ),
    )
    report = run_scenario(Scenario("jumps", ORBIT, faults, duration_s=200.0, seed=2))
    assert report.jumps_injected == 3  # 1 + 2 örnek
    assert report.jumps_rejected == 3
    assert report.false_rejections <= 2
    assert report.filtered_rmse_m < 0.5 * report.raw_rmse_m


def test_dropout_is_coasted_with_bounded_error_and_reported():
    faults = dataclasses.replace(NOISE_ONLY, scripted_dropouts=(TimeWindow(80.0, 86.0),))
    report = run_scenario(Scenario("dropout", ORBIT, faults, duration_s=200.0, seed=3))
    assert report.dropouts == 6
    # Sabit hız modeli dönen hedefi ~a·t²/2 (a = v²/r = 2,7 m/s², t = 6 s -> ~48 m) kadar ıskalar;
    # önemli olan son ölçümü tutmaktan iyi olması ve sınırlı kalmasıdır.
    assert report.max_coast_error_m < report.max_hold_error_m
    assert report.max_coast_error_m < 100.0
    assert report.reinitializations == 0


def test_same_scenario_and_seed_reproduce_the_same_report():
    scenario = Scenario("repeat", ORBIT, GnssFaultConfig(), duration_s=100.0, seed=4)
    assert run_scenario(scenario) == run_scenario(scenario)


def test_imm_does_not_lock_up_on_an_aggressive_maneuver_but_a_single_model_does():
    scenario = next(s for s in DEFAULT_SCENARIOS if s.name == "orbit_aggressive")
    imm = run_scenario(scenario)
    single = run_scenario(scenario, SINGLE_MODEL_CONFIG)
    assert imm.filtered_rmse_m < imm.raw_rmse_m
    assert imm.false_rejections / imm.samples < 0.05
    assert single.filtered_rmse_m > 1.5 * single.raw_rmse_m  # tek model ham veriden bile kötü
    assert single.false_rejections > 10 * max(imm.false_rejections, 1)


def test_imm_coasts_better_on_average_over_a_whole_racetrack_lap():
    """Kayıp başlangıcı tur boyunca taranır: dönüş çıkışında IMM kötüleşir, ortalamada kazanır."""
    race = next(s for s in DEFAULT_SCENARIOS if s.name == "race_all_faults").trajectory

    def mean_coast_error(config: StateEstConfig | None) -> float:
        errors = []
        for start in range(30, 128, 7):
            faults = dataclasses.replace(
                NOISE_ONLY, scripted_dropouts=(TimeWindow(float(start), float(start) + 8.0),)
            )
            for seed in range(2):
                scenario = Scenario("lap", race, faults, duration_s=start + 12.0, seed=seed)
                errors.append(run_scenario(scenario, config).max_coast_error_m)
        return sum(errors) / len(errors)

    assert mean_coast_error(None) < 0.85 * mean_coast_error(SINGLE_MODEL_CONFIG)


def test_default_scenarios_run_and_the_filter_improves_every_one():
    reports = [run_scenario(scenario) for scenario in DEFAULT_SCENARIOS]
    assert len(reports) == len(DEFAULT_SCENARIOS)
    for report in reports:
        assert report.filtered_rmse_m < report.raw_rmse_m, report.name


def test_report_table_lists_every_scenario():
    reports = [run_scenario(s) for s in DEFAULT_SCENARIOS[:2]]
    table = format_reports(reports)
    for report in reports:
        assert report.name in table
    assert "RMSE" in table


def test_invalid_scenario_is_rejected():
    with pytest.raises(ValueError):
        Scenario("bad", ORBIT, NOISE_ONLY, duration_s=0.0)
    with pytest.raises(ValueError):
        Scenario("bad", ORBIT, NOISE_ONLY, sample_period_s=-1.0)


def test_cli_prints_table_and_writes_plots(tmp_path, capsys):
    from state_est.evaluate import main

    assert main(["--scenario", "orbit_noise", "--plot", str(tmp_path)]) == 0
    assert "orbit_noise" in capsys.readouterr().out
    assert (tmp_path / "orbit_noise.png").exists()


def test_cli_rejects_unknown_scenario(capsys):
    from state_est.evaluate import main

    with pytest.raises(SystemExit):
        main(["--scenario", "yok_boyle_bir_senaryo"])
    assert "bilinmeyen senaryo" in capsys.readouterr().err
