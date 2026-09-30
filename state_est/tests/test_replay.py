import dataclasses
from pathlib import Path

import pytest

from common.config import StateEstConfig
from state_est.evaluate import DEFAULT_SCENARIOS, REFERENCE_ORIGIN, Scenario
from state_est.gnss_sim import GnssFaultConfig, ScriptedJump, TimeWindow
from state_est.replay import (
    format_replay_report,
    load_gnss_log,
    replay,
    write_simulated_log,
)
from state_est.trajectories import OrbitTrajectory

ORBIT = OrbitTrajectory((0.0, 0.0), 150.0, 20.0, 120.0)
NOISE_ONLY = GnssFaultConfig(jump_probability=0.0, dropout_start_probability=0.0)


def simulated_log(
    tmp_path: Path, faults: GnssFaultConfig, *, seed: int = 1, duration_s: float = 300.0
) -> Path:
    path = tmp_path / "log.csv"
    write_simulated_log(path, Scenario("log", ORBIT, faults, duration_s=duration_s, seed=seed))
    return path


def test_simulated_log_round_trips_through_the_loader(tmp_path):
    fixes, invalid = load_gnss_log(simulated_log(tmp_path, NOISE_ONLY, duration_s=60.0))
    assert invalid == 0
    assert len(fixes) == 61
    assert fixes[0].timestamp == 0.0
    assert fixes[1].timestamp == pytest.approx(1.0)
    assert fixes[0].alt_m == pytest.approx(REFERENCE_ORIGIN[2] + 120.0, abs=50.0)


def test_loader_counts_garbage_rows_instead_of_crashing(tmp_path):
    path = tmp_path / "dirty.csv"
    path.write_text(
        "timestamp,lat_deg,lon_deg,alt_m,speed_mps\n"
        "1.0,39.9,32.8,900,18\n"
        "2.0,999.0,32.8,900,18\n"  # imkânsız enlem
        "3.0,abc,32.8,900,18\n"  # sayı değil
        "4.0,39.9,32.8,nan,18\n"  # sonlu değil
        "5.0,39.9,32.8,900,18\n",
        encoding="utf-8",
    )
    fixes, invalid = load_gnss_log(path)
    assert [f.timestamp for f in fixes] == [1.0, 5.0]
    assert invalid == 3


def test_speed_column_is_optional(tmp_path):
    path = tmp_path / "nospeed.csv"
    path.write_text("timestamp,lat_deg,lon_deg,alt_m\n1.0,39.9,32.8,900\n", encoding="utf-8")
    fixes, _ = load_gnss_log(path)
    assert fixes[0].speed_mps == 0.0


@pytest.mark.parametrize("content", ["", "a,b,c\n1,2,3\n", "timestamp,lat_deg\n1,2\n"])
def test_loader_rejects_files_without_the_required_columns(tmp_path, content):
    path = tmp_path / "bad.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="sütun"):
        load_gnss_log(path)


def test_well_tuned_filter_is_reported_as_consistent(tmp_path):
    fixes, _ = load_gnss_log(simulated_log(tmp_path, NOISE_ONLY))
    report = replay(fixes, StateEstConfig())
    assert report.consistent
    assert report.rejected / report.accepted < 0.02
    assert "tutarlı" in format_replay_report(report)


def test_underestimated_noise_is_detected_and_the_suggested_value_is_close_to_the_truth(tmp_path):
    fixes, _ = load_gnss_log(simulated_log(tmp_path, NOISE_ONLY, duration_s=400.0))
    wrong = dataclasses.replace(
        StateEstConfig(), measurement_noise_pos_m=2.0, measurement_noise_alt_m=3.2
    )
    report = replay(fixes, wrong)
    assert not report.consistent
    assert report.mean_nis is not None
    assert report.mean_nis > report.nis_upper_bound
    assert report.suggested_noise_scale is not None
    # simülatörün gerçek yatay gürültüsü 5 m; öneri yanlış varsayım (2 m) × ölçek ≈ 5 m olmalı
    assert 2.0 * report.suggested_noise_scale == pytest.approx(5.0, rel=0.35)


def test_overestimated_noise_is_reported_as_conservative(tmp_path):
    fixes, _ = load_gnss_log(simulated_log(tmp_path, NOISE_ONLY, duration_s=400.0))
    wrong = dataclasses.replace(
        StateEstConfig(), measurement_noise_pos_m=20.0, measurement_noise_alt_m=32.0
    )
    report = replay(fixes, wrong)
    assert report.mean_nis is not None
    assert report.mean_nis < report.nis_lower_bound
    assert "temkinli" in format_replay_report(report)


def test_jumps_gaps_and_reinitializations_are_counted(tmp_path):
    faults = dataclasses.replace(
        NOISE_ONLY,
        scripted_jumps=(
            ScriptedJump(100.0, 1.0, (300.0, 0.0, 0.0)),
            ScriptedJump(200.0, 5.0, (0.0, 400.0, 0.0)),
        ),
        scripted_dropouts=(TimeWindow(150.0, 160.0),),
    )
    fixes, _ = load_gnss_log(simulated_log(tmp_path, faults))
    report = replay(fixes, StateEstConfig())
    assert report.rejected >= 5  # 1 tek örneklik sıçrama + kalıcı ofsetin giriş ve çıkış retleri
    # 5 sn'lik kalıcı ofset: içine girerken ve ofset bitince geri dönerken birer yeniden başlatma
    assert report.reinitializations == 2
    assert report.gaps == 1
    assert report.max_gap_s == pytest.approx(11.0)
    assert report.median_interval_s == pytest.approx(1.0)


def test_model_occupancy_sums_to_one_and_names_the_models(tmp_path):
    fixes, _ = load_gnss_log(simulated_log(tmp_path, NOISE_ONLY))
    report = replay(fixes, StateEstConfig())
    assert sum(share for _, share in report.model_occupancy) == pytest.approx(1.0)
    assert {name for name, _ in report.model_occupancy} == {
        "quiet",
        "maneuver",
        "turn+0.15",
        "turn-0.15",
    }


def test_replay_of_an_empty_log_is_an_error():
    with pytest.raises(ValueError, match="ölçüm"):
        replay([], StateEstConfig())


def test_cli_simulates_and_analyzes_a_log(tmp_path, capsys):
    from state_est.replay import main

    target = tmp_path / "demo.csv"
    assert main(["--simulate", str(target), "--scenario", DEFAULT_SCENARIOS[0].name]) == 0
    assert target.exists()
    assert main([str(target)]) == 0
    assert "NIS" in capsys.readouterr().out


def test_cli_rejects_a_missing_file_and_unknown_scenario(tmp_path):
    from state_est.replay import main

    with pytest.raises(SystemExit):
        main([str(tmp_path / "yok.csv")])
    with pytest.raises(SystemExit):
        main(["--simulate", str(tmp_path / "x.csv"), "--scenario", "yok_boyle_bir_senaryo"])
