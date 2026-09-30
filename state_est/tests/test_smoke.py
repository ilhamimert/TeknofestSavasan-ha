"""Smoke test: modül import edilebiliyor, demo çalışıyor, kestirimci boş girdide None veriyor."""

from state_est import main as module_main


def test_main_prints_the_evaluation_table(capsys):
    assert module_main.main() == 0
    assert "orbit_noise" in capsys.readouterr().out


def test_estimator_is_exposed_and_returns_none_without_data():
    assert module_main.StateEstimator().update([]) is None
