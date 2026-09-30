"""Smoke test: modül import edilebiliyor ve iskelet fonksiyonları sözleşmeye uyuyor."""

from state_est import main as module_main


def test_main_runs():
    assert module_main.main() == 0


def test_update_returns_none_without_tracks():
    assert module_main.update([]) is None
