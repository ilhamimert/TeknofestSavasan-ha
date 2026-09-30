"""Smoke test: modül import edilebiliyor ve iskelet fonksiyonları sözleşmeye uyuyor."""

from guidance import main as module_main


def test_main_runs():
    assert module_main.main() == 0


def test_compute_returns_none_without_target():
    assert module_main.compute(None) is None
