"""Smoke test: modül import edilebiliyor ve main() hatasız dönüyor."""
from state_est import main as module_main


def test_main_runs():
    assert module_main.main() == 0
