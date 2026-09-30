"""Smoke test: modül import edilebiliyor ve main() hatasız dönüyor."""
from yolo_data import main as module_main


def test_main_runs():
    assert module_main.main() == 0
