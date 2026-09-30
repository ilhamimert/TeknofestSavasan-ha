"""Smoke test: modül import edilebiliyor ve iskelet fonksiyonları sözleşmeye uyuyor."""

from yolo_data import main as module_main


def test_main_runs():
    assert module_main.main() == 0


def test_detect_returns_empty_list():
    import numpy as np

    assert module_main.detect(np.zeros((8, 8, 3), dtype=np.uint8), timestamp=0.0) == []
