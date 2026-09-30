"""Smoke test: modül import edilebiliyor ve komut özeti çalışıyor."""

from yolo_data import main as module_main


def test_main_prints_the_command_summary(capsys):
    assert module_main.main() == 0
    assert "yolo_data.prepare" in capsys.readouterr().out


def test_detector_is_exposed():
    assert module_main.Detector.__name__ == "Detector"
