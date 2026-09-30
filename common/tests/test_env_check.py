from common import env_check


def test_check_package_reports_installed_version():
    result = env_check.check_package("numpy", "numpy", "numpy")
    assert result.ok
    assert result.detail[0].isdigit()


def test_check_package_reports_missing_package_without_raising():
    result = env_check.check_package("x", "modul_yok_123", "modul-yok-123")
    assert not result.ok
    assert "import edilemedi" in result.detail


def test_yolo_failure_is_reported_as_skipped_not_raised(monkeypatch):
    def broken_model(*_args, **_kwargs):
        raise ConnectionError("ag yok")

    monkeypatch.setattr("ultralytics.models.YOLO", broken_model)
    result = env_check.check_yolo_inference("cpu")
    assert not result.ok
    assert result.detail.startswith("ATLANDI")
    assert "ConnectionError" in result.detail


def test_main_returns_zero_when_yolo_skipped(monkeypatch, capsys):
    monkeypatch.setattr(
        env_check,
        "check_yolo_inference",
        lambda device: env_check.StepResult("yolo", False, "ATLANDI"),
    )
    assert env_check.main() == 0
    assert "SÜRÜM ÖZETİ" in capsys.readouterr().out
