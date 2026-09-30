import pytest

from common.config import CONFIG_ENV_VAR, Config, load_config


def test_defaults_when_no_file(monkeypatch):
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    assert load_config() == Config()


def test_toml_overrides_only_given_keys(tmp_path):
    file = tmp_path / "c.toml"
    file.write_text('[detection]\ndevice = "cuda:0"\ntarget_class_ids = [1, 2]\n', encoding="utf-8")
    cfg = load_config(file)
    assert cfg.detection.device == "cuda:0"
    assert cfg.detection.target_class_ids == (1, 2)
    assert cfg.detection.conf_threshold == Config().detection.conf_threshold
    assert Config().detection.device == "cpu"  # varsayılan değişmedi


def test_unknown_key_rejected(tmp_path):
    file = tmp_path / "c.toml"
    file.write_text("[guidance]\nkpp = 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"guidance\.kpp"):
        load_config(file)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "yok.toml")


def test_env_var_selects_file(tmp_path, monkeypatch):
    file = tmp_path / "c.toml"
    file.write_text("[guidance]\nkp = 2.5\n", encoding="utf-8")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(file))
    assert load_config().guidance.kp == 2.5
