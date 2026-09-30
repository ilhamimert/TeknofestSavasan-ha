"""Repo hijyeni: sırlar, model/veri dosyaları ve üretilen artefaktlar Git'e girmemeli.

Yalnızca Git deposunda çalışır (teslim zip'inde atlanır). Başarısızlık mesajları sırrın kendisini
değil, yalnızca dosya yolunu ve türünü yazar.
"""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MAX_TRACKED_FILE_BYTES = 5 * 1024 * 1024
MAX_SCANNED_TEXT_BYTES = 2 * 1024 * 1024

FORBIDDEN_NAMES = {".env", ".coverage"}
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".onnx", ".engine", ".safetensors"}
FORBIDDEN_DIRS = {"runs", "datasets", "dataset", ".venv", "__pycache__", "htmlcov"}

# Desen metinleri kendi kaynağında eşleşmesin diye sınıf/ifade işaretleri içerir.
SECRET_PATTERNS = {
    "NVIDIA API anahtarı": r"nvapi-[A-Za-z0-9_\-]{30,}",
    "GitHub token": r"\bgh[pousr]_[A-Za-z0-9]{30,}",
    "OpenAI tarzı anahtar": r"\bsk-[A-Za-z0-9]{32,}\b",
    "AWS erişim anahtarı": r"\bAKIA[0-9A-Z]{16}\b",
    "Google API anahtarı": r"\bAIza[0-9A-Za-z_\-]{35}",
    "özel anahtar bloğu": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
}
MIN_SECRET_VALUE_LENGTH = 12


def _tracked_files() -> list[Path]:
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("Git deposu değil")
    names = [name for name in result.stdout.decode("utf-8").split("\0") if name]
    return [ROOT / name for name in names if (ROOT / name).is_file()]


def _text_of(path: Path) -> str | None:
    if path.stat().st_size > MAX_SCANNED_TEXT_BYTES:
        return None
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None  # ikili dosya


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def test_no_forbidden_files_are_tracked():
    offenders = [
        _relative(path)
        for path in _tracked_files()
        if path.name in FORBIDDEN_NAMES
        or path.suffix in FORBIDDEN_SUFFIXES
        or FORBIDDEN_DIRS & set(path.relative_to(ROOT).parts)
    ]
    assert offenders == [], f"Git'e girmemesi gereken dosyalar takipte: {offenders}"


def test_no_large_files_are_tracked():
    large = [
        f"{_relative(path)} ({path.stat().st_size / 1e6:.1f} MB)"
        for path in _tracked_files()
        if path.stat().st_size > MAX_TRACKED_FILE_BYTES
    ]
    assert large == [], f"5 MB'tan büyük dosyalar takipte (veri/model olabilir): {large}"


def test_no_known_secret_formats_appear_in_tracked_files():
    findings = []
    for path in _tracked_files():
        text = _text_of(path)
        if text is None:
            continue
        findings += [
            f"{_relative(path)}: {kind}"
            for kind, pattern in SECRET_PATTERNS.items()
            if re.search(pattern, text)
        ]
    assert findings == [], f"Sır gibi görünen içerik bulundu: {findings}"


def test_values_from_the_local_env_file_never_appear_in_tracked_files():
    env_file = ROOT / ".env"
    if not env_file.is_file():
        pytest.skip(".env yok")
    secrets = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        value = value.strip().strip("\"'")
        if separator and not key.lstrip().startswith("#") and len(value) >= MIN_SECRET_VALUE_LENGTH:
            secrets[key.strip()] = value
    leaks = []
    for path in _tracked_files():
        text = _text_of(path)
        if text is not None:
            leaks += [
                f"{_relative(path)}: {name}" for name, value in secrets.items() if value in text
            ]
    assert leaks == [], f".env içindeki değerler takipli dosyalarda bulundu: {leaks}"


def test_env_file_is_git_ignored():
    _tracked_files()  # Git yoksa atla
    result = subprocess.run(
        ["git", "check-ignore", "-q", ".env"], cwd=ROOT, capture_output=True, check=False
    )
    assert result.returncode == 0, ".env .gitignore tarafından yok sayılmıyor"


def _sample_secrets() -> dict[str, str]:
    """Gerçekçi sahte örnekler; kaynakta bitişik durmaz ki test dosyası kendini yakalamasın."""
    return {
        "NVIDIA API anahtarı": "nvapi-" + "aB3_-" * 9,
        "GitHub token": "ghp_" + "a1B2c3D4e5" * 4,
        "OpenAI tarzı anahtar": "sk-" + "a1B2c3D4" * 5,
        "AWS erişim anahtarı": "AKIA" + "ABCDEFGH12345678",
        "Google API anahtarı": "AIza" + "a1B2c3D4e5" * 3 + "a1B2c",
        "özel anahtar bloğu": "-----BEGIN " + "RSA PRIVATE KEY-----",
    }


def test_secret_patterns_detect_realistic_samples():
    for kind, sample in _sample_secrets().items():
        assert re.search(SECRET_PATTERNS[kind], sample), f"{kind} örneği yakalanmadı"


def test_secret_patterns_do_not_match_this_very_file():
    source = Path(__file__).read_text(encoding="utf-8")
    assert [k for k, p in SECRET_PATTERNS.items() if re.search(p, source)] == []
