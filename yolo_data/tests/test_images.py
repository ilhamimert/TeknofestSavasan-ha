from pathlib import Path

import numpy as np
import pytest

from yolo_data.images import image_size, read_image, write_image


def _image(width: int = 64, height: int = 48) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, (height, width, 3), dtype=np.uint8)


def test_round_trip_through_a_path_with_turkish_characters(tmp_path: Path):
    target = tmp_path / "Uçak görüntüleri ışık" / "kare_000001.png"
    image = _image()
    write_image(target, image)
    assert target.is_file()
    loaded = read_image(target)
    assert loaded is not None
    assert loaded.shape == image.shape
    assert np.array_equal(loaded, image)  # PNG kayıpsız


def test_jpeg_quality_is_applied_and_size_is_read_without_decoding(tmp_path: Path):
    path = tmp_path / "a.jpg"
    write_image(path, _image(200, 100), jpeg_quality=95)
    small = tmp_path / "b.jpg"
    write_image(small, _image(200, 100), jpeg_quality=10)
    assert small.stat().st_size < path.stat().st_size
    assert image_size(path) == (200, 100)  # (genişlik, yükseklik)


def test_read_image_returns_none_for_missing_or_corrupt_files(tmp_path: Path):
    assert read_image(tmp_path / "yok.jpg") is None
    broken = tmp_path / "bozuk.jpg"
    broken.write_bytes(b"bu bir resim degil")
    assert read_image(broken) is None


def test_write_image_rejects_unknown_formats_and_bad_quality(tmp_path: Path):
    with pytest.raises(ValueError, match="uzantı"):
        write_image(tmp_path / "a.xyz", _image())
    with pytest.raises(ValueError, match="kalite"):
        write_image(tmp_path / "a.jpg", _image(), jpeg_quality=0)


def test_image_size_raises_for_unreadable_files(tmp_path: Path):
    broken = tmp_path / "bozuk.jpg"
    broken.write_bytes(b"x")
    with pytest.raises(ValueError, match="okunamadı"):
        image_size(broken)
