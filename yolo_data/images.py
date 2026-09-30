"""Görüntü okuma/yazma: Türkçe karakterli yollarda da çalışır.

OpenCV'nin imread/imwrite'ı Windows'ta ASCII olmayan yollarda (ör. "Masaüstü" klasörü)
sessizce başarısız olabilir. Bu yüzden dosya G/Ç'si Python'da yapılır; OpenCV yalnızca
kodlar/çözer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

SUPPORTED_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
_JPEG_SUFFIXES = frozenset({".jpg", ".jpeg"})
MAX_JPEG_QUALITY = 100

Image8 = NDArray[np.uint8]


def read_image(path: Path) -> Image8 | None:
    """BGR (HxWx3) okur; dosya yoksa ya da bozuksa None döner."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cast("Image8 | None", cv2.imdecode(data, cv2.IMREAD_COLOR))


def write_image(path: Path, image: NDArray[Any], *, jpeg_quality: int = 95) -> None:
    """Görüntüyü yazar (üst klasörleri oluşturur). Biçim uzantıdan anlaşılır."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"desteklenmeyen uzantı: {suffix!r} (desteklenen: {sorted(SUPPORTED_SUFFIXES)})"
        )
    if not 1 <= jpeg_quality <= MAX_JPEG_QUALITY:
        raise ValueError(f"JPEG kalitesi 1-100 olmalı, gelen: {jpeg_quality}")
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if suffix in _JPEG_SUFFIXES else []
    ok, encoded = cv2.imencode(suffix, image, params)
    if not ok:
        raise OSError(f"görüntü kodlanamadı: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(path)


def image_size(path: Path) -> tuple[int, int]:
    """(genişlik, yükseklik). Yalnızca başlığı okur, görüntüyü çözmez."""
    try:
        with Image.open(path) as handle:
            return handle.size
    except (OSError, ValueError) as exc:
        raise ValueError(f"görüntü okunamadı: {path}") from exc
