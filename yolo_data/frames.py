"""Videodan eğitim karesi çıkarma (veri seti toplama aracı).

Her `every_n` karede bir kare kaydeder. İki filtre vardır:
- Bulanıklık: Laplace varyansı `min_sharpness` altındaysa kare atlanır. Analog görüntüde gürültü
  bu ölçüyü şişirir, bu yüzden eşiği kendi videolarınıza göre ayarlayın (0 = kapalı).
- Tekrar: küçültülmüş gri kare, son kaydedilenden ortalama mutlak farkla `min_difference`
  kadar bile ayrılmıyorsa (durdurulmuş/statik sahne) atlanır (0 = kapalı). Hareketli bir uçak
  karenin çok küçük bir kısmını değiştirdiği için tam görüntü karşılaştırılmaz: örnekleme aralığı
  (`every_n`) hareketi zaten ayırır.

Dosya adı `<önek>_<6 haneli kare no>.jpg`: aynı videonun kareleri bölmede birlikte tutulur
(bkz. dataset.group_of).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from yolo_data.images import write_image

DEFAULT_EVERY_N = 30
DEFAULT_MIN_SHARPNESS = 15.0
DEFAULT_MIN_DIFFERENCE = 0.5
DEFAULT_JPEG_QUALITY = 95
THUMBNAIL_SIZE = (64, 48)  # (genişlik, yükseklik)
FALLBACK_NAME = "video"

_TURKISH_TO_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


@dataclass(frozen=True, slots=True)
class ExtractionReport:
    """Bir videodan kare çıkarmanın özeti."""

    video: Path
    frames_read: int
    saved: tuple[Path, ...]
    skipped_blurry: int
    skipped_static: int


def slugify(text: str) -> str:
    """Dosya adı öneki için güvenli ASCII: Türkçe harfler sadeleşir, diğer her şey `_` olur."""
    ascii_text = unicodedata.normalize("NFKD", text.translate(_TURKISH_TO_ASCII))
    ascii_text = ascii_text.encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", ascii_text).strip("_") or FALLBACK_NAME


def sharpness(image: NDArray[Any]) -> float:
    """Laplace varyansı: büyükse keskin, küçükse bulanık."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _mean_abs_difference(a: NDArray[Any], b: NDArray[Any]) -> float:
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def extract_frames(
    video: Path,
    out_dir: Path,
    *,
    every_n: int = DEFAULT_EVERY_N,
    prefix: str | None = None,
    min_sharpness: float = DEFAULT_MIN_SHARPNESS,
    min_difference: float = DEFAULT_MIN_DIFFERENCE,
    max_frames: int | None = None,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> ExtractionReport:
    """Videodan kare çıkarır ve kaydedilen dosyaları raporlar."""
    if every_n < 1:
        raise ValueError(f"every_n >= 1 olmalı, gelen: {every_n}")
    if max_frames is not None and max_frames < 1:
        raise ValueError(f"max_frames >= 1 olmalı, gelen: {max_frames}")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError(f"JPEG kalitesi 1-100 olmalı, gelen: {jpeg_quality}")
    if not video.is_file():
        raise FileNotFoundError(video)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"video açılamadı: {video}")

    name = prefix if prefix is not None else slugify(video.stem)
    saved: list[Path] = []
    skipped_blurry = skipped_static = 0
    last_thumbnail: NDArray[Any] | None = None
    index = -1
    try:
        while capture.grab():  # grab atlanan karelerde çözme maliyetini azaltır
            index += 1
            if index % every_n:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                continue
            if sharpness(frame) < min_sharpness:
                skipped_blurry += 1
                continue
            thumbnail = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                THUMBNAIL_SIZE,
                interpolation=cv2.INTER_AREA,
            )
            if (
                last_thumbnail is not None
                and _mean_abs_difference(thumbnail, last_thumbnail) < min_difference
            ):
                skipped_static += 1
                continue
            path = out_dir / f"{name}_{index:06d}.jpg"
            write_image(path, frame, jpeg_quality=jpeg_quality)
            saved.append(path)
            last_thumbnail = thumbnail
            if max_frames is not None and len(saved) >= max_frames:
                break
    finally:
        capture.release()
    return ExtractionReport(video, index + 1, tuple(saved), skipped_blurry, skipped_static)
