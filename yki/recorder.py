"""Değerlendirme videosu kaydı (şartname 6.1.4).

Kurallar: orijinal görüntü (zoom/çizim yok, yalnızca kırmızı kilit dörtgeni ve sunucu saati),
H264 mp4, OpenCV 4.5 ve ffplay ile açılabilmeli, ad "MusabakaNo_TakimAdi_gg_aa_yyyy.mp4"
biçiminde ve ASCII olmalı.

Not: pip ile gelen OpenCV çoğu zaman H264 (avc1) yazamaz. Bu durumda mp4v'ye düşülür ve
uyarı verilir; yarışma öncesi kayıt formatını komitenin araçlarıyla mutlaka deneyin.
"""
from __future__ import annotations

import re
import unicodedata
import warnings
from datetime import date
from pathlib import Path

import cv2
import numpy as np

FOURCC_PREFERENCE = ("avc1", "H264", "mp4v")


def video_filename(match_no: int, team_name: str, day: date) -> str:
    """Örnek: 2_Anadolu_IHA_Takimi_14_07_2026.mp4 (özel ve Türkçe karakter yok)."""
    ascii_name = unicodedata.normalize("NFKD", team_name.replace("ı", "i").replace("İ", "I"))
    ascii_name = ascii_name.encode("ascii", "ignore").decode()
    safe_name = re.sub(r"[^A-Za-z0-9]+", "_", ascii_name).strip("_") or "Takim"
    return f"{match_no}_{safe_name}_{day:%d_%m_%Y}.mp4"


class VideoRecorder:
    """Kareleri mp4'e yazar. Çizimsiz ham kare vermek çağıranın sorumluluğu."""

    def __init__(self, path: Path, fps: float, frame_size: tuple[int, int]) -> None:
        """frame_size: (genişlik, yükseklik)."""
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = self._open(path, fps, frame_size)

    @staticmethod
    def _open(path: Path, fps: float, frame_size: tuple[int, int]) -> cv2.VideoWriter:
        for code in FOURCC_PREFERENCE:
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, frame_size)
            if writer.isOpened():
                if code == "mp4v":
                    warnings.warn("H264 encoder bulunamadı, mp4v kullanılıyor", stacklevel=3)
                return writer
        raise RuntimeError(f"Video yazıcı açılamadı: {path}")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()
