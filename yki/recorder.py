"""Değerlendirme videosu kaydı (şartname 6.1.4).

Kurallar: orijinal görüntü (zoom/çizim yok, yalnızca kırmızı kilit dörtgeni ve sunucu saati),
H264 mp4, OpenCV 4.5 ve ffplay ile açılabilmeli, ad "MusabakaNo_TakimAdi_gg_aa_yyyy.mp4"
biçiminde ve ASCII olmalı.

H264 için imageio-ffmpeg paketinin getirdiği ffmpeg (libx264) kullanılır; kareler ona pipe edilir.
pip'teki OpenCV'nin kendi yazıcısı openh264 DLL'i olmadan H264 yazamıyor, o yüzden sadece
imageio-ffmpeg yoksa yedek olarak OpenCV mp4v'ye düşülür (şartnameye uygun değildir, uyarı verir).
"""
from __future__ import annotations

import re
import subprocess
import unicodedata
import warnings
from datetime import date
from pathlib import Path

import cv2
import numpy as np

CRF = "18"  # x264 kalitesi, düşük = daha iyi; 18 görsel olarak kayıpsız sayılır


def video_filename(match_no: int, team_name: str, day: date) -> str:
    """Örnek: 2_Anadolu_IHA_Takimi_14_07_2026.mp4 (özel ve Türkçe karakter yok)."""
    ascii_name = unicodedata.normalize("NFKD", team_name.replace("ı", "i").replace("İ", "I"))
    ascii_name = ascii_name.encode("ascii", "ignore").decode()
    safe_name = re.sub(r"[^A-Za-z0-9]+", "_", ascii_name).strip("_") or "Takim"
    return f"{match_no}_{safe_name}_{day:%d_%m_%Y}.mp4"


class VideoRecorder:
    """Kareleri mp4'e yazar. Çizimsiz ham kare vermek çağıranın sorumluluğu."""

    def __init__(self, path: Path, fps: float, frame_size: tuple[int, int]) -> None:
        """frame_size: (genişlik, yükseklik). yuv420p için ikisi de çift olmalı."""
        width, height = frame_size
        if width % 2 or height % 2:
            raise ValueError(f"H264 için genişlik ve yükseklik çift olmalı, gelen: {frame_size}")
        self.path = path
        self._frame_size = frame_size
        path.parent.mkdir(parents=True, exist_ok=True)
        self._process: subprocess.Popen[bytes] | None = None
        self._writer: cv2.VideoWriter | None = None
        try:
            import imageio_ffmpeg
        except ImportError:
            warnings.warn("imageio-ffmpeg yok, mp4v kullanılıyor (H264 değil)", stacklevel=2)
            self._writer = self._open_opencv(path, fps, frame_size)
        else:
            self._process = self._open_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe(), path, fps, frame_size)

    @staticmethod
    def _open_ffmpeg(exe: str, path: Path, fps: float, size: tuple[int, int]) -> subprocess.Popen[bytes]:
        cmd = [
            exe, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", CRF, "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ]  # fmt: skip
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    @staticmethod
    def _open_opencv(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise RuntimeError(f"Video yazıcı açılamadı: {path}")
        return writer

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self._frame_size:
            raise ValueError(f"kare boyutu {self._frame_size} olmalı, gelen: {frame.shape[1]}x{frame.shape[0]}")
        if self._process is not None:
            assert self._process.stdin is not None
            try:
                self._process.stdin.write(np.ascontiguousarray(frame).tobytes())
            except BrokenPipeError as exc:
                raise RuntimeError("ffmpeg beklenmedik şekilde kapandı, kayıt durdu") from exc
        elif self._writer is not None:
            self._writer.write(frame)

    def close(self) -> None:
        if self._process is not None:
            assert self._process.stdin is not None
            self._process.stdin.close()
            code = self._process.wait()
            if code != 0:
                raise RuntimeError(f"ffmpeg hata koduyla bitti: {code}")
        if self._writer is not None:
            self._writer.release()
