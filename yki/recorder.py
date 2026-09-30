"""Değerlendirme videosu kaydı (şartname 6.1.4).

Kurallar: orijinal görüntü (zoom/çizim yok, yalnızca kırmızı kilit dörtgeni ve sunucu saati),
H264 mp4, OpenCV 4.5 ve ffplay ile açılabilmeli, ad "MusabakaNo_TakimAdi_gg_aa_yyyy.mp4"
biçiminde ve ASCII olmalı.

H264 için imageio-ffmpeg paketinin getirdiği ffmpeg (libx264) kullanılır; kareler ona pipe edilir.
pip'teki OpenCV'nin kendi yazıcısı OpenH264 DLL'i olmadan H264 yazamadığı için kullanılmıyor.
"""

from __future__ import annotations

import re
import subprocess
import unicodedata
from datetime import date
from pathlib import Path
from types import TracebackType
from typing import Self

import imageio_ffmpeg
import numpy as np
from numpy.typing import NDArray

X264_CRF = "18"  # x264 kalitesi, düşük = daha iyi; 18 görsel olarak kayıpsız sayılır
STDERR_TAIL_CHARS = 500


def video_filename(match_no: int, team_name: str, day: date) -> str:
    """Örnek: 2_Anadolu_IHA_Takimi_14_07_2026.mp4 (özel ve Türkçe karakter yok)."""
    ascii_name = unicodedata.normalize("NFKD", team_name.replace("ı", "i").replace("İ", "I"))
    ascii_name = ascii_name.encode("ascii", "ignore").decode()
    safe_name = re.sub(r"[^A-Za-z0-9]+", "_", ascii_name).strip("_") or "Takim"
    return f"{match_no}_{safe_name}_{day:%d_%m_%Y}.mp4"


def _ffmpeg_command(path: Path, fps: float, width: int, height: int) -> list[str]:
    source = ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps)]
    encoder = ["-c:v", "libx264", "-preset", "veryfast", "-crf", X264_CRF, "-pix_fmt", "yuv420p"]
    return [
        imageio_ffmpeg.get_ffmpeg_exe(),
        *("-y", "-loglevel", "error"),
        *source,
        *("-i", "-"),
        "-an",
        *encoder,
        *("-movflags", "+faststart"),
        str(path),
    ]


class VideoRecorder:
    """Kareleri H264 mp4'e yazar. Çizimsiz ham kare vermek çağıranın sorumluluğudur.

    Kare biçimi: uint8, HxWx3, BGR. `with` bloğuyla kullanılırsa dosya hata olsa da kapatılır.
    """

    def __init__(self, path: Path, fps: float, frame_size: tuple[int, int]) -> None:
        """frame_size: (genişlik, yükseklik). yuv420p için ikisi de çift olmalı."""
        width, height = frame_size
        if width % 2 or height % 2:
            raise ValueError(f"H264 için genişlik ve yükseklik çift olmalı, gelen: {frame_size}")
        if fps <= 0:
            raise ValueError(f"fps pozitif olmalı, gelen: {fps}")
        self.path = path
        self._frame_size = frame_size
        path.parent.mkdir(parents=True, exist_ok=True)
        self._process: subprocess.Popen[bytes] | None = subprocess.Popen(
            _ffmpeg_command(path, fps, width, height),
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: NDArray[np.uint8]) -> None:
        """Bir kare yazar. Boyut uyuşmazlığı ValueError, kapanmış ffmpeg RuntimeError verir."""
        process = self._require_open()
        expected_shape = (self._frame_size[1], self._frame_size[0], 3)
        if frame.shape != expected_shape or frame.dtype != np.uint8:
            raise ValueError(
                f"kare {expected_shape} uint8 olmalı, gelen: {frame.shape} {frame.dtype}"
            )
        assert process.stdin is not None  # stdin=PIPE ile açıldı
        try:
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError(f"ffmpeg kapandı, kayıt durdu: {self._finish()}") from exc

    def close(self) -> None:
        """Dosyayı tamamlar. Birden çok kez çağrılabilir."""
        if self._process is None:
            return
        error = self._finish()
        if error:
            raise RuntimeError(f"ffmpeg hata verdi: {error}")

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _require_open(self) -> subprocess.Popen[bytes]:
        if self._process is None:
            raise RuntimeError("kayıt zaten kapatıldı")
        return self._process

    def _finish(self) -> str:
        """ffmpeg'i sonlandırır; hata varsa stderr'in sonunu, yoksa boş metin döndürür."""
        process = self._require_open()
        self._process = None
        _, stderr = process.communicate()
        if process.returncode == 0:
            return ""
        message = stderr.decode(errors="replace").strip()[-STDERR_TAIL_CHARS:]
        return message or f"çıkış kodu {process.returncode}"
