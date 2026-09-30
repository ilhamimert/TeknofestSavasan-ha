"""YKI'nin diğer modüllerden veri aldığı yer.

Şimdilik hepsi sahte veri üreten stub. Modüller hazır oldukça buradaki gövdeler
gerçek çağrılarla (yolo_data.detect -> tracking.update -> ...) değiştirilecek.
Fonksiyon imzaları sabit kalsın ki arayüz kodu bozulmasın.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from common.config import YkiConfig
from common.messages import GuidanceCommand, TargetState, Track

FRAME_SIZE = (720, 1280)  # sentetik kare (yükseklik, genişlik)


class FrameSource:
    """Video dosyası ya da kamera; kaynak boşsa sentetik gökyüzü karesi üretir."""

    def __init__(self, cfg: YkiConfig) -> None:
        self._capture = None
        if cfg.video_source:
            source = int(cfg.video_source) if cfg.video_source.isdigit() else cfg.video_source
            self._capture = cv2.VideoCapture(source)
            if not self._capture.isOpened():
                raise RuntimeError(f"Video kaynağı açılamadı: {cfg.video_source!r}")

    def read(self) -> tuple[np.ndarray, float] | None:
        """(BGR kare, yakalanma zamanı) döndürür; video bittiyse None."""
        timestamp = time.time()
        if self._capture is None:
            return _synthetic_frame(), timestamp
        ok, frame = self._capture.read()
        return (frame, timestamp) if ok else None

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()


def _synthetic_frame() -> np.ndarray:
    height, width = FRAME_SIZE
    # yukarıdan aşağı açılan mavi gökyüzü degradesi
    sky = np.linspace(230, 140, height)[:, None]  # float, uint8'de taşmasın
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[..., 0] = sky
    frame[..., 1] = sky * 0.75
    frame[..., 2] = sky * 0.35
    return frame


def get_tracks(timestamp: float) -> list[Track]:
    """SAHTE: tracking.update çıktısı yerine iki hareketli kutu."""
    height, width = FRAME_SIZE
    tracks = []
    for track_id, (phase, box_w, box_h) in enumerate([(0.0, 90, 40), (2.1, 50, 24)], start=1):
        cx = width / 2 + 350 * math.cos(timestamp * 0.6 + phase)
        cy = height / 2 + 150 * math.sin(timestamp * 0.9 + phase)
        bbox = (cx - box_w / 2, cy - box_h / 2, cx + box_w / 2, cy + box_h / 2)
        tracks.append(Track(track_id, bbox, conf=0.9 - 0.2 * track_id / 2, class_id=0, timestamp=timestamp))
    return tracks


def get_target_state(tracks: list[Track]) -> TargetState | None:
    """SAHTE: state_est.update çıktısı yerine ilk izden uydurulmuş bir durum."""
    if not tracks:
        return None
    first = tracks[0]
    cx, cy = first.center_px
    height, width = FRAME_SIZE
    position = (120.0, (cx - width / 2) / 10, (cy - height / 2) / 10)
    return TargetState(position, (-5.0, 0.0, 0.0), first.timestamp, track_id=first.track_id)


def get_guidance_command(state: TargetState | None) -> GuidanceCommand | None:
    """SAHTE: guidance.compute çıktısı yerine hedefe göre orantılı bir komut."""
    if state is None:
        return None
    _, east, down = state.position_ned_m
    return GuidanceCommand.attitude(
        timestamp=state.timestamp,
        roll_rad=max(-0.5, min(0.5, east / 100)),
        pitch_rad=max(-0.3, min(0.3, -down / 100)),
        yaw_rad=0.0,
        throttle=0.6,
    )
