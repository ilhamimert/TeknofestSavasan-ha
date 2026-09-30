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

from common.config import CameraConfig, YkiConfig
from common.messages import (
    GuidanceCommand,
    LockStatus,
    MissionPhase,
    TargetState,
    Track,
)

FrameShape = tuple[int, int]  # (yükseklik, genişlik)


class FrameSource:
    """Video dosyası ya da kamera; kaynak boşsa sentetik gökyüzü karesi üretir."""

    def __init__(self, yki_cfg: YkiConfig, camera_cfg: CameraConfig) -> None:
        self.shape: FrameShape = (camera_cfg.height_px, camera_cfg.width_px)
        self._capture = None
        if yki_cfg.video_source:
            source = (
                int(yki_cfg.video_source)
                if yki_cfg.video_source.isdigit()
                else yki_cfg.video_source
            )
            self._capture = cv2.VideoCapture(source)
            if not self._capture.isOpened():
                raise RuntimeError(f"Video kaynağı açılamadı: {yki_cfg.video_source!r}")
            self.shape = (
                int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.shape[0],
                int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.shape[1],
            )

    def read(self) -> tuple[np.ndarray, float] | None:
        """(BGR kare, yakalanma zamanı) döndürür; video bittiyse None."""
        timestamp = time.time()
        if self._capture is None:
            return _synthetic_frame(self.shape), timestamp
        ok, frame = self._capture.read()
        return (frame, timestamp) if ok else None

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()


def _synthetic_frame(shape: FrameShape) -> np.ndarray:
    height, width = shape
    sky = np.linspace(230, 140, height)[:, None]  # float, uint8'de taşmasın
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[..., 0] = sky
    frame[..., 1] = sky * 0.75
    frame[..., 2] = sky * 0.35
    return frame


def get_tracks(timestamp: float, shape: FrameShape) -> list[Track]:
    """SAHTE: tracking.update çıktısı yerine iki hareketli kutu."""
    height, width = shape
    tracks = []
    for track_id, (phase, box_w, box_h) in enumerate(
        [(0.0, 0.16, 0.08), (2.1, 0.09, 0.05)], start=1
    ):
        cx = width / 2 + 0.28 * width * math.cos(timestamp * 0.6 + phase)
        cy = height / 2 + 0.2 * height * math.sin(timestamp * 0.9 + phase)
        w, h = box_w * width, box_h * height
        bbox = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        tracks.append(
            Track(track_id, bbox, conf=0.9 - 0.1 * track_id, class_id=0, timestamp=timestamp)
        )
    return tracks


def get_lock_status(tracks: list[Track], timestamp: float) -> LockStatus:
    """SAHTE: ilk iz varsa kilitli say. Gerçek kilit kuralları tracking tarafında olacak."""
    if not tracks:
        return LockStatus(is_locked=False, timestamp=timestamp)
    return LockStatus(True, timestamp, rect=tracks[0].bbox, track_id=tracks[0].track_id)


def get_target_state(tracks: list[Track], shape: FrameShape) -> TargetState | None:
    """SAHTE: state_est.update çıktısı yerine ilk izden uydurulmuş bir durum."""
    if not tracks:
        return None
    first = tracks[0]
    cx, cy = first.center_px
    height, width = shape
    position = (120.0, (cx - width / 2) / 10, (cy - height / 2) / 10)
    return TargetState(position, (-5.0, 0.0, 0.0), first.timestamp, track_id=first.track_id)


def get_guidance_command(state: TargetState | None, timestamp: float) -> GuidanceCommand | None:
    """SAHTE: guidance.compute çıktısı yerine hedefe göre orantılı bir komut."""
    if state is None:
        return None
    _, east, down = state.position_ned_m
    return GuidanceCommand(
        timestamp=timestamp,
        roll_rad=max(-0.5, min(0.5, east / 100)),
        pitch_rad=max(-0.3, min(0.3, -down / 100)),
        yaw_rate_rps=0.0,
        throttle=0.6,
        phase=MissionPhase.TRACK_VISUAL,
    )


def get_server_time_ms() -> int:
    """SAHTE: yarışma sunucusunun saati (ms). Gerçekte hakem sunucusundan senkronlanacak."""
    return int(time.time() * 1000)
