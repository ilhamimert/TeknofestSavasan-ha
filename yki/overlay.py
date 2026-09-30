"""Kare üzerine çizim. Fonksiyonlar girdi karesini değiştirmez, kopyasını döndürür.

İki ayrı görünüm var, karıştırmayın:
- Kayıt karesi (değerlendirme videosu): sadece kırmızı kilit dörtgeni ve sunucu saati çizilir
  (draw_lock_rect, draw_server_clock). Şartname başka çizim/işlem istemiyor.
- Operatör ekranı: kayıt karesinin üstüne izler ve durum yazısı eklenir (draw_tracks, draw_status).
"""
from __future__ import annotations

from datetime import datetime, timezone

import cv2
import numpy as np

from common.config import LockConfig
from common.messages import GuidanceCommand, LockStatus, TargetState, Track

GREEN = (80, 220, 80)
WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_lock_rect(frame: np.ndarray, lock: LockStatus, cfg: LockConfig) -> np.ndarray:
    """Kilit varsa dörtgeni şartnamedeki renk ve kalınlıkta çizer."""
    out = frame.copy()
    if lock.is_locked and lock.rect is not None:
        x1, y1, x2, y2 = (int(v) for v in lock.rect)
        cv2.rectangle(out, (x1, y1), (x2, y2), cfg.rect_color_bgr, cfg.rect_thickness_px)
    return out


def draw_server_clock(frame: np.ndarray, server_time_ms: int) -> np.ndarray:
    """Sağ üste ms hassasiyetinde sunucu saatini yazar."""
    out = frame.copy()
    stamp = datetime.fromtimestamp(server_time_ms / 1000, tz=timezone.utc).strftime("%H:%M:%S.%f")[:-3]
    (text_w, text_h), _ = cv2.getTextSize(stamp, FONT, 0.6, 1)
    origin = (out.shape[1] - text_w - 8, text_h + 8)
    cv2.putText(out, stamp, origin, FONT, 0.6, WHITE, 1, cv2.LINE_AA)
    return out


def draw_tracks(frame: np.ndarray, tracks: list[Track]) -> np.ndarray:
    out = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = (int(v) for v in track.bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), GREEN, 1)
        label = f"#{track.track_id} {track.conf:.2f}"
        cv2.putText(out, label, (x1, max(y1 - 6, 12)), FONT, 0.5, GREEN, 1, cv2.LINE_AA)
    return out


def draw_status(
    frame: np.ndarray,
    state: TargetState | None,
    command: GuidanceCommand | None,
    fps: float,
) -> np.ndarray:
    out = frame.copy()
    lines = [f"FPS {fps:.0f}"]
    if state is not None:
        lines.append(f"Hedef mesafe {state.range_m:.0f} m (track #{state.track_id})")
    else:
        lines.append("Hedef yok")
    if command is not None:
        roll, pitch = np.degrees(command.roll_rad), np.degrees(command.pitch_rad)
        lines.append(f"Faz {command.phase.value}  roll {roll:+.1f} pitch {pitch:+.1f}")
    for i, text in enumerate(lines):
        cv2.putText(out, text, (12, 26 + 24 * i), FONT, 0.6, WHITE, 1, cv2.LINE_AA)
    return out
