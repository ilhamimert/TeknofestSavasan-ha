"""Kare üzerine çizim. Fonksiyonlar girdi karesini değiştirmez, kopyasını döndürür."""
from __future__ import annotations

import cv2
import numpy as np

from common.messages import GuidanceCommand, TargetState, Track

GREEN = (80, 220, 80)
WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_tracks(frame: np.ndarray, tracks: list[Track]) -> np.ndarray:
    out = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = (int(v) for v in track.bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), GREEN, 2)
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
    if command is not None and command.roll_rad is not None:
        lines.append(f"Komut roll {np.degrees(command.roll_rad):+.1f} pitch {np.degrees(command.pitch_rad):+.1f}")
    for i, text in enumerate(lines):
        cv2.putText(out, text, (12, 26 + 24 * i), FONT, 0.6, WHITE, 1, cv2.LINE_AA)
    return out
