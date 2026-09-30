"""YKI arayüzü: video/kamera karesi üzerine izleri ve durumu çizer.

Şimdilik veri yki/integration.py'daki sahte fonksiyonlardan geliyor.
Çalıştır: python -m yki.main            (q veya ESC ile çıkılır)
          python -m yki.main --frames 30 --no-window   (pencere açmadan deneme)
"""
from __future__ import annotations

import argparse
import time

import cv2

from common.config import Config, load_config
from yki import integration, overlay

QUIT_KEYS = (ord("q"), 27)


def run(cfg: Config, max_frames: int | None = None, show: bool = True) -> int:
    """Ana döngü. Çizilen kare sayısını döndürür."""
    source = integration.FrameSource(cfg.yki)
    min_period = 1.0 / cfg.yki.max_display_fps
    drawn = 0
    last_tick = time.perf_counter()
    try:
        while max_frames is None or drawn < max_frames:
            item = source.read()
            if item is None:
                break
            frame, timestamp = item

            tracks = integration.get_tracks(timestamp)
            state = integration.get_target_state(tracks)
            command = integration.get_guidance_command(state)

            now = time.perf_counter()
            fps = 1.0 / max(now - last_tick, 1e-6)
            last_tick = now

            view = overlay.draw_status(overlay.draw_tracks(frame, tracks), state, command, fps)
            drawn += 1
            if show:
                cv2.imshow(cfg.yki.window_name, view)
                delay_ms = max(1, int((min_period - (time.perf_counter() - now)) * 1000))
                if cv2.waitKey(delay_ms) & 0xFF in QUIT_KEYS:
                    break
    finally:
        source.close()
        if show:
            cv2.destroyAllWindows()
    return drawn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="YKI arayüzü (sahte veriyle)")
    parser.add_argument("--frames", type=int, default=None, help="bu kadar kare çizip çık")
    parser.add_argument("--no-window", action="store_true", help="pencere açma")
    parser.add_argument("--config", default=None, help="TOML ayar dosyası")
    args = parser.parse_args(argv)

    run(load_config(args.config), max_frames=args.frames, show=not args.no_window)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
