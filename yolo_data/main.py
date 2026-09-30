"""YOLO tespit ve veri seti — iskelet (Hafta 1). Sahibi doldurur."""

from __future__ import annotations

from typing import TYPE_CHECKING

from common.messages import Detection

if TYPE_CHECKING:
    import numpy as np


def detect(frame: np.ndarray, timestamp: float) -> list[Detection]:
    """BGR kare (HxWx3) üzerinde tespit yapar. `timestamp` karenin yakalanma zamanıdır."""
    return []


def main() -> int:
    print("[yolo_data] iskelet çalışıyor (henüz işlev yok).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
