"""YOLO tespit ve veri seti: komut özeti.

Kütüphane girişi: `yolo_data.detector.Detector` (çalışma zamanı tespiti).
Veri seti ve eğitim araçları komut satırından çalışır (ayrıntı: yolo_data/README.md):

    python -m yolo_data.prepare extract|check|split   # video -> kare, etiket doğrulama, bölme
    python -m yolo_data.augment                       # train bölmesine augmentation
    python -m yolo_data.train                         # eğitim (veri doğrulamalı), best.pt -> model/
    python -m yolo_data.evaluation                    # boyut kovalı recall, hız, dayanıklılık
"""

from __future__ import annotations

from yolo_data.detector import Detector

__all__ = ["Detector", "main"]


def main() -> int:
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
