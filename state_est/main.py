"""Durum kestirimi (hedef GNSS'i için Kalman füzyonu).

Kütüphane girişi: `StateEstimator` (bkz. estimator.py). Bu dosya komut satırı demosudur:

    python -m state_est.main          # bozuk GNSS senaryolarında filtre doğrulama tablosu
"""

from __future__ import annotations

from state_est import evaluate
from state_est.estimator import StateEstimator

__all__ = ["StateEstimator", "main"]


def main() -> int:
    return evaluate.main([])


if __name__ == "__main__":
    raise SystemExit(main())
