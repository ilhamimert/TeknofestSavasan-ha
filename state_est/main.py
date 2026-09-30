"""Kalman filtresi ve GNSS füzyonu — iskelet (Hafta 1). Sahibi doldurur."""
from __future__ import annotations

from common.messages import TargetState, Track


def update(tracks: list[Track]) -> TargetState | None:
    """Güncel izlerden hedef durumunu kestirir; hedef yoksa `None`."""
    return None


def main() -> int:
    print("[state_est] iskelet çalışıyor (henüz işlev yok).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
