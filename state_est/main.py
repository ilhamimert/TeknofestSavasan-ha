"""Kalman filtresi ve GNSS füzyonu — iskelet (Hafta 1). Sahibi doldurur."""

from __future__ import annotations

from common.messages import OwnTelemetry, TargetGnss, TargetState, Track


def update(
    tracks: list[Track],
    target_gnss: TargetGnss | None = None,
    own: OwnTelemetry | None = None,
) -> TargetState | None:
    """Hedef durumunu kestirir; hedef yoksa None.

    tracks: görüntüden gelen izler. target_gnss: bozuk hedef GNSS'i (yoksa/kayıpsa None).
    own: bizim drone telemetrisi. Görsel takip başladıktan sonra hedef konumu için
    GNSS'e güvenilmemeli (şartname 6.1).
    """
    return None


def main() -> int:
    print("[state_est] iskelet çalışıyor (henüz işlev yok).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
