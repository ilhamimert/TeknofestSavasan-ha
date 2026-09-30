"""ByteTrack takip — iskelet (Hafta 1). Sahibi doldurur."""

from __future__ import annotations

from common.messages import Detection, Track


def update(detections: list[Detection]) -> list[Track]:
    """Bir karenin tespitlerini kimlikli izlere bağlar."""
    return []


def main() -> int:
    print("[tracking] iskelet çalışıyor (henüz işlev yok).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
