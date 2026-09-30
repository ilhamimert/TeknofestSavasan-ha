"""PID ve güdüm — iskelet (Hafta 1). Sahibi doldurur."""

from __future__ import annotations

from common.messages import GuidanceCommand, TargetState


def compute(state: TargetState | None) -> GuidanceCommand | None:
    """Hedef durumundan güdüm komutu üretir; hedef yoksa `None`."""
    return None


def main() -> int:
    print("[guidance] iskelet çalışıyor (henüz işlev yok).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
